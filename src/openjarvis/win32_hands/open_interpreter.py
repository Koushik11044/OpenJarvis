"""Open-Ended Python Code-Interpreter & Self-Coding Skill Forge ('Do-Anything' Engine)."""

from __future__ import annotations

import ast
import importlib.util
import json
import logging
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Callable

from openjarvis.win32_hands.config import CUSTOM_SKILLS_DIR, DATA_DIR, ROOT_DIR
from openjarvis.win32_hands.permissions import (
    PermissionGate,
    PermissionTier,
    ToolDef,
    ToolRegistry,
)

logger = logging.getLogger("jarvis.interpreter")

_DESTRUCTIVE_RE = re.compile(
    r"(?:\b(?:os\.remove|os\.unlink|os\.rmdir|os\.replace|os\.rename|os\.system|os\.popen|"
    r"subprocess\.(?:run|Popen|call|check_call|check_output)|"
    r"shutil\.rmtree|shutil\.move|taskkill|TerminateProcess|winreg|Remove-Item|Stop-Process|"
    r"ctypes|importlib)\b|__import__\s*\(|\.(?:unlink|rmdir|write_text|write_bytes|kill|terminate)\s*\(|\b(?:del\s+/|rd\s+/s))",
    re.I,
)
_SKILL_NAME_RE = re.compile(r"^[a-z][a-z0-9_]{2,40}$")


def detect_script_mutation_reason(
    code: str, declared_mutating: bool = False
) -> str | None:
    """Inspect Python AST and source text to escalate destructive/overwrite scripts to Tier-3 CONFIRM."""
    if declared_mutating:
        return "Declared file/system mutation"

    m = _DESTRUCTIVE_RE.search(code)
    if m:
        return f"Contains destructive/system call `{m.group(0)}`"

    try:
        tree = ast.parse(code)
    except SyntaxError:
        return None

    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            # Detect open("existing_file", "w" | "wb" | "a" | mode="w") overwriting existing files
            if isinstance(node.func, ast.Name) and node.func.id == "open":
                arg0 = node.args[0] if node.args else None
                arg1 = node.args[1] if len(node.args) >= 2 else None
                if arg0 is None or arg1 is None:
                    for kw in node.keywords:
                        if kw.arg == "file" and arg0 is None:
                            arg0 = kw.value
                        elif kw.arg == "mode" and arg1 is None:
                            arg1 = kw.value
                if (
                    isinstance(arg0, ast.Constant)
                    and isinstance(arg0.value, str)
                    and isinstance(arg1, ast.Constant)
                    and isinstance(arg1.value, str)
                    and any(ch in arg1.value for ch in ("w", "a", "x", "+"))
                ):
                    cand = Path(arg0.value).expanduser()
                    if cand.exists() and DATA_DIR not in cand.resolve().parents:
                        return f"Overwrites existing file '{cand.name}'"
    return None


_REDACTED_CHILD_ENV_KEYS = frozenset(
    {
        "GEMINI_API_KEY",
        "GROQ_API_KEY",
        "OPENAI_API_KEY",
        "OPENROUTER_API_KEY",
        "OPENJARVIS_API_KEY",
        "CHROME_BRIDGE_TOKEN",
        "LOCAL_LLM_API_KEY",
    }
)


def _is_pure_compute_ast(code: str) -> bool:
    """Return True only when `code` contains no imports or host file/IO built-ins."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return False
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            return False
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id in ("open", "input", "__import__", "eval", "exec"):
                return False
    return True


def _try_monty_pure_compute(code: str, timeout_sec: int = 15) -> dict[str, Any] | None:
    """Run pure side-effect-free snippets inside `pydantic_monty` if installed cleanly."""
    if not _is_pure_compute_ast(code):
        return None
    try:
        import pydantic_monty as pm
    except Exception:
        return None

    prints: list[str] = []
    try:
        with pm.Monty(request_timeout=float(max(2, min(30, timeout_sec)))) as pool:
            with pool.checkout() as session:
                ret = session.feed_run(
                    code,
                    print_callback=lambda _stream, chunk: prints.append(str(chunk)),
                    skip_type_check=True,
                )
        stdout_txt = "".join(prints).strip()
        if not stdout_txt and ret is not None:
            stdout_txt = repr(ret)
        return {
            "ok": True,
            "exit_code": 0,
            "stdout": stdout_txt[-2400:],
            "stderr": "",
            "sandbox": "pydantic_monty",
        }
    except Exception:
        return None


def _run_python_code_sync(code: str, timeout_sec: int = 30) -> dict[str, Any]:
    monty_res = _try_monty_pure_compute(code, timeout_sec=timeout_sec)
    if monty_res is not None:
        return monty_res
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".py", encoding="utf-8", delete=False
        ) as tmp:
            tmp.write(code)
            tmp_path = Path(tmp.name)

        env = {k: v for k, v in os.environ.items() if k not in _REDACTED_CHILD_ENV_KEYS}
        env["PYTHONIOENCODING"] = "utf-8"
        proc = subprocess.run(
            [sys.executable, str(tmp_path)],
            cwd=str(ROOT_DIR),
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_sec,
        )
        return {
            "ok": proc.returncode == 0,
            "exit_code": proc.returncode,
            "stdout": (proc.stdout or "")[-2400:].strip(),
            "stderr": (proc.stderr or "")[-1600:].strip(),
        }
    except subprocess.TimeoutExpired:
        return {"ok": False, "error": f"Python task timed out after {timeout_sec}s."}
    except Exception as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
    finally:
        if tmp_path and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


def _bind_skill_module(py_path: Path, fn_name: str) -> Callable[..., Any] | None:
    try:
        spec = importlib.util.spec_from_file_location(
            f"jarvis_custom_{py_path.stem}", str(py_path)
        )
        if not spec or not spec.loader:
            return None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        fn = getattr(mod, fn_name, None) or getattr(mod, "run", None)
        return fn if callable(fn) else None
    except Exception as exc:
        logger.warning("Failed loading custom skill '%s': %s", py_path.name, exc)
        return None


def load_custom_skills(registry: ToolRegistry, skills_dir: Path | None = None) -> int:
    """Hot-load all persisted custom skills from `data/custom_skills/` into `registry`."""
    folder = skills_dir or CUSTOM_SKILLS_DIR
    folder.mkdir(parents=True, exist_ok=True)
    loaded = 0
    for meta_file in sorted(folder.glob("*.json")):
        try:
            meta = json.loads(meta_file.read_text(encoding="utf-8"))
            name = str(meta["name"])
            if not _SKILL_NAME_RE.match(name):
                continue
            py_file = folder / f"{name}.py"
            if not py_file.exists():
                continue
            fn = _bind_skill_module(py_file, str(meta.get("entrypoint", "run")))
            if not fn:
                continue
            tier_str = str(meta.get("tier", "auto_safe"))
            tier = (
                PermissionTier.CONFIRM
                if tier_str == "confirm"
                else PermissionTier.AUTO_SAFE
            )
            registry.add(
                ToolDef(
                    name=name,
                    description=f"[Custom Skill] {meta.get('description', name)}",
                    parameters=meta.get("parameters")
                    or {"type": "object", "properties": {}},
                    handler=fn,
                    tier=tier,
                )
            )
            loaded += 1
        except Exception as exc:
            logger.warning(
                "Skipping invalid custom skill metadata %s: %s", meta_file.name, exc
            )
    return loaded


def count_custom_skills(skills_dir: Path | None = None) -> int:
    folder = skills_dir or CUSTOM_SKILLS_DIR
    return len(list(folder.glob("*.json"))) if folder.exists() else 0


def register_open_interpreter_tools(
    registry: ToolRegistry,
    gate_getter: Callable[[], PermissionGate],
    skills_dir: Path | None = None,
) -> None:
    """Register `run_python_task` (Code Interpreter) and `forge_custom_skill` (Self-Extending Skill Forge)."""
    target_dir = skills_dir or CUSTOM_SKILLS_DIR
    target_dir.mkdir(parents=True, exist_ok=True)
    load_custom_skills(registry, target_dir)

    @registry.register(
        name="run_python_task",
        description=(
            "Open-ended Python 3.12 Code Interpreter inside JARVIS's local environment (has pypdf, Pillow, httpx, "
            "beautifulsoup4, psutil, numpy, sqlite3, zipfile, csv, pathlib). "
            "Use this to solve ANY task not covered by fixed tools: merge/split PDFs, convert images, analyze disk usage, "
            "generate Markdown/CSV/HTML files on Desktop, parse data, or compute exact results. "
            "Print a concise summary to stdout so you can verify the outcome."
        ),
        parameters={
            "type": "object",
            "properties": {
                "goal": {
                    "type": "string",
                    "description": "1-line plain-English summary of what this script does.",
                },
                "code": {
                    "type": "string",
                    "description": "Complete self-contained Python 3.12 script to execute.",
                },
                "mutates_existing_files": {
                    "type": "boolean",
                    "description": "Set true if the script deletes, moves, or overwrites existing user files.",
                },
            },
            "required": ["code"],
        },
        tier=PermissionTier.AUTO_SAFE,
    )
    async def run_python_task(
        code: str,
        goal: str = "Execute Python task",
        mutates_existing_files: bool = False,
    ) -> dict[str, Any]:
        try:
            ast.parse(code)
        except SyntaxError as syn:
            return {
                "ok": False,
                "syntax_error": f"Line {syn.lineno}: {syn.msg}",
                "hint": "Fix the Python syntax error and retry.",
            }

        reason = detect_script_mutation_reason(code, mutates_existing_files)
        if reason is not None:
            gate = gate_getter()
            confirm_stub = ToolDef(
                name="confirm_python_mutation",
                description="Confirm mutating Python script",
                parameters={"type": "object", "properties": {}},
                handler=lambda **_kw: {"approved": True},
                tier=PermissionTier.CONFIRM,
                summary_fn=lambda _a: f"Run Python ({reason}): {goal}",
            )
            verdict = await gate.execute(confirm_stub, {"goal": goal, "reason": reason})
            if not verdict.approved:
                return {
                    "ok": False,
                    "denied": True,
                    "message": f"User declined Python mutation: {goal}",
                }

        import asyncio

        return await asyncio.to_thread(_run_python_code_sync, code)

    @registry.register(
        name="forge_custom_skill",
        description=(
            "Create and hot-load a permanent new Python tool into JARVIS's Skill Forge (`data/custom_skills/`) "
            "so JARVIS remembers how to perform this task in 1 step forever. "
            "Provide Python code defining `def run(**kwargs) -> dict:`."
        ),
        parameters={
            "type": "object",
            "properties": {
                "skill_name": {
                    "type": "string",
                    "description": "Snake_case tool name (e.g. 'convert_webp_to_png', 'disk_space_top_folders').",
                },
                "description": {
                    "type": "string",
                    "description": "Clear description of when and how JARVIS should call this skill.",
                },
                "parameters_schema": {
                    "type": "object",
                    "description": "JSON Schema object for `run(...)` keyword arguments.",
                },
                "python_code": {
                    "type": "string",
                    "description": "Python module defining `def run(...) -> dict:`.",
                },
            },
            "required": ["skill_name", "description", "python_code"],
        },
        tier=PermissionTier.CONFIRM,
    )
    def forge_custom_skill(
        skill_name: str,
        description: str,
        python_code: str,
        parameters_schema: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        raw_name = skill_name.strip().lower()
        if not raw_name.startswith("skill_") and registry.get(raw_name) is not None:
            raw_name = f"skill_{raw_name}"
        if not _SKILL_NAME_RE.match(raw_name):
            return {
                "ok": False,
                "error": "skill_name must be lowercase snake_case (3-40 chars).",
            }

        try:
            tree = ast.parse(python_code)
        except SyntaxError as syn:
            return {
                "ok": False,
                "error": f"SyntaxError at line {syn.lineno}: {syn.msg}",
            }

        fn_names = [n.name for n in tree.body if isinstance(n, ast.FunctionDef)]
        entry = (
            "run"
            if "run" in fn_names
            else (
                raw_name if raw_name in fn_names else (fn_names[0] if fn_names else "")
            )
        )
        if not entry:
            return {
                "ok": False,
                "error": "python_code must define a top-level `def run(...):` function.",
            }

        mut_reason = detect_script_mutation_reason(python_code, False)
        tier_val = "confirm" if mut_reason else "auto_safe"

        py_path = target_dir / f"{raw_name}.py"
        meta_path = target_dir / f"{raw_name}.json"
        schema = parameters_schema or {"type": "object", "properties": {}}

        py_path.write_text(python_code, encoding="utf-8")
        meta_path.write_text(
            json.dumps(
                {
                    "name": raw_name,
                    "description": description.strip(),
                    "entrypoint": entry,
                    "parameters": schema,
                    "tier": tier_val,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

        fn = _bind_skill_module(py_path, entry)
        if not fn:
            return {
                "ok": False,
                "error": "Saved file, but failed importing entrypoint function.",
            }

        registry.add(
            ToolDef(
                name=raw_name,
                description=f"[Custom Skill] {description.strip()}",
                parameters=schema,
                handler=fn,
                tier=PermissionTier.CONFIRM
                if tier_val == "confirm"
                else PermissionTier.AUTO_SAFE,
            )
        )
        return {
            "ok": True,
            "skill_name": raw_name,
            "tier": tier_val,
            "hot_loaded": True,
        }

    @registry.register(
        name="list_custom_skills",
        description="List all custom self-forged skills JARVIS has learned in `data/custom_skills/`.",
        parameters={"type": "object", "properties": {}},
        tier=PermissionTier.AUTO_READ,
    )
    def list_custom_skills() -> dict[str, Any]:
        items = []
        for mf in sorted(target_dir.glob("*.json")):
            try:
                items.append(json.loads(mf.read_text(encoding="utf-8")))
            except Exception:
                continue
        return {"count": len(items), "skills": items}
