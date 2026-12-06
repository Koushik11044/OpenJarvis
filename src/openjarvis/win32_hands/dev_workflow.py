"""Developer & Git Workspace Pack: inspect local Git repos, search codebases, and launch editors."""

from __future__ import annotations

import fnmatch
import os
from pathlib import Path
import shutil
import subprocess
from typing import Any

from openjarvis.win32_hands.permissions import PermissionTier, ToolRegistry

_SKIP_CODE_DIRS = {
    ".git",
    ".venv",
    "venv",
    "node_modules",
    "__pycache__",
    ".pytest_cache",
    "dist",
    "build",
    "browser-profile",
}

_BINARY_EXTS = {
    ".png",
    ".jpg",
    ".jpeg",
    ".gif",
    ".webp",
    ".ico",
    ".pdf",
    ".exe",
    ".dll",
    ".pyd",
    ".onnx",
    ".db",
    ".sqlite",
    ".zip",
    ".mp3",
    ".wav",
}


def register_dev_tools(registry: ToolRegistry) -> None:
    """Register Git repository inspection, codebase grep, and editor launch tools."""

    @registry.register(
        name="git_repo_inspect",
        description="Inspect a local Git repository (status, diff, staged_diff, or recent commit log).",
        parameters={
            "type": "object",
            "properties": {
                "repo_path": {
                    "type": "string",
                    "description": "Path to the Git repository folder (defaults to current workspace).",
                },
                "action": {
                    "type": "string",
                    "enum": ["status", "diff", "staged_diff", "log"],
                    "description": "Git inspection action.",
                },
            },
            "required": ["action"],
        },
        tier=PermissionTier.AUTO_READ,
    )
    def git_repo_inspect(action: str = "status", repo_path: str = ".") -> dict[str, Any]:
        target = Path(repo_path).expanduser().resolve()
        if not target.exists():
            return {"ok": False, "error": f"Path does not exist: {target}"}

        cmd_map = {
            "status": ["git", "status", "-sb"],
            "diff": ["git", "diff"],
            "staged_diff": ["git", "diff", "--cached"],
            "log": ["git", "log", "-n", "12", "--oneline", "--decorate"],
        }
        cmd = cmd_map.get(action, ["git", "status", "-sb"])
        proc = subprocess.run(
            cmd,
            cwd=str(target),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=15,
        )
        if proc.returncode != 0:
            return {
                "ok": False,
                "repo": str(target),
                "error": proc.stderr.strip() or "Not a Git repository or Git not installed.",
            }
        return {
            "ok": True,
            "repo": str(target),
            "action": action,
            "output": proc.stdout[:10000] or "(Clean / no output)",
        }

    @registry.register(
        name="search_codebase",
        description="Search source-code files inside a folder for a function name, error message, or text snippet.",
        parameters={
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Substring or symbol to search for."},
                "folder": {
                    "type": "string",
                    "description": "Root project directory to search (default '.').",
                },
                "file_pattern": {
                    "type": "string",
                    "description": "Optional filename glob filter (e.g. '*.py' or '*.js').",
                },
            },
            "required": ["query"],
        },
        tier=PermissionTier.AUTO_READ,
    )
    def search_codebase(
        query: str, folder: str = ".", file_pattern: str = ""
    ) -> dict[str, Any]:
        root = Path(folder).expanduser().resolve()
        if not root.exists():
            return {"ok": False, "error": f"Folder not found: {root}"}

        needle = query.lower()
        hits: list[dict[str, Any]] = []
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = [d for d in dirnames if d not in _SKIP_CODE_DIRS]
            for fn in filenames:
                if file_pattern and not fnmatch.fnmatch(fn.lower(), file_pattern.lower()):
                    continue
                fpath = Path(dirpath) / fn
                if fpath.suffix.lower() in _BINARY_EXTS:
                    continue
                try:
                    if fpath.stat().st_size > 1_500_000:
                        continue
                    lines = fpath.read_text(encoding="utf-8", errors="ignore").splitlines()
                except OSError:
                    continue
                for idx, line in enumerate(lines, start=1):
                    if needle in line.lower():
                        hits.append(
                            {
                                "file": str(fpath),
                                "line": idx,
                                "snippet": line.strip()[:180],
                            }
                        )
                        if len(hits) >= 30:
                            return {"ok": True, "count": len(hits), "matches": hits}
        return {"ok": True, "count": len(hits), "matches": hits}

    @registry.register(
        name="open_project_in_editor",
        description="Open a project folder or file in VS Code ('code'), Windows Terminal ('wt'), or File Explorer ('explorer').",
        parameters={
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Folder or file path to open."},
                "editor": {
                    "type": "string",
                    "enum": ["code", "wt", "explorer"],
                    "description": "Target developer tool (default 'code').",
                },
            },
            "required": ["path"],
        },
        tier=PermissionTier.AUTO_SAFE,
    )
    def open_project_in_editor(path: str, editor: str = "code") -> dict[str, Any]:
        target = Path(path).expanduser().resolve()
        if not target.exists():
            return {"ok": False, "error": f"Path not found: {target}"}

        if editor == "explorer":
            subprocess.Popen(["explorer.exe", str(target)], shell=False)  # noqa: S603
            return {"ok": True, "opened": str(target), "editor": "explorer"}
        if editor == "wt":
            exe = shutil.which("wt") or "wt.exe"
            subprocess.Popen([exe, "-d", str(target if target.is_dir() else target.parent)], shell=False)  # noqa: S603
            return {"ok": True, "opened": str(target), "editor": "wt"}

        code_exe = shutil.which("code") or shutil.which("code.cmd")
        if not code_exe:
            return {"ok": False, "error": "VS Code ('code') CLI not found in PATH."}
        subprocess.Popen([code_exe, str(target)], shell=False)  # noqa: S603
        return {"ok": True, "opened": str(target), "editor": "code"}
