"""Vercel Labs `agent-browser` Live Accessibility-Ref Browser Tool (`@e1`, `@e2`)."""

from __future__ import annotations

import asyncio
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from openjarvis.win32_hands.browser import resolve_browser_exe
from openjarvis.win32_hands.config import JarvisConfig, find_stack_binary
from openjarvis.win32_hands.permissions import PermissionTier, ToolRegistry

_NATIVE_AB_REL = (
    r"npm-global\node_modules\agent-browser\bin\agent-browser-win32-x64.exe"
)
_CMD_AB_REL = r"npm-global\agent-browser.cmd"

_RISKY_CLICK_RE = re.compile(
    r"\b(?:buy|pay|checkout|place\s+order|confirm\s+payment|purchase|delete\s+account|send\s+money|transfer|submit\s+order)\b",
    re.I,
)
_BLOCKED_SCHEMES = ("file:", "javascript:", "chrome:", "data:", "vbscript:")
_MAX_OUTPUT_CHARS = 4500


def find_agent_browser_binary() -> str | None:
    """Locate `agent-browser` via JARVIS_STACK_DIR -> local-stack -> E:\\jarvis-stack -> PATH."""
    found_stack = find_stack_binary(_NATIVE_AB_REL, _CMD_AB_REL)
    if found_stack:
        return found_stack
    found = shutil.which("agent-browser")
    if found:
        fpath = Path(found)
        if fpath.suffix.lower() in (".cmd", ".bat", ".ps1"):
            sibling_native = (
                fpath.parent
                / "node_modules"
                / "agent-browser"
                / "bin"
                / "agent-browser-win32-x64.exe"
            )
            if sibling_native.exists():
                return str(sibling_native)
        return found
    return None


def _normalize_web_url(raw: str) -> tuple[str | None, str | None]:
    cleaned = (raw or "").strip()
    if not cleaned:
        return None, "URL is required."
    low = cleaned.lower()
    if low.startswith(_BLOCKED_SCHEMES):
        return None, f"Blocked URL scheme for agent_browser: {cleaned.split(':', 1)[0]}"
    if not low.startswith(("http://", "https://")):
        cleaned = f"https://{cleaned}"
    parsed = urlparse(cleaned)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        return None, f"Invalid web URL: {raw}"
    return cleaned, None


def _run_ab_sync(cmd: list[str], *, timeout: float = 25.0) -> dict[str, Any]:
    try:
        proc = subprocess.run(  # noqa: S603
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000),
        )
    except subprocess.TimeoutExpired:
        return {"ok": False, "error": f"agent-browser timed out after {int(timeout)}s"}
    except Exception as exc:
        return {"ok": False, "error": f"agent-browser failed to launch: {exc}"}

    out = (proc.stdout or "").strip()
    err = (proc.stderr or "").strip()
    if len(out) > _MAX_OUTPUT_CHARS:
        out = out[:_MAX_OUTPUT_CHARS] + "\n...[truncated]"
    if len(err) > 1000:
        err = err[:1000] + "...[truncated]"

    if proc.returncode != 0:
        return {
            "ok": False,
            "returncode": proc.returncode,
            "error": err or out or f"agent-browser exited with code {proc.returncode}",
            "output": out,
        }
    return {"ok": True, "output": out or "done"}


def register_agent_browser_tools(registry: ToolRegistry, config: JarvisConfig) -> None:
    """Register the `vercel-labs/agent-browser` CLI accessibility-tree browser tool."""

    @registry.register(
        name="agent_browser",
        description=(
            "Reliable generalized web browser automation via accessibility-tree `@e1`/`@e2` refs (`vercel-labs/agent-browser`). "
            "Workflow: 'open' URL -> 'snapshot' (returns compact interactive `@eN` elements) -> 'fill'/'click'/'press' using `@eN` -> 'snapshot'. "
            "Use 'read' for fast HTTP/rendered readable text extraction, 'scroll', 'wait', 'get_url', 'get_title', or 'close'."
        ),
        parameters={
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": [
                        "open",
                        "snapshot",
                        "click",
                        "fill",
                        "type",
                        "press",
                        "read",
                        "scroll",
                        "wait",
                        "get_url",
                        "get_title",
                        "close",
                    ],
                    "description": "Browser action to perform.",
                },
                "target": {
                    "type": "string",
                    "description": "URL ('open'/'read'), `@eN` ref or selector ('click'/'fill'/'type'/'wait'), key ('press', e.g. 'Enter'), or direction ('scroll': 'down'/'up').",
                },
                "value": {
                    "type": "string",
                    "description": "Text to fill/type, or pixel/ms amount for 'scroll'/'wait'.",
                },
                "headed": {
                    "type": "boolean",
                    "description": "Show visible Chrome window (default true).",
                },
            },
            "required": ["action"],
        },
        tier=PermissionTier.AUTO_SAFE,
    )
    async def agent_browser(
        action: str,
        target: str = "",
        value: str = "",
        headed: bool = True,
    ) -> dict[str, Any]:
        ab_bin = find_agent_browser_binary()
        if not ab_bin:
            return {
                "ok": False,
                "error": "agent-browser binary not found in JARVIS_STACK_DIR, local-stack, E:\\jarvis-stack, or PATH.",
            }

        cmd: list[str] = [ab_bin, "--session", "jarvis"]
        exe, _ = resolve_browser_exe("default", config)

        if action == "open":
            url, err = _normalize_web_url(target)
            if err or not url:
                return {"ok": False, "error": err or "Invalid URL."}
            if headed:
                cmd.append("--headed")
            if exe:
                cmd.extend(["--executable-path", exe])
            cmd.extend(["open", "--", url])
        elif action == "snapshot":
            cmd.extend(["snapshot", "-i", "-c"])
        elif action == "click":
            sel = (target or "").strip()
            if not sel:
                return {
                    "ok": False,
                    "error": "target (@eN or selector) is required for click.",
                }
            if _RISKY_CLICK_RE.search(sel):
                return {
                    "ok": False,
                    "requires_confirmation": True,
                    "error": f"Refusing high-risk click target '{sel}' without confirmation.",
                }
            cmd.extend(["click", "--", sel])
        elif action == "fill":
            sel = (target or "").strip()
            if not sel:
                return {
                    "ok": False,
                    "error": "target (@eN or selector) is required for fill.",
                }
            cmd.extend(["fill", sel, "--", value])
        elif action == "type":
            sel = (target or "").strip()
            if not sel:
                return {
                    "ok": False,
                    "error": "target (@eN or selector) is required for type.",
                }
            cmd.extend(["type", sel, "--", value])
        elif action == "press":
            key_name = (target or "Enter").strip() or "Enter"
            cmd.extend(["press", "--", key_name])
        elif action == "read":
            t = (target or "").strip()
            if t:
                url, err = _normalize_web_url(t)
                if err or not url:
                    return {"ok": False, "error": err or "Invalid URL."}
                cmd.extend(["read", url])
            else:
                cmd.append("read")
        elif action == "scroll":
            direction = (target or "down").strip().lower()
            if direction not in ("down", "up", "left", "right"):
                direction = "down"
            cmd.extend(["scroll", direction])
            if (value or "").strip():
                cmd.append(value.strip())
        elif action == "wait":
            w = (target or value or "1000").strip()
            cmd.extend(["wait", w])
        elif action == "get_url":
            cmd.extend(["get", "url"])
        elif action == "get_title":
            cmd.extend(["get", "title"])
        elif action == "close":
            cmd.append("close")
        else:
            return {"ok": False, "error": f"Unsupported agent_browser action: {action}"}

        res = await asyncio.to_thread(_run_ab_sync, cmd)
        return {"action": action, **res}


__all__ = ["find_agent_browser_binary", "register_agent_browser_tools"]
