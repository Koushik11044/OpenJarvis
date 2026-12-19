"""RTK-Backed CLI Token Compressor with Transparent Native Fallback."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from typing import Any

from openjarvis.win32_hands.config import find_stack_binary


def find_rtk_binary() -> str | None:
    """Locate `rtk.exe` via JARVIS_STACK_DIR -> local-stack -> E:\\jarvis-stack -> PATH."""
    return find_stack_binary(r"bin\rtk.exe", which_name="rtk")


def run_compressed_cli(
    cmd: list[str],
    *,
    cwd: str | Path = ".",
    timeout: float = 15.0,
    max_chars: int = 10000,
    use_rtk: bool = True,
) -> dict[str, Any]:
    """Execute a CLI command through `rtk` when available, falling back cleanly to native command."""
    rtk_bin = find_rtk_binary() if use_rtk else None
    creationflags = (
        getattr(subprocess, "CREATE_NO_WINDOW", 0) if sys.platform == "win32" else 0
    )
    run_env = {**os.environ, "NO_COLOR": "1"}

    if rtk_bin:
        try:
            proc = subprocess.run(
                [rtk_bin, *cmd],
                cwd=str(cwd),
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                env=run_env,
                timeout=timeout,
                creationflags=creationflags,
            )
            if proc.returncode == 0 or (proc.stdout and not proc.stderr):
                return {
                    "ok": proc.returncode == 0,
                    "returncode": proc.returncode,
                    "stdout": (proc.stdout or "")[:max_chars],
                    "stderr": (proc.stderr or "")[:2000],
                    "compressed": True,
                }
        except Exception:
            pass

    proc = subprocess.run(
        cmd,
        cwd=str(cwd),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=run_env,
        timeout=timeout,
        creationflags=creationflags,
    )
    return {
        "ok": proc.returncode == 0,
        "returncode": proc.returncode,
        "stdout": (proc.stdout or "")[:max_chars],
        "stderr": (proc.stderr or "")[:2000],
        "compressed": False,
    }


__all__ = ["find_rtk_binary", "run_compressed_cli"]
