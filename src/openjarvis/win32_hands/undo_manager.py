"""Universal 'Undo That' Rollback Stack (VoiceOS googledocs_undo / reversible edits)."""

from __future__ import annotations

import threading
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from openjarvis.win32_hands.desktop_agent import (
    ExternalWindowTracker,
    force_focus_hwnd,
    send_key_chord,
)
from openjarvis.win32_hands.permissions import PermissionTier, ToolRegistry


@dataclass
class UndoEntry:
    kind: str
    description: str
    rollback_fn: Callable[[], dict[str, Any]]


class UndoManager:
    """Thread-safe bounded rollback stack for text rewrites, dictations, file writes, and task edits."""

    def __init__(self, max_entries: int = 25) -> None:
        self._stack: deque[UndoEntry] = deque(maxlen=max_entries)
        self._lock = threading.Lock()

    def push(
        self,
        kind: str,
        description: str,
        rollback_fn: Callable[[], dict[str, Any]],
    ) -> None:
        with self._lock:
            self._stack.append(
                UndoEntry(kind=kind, description=description, rollback_fn=rollback_fn)
            )

    def push_window_paste_undo(
        self,
        hwnd: int,
        window_title: str,
        previous_text: str,
        tracker: ExternalWindowTracker,
    ) -> None:
        def _revert() -> dict[str, Any]:
            import pyperclip

            if previous_text:
                try:
                    pyperclip.copy(previous_text)
                except Exception:
                    pass
            target = hwnd or tracker.last_hwnd
            if target and force_focus_hwnd(target):
                send_key_chord("ctrl+z")
                return {
                    "ok": True,
                    "reverted": "window_ctrl_z",
                    "window": window_title,
                    "restored_clipboard_backup": bool(previous_text),
                }
            return {
                "ok": bool(previous_text),
                "reverted": "clipboard_restored_only",
                "note": "Original text copied back to clipboard.",
            }

        self.push(
            "text_edit", f"Text edit in '{window_title or 'active app'}'", _revert
        )

    def push_file_snapshot(self, path: Path) -> None:
        existed = path.exists()
        prior_bytes = path.read_bytes() if existed and path.is_file() else None

        def _revert_file() -> dict[str, Any]:
            if existed and prior_bytes is not None:
                path.write_bytes(prior_bytes)
                return {
                    "ok": True,
                    "reverted_file": str(path),
                    "action": "restored_bytes",
                }
            if not existed and path.exists():
                path.unlink(missing_ok=True)
                return {
                    "ok": True,
                    "reverted_file": str(path),
                    "action": "removed_created_file",
                }
            return {"ok": False, "error": "Nothing to revert for file."}

        self.push("file_edit", f"File change '{path.name}'", _revert_file)

    def undo_last(self) -> dict[str, Any]:
        with self._lock:
            if not self._stack:
                return {
                    "ok": False,
                    "error": "Undo stack is empty — no recent reversible action.",
                }
            entry = self._stack.pop()
        res = entry.rollback_fn()
        return {
            **res,
            "undone_kind": entry.kind,
            "description": entry.description,
            "remaining_undo_steps": len(self._stack),
        }

    def peek_list(self) -> list[dict[str, str]]:
        with self._lock:
            return [
                {"kind": e.kind, "description": e.description}
                for e in reversed(self._stack)
            ]


def register_undo_tools(registry: ToolRegistry, undo_mgr: UndoManager) -> None:
    """Register universal 'Undo That' rollback tool."""

    @registry.register(
        name="undo_last_action",
        description=(
            "Revert or undo the most recent JARVIS text rewrite, dictation paste, file edit, or reversible action "
            "('Undo that', 'Revert my last edit')."
        ),
        parameters={"type": "object", "properties": {}},
        tier=PermissionTier.AUTO_SAFE,
    )
    def undo_last_action() -> dict[str, Any]:
        return undo_mgr.undo_last()
