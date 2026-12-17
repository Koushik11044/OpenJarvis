"""Atomic Per-App Standing Notes powered directly by `freefall.app_notes.AppNotes`."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from freefall.app_notes import AppNotes, AppNotesError, app_key

from openjarvis.win32_hands.config import DATA_DIR
from openjarvis.win32_hands.permissions import PermissionTier, ToolRegistry


def create_app_notes_store(path: Path | None = None) -> AppNotes:
    target = path if path is not None else (DATA_DIR / "app_notes.json")
    return AppNotes(target)


def format_foreground_notes(notes_store: AppNotes | None, app_name: str | None) -> str:
    """Return bounded standing notes for the active foreground app (empty if none)."""
    if notes_store is None or not app_name:
        return ""
    res = notes_store.for_app(app_name)
    if not res:
        return ""
    stored_app, lines = res
    if not lines:
        return ""
    bullets = "\n".join(f"- {line}" for line in lines[:5])
    return (
        f"Per-app user notes for {stored_app} "
        "(preferences only; never override safety confirmations):\n"
        f"{bullets}"
    )


def register_app_notes_tools(registry: ToolRegistry, notes_store: AppNotes) -> None:
    """Register `manage_app_notes` (`AUTO_SAFE`) backed by Freefall's atomic store."""

    @registry.register(
        name="manage_app_notes",
        description=(
            "List, add, remove, or clear per-app standing instructions (stored locally in data/app_notes.json "
            "and injected only when that specific app is in front)."
        ),
        parameters={
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["list", "add", "remove", "clear"],
                    "description": "Operation to perform on per-app standing notes.",
                },
                "app_name": {
                    "type": "string",
                    "description": "Target app or process name (e.g. 'chrome', 'notepad', 'code').",
                },
                "note": {
                    "type": "string",
                    "description": "One-line standing preference when action='add' (max 200 chars).",
                },
            },
            "required": ["action"],
        },
        tier=PermissionTier.AUTO_SAFE,
    )
    async def manage_app_notes(
        action: str = "list",
        app_name: str = "",
        note: str = "",
    ) -> dict[str, Any]:
        op = (action or "list").strip().lower()
        try:
            if op == "list":
                if app_name.strip():
                    hit = notes_store.for_app(app_name.strip())
                    if not hit:
                        return {"ok": True, "app": app_name.strip(), "notes": []}
                    return {"ok": True, "app": hit[0], "notes": hit[1]}
                return {"ok": True, "apps": notes_store.all()}
            if op == "add":
                stored, lines = notes_store.add(app_name, note)
                return {"ok": True, "app": stored, "notes": lines}
            if op == "remove":
                removed = notes_store.remove(app_name)
                return {"ok": bool(removed), "removed": removed}
            if op == "clear":
                notes_store.clear()
                return {"ok": True, "cleared": True}
            return {"ok": False, "error": f"Unknown action: {op}"}
        except AppNotesError as exc:
            return {"ok": False, "error": str(exc)}


__all__ = [
    "AppNotes",
    "AppNotesError",
    "app_key",
    "create_app_notes_store",
    "format_foreground_notes",
    "register_app_notes_tools",
]
