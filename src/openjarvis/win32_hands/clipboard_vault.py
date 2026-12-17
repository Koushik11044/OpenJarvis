"""Smart Clipboard & Snippet Vault: indexes recent copied links, code, and text locally (0 API tokens)."""

from __future__ import annotations

import asyncio
import ctypes
import re
import threading
import time
from typing import Any

import pyperclip

from openjarvis.win32_hands.bus import EventBus
from openjarvis.win32_hands.memory_store import MemoryStore
from openjarvis.win32_hands.permissions import PermissionTier, ToolRegistry

_LIKELY_SECRET_RE = re.compile(
    r"(?:"
    r"AIzaSy[A-Za-z0-9_-]{20,}|"
    r"gsk_[A-Za-z0-9]{20,}|"
    r"sk-[A-Za-z0-9_-]{20,}|"
    r"ghp_[A-Za-z0-9]{20,}|"
    r"github_pat_[A-Za-z0-9_]{20,}|"
    r"AKIA[0-9A-Z]{16}|"
    r"eyJ[A-Za-z0-9_-]{10,}\.eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]+|"
    r"-----BEGIN\s+(?:[A-Z0-9]+\s+)?PRIVATE\s+KEY-----|"
    r"^\s*(?:[A-Z0-9_]*(?:API_KEY|SECRET|TOKEN|PASSWORD|PASSWD|PRIVATE_KEY)[A-Z0-9_]*)\s*=\s*\S+|"
    r"^\d{6,}:[A-Za-z0-9_-]{25,}$"
    r")",
    re.M,
)
_STACKTRACE_RE = re.compile(
    r"(?:Traceback \(most recent call last\)|^\s*at\s+[A-Za-z0-9_$.]+\s*\(|\b(?:TypeError|ValueError|KeyError|AttributeError|SyntaxError|RuntimeError|NullPointerException):)",
    re.M,
)


def detect_clipboard_suggestions(text: str) -> list[dict[str, str]]:
    """Return 0-token contextual suggestion pills for newly copied stack traces, JSON, or URLs."""
    s = text.strip()
    if not is_safe_to_vault(s):
        return []
    if _STACKTRACE_RE.search(s):
        return [
            {
                "label": "Debug Copied Error",
                "prompt": "Analyze and fix the error/stacktrace I just copied to my clipboard.",
            }
        ]
    if (s.startswith("{") and s.endswith("}")) or (
        s.startswith("[") and s.endswith("]")
    ):
        if len(s) >= 35:
            return [
                {
                    "label": "Format & Inspect JSON",
                    "prompt": "Pretty-format, validate, and summarize the JSON data on my clipboard.",
                }
            ]
    if s.startswith(("http://", "https://")) and "\n" not in s:
        if "youtube.com/watch" in s or "youtu.be/" in s:
            return [
                {
                    "label": "Summarize YT Video",
                    "prompt": f"Summarize this YouTube video: {s}",
                }
            ]
        return [
            {
                "label": "Summarize Copied Link",
                "prompt": f"Read and summarize this link: {s}",
            }
        ]
    return []


def classify_clipboard_text(text: str) -> str:
    s = text.strip()
    if s.startswith(("http://", "https://")) and "\n" not in s:
        return "url"
    if any(
        tok in s
        for tok in ("def ", "function ", "const ", "import ", "SELECT ", "{", "=>")
    ):
        return "code"
    return "text"


def is_safe_to_vault(text: str) -> bool:
    s = text.strip()
    if len(s) < 3 or len(s) > 12000:
        return False
    if _LIKELY_SECRET_RE.search(s):
        return False
    return True


class ClipboardVaultWatcher:
    """Polls clipboard every 2.5s locally, storing non-secret snippets & emitting 0-token HUD suggestions."""

    def __init__(self, store: MemoryStore, bus: EventBus | None = None) -> None:
        self.store = store
        self.bus = bus
        self._running = False
        self._last_seen = ""
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None

    def start(self, loop: asyncio.AbstractEventLoop | None = None) -> None:
        if self._running:
            return
        self._running = True
        self._loop = loop
        try:
            self._last_seen = (pyperclip.paste() or "").strip()
        except Exception:
            self._last_seen = ""
        self._thread = threading.Thread(
            target=self._loop_worker, daemon=True, name="jarvis-clipboard-vault"
        )
        self._thread.start()

    def stop(self) -> None:
        self._running = False

    def _loop_worker(self) -> None:
        get_seq = None
        try:
            get_seq = ctypes.windll.user32.GetClipboardSequenceNumber
            get_seq.restype = ctypes.c_uint32
        except Exception:
            get_seq = None
        last_seq = int(get_seq()) if get_seq is not None else -1

        while self._running:
            try:
                if get_seq is not None:
                    seq = int(get_seq())
                    if seq == last_seq:
                        time.sleep(2.5)
                        continue
                    last_seq = seq
                cur = (pyperclip.paste() or "").strip()
                if cur and cur != self._last_seen:
                    self._last_seen = cur
                    if is_safe_to_vault(cur):
                        self.store.add_clipboard_entry(
                            cur, kind=classify_clipboard_text(cur)
                        )
                        if self.bus is not None and self._loop is not None:
                            suggestions = detect_clipboard_suggestions(cur)
                            if suggestions:
                                asyncio.run_coroutine_threadsafe(
                                    self.bus.emit(
                                        "context_suggestion", items=suggestions
                                    ),
                                    self._loop,
                                )
            except Exception:
                pass
            time.sleep(2.5)


def register_clipboard_vault_tools(registry: ToolRegistry, store: MemoryStore) -> None:
    """Register searchable clipboard history & 1-step snippet restore tools."""

    @registry.register(
        name="search_clipboard_vault",
        description="Search or list recent items copied to the Windows clipboard (links, code snippets, text).",
        parameters={
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Optional keyword filter (leave empty to list most recent copied items).",
                },
                "limit": {
                    "type": "integer",
                    "description": "Max items to return (default 8).",
                },
            },
        },
        tier=PermissionTier.AUTO_READ,
    )
    def search_clipboard_vault(query: str = "", limit: int = 8) -> dict[str, Any]:
        items = store.search_clipboard_entries(
            query=query, limit=max(1, min(25, int(limit)))
        )
        return {"count": len(items), "items": items}

    @registry.register(
        name="restore_clipboard_item",
        description="Copy a saved clipboard history item back onto the active Windows clipboard by its ID.",
        parameters={
            "type": "object",
            "properties": {
                "entry_id": {
                    "type": "integer",
                    "description": "Clipboard vault entry ID.",
                }
            },
            "required": ["entry_id"],
        },
        tier=PermissionTier.AUTO_SAFE,
    )
    def restore_clipboard_item(entry_id: int) -> dict[str, Any]:
        content = store.get_clipboard_entry_by_id(int(entry_id))
        if content is None:
            return {"ok": False, "error": f"No clipboard entry #{entry_id}."}
        pyperclip.copy(content)
        return {"ok": True, "entry_id": entry_id, "preview": content[:120]}
