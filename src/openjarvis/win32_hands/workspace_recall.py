"""Screenpipe-Lite Activity Recall Timeline + 1-Command Workspace 'Time-Machine' Snapshots."""

from __future__ import annotations

import ctypes
import os
import re
import shutil
import subprocess
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from openjarvis.win32_hands.browser import launch_in_browser
from openjarvis.win32_hands.chrome_bridge import ChromeBridgeHub
from openjarvis.win32_hands.config import JarvisConfig
from openjarvis.win32_hands.desktop_agent import (
    ExternalWindowTracker,
    _get_hwnd_title,
    _is_jarvis_title,
)
from openjarvis.win32_hands.memory_store import MemoryStore
from openjarvis.win32_hands.permissions import PermissionTier, ToolRegistry

_PRIVATE_TITLE_RE = re.compile(
    r"\b(?:inprivate|incognito|private\s+browsing|1password|bitwarden|keepass|password\s+manager|bank\s+login)\b",
    re.I,
)


def is_private_window_title(title: str) -> bool:
    t = title.strip()
    if not t or _is_jarvis_title(t):
        return True
    return bool(_PRIVATE_TITLE_RE.search(t))


def _list_visible_windows() -> list[str]:
    titles: list[str] = []
    user32 = ctypes.windll.user32

    @ctypes.WINFUNCTYPE(ctypes.c_bool, ctypes.c_void_p, ctypes.c_void_p)
    def _cb(hwnd: int, _lp: int) -> bool:
        if user32.IsWindowVisible(hwnd):
            t = _get_hwnd_title(int(hwnd))
            if (
                t
                and not is_private_window_title(t)
                and t not in ("Program Manager", "Settings")
            ):
                titles.append(t)
        return True

    user32.EnumWindows(_cb, 0)
    return titles[:25]


class ActivityRecallWatcher:
    """Zero-video, <2 MB SQLite activity timeline logging non-private window switches (0 LLM tokens)."""

    def __init__(self, store: MemoryStore, tracker: ExternalWindowTracker) -> None:
        self.store = store
        self.tracker = tracker
        self._running = False
        self._last_logged = ""
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        if self._running:
            return
        self._running = True
        if self.tracker.last_title:
            self.record_once(self.tracker.last_title)
        if hasattr(self.tracker, "add_change_listener"):
            self.tracker.add_change_listener(self.record_once)
        else:
            self._thread = threading.Thread(
                target=self._loop, daemon=True, name="jarvis-activity-recall"
            )
            self._thread.start()

    def stop(self) -> None:
        self._running = False
        if hasattr(self.tracker, "remove_change_listener"):
            self.tracker.remove_change_listener(self.record_once)

    def record_once(self, title: str, url: str = "") -> bool:
        clean = title.strip()
        if not clean or clean == self._last_logged or is_private_window_title(clean):
            return False
        self._last_logged = clean
        self.store.add_activity_event(clean, url=url, kind="tab" if url else "window")
        return True

    def _loop(self) -> None:
        while self._running:
            try:
                cur = self.tracker.last_title
                if cur:
                    self.record_once(cur)
            except Exception:
                pass
            time.sleep(3.5)


def register_workspace_recall_tools(
    registry: ToolRegistry,
    store: MemoryStore,
    chrome_hub: ChromeBridgeHub,
    config: JarvisConfig,
) -> None:
    """Register Screenpipe-Lite activity recall & Workspace Snapshot ('Save/Restore Desk') tools."""

    @registry.register(
        name="search_activity_recall",
        description=(
            "Search the user's recent desktop & browser activity timeline ('What PDF, GitHub repo, or window was I "
            "looking at earlier today / in the last N hours?'). Privacy-safe local recall."
        ),
        parameters={
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Optional keyword (e.g. 'GitHub', 'pdf', 'Dijkstra').",
                },
                "hours_back": {
                    "type": "integer",
                    "description": "Lookback window in hours (default 12).",
                },
            },
        },
        tier=PermissionTier.AUTO_READ,
    )
    def search_activity_recall(query: str = "", hours_back: int = 12) -> dict[str, Any]:
        since = (
            datetime.now(timezone.utc)
            - timedelta(hours=max(1, min(720, int(hours_back))))
        ).isoformat()
        events = store.search_activity_events(query=query, since_iso=since, limit=25)
        return {"count": len(events), "hours_back": hours_back, "events": events}

    @registry.register(
        name="save_workspace_snapshot",
        description=(
            "Save the user's current workspace ('Save my desk as Exam Prep'): snapshots open Chrome tab URLs, "
            "specified project folders, and active window layout so it can be restored anytime in 1 command."
        ),
        parameters={
            "type": "object",
            "properties": {
                "name": {
                    "type": "string",
                    "description": "Snapshot name (e.g. 'OS Exam Prep', 'Web Dev').",
                },
                "folders": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Optional folder/file paths to include in the snapshot.",
                },
                "extra_urls": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Optional extra URLs to save in this workspace.",
                },
            },
            "required": ["name"],
        },
        tier=PermissionTier.AUTO_SAFE,
    )
    async def save_workspace_snapshot(
        name: str,
        folders: list[str] | None = None,
        extra_urls: list[str] | None = None,
    ) -> dict[str, Any]:
        chrome_tabs: list[dict[str, str]] = []
        if chrome_hub.is_connected:
            try:
                res = await chrome_hub.call("list_tabs", {})
                raw_tabs = res.get("items") or res.get("tabs") or []
                for t in raw_tabs[:20]:
                    u = str(t.get("url") or "")
                    if u.startswith(("http://", "https://")):
                        chrome_tabs.append(
                            {"title": str(t.get("title") or ""), "url": u}
                        )
            except Exception:
                pass
        for u in extra_urls or []:
            if u.strip():
                chrome_tabs.append({"title": u.strip(), "url": u.strip()})

        valid_folders = [
            str(Path(f).expanduser().resolve())
            for f in (folders or [])
            if Path(f).expanduser().exists()
        ]
        win_titles = _list_visible_windows()
        apps: list[str] = []
        for wt in win_titles:
            low = wt.lower()
            if "visual studio code" in low and "code" not in apps:
                apps.append("code")
            elif "spotify" in low and "spotify" not in apps:
                apps.append("spotify")
            elif "notepad" in low and "notepad" not in apps:
                apps.append("notepad")

        payload = {
            "chrome_tabs": chrome_tabs,
            "folders": valid_folders,
            "apps": apps,
            "windows_seen": win_titles[:12],
        }
        store.save_workspace_snapshot(name, payload)
        return {
            "ok": True,
            "snapshot": name,
            "tabs_saved": len(chrome_tabs),
            "folders_saved": len(valid_folders),
            "apps_saved": apps,
        }

    @registry.register(
        name="restore_workspace_snapshot",
        description="Restore a previously saved workspace snapshot (reopens saved Chrome tabs, folders, and apps).",
        parameters={
            "type": "object",
            "properties": {
                "name": {"type": "string", "description": "Snapshot name to restore."}
            },
            "required": ["name"],
        },
        tier=PermissionTier.AUTO_SAFE,
    )
    def restore_workspace_snapshot(name: str) -> dict[str, Any]:
        snap = store.get_workspace_snapshot(name)
        if not snap:
            return {"ok": False, "error": f"No workspace snapshot named '{name}'."}
        p = snap["payload"]
        opened_tabs = 0
        for tab in p.get("chrome_tabs", [])[:12]:
            u = tab.get("url", "")
            if u:
                launch_in_browser(u, "chrome", config)
                opened_tabs += 1

        opened_folders = 0
        for folder in p.get("folders", [])[:6]:
            fp = Path(folder)
            if fp.exists():
                if fp.is_dir():
                    subprocess.Popen(["explorer.exe", str(fp)], shell=False)  # noqa: S603
                else:
                    os.startfile(str(fp))  # noqa: S606
                opened_folders += 1

        opened_apps = 0
        allowed_app_bins = {
            "code": "code",
            "spotify": "spotify",
            "notepad": "notepad.exe",
        }
        for app_name in p.get("apps", [])[:4]:
            bin_name = allowed_app_bins.get(str(app_name).lower())
            if not bin_name:
                continue
            exe_path = shutil.which(bin_name)
            if exe_path:
                try:
                    subprocess.Popen([exe_path], shell=False)  # noqa: S603
                    opened_apps += 1
                except Exception:
                    pass

        return {
            "ok": True,
            "restored": snap["name"],
            "opened_tabs": opened_tabs,
            "opened_folders": opened_folders,
            "opened_apps": opened_apps,
        }

    @registry.register(
        name="list_workspace_snapshots",
        description="List all saved workspace snapshots.",
        parameters={"type": "object", "properties": {}},
        tier=PermissionTier.AUTO_READ,
    )
    def list_workspace_snapshots() -> dict[str, Any]:
        snaps = store.list_workspace_snapshots()
        return {"count": len(snaps), "snapshots": snaps}
