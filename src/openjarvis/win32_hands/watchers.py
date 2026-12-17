"""Zero-Token Background Watchers ('Tell me when download finishes / webpage updates / build exits')."""

from __future__ import annotations

import asyncio
import logging
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
import psutil

from openjarvis.agents.guarded_desktop import JarvisOrchestrator
from openjarvis.win32_hands.chrome_bridge import ChromeBridgeHub
from openjarvis.win32_hands.permissions import PermissionTier, ToolRegistry

logger = logging.getLogger("jarvis.watchers")


@dataclass
class WatchTask:
    watch_id: str
    label: str
    watch_type: str  # file_ready | chrome_tab_text | url_text | process_exit
    target: str
    keyword: str = ""


class BackgroundWatchManager:
    """Polls active watch conditions every 6s locally using 0 LLM tokens, announcing when triggered."""

    def __init__(
        self,
        *,
        orchestrator: JarvisOrchestrator,
        chrome_hub: ChromeBridgeHub,
        poll_seconds: float = 6.0,
    ) -> None:
        self.orchestrator = orchestrator
        self.chrome_hub = chrome_hub
        self.poll_seconds = poll_seconds
        self._watches: dict[str, WatchTask] = {}
        self._running = False
        self._task: asyncio.Task[None] | None = None

    def start(self) -> None:
        if self._running:
            return
        self._running = True
        self._task = asyncio.create_task(self._loop(), name="jarvis-watchers")

    def stop(self) -> None:
        self._running = False
        if self._task and not self._task.done():
            self._task.cancel()

    def add_watch(
        self, *, label: str, watch_type: str, target: str, keyword: str = ""
    ) -> WatchTask:
        wid = uuid.uuid4().hex[:8]
        item = WatchTask(
            watch_id=wid,
            label=label.strip() or f"Watch {target}",
            watch_type=watch_type,
            target=target.strip(),
            keyword=keyword.strip(),
        )
        self._watches[wid] = item
        return item

    def list_watches(self) -> list[dict[str, str]]:
        return [
            {
                "watch_id": w.watch_id,
                "label": w.label,
                "watch_type": w.watch_type,
                "target": w.target,
                "keyword": w.keyword,
            }
            for w in self._watches.values()
        ]

    def cancel_watch(self, watch_id: str) -> bool:
        return self._watches.pop(watch_id, None) is not None

    async def check_once(self) -> list[str]:
        """Evaluate all active watches once (callable directly in unit tests)."""
        triggered_ids: list[str] = []
        for wid, w in list(self._watches.items()):
            matched, detail = await self._evaluate(w)
            if matched:
                self._watches.pop(wid, None)
                triggered_ids.append(wid)
                await self.orchestrator.announce_proactive(
                    category="watcher",
                    title=f"Watch Triggered • {w.label}",
                    message=f"Sir, your background watch '{w.label}' just triggered: {detail}",
                )
        return triggered_ids

    async def _evaluate(self, w: WatchTask) -> tuple[bool, str]:
        try:
            if w.watch_type == "file_ready":
                p = Path(w.target).expanduser()
                if p.is_dir():
                    # Check if no partial .crdownload/.part files remain and keyword file exists
                    partials = list(p.glob("*.crdownload")) + list(p.glob("*.part"))
                    if w.keyword:
                        matches = [
                            f
                            for f in p.iterdir()
                            if w.keyword.lower() in f.name.lower()
                            and f.suffix.lower() not in {".crdownload", ".part", ".tmp"}
                        ]
                        if matches and not partials:
                            return (
                                True,
                                f"File '{matches[0].name}' is ready in {p.name}.",
                            )
                    elif not partials:
                        return True, f"All active downloads in {p.name} have finished."
                elif p.exists():
                    return True, f"File '{p.name}' is now present."

            elif w.watch_type == "chrome_tab_text" and self.chrome_hub.is_connected:
                info = await self.chrome_hub.call("inspect_tab", {"query": w.target})
                haystack = f"{info.get('title', '')} {info.get('excerpt', '')}".lower()
                if w.keyword and w.keyword.lower() in haystack:
                    return (
                        True,
                        f"'{w.keyword}' appeared on Chrome tab '{info.get('title', w.target)}'.",
                    )

            elif w.watch_type == "url_text":
                async with httpx.AsyncClient(
                    timeout=8.0, follow_redirects=True
                ) as client:
                    r = await client.get(w.target)
                    if w.keyword and w.keyword.lower() in r.text.lower():
                        return True, f"'{w.keyword}' was detected on {w.target}."

            elif w.watch_type == "process_exit":
                needle = w.target.lower()
                alive = any(
                    needle in (proc.info.get("name") or "").lower()
                    for proc in psutil.process_iter(["name"])
                )
                if not alive:
                    return True, f"Process '{w.target}' has finished running."
        except Exception as exc:
            logger.debug("Watcher check skipped (%s): %s", w.watch_id, exc)
        return False, ""

    async def _loop(self) -> None:
        while self._running:
            try:
                if self._watches:
                    await self.check_once()
                await asyncio.sleep(self.poll_seconds)
            except asyncio.CancelledError:
                break
            except Exception:
                await asyncio.sleep(self.poll_seconds)


def register_watcher_tools(
    registry: ToolRegistry, manager: BackgroundWatchManager
) -> None:
    """Register zero-token background condition watcher tools."""

    @registry.register(
        name="create_watcher",
        description=(
            "Start a zero-token background watcher ('tell me when...'): "
            "'file_ready' alerts when a download/file appears; "
            "'chrome_tab_text' alerts when specific text appears in an open Chrome tab; "
            "'url_text' alerts when text appears on a URL; "
            "'process_exit' alerts when a running process/build finishes."
        ),
        parameters={
            "type": "object",
            "properties": {
                "label": {
                    "type": "string",
                    "description": "Short human label for this watch.",
                },
                "watch_type": {
                    "type": "string",
                    "enum": [
                        "file_ready",
                        "chrome_tab_text",
                        "url_text",
                        "process_exit",
                    ],
                    "description": "Condition type to monitor.",
                },
                "target": {
                    "type": "string",
                    "description": "Folder/file path, Chrome tab name, URL, or process name (e.g. 'ffmpeg').",
                },
                "keyword": {
                    "type": "string",
                    "description": "Filename substring (for folder watch) or text to detect (for tab/url watch).",
                },
            },
            "required": ["label", "watch_type", "target"],
        },
        tier=PermissionTier.AUTO_SAFE,
    )
    def create_watcher(
        label: str, watch_type: str, target: str, keyword: str = ""
    ) -> dict[str, Any]:
        item = manager.add_watch(
            label=label, watch_type=watch_type, target=target, keyword=keyword
        )
        return {
            "ok": True,
            "watch_id": item.watch_id,
            "label": item.label,
            "watch_type": item.watch_type,
        }

    @registry.register(
        name="list_watchers",
        description="List active background watchers.",
        parameters={"type": "object", "properties": {}},
        tier=PermissionTier.AUTO_READ,
    )
    def list_watchers() -> dict[str, Any]:
        items = manager.list_watches()
        return {"count": len(items), "watchers": items}

    @registry.register(
        name="cancel_watcher",
        description="Cancel an active background watcher by ID.",
        parameters={
            "type": "object",
            "properties": {"watch_id": {"type": "string"}},
            "required": ["watch_id"],
        },
        tier=PermissionTier.AUTO_SAFE,
    )
    def cancel_watcher(watch_id: str) -> dict[str, Any]:
        return {"ok": manager.cancel_watch(watch_id), "watch_id": watch_id}
