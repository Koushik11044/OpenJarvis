"""Windows Universal SMTC (GlobalSystemMediaTransportControls) Live Media Sync."""

from __future__ import annotations

import asyncio
import logging
from typing import Any

from openjarvis.win32_hands.bus import EventBus
from openjarvis.win32_hands.permissions import PermissionTier, ToolRegistry

logger = logging.getLogger("jarvis.smtc_media")
_SMTC_MANAGER: Any | None = None


async def _await_winrt_safe(awaitable: Any, *, timeout: float = 2.5) -> Any:
    """Await a WinRT IAsyncOperation safely without cancelled Future.set_result tracebacks."""
    fut = asyncio.ensure_future(awaitable)

    def _consume_late(done_fut: asyncio.Future[Any]) -> None:
        if not done_fut.cancelled():
            try:
                done_fut.exception()
            except BaseException:
                pass

    fut.add_done_callback(_consume_late)
    return await asyncio.wait_for(asyncio.shield(fut), timeout=timeout)


async def query_active_smtc_media() -> dict[str, Any]:
    """Query Windows 10/11 SMTC for currently playing/paused track across Spotify, Chrome, Brave, VLC, etc."""
    global _SMTC_MANAGER
    try:
        if _SMTC_MANAGER is None:
            import winsdk.windows.media.control as smtc

            _SMTC_MANAGER = await _await_winrt_safe(
                smtc.GlobalSystemMediaTransportControlsSessionManager.request_async()
            )
        session = _SMTC_MANAGER.get_current_session()
        if session is None:
            return {
                "active": False,
                "status": "none",
                "title": "",
                "artist": "",
                "source_app": "",
            }

        info = session.get_playback_info()
        # PlaybackStatus: 4 == Playing, 5 == Paused
        pb_status = int(info.playback_status) if info else 0
        status_str = (
            "playing" if pb_status == 4 else "paused" if pb_status == 5 else "stopped"
        )

        props = await _await_winrt_safe(session.try_get_media_properties_async())
        title = (props.title or "").strip() if props else ""
        artist = (props.artist or "").strip() if props else ""
        source_app = (session.source_app_user_model_id or "").strip()
        short_app = (
            source_app.split("!")[0].replace(".exe", "").split(".")[-1]
            if source_app
            else "System"
        )

        return {
            "active": bool(title),
            "status": status_str,
            "title": title,
            "artist": artist,
            "source_app": short_app,
        }
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        _SMTC_MANAGER = None
        logger.debug("SMTC query unavailable: %s", exc)
        return {
            "active": False,
            "status": "unavailable",
            "title": "",
            "artist": "",
            "source_app": "",
        }


class SmtcMediaWatcher:
    """Polls Windows SMTC every 3.5s (0 LLM tokens) and auto-updates the HUD Now-Playing Mini-Player."""

    def __init__(self, bus: EventBus) -> None:
        self.bus = bus
        self._running = False
        self._task: asyncio.Task[None] | None = None
        self._last_sig: tuple[str, str, str] = ("", "", "")

    def start(self) -> None:
        if self._running:
            return
        self._running = True
        self._task = asyncio.create_task(self._poll_loop())

    def stop(self) -> None:
        self._running = False
        if self._task and not self._task.done():
            self._task.cancel()

    async def aclose(self) -> None:
        self._running = False
        task = self._task
        if task is not None and not task.done():
            task.cancel()
            try:
                await asyncio.gather(task, return_exceptions=True)
            except Exception:
                pass
        self._task = None

    async def _poll_loop(self) -> None:
        while self._running:
            try:
                cur = await query_active_smtc_media()
                sig = (
                    cur.get("title", ""),
                    cur.get("artist", ""),
                    cur.get("status", ""),
                )
                if (
                    sig != self._last_sig
                    and cur.get("active")
                    and cur.get("status") in ("playing", "paused")
                ):
                    self._last_sig = sig
                    label = (
                        f"{cur['title']} — {cur['artist']}"
                        if cur.get("artist")
                        else cur["title"]
                    )
                    await self.bus.emit(
                        "rich_card",
                        card_type="media",
                        data={
                            "title": label,
                            "artist": cur.get("artist", ""),
                            "browser": cur.get("source_app", "Windows"),
                            "status": cur.get("status", "playing"),
                        },
                    )
                elif not cur.get("active"):
                    self._last_sig = ("", "", "")
            except asyncio.CancelledError:
                break
            except Exception:
                pass
            await asyncio.sleep(3.5)


def register_smtc_media_tools(registry: ToolRegistry) -> None:
    """Register OS-wide Now-Playing track inspection tool."""

    @registry.register(
        name="get_now_playing_media",
        description=(
            "Detect the exact song, video, artist, source app (Spotify, Chrome, VLC, Brave), and play/pause status "
            "currently active anywhere on Windows via System Media Transport Controls (SMTC)."
        ),
        parameters={"type": "object", "properties": {}},
        tier=PermissionTier.AUTO_READ,
    )
    async def get_now_playing_media() -> dict[str, Any]:
        return await query_active_smtc_media()
