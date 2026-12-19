"""Async Event Bus bridging Backend, Desktop HUD, Voice, and Proactive Scheduler."""

from __future__ import annotations

import asyncio
import json
import logging
from datetime import datetime, timezone
from typing import Any, Callable, Coroutine

from fastapi import WebSocket

logger = logging.getLogger("jarvis.bus")

Subscriber = Callable[[dict[str, Any]], Coroutine[Any, Any, None]]


class EventBus:
    """Broadcasts structured JSON events to WebSocket clients and internal async listeners."""

    def __init__(self, core_bus: Any | None = None) -> None:
        self._clients: set[WebSocket] = set()
        self._subscribers: list[Subscriber] = []
        self._core_bus = core_bus
        self._state: str = "idle"
        self._detail: str = "Ready"
        self._lock = asyncio.Lock()

    def attach_core_bus(self, core_bus: Any) -> None:
        """Bridge desktop events cleanly onto OpenJarvis telemetry EventBus."""
        self._core_bus = core_bus

    def _ensure_core_bus(self) -> Any:
        if self._core_bus is None:
            from openjarvis.core.events import EventBus as CoreEventBus

            self._core_bus = CoreEventBus()
        return self._core_bus

    def publish(self, event_type: Any, data: dict[str, Any] | None = None) -> Any:
        """OpenJarvis CoreEventBus compatibility: forward synchronous telemetry events."""
        return self._ensure_core_bus().publish(event_type, data)

    def unsubscribe(self, event_type: Any, callback: Any) -> None:
        """OpenJarvis CoreEventBus compatibility: unsubscribe typed callback."""
        if self._core_bus is not None:
            self._core_bus.unsubscribe(event_type, callback)

    @property
    def history(self) -> list[Any]:
        if self._core_bus is not None:
            return list(self._core_bus.history)
        return []

    def clear_history(self) -> None:
        if self._core_bus is not None:
            self._core_bus.clear_history()

    @property
    def state(self) -> str:
        return self._state

    @property
    def detail(self) -> str:
        return self._detail

    async def connect(self, ws: WebSocket, *, subprotocol: str | None = None) -> None:
        await ws.accept(subprotocol=subprotocol)
        async with self._lock:
            self._clients.add(ws)
        logger.info("HUD client connected (%d active)", len(self._clients))

    async def disconnect(self, ws: WebSocket) -> None:
        async with self._lock:
            self._clients.discard(ws)
        logger.info("HUD client disconnected (%d active)", len(self._clients))

    def subscribe(
        self, callback_or_event_type: Any, core_callback: Any | None = None
    ) -> None:
        if core_callback is not None:
            self._ensure_core_bus().subscribe(callback_or_event_type, core_callback)
            return
        self._subscribers.append(callback_or_event_type)

    async def emit(self, event_type: str, **payload: Any) -> dict[str, Any]:
        event: dict[str, Any] = {
            "type": event_type,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            **payload,
        }
        raw = json.dumps(event, default=str)

        async with self._lock:
            clients = list(self._clients)

        stale: list[WebSocket] = []
        for ws in clients:
            try:
                await ws.send_text(raw)
            except Exception:
                stale.append(ws)

        if stale:
            async with self._lock:
                for ws in stale:
                    self._clients.discard(ws)

        for sub in self._subscribers:
            try:
                await sub(event)
            except Exception as exc:
                logger.warning("Event subscriber error: %s", exc)

        if self._core_bus is not None:
            try:
                from openjarvis.core.events import EventType

                if event_type == "tool_call":
                    st = payload.get("status", "")
                    etype = (
                        EventType.TOOL_CALL_START
                        if st == "running"
                        else EventType.TOOL_CALL_END
                    )
                    self._core_bus.publish(etype, payload)
            except Exception:
                pass

        return event

    async def set_status(
        self,
        state: str,
        detail: str = "",
        *,
        dnd: bool = False,
        tts: bool = True,
        wake_word: bool = True,
    ) -> None:
        self._state = state
        self._detail = detail
        await self.emit(
            "status",
            state=state,
            detail=detail,
            dnd=dnd,
            tts=tts,
            wake_word=wake_word,
        )
