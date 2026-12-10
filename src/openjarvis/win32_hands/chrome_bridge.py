"""Live Google Chrome WebSocket Bridge Hub + Automatic Focus-Safe Fallback."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import secrets
import uuid
from typing import Any

from fastapi import WebSocket

from openjarvis.win32_hands.browser import launch_in_browser
from openjarvis.win32_hands.config import JarvisConfig
from openjarvis.win32_hands.desktop_agent import (
    ExternalWindowTracker,
    _find_window_by_query,
    force_focus_hwnd,
    send_key_chord,
    switch_chrome_tab_via_shortcut,
)
from openjarvis.win32_hands.permissions import PermissionTier, ToolRegistry

logger = logging.getLogger("jarvis.chrome_bridge")

_RISKY_CLICK_RE = re.compile(
    r"\b(?:pay|checkout|place\s+order|buy\s+now|purchase|delete\s+account|transfer|confirm\s+payment)\b",
    re.I,
)

_SITE_FALLBACKS: dict[str, str] = {
    "gemini": "https://gemini.google.com",
    "youtube": "https://www.youtube.com",
    "gmail": "https://mail.google.com",
    "github": "https://github.com",
    "chatgpt": "https://chatgpt.com",
    "spotify": "https://open.spotify.com",
    "whatsapp": "https://web.whatsapp.com",
}


class ChromeBridgeHub:
    """Maintains the localhost WebSocket link to the unpacked J.A.R.V.I.S. Chrome MV3 extension."""

    def __init__(self) -> None:
        self._ws: WebSocket | None = None
        self._pending: dict[str, asyncio.Future[dict[str, Any]]] = {}
        self.last_auth_error: bool = False

    @property
    def is_connected(self) -> bool:
        return self._ws is not None

    async def handle_ws(self, ws: WebSocket) -> None:
        await ws.accept()
        expected_token = os.environ.get("CHROME_BRIDGE_TOKEN", "").strip()
        if expected_token:
            try:
                raw_hello = await asyncio.wait_for(ws.receive_text(), timeout=5.0)
                hello = json.loads(raw_hello)
            except Exception:
                try:
                    await ws.close(code=1008)
                except Exception:
                    pass
                return
            presented = str(hello.get("token") or "") if isinstance(hello, dict) else ""
            if not presented or not secrets.compare_digest(
                presented.encode("utf-8"), expected_token.encode("utf-8")
            ):
                self.last_auth_error = True
                logger.warning(
                    "Rejected Chrome WebSocket connection with invalid bridge token."
                )
                try:
                    await ws.close(code=1008)
                except Exception:
                    pass
                return

        self.last_auth_error = False
        prev_ws = self._ws
        self._ws = ws
        if prev_ws is not None and prev_ws is not ws:
            try:
                await prev_ws.close(code=1000)
            except Exception:
                pass
        try:
            await ws.send_text(json.dumps({"type": "hello_ok"}))
        except Exception:
            pass
        logger.info("J.A.R.V.I.S. Chrome Bridge Extension connected!")
        try:
            while True:
                raw = await ws.receive_text()
                try:
                    msg = json.loads(raw)
                except (json.JSONDecodeError, TypeError):
                    continue
                if not isinstance(msg, dict):
                    continue
                if msg.get("type") == "ping":
                    try:
                        await ws.send_text(json.dumps({"type": "pong"}))
                    except Exception:
                        pass
                    continue
                req_id = msg.get("id")
                if req_id and req_id in self._pending:
                    fut = self._pending.pop(req_id)
                    if not fut.done():
                        fut.set_result(msg)
        except Exception:
            pass
        finally:
            if self._ws is ws:
                self._ws = None
                for fut in list(self._pending.values()):
                    if not fut.done():
                        fut.set_exception(
                            ConnectionError("Chrome extension disconnected")
                        )
                self._pending.clear()

    async def call(
        self, action: str, params: dict[str, Any] | None = None, timeout: float = 8.0
    ) -> dict[str, Any]:
        if self._ws is None:
            return {"ok": False, "error": "chrome_extension_not_connected"}
        req_id = uuid.uuid4().hex[:10]
        loop = asyncio.get_running_loop()
        fut: asyncio.Future[dict[str, Any]] = loop.create_future()
        self._pending[req_id] = fut
        try:
            await self._ws.send_text(
                json.dumps({"id": req_id, "action": action, "params": params or {}})
            )
            reply = await asyncio.wait_for(fut, timeout=timeout)
            if not reply.get("ok"):
                return {"ok": False, "error": reply.get("error", "Chrome RPC failed")}
            res = reply.get("result")
            return res if isinstance(res, dict) else {"ok": True, "items": res}
        except Exception as exc:
            self._pending.pop(req_id, None)
            return {"ok": False, "error": str(exc)}


def navigate_active_chrome_tab_win32(
    url: str, tracker: ExternalWindowTracker | None = None
) -> dict[str, Any] | None:
    """Navigate the active tab inside an already-open Chrome window via Ctrl+L + paste when extension isn't linked."""
    if os.environ.get("PYTEST_CURRENT_TEST"):
        return None
    clean = (url or "").strip()
    if not clean:
        return None
    if not clean.lower().startswith(("http://", "https://")):
        clean = f"https://{clean}"
    hwnd, title = _find_window_by_query("chrome")
    if not hwnd:
        return None
    try:
        import time

        import pyperclip

        if not force_focus_hwnd(hwnd):
            return None
        time.sleep(0.08)
        if tracker is not None:
            tracker.last_hwnd = hwnd
            tracker.last_title = title
        prev_clip = None
        try:
            prev_clip = pyperclip.paste()
        except Exception:
            prev_clip = None
        try:
            pyperclip.copy(clean)
            send_key_chord("ctrl+l")
            time.sleep(0.06)
            send_key_chord("ctrl+v")
            time.sleep(0.05)
            send_key_chord("enter")
        finally:
            if prev_clip is not None:
                time.sleep(0.12)
                try:
                    pyperclip.copy(prev_clip)
                except Exception:
                    pass
        return {
            "ok": True,
            "browser": "chrome",
            "url": clean,
            "reused_tab": True,
            "via": "win32_address_bar",
            "window": title,
        }
    except Exception:
        return None


def register_chrome_bridge_tools(
    registry: ToolRegistry,
    hub: ChromeBridgeHub,
    tracker: ExternalWindowTracker,
    config: JarvisConfig,
) -> None:
    """Register universal live Chrome tab switching, DOM typing, page inspection, and media tools."""

    @registry.register(
        name="chrome_tabs_and_page",
        description=(
            "Interact directly with the user's real open Google Chrome tabs: "
            "'list_tabs' lists open tabs; 'switch_tab' jumps to an already-open tab (e.g. 'gemini', 'youtube', 'github'); "
            "'navigate_tab' opens a URL inside the CURRENT active (or queried) tab WITHOUT spawning a new tab; "
            "'close_tab' closes a tab; 'read_tab' reads visible inputs/buttons/text of a tab; "
            "'type_in_tab' types/pastes text into a webpage's prompt/search/input box (like Gemini, ChatGPT, YouTube) and optionally submits; "
            "'click_element' clicks a safe link/tab/button; 'media_control' plays/pauses/seeks/speeds up background video."
        ),
        parameters={
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": [
                        "list_tabs",
                        "switch_tab",
                        "navigate_tab",
                        "close_tab",
                        "read_tab",
                        "type_in_tab",
                        "click_element",
                        "media_control",
                    ],
                    "description": "Chrome operation to execute.",
                },
                "tab_query": {
                    "type": "string",
                    "description": "Tab title or site keyword (e.g. 'gemini', 'youtube', 'active').",
                },
                "text_or_target": {
                    "type": "string",
                    "description": "Text to type (for 'type_in_tab'), element text/selector (for 'click_element'), or media command ('play'|'pause'|'toggle'|'mute'|'unmute'|'seek_delta'|'rate').",
                },
                "submit": {
                    "type": "boolean",
                    "description": "Press Enter / click Send after typing in 'type_in_tab' (default true for prompts/searches).",
                },
                "value": {
                    "type": "number",
                    "description": "Optional numeric value for media_control ('seek_delta' seconds like 15 or -10, or 'rate' like 1.5).",
                },
            },
            "required": ["action"],
        },
        tier=PermissionTier.AUTO_SAFE,
    )
    async def chrome_tabs_and_page(
        action: str,
        tab_query: str = "active",
        text_or_target: str = "",
        submit: bool = True,
        value: float = 0.0,
    ) -> dict[str, Any]:
        q_clean = (tab_query or "active").strip()

        if action == "click_element" and _RISKY_CLICK_RE.search(text_or_target):
            return {
                "ok": False,
                "requires_confirmation": True,
                "error": "Target looks like a payment/checkout/delete button. Call `chrome_confirm_click` instead.",
            }

        # Live Chrome Extension path (<20ms DOM access!)
        if hub.is_connected:
            if action == "list_tabs":
                return await hub.call("list_tabs")
            if action == "switch_tab":
                fb = _SITE_FALLBACKS.get(q_clean.lower(), "")
                return await hub.call(
                    "switch_tab", {"query": q_clean, "fallback_url": fb}
                )
            if action == "navigate_tab":
                nav_url = (text_or_target or "").strip() or _SITE_FALLBACKS.get(
                    q_clean.lower(), ""
                )
                return await hub.call(
                    "navigate_tab",
                    {
                        "url": nav_url,
                        "tab_query": q_clean or "active",
                        "new_tab": False,
                    },
                )
            if action == "close_tab":
                return await hub.call("close_tab", {"query": q_clean})
            if action == "read_tab":
                return await hub.call("inspect_tab", {"query": q_clean})
            if action == "type_in_tab":
                return await hub.call(
                    "type_in_tab",
                    {"tab_query": q_clean, "text": text_or_target, "submit": submit},
                )
            if action == "click_element":
                return await hub.call(
                    "click_in_tab", {"tab_query": q_clean, "target": text_or_target}
                )
            if action == "media_control":
                return await hub.call(
                    "media_control",
                    {
                        "tab_query": q_clean,
                        "command": text_or_target or "toggle",
                        "value": value,
                    },
                )

        # Automatic Focus-Safe Fallback when unpacked Chrome extension isn't loaded yet
        if action == "navigate_tab":
            nav_url = (text_or_target or "").strip() or _SITE_FALLBACKS.get(
                q_clean.lower(), ""
            )
            reused = await asyncio.to_thread(
                navigate_active_chrome_tab_win32, nav_url, tracker
            )
            if reused and reused.get("ok"):
                return reused
            return launch_in_browser(nav_url, "chrome", config)
        if action == "switch_tab":
            res = await asyncio.to_thread(
                switch_chrome_tab_via_shortcut, q_clean, tracker
            )
            if not res.get("ok") and q_clean.lower() in _SITE_FALLBACKS:
                return launch_in_browser(
                    _SITE_FALLBACKS[q_clean.lower()], "chrome", config
                )
            return res

        if action == "navigate_tab":
            nav_url = (text_or_target or "").strip() or _SITE_FALLBACKS.get(
                q_clean.lower(), ""
            )
            reused = await asyncio.to_thread(
                navigate_active_chrome_tab_win32, nav_url, tracker
            )
            if reused and reused.get("ok"):
                return reused
            return launch_in_browser(nav_url, "chrome", config)

        if action == "type_in_tab":
            return {
                "ok": False,
                "extension_connected": False,
                "error": (
                    "Chrome Bridge extension is not connected (reload chrome://extensions and paste "
                    "CHROME_BRIDGE_TOKEN). Use `agent_browser` or `smart_open_web_or_youtube(mode='youtube_search')` instead."
                ),
            }

        if action == "close_tab":

            def _close_chrome_tabs_fallback() -> dict[str, Any]:
                import time

                hwnd, title = _find_window_by_query("chrome")
                if not hwnd or not force_focus_hwnd(hwnd):
                    return {
                        "ok": False,
                        "error": "Google Chrome window is not currently open.",
                    }
                if "all" in q_clean.lower():
                    send_key_chord("ctrl+shift+w")
                    return {
                        "ok": True,
                        "closed": "all_tabs_in_chrome_window",
                        "window": title,
                    }
                if q_clean.lower() not in ("", "active", "current"):
                    switch_chrome_tab_via_shortcut(q_clean, tracker)
                    time.sleep(0.25)
                send_key_chord("ctrl+w")
                return {"ok": True, "closed": q_clean or "active_tab", "window": title}

            return await asyncio.to_thread(_close_chrome_tabs_fallback)

        return {
            "ok": False,
            "extension_connected": False,
            "hint": "Load `c:\\Users\\India\\Documents\\JARVIS\\chrome-extension` in chrome://extensions for live DOM inspection & background tab control.",
        }

    @registry.register(
        name="chrome_confirm_click",
        description="Click a checkout, payment, order, or delete button inside an open Chrome tab (always requires user confirmation).",
        parameters={
            "type": "object",
            "properties": {
                "tab_query": {
                    "type": "string",
                    "description": "Target Chrome tab title/site.",
                },
                "target": {
                    "type": "string",
                    "description": "Button text or CSS selector to click.",
                },
                "summary": {
                    "type": "string",
                    "description": "Clear description of what clicking this button will do.",
                },
            },
            "required": ["target", "summary"],
        },
        tier=PermissionTier.CONFIRM,
        summary_fn=lambda a: (
            f"Chrome Click Confirmation: {a.get('summary', a.get('target'))}"
        ),
    )
    async def chrome_confirm_click(
        target: str, summary: str, tab_query: str = "active"
    ) -> dict[str, Any]:
        if not hub.is_connected:
            return {"ok": False, "error": "Chrome Bridge Extension is not connected."}
        return await hub.call(
            "click_in_tab", {"tab_query": tab_query, "target": target}
        )
