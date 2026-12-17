"""Native Windows UI Automation (IUIAutomation) Accessibility Bridge — 0 Mouse Cursor Movement."""

from __future__ import annotations

import asyncio
import ctypes
import logging
import re
from typing import Any

from openjarvis.win32_hands.desktop_agent import (
    ExternalWindowTracker,
    _find_window_by_query,
    _get_hwnd_title,
    check_hands_off_hwnd,
    focus_and_paste_text,
)
from openjarvis.win32_hands.permissions import PermissionTier, ToolRegistry

logger = logging.getLogger("jarvis.uia_bridge")

_CONTROL_TYPES: dict[int, str] = {
    50000: "Button",
    50002: "CheckBox",
    50003: "ComboBox",
    50004: "Edit",
    50005: "Hyperlink",
    50007: "ListItem",
    50011: "MenuItem",
    50013: "RadioButton",
    50019: "TabItem",
}
_SENSITIVE_LABEL_RE = re.compile(
    r"\b(?:delete|remove|uninstall|format|erase|wipe|pay|checkout|purchase|order|transfer|send\s+money)\b",
    re.I,
)
_UIA_INVOKE_PATTERN_ID = 10000
_UIA_VALUE_PATTERN_ID = 10002
_UIA_SELECTION_ITEM_PATTERN_ID = 10010
_UIA_TOGGLE_PATTERN_ID = 10015


def _resolve_target_hwnd(
    window_query: str, tracker: ExternalWindowTracker
) -> tuple[int, str]:
    if window_query.strip() and window_query.strip().lower() not in (
        "active",
        "current",
    ):
        hwnd, title = _find_window_by_query(window_query)
        if hwnd:
            return hwnd, title
    tracker._sample_once()
    if tracker.last_hwnd:
        return tracker.last_hwnd, tracker.last_title
    fg = int(ctypes.windll.user32.GetForegroundWindow() or 0)
    return fg, _get_hwnd_title(fg)


def _walk_uia_elements_sync(
    hwnd: int, max_items: int = 65, max_depth: int = 5, *, include_raw: bool = True
) -> tuple[list[dict[str, Any]], list[Any]]:
    import comtypes
    import comtypes.client

    comtypes.CoInitialize()
    try:
        uia_mod = comtypes.client.GetModule("UIAutomationCore.dll")
        uia = comtypes.client.CreateObject(
            uia_mod.CUIAutomation, interface=uia_mod.IUIAutomation
        )
        root = uia.ElementFromHandle(hwnd)
        if not root:
            return [], []

        walker = uia.ControlViewWalker
        summaries: list[dict[str, Any]] = []
        raw_elements: list[Any] = []

        def _visit(el: Any, depth: int) -> None:
            if depth > max_depth or len(summaries) >= max_items or el is None:
                return
            try:
                ctype = int(el.CurrentControlType)
                name = (el.CurrentName or "").strip()
                aid = (el.CurrentAutomationId or "").strip()
                if ctype in _CONTROL_TYPES and (name or aid):
                    idx = len(summaries) + 1
                    summaries.append(
                        {
                            "index": idx,
                            "type": _CONTROL_TYPES[ctype],
                            "name": name[:80],
                            "automation_id": aid[:50],
                        }
                    )
                    raw_elements.append((el, uia_mod))
            except Exception:
                pass

            if depth >= max_depth or len(summaries) >= max_items:
                return
            try:
                child = walker.GetFirstChildElement(el)
                while child is not None and len(summaries) < max_items:
                    _visit(child, depth + 1)
                    child = walker.GetNextSiblingElement(child)
            except Exception:
                pass

        _visit(root, 0)
        if not include_raw:
            raw_elements.clear()
        return summaries, raw_elements
    finally:
        comtypes.CoUninitialize()


def inspect_window_controls_sync(
    window_query: str, tracker: ExternalWindowTracker, max_items: int = 65
) -> dict[str, Any]:
    hwnd, title = _resolve_target_hwnd(window_query, tracker)
    if not hwnd:
        return {
            "ok": False,
            "error": f"No open window found matching '{window_query}'.",
        }
    items, _ = _walk_uia_elements_sync(hwnd, max_items=max_items, include_raw=False)
    return {
        "ok": True,
        "window_title": title,
        "hwnd": hwnd,
        "control_count": len(items),
        "controls": items,
    }


def _invoke_or_set_uia_sync(
    *,
    hwnd: int,
    title: str,
    control_query: str,
    mode: str,
    value: str = "",
    allow_sensitive: bool = False,
) -> dict[str, Any]:
    import comtypes
    import comtypes.client

    blocked_app = check_hands_off_hwnd(hwnd)
    if blocked_app:
        return {
            "ok": False,
            "hands_off_blocked": True,
            "error": f"HANDS_OFF safety guard refuses UIAutomation clicks/edits inside '{blocked_app}'.",
        }

    comtypes.CoInitialize()
    try:
        uia_mod = comtypes.client.GetModule("UIAutomationCore.dll")
        uia = comtypes.client.CreateObject(
            uia_mod.CUIAutomation, interface=uia_mod.IUIAutomation
        )
        root = uia.ElementFromHandle(hwnd)
        if not root:
            return {"ok": False, "error": "Could not attach UIAutomation to window."}

        walker = uia.ControlViewWalker
        needle = control_query.strip().lower()
        matched_el: Any = None
        matched_name = ""

        def _search(el: Any, depth: int) -> None:
            nonlocal matched_el, matched_name
            if matched_el is not None or depth > 6 or el is None:
                return
            try:
                ctype = int(el.CurrentControlType)
                name = (el.CurrentName or "").strip()
                aid = (el.CurrentAutomationId or "").strip()
                if ctype in _CONTROL_TYPES and (name or aid):
                    if needle in name.lower() or (aid and needle == aid.lower()):
                        if mode != "set_value" or ctype in (50004, 50003):
                            matched_el = el
                            matched_name = name or aid
                            return
            except Exception:
                pass
            try:
                child = walker.GetFirstChildElement(el)
                while child is not None and matched_el is None:
                    _search(child, depth + 1)
                    child = walker.GetNextSiblingElement(child)
            except Exception:
                pass

        _search(root, 0)
        if matched_el is None:
            return {
                "ok": False,
                "window": title,
                "error": f"No UI control matching '{control_query}' found in '{title}'. Call action='inspect' first.",
            }
        if (
            not allow_sensitive
            and mode != "set_value"
            and _SENSITIVE_LABEL_RE.search(matched_name)
        ):
            return {
                "ok": False,
                "requires_confirm_tool": True,
                "control": matched_name,
                "error": (
                    f"Resolved control '{matched_name}' appears destructive or financial. "
                    "Call `windows_ui_confirm_click` to request user confirmation."
                ),
            }

        if mode == "set_value":
            val_pat = matched_el.GetCurrentPattern(_UIA_VALUE_PATTERN_ID)
            if val_pat:
                typed = val_pat.QueryInterface(uia_mod.IUIAutomationValuePattern)
                typed.SetValue(value)
                return {
                    "ok": True,
                    "window": title,
                    "control": matched_name,
                    "set_chars": len(value),
                    "cursor_moved": False,
                }
            matched_el.SetFocus()
            return {"ok": False, "fallback_focus": True, "control": matched_name}

        # Invoke / Select / Toggle pattern without moving physical cursor!
        inv_pat = matched_el.GetCurrentPattern(_UIA_INVOKE_PATTERN_ID)
        if inv_pat:
            inv_pat.QueryInterface(uia_mod.IUIAutomationInvokePattern).Invoke()
            return {
                "ok": True,
                "window": title,
                "invoked": matched_name,
                "cursor_moved": False,
            }

        sel_pat = matched_el.GetCurrentPattern(_UIA_SELECTION_ITEM_PATTERN_ID)
        if sel_pat:
            sel_pat.QueryInterface(uia_mod.IUIAutomationSelectionItemPattern).Select()
            return {
                "ok": True,
                "window": title,
                "selected": matched_name,
                "cursor_moved": False,
            }

        tog_pat = matched_el.GetCurrentPattern(_UIA_TOGGLE_PATTERN_ID)
        if tog_pat:
            tog_pat.QueryInterface(uia_mod.IUIAutomationTogglePattern).Toggle()
            return {
                "ok": True,
                "window": title,
                "toggled": matched_name,
                "cursor_moved": False,
            }

        matched_el.SetFocus()
        return {
            "ok": True,
            "window": title,
            "focused_only": matched_name,
            "cursor_moved": False,
        }
    except Exception as exc:
        return {"ok": False, "window": title, "error": f"UIAutomation error: {exc}"}
    finally:
        comtypes.CoUninitialize()


def register_uia_bridge_tools(
    registry: ToolRegistry, tracker: ExternalWindowTracker
) -> None:
    """Register Microsoft UFO / Windows-Use style zero-cursor UIAutomation tools."""

    @registry.register(
        name="windows_ui_automation",
        description=(
            "Inspect or interact with real native UI controls (Buttons, Edit inputs, Tabs, Menus, Lists) inside ANY "
            "Windows desktop app (Spotify, WhatsApp, Explorer, Settings, VLC, Calculator, Discord) via Windows "
            "UIAutomation — 0 mouse cursor movement! Use action='inspect' first to list controls, then 'click_control' or 'set_value'."
        ),
        parameters={
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["inspect", "click_control", "set_value"],
                    "description": "UIAutomation operation.",
                },
                "window_query": {
                    "type": "string",
                    "description": "Window name substring (e.g. 'Spotify', 'Calculator', 'Settings', or 'active').",
                },
                "control_name": {
                    "type": "string",
                    "description": "Button/input name or automation_id when action is 'click_control' or 'set_value'.",
                },
                "value": {
                    "type": "string",
                    "description": "Text to set when action='set_value'.",
                },
            },
            "required": ["action"],
        },
        tier=PermissionTier.AUTO_SAFE,
    )
    async def windows_ui_automation(
        action: str,
        window_query: str = "active",
        control_name: str = "",
        value: str = "",
    ) -> dict[str, Any]:
        if action == "inspect":
            return await asyncio.to_thread(
                inspect_window_controls_sync, window_query, tracker
            )

        if action != "set_value" and _SENSITIVE_LABEL_RE.search(control_name):
            return {
                "ok": False,
                "requires_confirm_tool": True,
                "error": (
                    f"Control '{control_name}' appears destructive or financial. "
                    "Call `windows_ui_confirm_click` to request user confirmation."
                ),
            }

        hwnd, title = _resolve_target_hwnd(window_query, tracker)
        if not hwnd:
            return {"ok": False, "error": f"No open window matching '{window_query}'."}

        res = await asyncio.to_thread(
            _invoke_or_set_uia_sync,
            hwnd=hwnd,
            title=title,
            control_query=control_name,
            mode=action,
            value=value,
        )
        if action == "set_value" and res.get("fallback_focus"):
            return await asyncio.to_thread(
                focus_and_paste_text,
                value,
                tracker=tracker,
                target_window=window_query if window_query != "active" else "",
                press_enter=False,
            )
        return res

    def _confirm_click_preview(args: dict[str, Any]) -> dict[str, Any] | None:
        try:
            from openjarvis.win32_hands.input_guard import PixelPatchGuard
            from openjarvis.win32_hands.ui_resolver import resolve_ui_target

            hit = resolve_ui_target(
                str(args.get("control_name") or ""),
                window_query=str(args.get("window_query") or "active"),
                tracker=tracker,
                ocr_fallback=True,
            )
            if not hit:
                return None
            px, py = int(hit["x"]), int(hit["y"])
            b64, marker, rgb = PixelPatchGuard.capture_preview_b64(px, py, 240, 108)
            return {
                "preview_image_b64": b64,
                "marker": marker,
                "patch_rgb": rgb,
                "x": px,
                "y": py,
            }
        except Exception:
            return None

    @registry.register(
        name="windows_ui_confirm_click",
        description="Click a delete, uninstall, format, payment, or send button in a native Windows app (requires user confirmation).",
        parameters={
            "type": "object",
            "properties": {
                "window_query": {"type": "string"},
                "control_name": {"type": "string"},
                "summary": {
                    "type": "string",
                    "description": "Clear description of what clicking this control will do.",
                },
            },
            "required": ["window_query", "control_name", "summary"],
        },
        tier=PermissionTier.CONFIRM,
        summary_fn=lambda a: (
            f"Windows App Click ({a.get('window_query')}): {a.get('summary')}"
        ),
        preview_fn=_confirm_click_preview,
        confirm_timeout_s=24.0,
    )
    async def windows_ui_confirm_click(
        window_query: str, control_name: str, summary: str
    ) -> dict[str, Any]:
        hwnd, title = _resolve_target_hwnd(window_query, tracker)
        if not hwnd:
            return {"ok": False, "error": f"No open window matching '{window_query}'."}
        return await asyncio.to_thread(
            _invoke_or_set_uia_sync,
            hwnd=hwnd,
            title=title,
            control_query=control_name,
            mode="click_control",
            allow_sensitive=True,
        )
