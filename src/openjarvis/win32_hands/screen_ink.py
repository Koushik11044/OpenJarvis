"""Live On-Screen Glowing Teal Ink & Visual Pointing Overlay ('Show-Don't-Tell' Rings, Arrows, Spotlights & Cards)."""

from __future__ import annotations

import asyncio
from typing import Any

from openjarvis.win32_hands.bus import EventBus
from openjarvis.win32_hands.permissions import PermissionTier, ToolRegistry
from openjarvis.win32_hands.app_hands import ocr_find_in_target_sync
from openjarvis.win32_hands.desktop_agent import ExternalWindowTracker, ensure_per_monitor_dpi_aware
from openjarvis.win32_hands.uia_bridge import _CONTROL_TYPES, _resolve_target_hwnd


def _locate_uia_control_rect_sync(
    hwnd: int, control_query: str
) -> tuple[dict[str, int] | None, str]:
    """Find the screen pixel bounding rectangle `{x, y, width, height}` of a UIAutomation control in <15ms."""
    if not hwnd or not control_query.strip():
        return None, ""
    try:
        import comtypes
        import comtypes.client

        comtypes.CoInitialize()
        try:
            uia_mod = comtypes.client.GetModule("UIAutomationCore.dll")
            uia = comtypes.client.CreateObject(
                uia_mod.CUIAutomation, interface=uia_mod.IUIAutomation
            )
            root = uia.ElementFromHandle(int(hwnd))
            if not root:
                return None, ""
            walker = uia.ControlViewWalker
            needle = control_query.strip().lower()
            found_box: dict[str, int] | None = None
            found_label = ""

            def _walk(el: Any, depth: int) -> None:
                nonlocal found_box, found_label
                if found_box is not None or depth > 6 or el is None:
                    return
                try:
                    ctype = int(el.CurrentControlType or 0)
                    name = (el.CurrentName or "").strip()
                    aid = (el.CurrentAutomationId or "").strip()
                    if ctype in _CONTROL_TYPES and (name or aid):
                        if needle in name.lower() or (aid and needle == aid.lower()):
                            r = el.CurrentBoundingRectangle
                            bw = int(r.right - r.left)
                            bh = int(r.bottom - r.top)
                            if bw >= 8 and bh >= 8:
                                found_box = {
                                    "x": int(r.left),
                                    "y": int(r.top),
                                    "width": bw,
                                    "height": bh,
                                }
                                found_label = name or aid
                                return
                except Exception:
                    pass
                try:
                    ch = walker.GetFirstChildElement(el)
                    while ch is not None and found_box is None:
                        _walk(ch, depth + 1)
                        ch = walker.GetNextSiblingElement(ch)
                except Exception:
                    pass

            _walk(root, 0)
            return found_box, found_label
        finally:
            comtypes.CoUninitialize()
    except Exception:
        return None, ""


def register_screen_ink_tools(
    registry: ToolRegistry,
    *,
    bus: EventBus,
    tracker: ExternalWindowTracker,
) -> None:
    """Register 'Show-Don't-Tell' glowing on-screen pointing, ringing, arrow, spotlight, and diagram card tools."""

    @registry.register(
        name="point_or_draw_on_screen",
        description=(
            "Visually point, draw a glowing hand-sketched ring/arrow/spotlight around any button/control or screen "
            "coordinates, OR display a floating visual checklist/explanation card directly on the user's live monitor "
            "('show me where to click', 'circle the export button', 'sketch a visual card on screen')."
        ),
        parameters={
            "type": "object",
            "properties": {
                "style": {
                    "type": "string",
                    "enum": ["ring", "arrow", "spotlight", "box", "card"],
                    "description": "'ring' circles a control/area; 'arrow' draws a curved arrow + callout; 'spotlight' dims outside; 'card' draws a floating visual card.",
                },
                "window_query": {
                    "type": "string",
                    "description": "Optional target window title substring (defaults to 'active').",
                },
                "control_name": {
                    "type": "string",
                    "description": "UI button/menu/input label to locate via UIAutomation and point at (when x/y not given).",
                },
                "x": {"type": "integer", "description": "Optional screen X coordinate (pixels)."},
                "y": {"type": "integer", "description": "Optional screen Y coordinate (pixels)."},
                "width": {"type": "integer", "description": "Optional box width (default 120)."},
                "height": {"type": "integer", "description": "Optional box height (default 44)."},
                "label": {
                    "type": "string",
                    "description": "Short callout caption or card heading (e.g. 'Click Export PDF').",
                },
                "items": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Optional bullet steps/lines when style='card' (up to 8 lines).",
                },
                "tone": {
                    "type": "string",
                    "enum": ["teal", "cyan", "amber", "coral", "lilac"],
                    "description": "Ink glow color (default 'teal').",
                },
                "duration_seconds": {
                    "type": "number",
                    "description": "Seconds before the drawing smoothly dissolves (default 8.0).",
                },
            },
            "required": ["style"],
        },
        tier=PermissionTier.AUTO_SAFE,
    )
    async def point_or_draw_on_screen(
        style: str = "ring",
        window_query: str = "active",
        control_name: str = "",
        x: int | None = None,
        y: int | None = None,
        width: int = 120,
        height: int = 44,
        label: str = "",
        items: list[str] | None = None,
        tone: str = "teal",
        duration_seconds: float = 8.0,
    ) -> dict[str, Any]:
        dur = max(2.0, min(30.0, float(duration_seconds or 8.0)))

        if style == "card":
            card_payload = {
                "action": "draw",
                "style": "card",
                "label": (label or "J.A.R.V.I.S. Visual Note")[:80],
                "items": [str(it)[:120] for it in (items or [])[:8]],
                "tone": tone,
                "duration_ms": int(dur * 1000),
            }
            await bus.emit("screen_ink", **card_payload)
            return {"ok": True, "drawn": "card", "heading": card_payload["label"]}

        box: dict[str, int] | None = None
        matched_ctrl = ""
        if control_name.strip():
            await asyncio.to_thread(ensure_per_monitor_dpi_aware)
            hwnd, _ = await asyncio.to_thread(_resolve_target_hwnd, window_query, tracker)
            box, matched_ctrl = await asyncio.to_thread(
                _locate_uia_control_rect_sync, hwnd, control_name
            )
            if box is None:
                ocr_hits = await asyncio.to_thread(
                    ocr_find_in_target_sync, control_name, hwnd=hwnd, find_all=False
                )
                if ocr_hits:
                    hb = ocr_hits[0]["bounds"]
                    box = {"x": hb[0], "y": hb[1], "width": hb[2], "height": hb[3]}
                    matched_ctrl = control_name.strip()

        if box is None:
            if x is not None and y is not None:
                box = {
                    "x": int(x),
                    "y": int(y),
                    "width": max(20, int(width)),
                    "height": max(20, int(height)),
                }
            else:
                return {
                    "ok": False,
                    "error": (
                        f"Could not locate UI control '{control_name}' automatically. "
                        "Call `inspect_screen_set_of_marks` or pass explicit `x` and `y` coordinates."
                    ),
                }

        caption = (label or matched_ctrl or control_name)[:70]
        ink_payload = {
            "action": "draw",
            "style": style,
            "x": box["x"],
            "y": box["y"],
            "width": box["width"],
            "height": box["height"],
            "label": caption,
            "tone": tone,
            "duration_ms": int(dur * 1000),
        }
        await bus.emit("screen_ink", **ink_payload)
        return {
            "ok": True,
            "drawn": style,
            "target": caption,
            "bounds": box,
            "duration_seconds": dur,
        }

    @registry.register(
        name="clear_screen_annotations",
        description="Immediately erase any glowing rings, arrows, spotlights, or cards drawn on the screen.",
        parameters={"type": "object", "properties": {}},
        tier=PermissionTier.AUTO_SAFE,
    )
    async def clear_screen_annotations() -> dict[str, Any]:
        await bus.emit("screen_ink", action="clear")
        return {"ok": True, "cleared": True}
