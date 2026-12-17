"""Live On-Screen Glowing Teal Ink & Visual Pointing Overlay ('Show-Don't-Tell' Rings, Arrows, Spotlights & Cards)."""

from __future__ import annotations

import asyncio
import time
from typing import Any

from freefall.draw import asks_for_secret, strip_links

from openjarvis.win32_hands.app_hands import ocr_find_in_target_sync
from openjarvis.win32_hands.bus import EventBus
from openjarvis.win32_hands.desktop_agent import (
    ExternalWindowTracker,
    ensure_per_monitor_dpi_aware,
)
from openjarvis.win32_hands.permissions import PermissionTier, ToolRegistry
from openjarvis.win32_hands.ui_resolver import (
    collect_uia_candidates_sync,
    resolve_ui_target,
    resolve_window_hwnd,
)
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


class NumberedControlSession:
    """Zero-LLM numbered UIA badges (`show numbers` -> `click N`, 20s TTL, max 48 controls)."""

    def __init__(
        self, *, bus: EventBus, tracker: ExternalWindowTracker, ttl_s: float = 20.0
    ) -> None:
        self.bus = bus
        self.tracker = tracker
        self.ttl_s = float(ttl_s)
        self._targets: list[dict[str, Any]] = []
        self._expires_at: float = 0.0

    @property
    def active(self) -> bool:
        return bool(self._targets) and time.monotonic() < self._expires_at

    @staticmethod
    def layout_candidates(
        candidates: list[dict[str, Any]], max_items: int = 48
    ) -> list[dict[str, Any]]:
        points: list[dict[str, Any]] = []
        ordered = sorted(
            candidates,
            key=lambda c: (int(c.get("y", 0)), int(c.get("x", 0))),
        )
        for cand in ordered:
            bx = int(cand.get("x", 0))
            by = int(cand.get("y", 0))
            bw = int(cand.get("w", 20))
            bh = int(cand.get("h", 20))
            cx = int(cand.get("cx", bx + bw // 2))
            cy = int(cand.get("cy", by + bh // 2))
            if any(abs(p["x"] - bx) < 28 and abs(p["y"] - by) < 24 for p in points):
                continue
            points.append(
                {
                    "n": len(points) + 1,
                    "x": bx,
                    "y": by,
                    "cx": cx,
                    "cy": cy,
                    "label": str(cand.get("title") or cand.get("label") or ""),
                    "role": str(cand.get("role") or ""),
                }
            )
            if len(points) >= max_items:
                break
        return points

    async def show_numbers(
        self,
        *,
        hwnd: int | None = None,
        candidates: list[dict[str, Any]] | None = None,
    ) -> int:
        if candidates is None:
            resolved_hwnd, _ = resolve_window_hwnd("active", self.tracker)
            hwnd = hwnd or resolved_hwnd
            candidates = await asyncio.to_thread(
                collect_uia_candidates_sync, int(hwnd or 0)
            )
        points = self.layout_candidates(candidates or [])
        if not points:
            self._targets = []
            self._expires_at = 0.0
            return 0
        self._targets = points
        self._expires_at = time.monotonic() + self.ttl_s
        await self.bus.emit(
            "screen_ink",
            action="draw",
            style="numbers",
            points=[{"n": p["n"], "x": p["x"], "y": p["y"]} for p in points],
            tone="cyan",
            duration_ms=int(self.ttl_s * 1000),
        )
        return len(points)

    async def hide_numbers(self) -> None:
        self._targets = []
        self._expires_at = 0.0
        await self.bus.emit("screen_ink", action="clear")

    async def resolve_number(self, number: int) -> dict[str, Any] | None:
        if not self.active or number < 1 or number > len(self._targets):
            await self.hide_numbers()
            return None
        chosen = dict(self._targets[number - 1])
        await self.hide_numbers()
        return chosen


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
                    "enum": ["ring", "arrow", "spotlight", "box", "step", "card"],
                    "description": "'ring' circles a control/area; 'arrow' draws a curved arrow + callout; 'spotlight' dims outside; 'step' draws a numbered tutorial badge; 'card' draws a floating visual card.",
                },
                "window_query": {
                    "type": "string",
                    "description": "Optional target window title substring (defaults to 'active').",
                },
                "control_name": {
                    "type": "string",
                    "description": "UI button/menu/input label to locate via UIAutomation and point at (when x/y not given).",
                },
                "x": {
                    "type": "integer",
                    "description": "Optional screen X coordinate (pixels).",
                },
                "y": {
                    "type": "integer",
                    "description": "Optional screen Y coordinate (pixels).",
                },
                "width": {
                    "type": "integer",
                    "description": "Optional box width (default 120).",
                },
                "height": {
                    "type": "integer",
                    "description": "Optional box height (default 44).",
                },
                "step_number": {
                    "type": "integer",
                    "description": "Badge number (1-99) when style='step'.",
                },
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
        step_number: int = 1,
        label: str = "",
        items: list[str] | None = None,
        tone: str = "teal",
        duration_seconds: float = 8.0,
    ) -> dict[str, Any]:
        dur = max(2.0, min(30.0, float(duration_seconds or 8.0)))
        clean_label = strip_links(label or "")
        clean_items = [strip_links(str(it)) for it in (items or [])[:8]]
        if asks_for_secret(clean_label) or any(
            asks_for_secret(it) for it in clean_items
        ):
            return {
                "ok": False,
                "blocked": True,
                "error": "Refused on-screen text requesting credentials or security codes.",
            }

        if style == "card":
            card_payload = {
                "action": "draw",
                "style": "card",
                "label": (clean_label or "J.A.R.V.I.S. Visual Note")[:80],
                "items": [it[:120] for it in clean_items],
                "tone": tone,
                "duration_ms": int(dur * 1000),
            }
            await bus.emit("screen_ink", **card_payload)
            return {"ok": True, "drawn": "card", "heading": card_payload["label"]}

        box: dict[str, int] | None = None
        matched_ctrl = ""
        if control_name.strip():
            await asyncio.to_thread(ensure_per_monitor_dpi_aware)
            resolved = await asyncio.to_thread(
                resolve_ui_target,
                control_name,
                window_query=window_query,
                tracker=tracker,
                ocr_fallback=True,
            )
            if resolved:
                box = dict(resolved["bounds"])
                matched_ctrl = str(resolved.get("label") or control_name.strip())
            else:
                hwnd, _ = await asyncio.to_thread(
                    _resolve_target_hwnd, window_query, tracker
                )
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

        caption = (clean_label or matched_ctrl or control_name)[:70]
        ink_payload: dict[str, Any] = {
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
        if style == "step":
            ink_payload["step_number"] = max(1, min(99, int(step_number or 1)))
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
