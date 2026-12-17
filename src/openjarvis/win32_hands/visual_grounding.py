"""Microsoft OmniParser-Style Set-of-Marks ([1], [2], [3]) UIA + Vision Grounding — 0 Cursor Movement."""

from __future__ import annotations

import asyncio
import ctypes
import io
from ctypes import wintypes
from typing import Any

import mss
from PIL import Image, ImageDraw, ImageFont

from openjarvis.win32_hands.app_hands import get_window_frame_bounds
from openjarvis.win32_hands.desktop_agent import (
    ExternalWindowTracker,
    ensure_per_monitor_dpi_aware,
)
from openjarvis.win32_hands.permissions import PermissionTier, ToolRegistry, ToolResult
from openjarvis.win32_hands.uia_bridge import (
    _CONTROL_TYPES,
    _SENSITIVE_LABEL_RE,
    _invoke_or_set_uia_sync,
    _resolve_target_hwnd,
)


def annotate_image_with_marks(
    base_img: Image.Image,
    boxes: list[dict[str, Any]],
) -> Image.Image:
    """Overlay crisp OmniParser-style numbered tags `[1]`, `[2]` onto `base_img`."""
    annotated = base_img.convert("RGB").copy()
    draw = ImageDraw.Draw(annotated)
    try:
        font = ImageFont.load_default(size=13)
    except TypeError:
        font = ImageFont.load_default()

    for b in boxes:
        mid = b["mark_id"]
        x1 = max(0, min(annotated.width - 4, int(b["rel_x"])))
        y1 = max(0, min(annotated.height - 4, int(b["rel_y"])))
        x2 = max(x1 + 4, min(annotated.width - 1, x1 + int(b["width"])))
        y2 = max(y1 + 4, min(annotated.height - 1, y1 + int(b["height"])))

        draw.rectangle([x1, y1, x2, y2], outline=(16, 239, 176), width=2)
        tag_txt = f"[{mid}]"
        pill_w = 8 + len(tag_txt) * 7
        pill_h = 16
        py = max(0, y1 - pill_h if y1 >= pill_h else y1)
        draw.rectangle(
            [x1, py, x1 + pill_w, py + pill_h], fill=(4, 12, 24), outline=(0, 240, 255)
        )
        draw.text((x1 + 4, py + 1), tag_txt, fill=(16, 239, 176), font=font)

    return annotated


class SetOfMarksCache:
    """Caches the latest Set-of-Marks `(hwnd, title, mark_id -> control_name)` map for 1-step invocation."""

    def __init__(self) -> None:
        self.hwnd: int = 0
        self.window_title: str = ""
        self.marks: dict[int, dict[str, Any]] = {}


def _capture_set_of_marks_sync(
    window_query: str,
    tracker: ExternalWindowTracker,
    cache: SetOfMarksCache,
    max_marks: int = 40,
) -> ToolResult:
    import comtypes
    import comtypes.client

    ensure_per_monitor_dpi_aware()
    hwnd, title = _resolve_target_hwnd(window_query, tracker)
    if not hwnd:
        return ToolResult(
            output={"ok": False, "error": f"No open window matching '{window_query}'."}
        )

    fb = get_window_frame_bounds(hwnd)
    if fb[2] > 20 and fb[3] > 20:
        wx, wy, ww, wh = (
            int(fb[0]),
            int(fb[1]),
            max(80, int(fb[2])),
            max(80, int(fb[3])),
        )
    else:
        win_rect = wintypes.RECT()
        if not ctypes.windll.user32.GetWindowRect(hwnd, ctypes.byref(win_rect)):
            return ToolResult(
                output={"ok": False, "error": "Could not read window bounds."}
            )
        wx, wy = int(win_rect.left), int(win_rect.top)
        ww = max(80, int(win_rect.right - win_rect.left))
        wh = max(80, int(win_rect.bottom - win_rect.top))

    boxes: list[dict[str, Any]] = []
    comtypes.CoInitialize()
    try:
        uia_mod = comtypes.client.GetModule("UIAutomationCore.dll")
        uia = comtypes.client.CreateObject(
            uia_mod.CUIAutomation, interface=uia_mod.IUIAutomation
        )
        root = uia.ElementFromHandle(hwnd)
        walker = uia.ControlViewWalker

        def _walk(el: Any, depth: int) -> None:
            if el is None or depth > 5 or len(boxes) >= max_marks:
                return
            try:
                ctype = int(el.CurrentControlType or 0)
                name = (el.CurrentName or "").strip()
                aid = (el.CurrentAutomationId or "").strip()
                if ctype in _CONTROL_TYPES and (name or aid):
                    r = el.CurrentBoundingRectangle
                    bw = int(r.right - r.left)
                    bh = int(r.bottom - r.top)
                    if bw >= 12 and bh >= 12:
                        mid = len(boxes) + 1
                        boxes.append(
                            {
                                "mark_id": mid,
                                "type": _CONTROL_TYPES[ctype],
                                "name": (name or aid)[:70],
                                "rel_x": int(r.left) - wx,
                                "rel_y": int(r.top) - wy,
                                "width": bw,
                                "height": bh,
                            }
                        )
            except Exception:
                pass
            if depth >= 5 or len(boxes) >= max_marks:
                return
            try:
                ch = walker.GetFirstChildElement(el)
                while ch is not None and len(boxes) >= 0 and len(boxes) < max_marks:
                    _walk(ch, depth + 1)
                    ch = walker.GetNextSiblingElement(ch)
            except Exception:
                pass

        if root:
            _walk(root, 0)
    finally:
        comtypes.CoUninitialize()

    with mss.MSS() as sct:
        raw = sct.grab({"left": wx, "top": wy, "width": ww, "height": wh})
        base_img = Image.frombytes("RGB", raw.size, raw.bgra, "raw", "BGRX")

    marked_img = annotate_image_with_marks(base_img, boxes)
    if marked_img.width > 1500:
        ratio = 1500.0 / float(marked_img.width)
        marked_img = marked_img.resize(
            (1500, int(marked_img.height * ratio)), Image.Resampling.LANCZOS
        )

    buf = io.BytesIO()
    marked_img.save(buf, format="PNG")

    cache.hwnd = hwnd
    cache.window_title = title
    cache.marks = {b["mark_id"]: b for b in boxes}

    return ToolResult(
        output={
            "ok": True,
            "window": title,
            "mark_count": len(boxes),
            "marks": [
                {"mark_id": b["mark_id"], "type": b["type"], "name": b["name"]}
                for b in boxes
            ],
        },
        image_bytes=buf.getvalue(),
        image_mime="image/png",
    )


def register_visual_grounding_tools(
    registry: ToolRegistry, tracker: ExternalWindowTracker
) -> None:
    """Register Microsoft OmniParser-style Set-of-Marks visual UI grounding tools."""
    som_cache = SetOfMarksCache()

    @registry.register(
        name="inspect_screen_set_of_marks",
        description=(
            "Capture a Set-of-Marks ([1], [2], [3]) annotated screenshot of a desktop app window, combining "
            "visual layout with UIAutomation controls so you can inspect dense/complex UIs and invoke exact mark IDs."
        ),
        parameters={
            "type": "object",
            "properties": {
                "window_query": {
                    "type": "string",
                    "description": "Window name substring (e.g. 'Spotify', 'Settings', 'Explorer', or 'active').",
                }
            },
        },
        tier=PermissionTier.AUTO_READ,
    )
    async def inspect_screen_set_of_marks(window_query: str = "active") -> ToolResult:
        return await asyncio.to_thread(
            _capture_set_of_marks_sync, window_query, tracker, som_cache
        )

    @registry.register(
        name="invoke_marked_element",
        description=(
            "Click or set a value on a numbered Set-of-Marks UI element (`mark_id` from `inspect_screen_set_of_marks`) "
            "with 0 mouse cursor movement."
        ),
        parameters={
            "type": "object",
            "properties": {
                "mark_id": {
                    "type": "integer",
                    "description": "Numbered `[mark_id]` tag from Set-of-Marks.",
                },
                "value": {
                    "type": "string",
                    "description": "Optional text to enter if the marked control is an Edit input.",
                },
            },
            "required": ["mark_id"],
        },
        tier=PermissionTier.AUTO_SAFE,
    )
    async def invoke_marked_element(mark_id: int, value: str = "") -> dict[str, Any]:
        target = som_cache.marks.get(int(mark_id))
        if not target or not som_cache.hwnd:
            return {
                "ok": False,
                "error": f"Mark [{mark_id}] not found. Call `inspect_screen_set_of_marks` first.",
            }
        ctrl_name = str(target["name"])
        if _SENSITIVE_LABEL_RE.search(ctrl_name):
            return {
                "ok": False,
                "requires_confirm_tool": True,
                "error": f"Control [{mark_id}] '{ctrl_name}' requires `windows_ui_confirm_click` confirmation.",
            }
        mode = "set_value" if value else "click_control"
        return await asyncio.to_thread(
            _invoke_or_set_uia_sync,
            hwnd=som_cache.hwnd,
            title=som_cache.window_title,
            control_query=ctrl_name,
            mode=mode,
            value=value,
        )
