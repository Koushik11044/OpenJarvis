"""Screen & Vision Awareness tool: captures active foreground window or full display for multimodal inspection."""

from __future__ import annotations

import ctypes
import io
from ctypes import wintypes
from typing import Any

import mss
import pygetwindow as gw
from PIL import Image, ImageGrab

from openjarvis.win32_hands.app_hands import (
    capture_window_pixels_sync,
    get_window_frame_bounds,
    record_capture_geometry,
    resolve_target_window_sync,
)
from openjarvis.win32_hands.config import DATA_DIR
from openjarvis.win32_hands.desktop_agent import (
    ExternalWindowTracker,
    ensure_per_monitor_dpi_aware,
)
from openjarvis.win32_hands.permissions import PermissionTier, ToolRegistry, ToolResult


def _find_active_monitor_bbox(sct: mss.base.MSSBase) -> dict[str, int]:
    """Return the monitor rect containing the mouse cursor (works seamlessly on dual/triple monitors, incl. negative coords)."""
    pt = wintypes.POINT()
    if ctypes.windll.user32.GetCursorPos(ctypes.byref(pt)):
        cx, cy = int(pt.x), int(pt.y)
        for mon in sct.monitors[1:]:
            if (
                mon["left"] <= cx < mon["left"] + mon["width"]
                and mon["top"] <= cy < mon["top"] + mon["height"]
            ):
                return mon
    return sct.monitors[1] if len(sct.monitors) > 1 else sct.monitors[0]


def _grab_display_image(
    bbox: dict[str, int] | None, monitor_index: int | None
) -> Image.Image:
    """Capture active/target monitor or window cleanly across single & multi-monitor setups (including negative coords)."""
    with mss.MSS() as sct:
        if bbox:
            target_box = bbox
        elif monitor_index == 0:
            target_box = sct.monitors[0]  # Combined all-monitors virtual canvas
        elif monitor_index is not None and 1 <= int(monitor_index) < len(sct.monitors):
            target_box = sct.monitors[int(monitor_index)]
        else:
            target_box = _find_active_monitor_bbox(sct)

        try:
            pil_box = (
                target_box["left"],
                target_box["top"],
                target_box["left"] + target_box["width"],
                target_box["top"] + target_box["height"],
            )
            return ImageGrab.grab(bbox=pil_box, all_screens=True).convert("RGB")
        except Exception:
            raw = sct.grab(target_box)
            return Image.frombytes("RGB", raw.size, raw.bgra, "raw", "BGRX")


def register_vision_tools(
    registry: ToolRegistry, tracker: ExternalWindowTracker | None = None
) -> None:
    """Register `capture_screen` so JARVIS can inspect errors, documents, UI, and specific app windows."""
    win_tracker = tracker or ExternalWindowTracker()

    @registry.register(
        name="capture_screen",
        description=(
            "Capture a screenshot of a specific app window (`target='Notepad'` / `'window:<id>'`, works even when behind other windows), "
            "the active window, or the full display so you can visually read UI, errors, layout, or canvas apps."
        ),
        parameters={
            "type": "object",
            "properties": {
                "mode": {
                    "type": "string",
                    "enum": ["full_screen", "active_window"],
                    "description": "Capture 'full_screen' (monitor where user is working) or 'active_window' (ignored if `target` is given).",
                },
                "monitor_index": {
                    "type": "integer",
                    "description": "Optional monitor override: omit/null = monitor with cursor, 1 = Display 1, 2 = Display 2, 0 = ALL screens stitched.",
                },
                "target": {
                    "type": "string",
                    "description": "Optional specific app or window target (e.g. 'Notepad', 'Chrome', 'front', or 'window:<id>') to capture via PrintWindow.",
                },
            },
        },
        tier=PermissionTier.AUTO_READ,
    )
    def capture_screen(
        mode: str = "full_screen",
        monitor_index: int | None = None,
        target: str = "",
    ) -> ToolResult:
        ensure_per_monitor_dpi_aware()
        win_title = ""
        cap_hwnd = 0
        bbox: dict[str, int] | None = None
        img: Image.Image | None = None

        if target.strip():
            resolved = resolve_target_window_sync(
                target, win_tracker, allow_launch=False
            )
            if resolved:
                cap_hwnd = int(resolved["id"])
                win_title = resolved.get("title") or resolved.get("app") or ""
                cap = capture_window_pixels_sync(cap_hwnd)
                if cap:
                    img, wbounds = cap
                    bbox = {
                        "left": wbounds[0],
                        "top": wbounds[1],
                        "width": wbounds[2],
                        "height": wbounds[3],
                    }

        if img is None:
            try:
                active = gw.getActiveWindow()
                if active:
                    win_title = active.title or ""
                    if (
                        mode == "active_window"
                        and "J.A.R.V.I.S" not in win_title
                        and active.width > 120
                        and active.height > 120
                    ):
                        cap_hwnd = int(getattr(active, "_hWnd", 0) or 0)
                        fb = (
                            get_window_frame_bounds(cap_hwnd)
                            if cap_hwnd
                            else [0, 0, 0, 0]
                        )
                        if fb[2] > 10 and fb[3] > 10:
                            bbox = {
                                "left": fb[0],
                                "top": fb[1],
                                "width": fb[2],
                                "height": fb[3],
                            }
                        else:
                            bbox = {
                                "left": int(active.left),
                                "top": int(active.top),
                                "width": int(active.width),
                                "height": int(active.height),
                            }
            except Exception:
                pass

        try:
            if img is None:
                img = _grab_display_image(bbox, monitor_index)
        except Exception as exc:
            return ToolResult(
                output={
                    "captured": False,
                    "active_window_title": win_title,
                    "error": f"Screen capture unavailable in current session ({exc}).",
                }
            )

        # Downscale gently to max 1600px wide for fast ~250ms Gemini vision upload while keeping crisp text
        max_w = 1600
        if img.width > max_w:
            ratio = max_w / float(img.width)
            img = img.resize((max_w, int(img.height * ratio)), Image.Resampling.LANCZOS)

        if cap_hwnd and bbox:
            record_capture_geometry(
                cap_hwnd,
                img.width,
                img.height,
                [bbox["left"], bbox["top"], bbox["width"], bbox["height"]],
            )

        buf = io.BytesIO()
        img.save(buf, format="PNG", optimize=True)
        png_bytes = buf.getvalue()

        DATA_DIR.mkdir(parents=True, exist_ok=True)
        latest_path = DATA_DIR / "latest_screen.png"
        try:
            latest_path.write_bytes(png_bytes)
        except OSError:
            pass

        meta: dict[str, Any] = {
            "captured": True,
            "mode": "active_window" if bbox else "full_screen",
            "active_window_title": win_title,
            "dimensions": f"{img.width}x{img.height}",
            "saved_preview": str(latest_path),
            **(
                {
                    "window_bounds": [
                        bbox["left"],
                        bbox["top"],
                        bbox["width"],
                        bbox["height"],
                    ]
                }
                if bbox
                else {}
            ),
        }
        return ToolResult(output=meta, image_bytes=png_bytes, image_mime="image/png")
