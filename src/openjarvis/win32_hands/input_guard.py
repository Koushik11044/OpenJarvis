"""Direct Freefall takeover/killswitch adapter and Opensky 240x108 pixel-patch click verification."""

from __future__ import annotations

import base64
import ctypes
import io
import math
import threading
import time
from ctypes import wintypes
from typing import Any, Callable

from freefall._win32 import OUR_TAG
from freefall.act.interrupt import ESC_KEYCODE, UserInputMonitor
from freefall.safety.killswitch import KillSwitch

JARVIS_INPUT_TAG: int = int(OUR_TAG)
MAX_DRIVE_TYPE_CHARS: int = 1000

# (smooth_move_duration_s, char_delay_s) — >=15ms char delay avoids Win11 Notepad VK_PACKET repeat bug
CURSOR_PACING_PRESETS: dict[str, tuple[float, float]] = {
    "deliberate": (0.36, 0.024),
    "balanced": (0.16, 0.015),
    "fast": (0.05, 0.015),
}


def resolve_pacing(preset: str | None) -> tuple[float, float]:
    key = (preset or "balanced").strip().lower()
    return CURSOR_PACING_PRESETS.get(key, CURSOR_PACING_PRESETS["balanced"])


def _current_cursor_xy() -> tuple[int, int] | None:
    try:
        pt = wintypes.POINT()
        if ctypes.windll.user32.GetCursorPos(ctypes.byref(pt)):
            return int(pt.x), int(pt.y)
    except Exception:
        pass
    return None


class ScopedFreefallGuard:
    """Attach Freefall's listen-only LL hooks strictly while an autonomous action runs."""

    def __init__(
        self,
        *,
        window_s: float = 1.0,
        mouse_tolerance_px: int = 10,
        enable_hooks: bool = True,
        on_takeover: Callable[[str], Any] | None = None,
        on_kill: Callable[[str], Any] | None = None,
    ) -> None:
        self.killswitch = KillSwitch(window_s=window_s)
        self.mouse_tolerance_px = max(2, int(mouse_tolerance_px))
        self.enable_hooks = bool(enable_hooks)
        self._on_takeover = on_takeover
        self._on_kill = on_kill
        self.took_over = threading.Event()
        self.reason: str | None = None
        self._anchor: tuple[int, int] | None = _current_cursor_xy()
        self._last_agent_xy: tuple[int, int] | None = None
        self._last_agent_ts: float = 0.0
        self.monitor = UserInputMonitor(
            self.killswitch,
            on_user_input=self._handle_user_input,
            on_kill=self._handle_kill,
        )

    def note_agent_move(self, x: int, y: int) -> None:
        """Record an expected cursor coordinate placed by J.A.R.V.I.S. (SetCursorPos carries no dwExtraInfo)."""
        pt = (int(x), int(y))
        self._last_agent_xy = pt
        self._anchor = pt
        self._last_agent_ts = time.monotonic()

    def _handle_kill(self) -> None:
        self.reason = self.killswitch.reason or "Esc pressed twice"
        self.took_over.set()
        if self._on_kill is not None:
            try:
                self._on_kill(self.reason)
            except Exception:
                pass

    def _handle_user_input(self, kind: str, _keycode: int | None, _at: float) -> None:
        if self.killswitch.stopped or self.took_over.is_set():
            return
        if kind == "mouse_move":
            cur = _current_cursor_xy()
            if cur is not None:
                if (
                    self._last_agent_xy is not None
                    and (time.monotonic() - self._last_agent_ts) < 0.12
                    and math.hypot(
                        cur[0] - self._last_agent_xy[0],
                        cur[1] - self._last_agent_xy[1],
                    )
                    <= self.mouse_tolerance_px
                ):
                    return
                if self._anchor is None:
                    self._anchor = cur
                    return
                if (
                    math.hypot(cur[0] - self._anchor[0], cur[1] - self._anchor[1])
                    <= self.mouse_tolerance_px
                ):
                    return
        self.reason = "Paused — you took control"
        self.took_over.set()
        if self._on_takeover is not None:
            try:
                self._on_takeover(self.reason)
            except Exception:
                pass

    def handle(
        self,
        kind: str,
        keycode: int | None,
        tagged: bool,
        now: float | None = None,
    ) -> None:
        """Feed an event (real hook event or synthetic test event)."""
        self.monitor.handle(kind, keycode, tagged, now=now)

    def check_abort(self) -> str | None:
        if self.killswitch.stopped:
            return self.killswitch.reason or "Esc pressed twice"
        if self.took_over.is_set():
            return self.reason or "Paused — you took control"
        return None

    def trigger_abort(self, reason: str = "Action stopped") -> None:
        self.reason = reason
        self.took_over.set()

    def __enter__(self) -> ScopedFreefallGuard:
        if self.enable_hooks:
            self.monitor.start()
        return self

    def __exit__(self, *_exc: object) -> None:
        if self.enable_hooks:
            try:
                self.monitor.stop()
            except Exception:
                pass


class PixelPatchGuard:
    """240x108 target-crop capture and TOCTOU / unchanged-screen pixel verification."""

    @staticmethod
    def capture_patch_png_and_rgb(
        x: int,
        y: int,
        width: int = 240,
        height: int = 108,
    ) -> tuple[bytes, bytes, tuple[int, int], tuple[int, int]]:
        import mss
        from PIL import Image

        with mss.MSS() as sct:
            monitors = list(sct.monitors[1:] or sct.monitors[:1])
            mon = monitors[0]
            for m in monitors:
                if (
                    m["left"] <= x < m["left"] + m["width"]
                    and m["top"] <= y < m["top"] + m["height"]
                ):
                    mon = m
                    break
            aw = max(16, min(int(width), int(mon["width"])))
            ah = max(16, min(int(height), int(mon["height"])))
            left = max(
                int(mon["left"]),
                min(int(mon["left"] + mon["width"] - aw), int(round(x - aw / 2))),
            )
            top = max(
                int(mon["top"]),
                min(int(mon["top"] + mon["height"] - ah), int(round(y - ah / 2))),
            )
            raw = sct.grab({"left": left, "top": top, "width": aw, "height": ah})
            img = Image.frombytes("RGB", raw.size, raw.bgra, "raw", "BGRX")

        mx = max(0, min(aw - 1, int(round(x)) - left))
        my = max(0, min(ah - 1, int(round(y)) - top))
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return img.tobytes(), buf.getvalue(), (aw, ah), (mx, my)

    @staticmethod
    def patch_matches(
        before_rgb: bytes,
        after_rgb: bytes,
        *,
        channel_tol: int = 84,
        max_diff_ratio: float = 0.003,
    ) -> bool:
        if not before_rgb or not after_rgb or len(before_rgb) != len(after_rgb):
            return False
        if before_rgb == after_rgb:
            return True
        pixel_count = len(before_rgb) // 3
        limit = min(320, max(1, math.ceil(pixel_count * max_diff_ratio)))
        different = 0
        mv_a = memoryview(before_rgb)
        mv_b = memoryview(after_rgb)
        for i in range(0, len(before_rgb) - 2, 3):
            diff = (
                abs(mv_a[i] - mv_b[i])
                + abs(mv_a[i + 1] - mv_b[i + 1])
                + abs(mv_a[i + 2] - mv_b[i + 2])
            )
            if diff > channel_tol:
                different += 1
                if different > limit:
                    return False
        return True

    @classmethod
    def capture_preview_b64(
        cls,
        x: int,
        y: int,
        width: int = 240,
        height: int = 108,
    ) -> tuple[str, dict[str, int], bytes]:
        rgb, png, (aw, ah), (mx, my) = cls.capture_patch_png_and_rgb(
            x, y, width=width, height=height
        )
        return (
            base64.b64encode(png).decode("ascii"),
            {"x": mx, "y": my, "w": aw, "h": ah},
            rgb,
        )


__all__ = [
    "CURSOR_PACING_PRESETS",
    "ESC_KEYCODE",
    "JARVIS_INPUT_TAG",
    "MAX_DRIVE_TYPE_CHARS",
    "PixelPatchGuard",
    "ScopedFreefallGuard",
    "resolve_pacing",
]
