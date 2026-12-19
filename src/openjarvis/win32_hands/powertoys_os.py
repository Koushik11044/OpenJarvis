"""PowerToys + Raycast Native OS Pack: <60ms Offline WinRT OCR, Keep-Awake ('Caffeine'), Window Tiling & Port Guard."""

from __future__ import annotations

import asyncio
import ctypes
import io
import logging
import queue
import socket
import subprocess
import threading
import winreg
from ctypes import wintypes
from pathlib import Path
from typing import Any

import mss
import psutil
from PIL import Image

from openjarvis.win32_hands.app_hands import (
    extract_ocr_lines_with_words,
    get_window_frame_bounds,
    match_ocr_words_in_lines,
)
from openjarvis.win32_hands.config import JarvisConfig
from openjarvis.win32_hands.desktop_agent import (
    ExternalWindowTracker,
    _find_window_by_query,
    ensure_per_monitor_dpi_aware,
    force_focus_hwnd,
    send_key_chord,
)
from openjarvis.win32_hands.permissions import PermissionTier, ToolRegistry

logger = logging.getLogger("jarvis.powertoys_os")

_ES_CONTINUOUS = 0x80000000
_ES_SYSTEM_REQUIRED = 0x00000001
_ES_DISPLAY_REQUIRED = 0x00000002


async def run_winrt_ocr_on_png_bytes(png_bytes: bytes) -> dict[str, Any]:
    """Run built-in Windows 10/11 `Windows.Media.Ocr` in memory (<60ms, 0 cloud tokens, 100% offline)."""
    from winsdk.windows.globalization import Language
    from winsdk.windows.graphics.imaging import BitmapDecoder
    from winsdk.windows.media.ocr import OcrEngine
    from winsdk.windows.storage.streams import DataWriter, InMemoryRandomAccessStream

    stream = InMemoryRandomAccessStream()
    writer = DataWriter(stream)
    writer.write_bytes(png_bytes)
    await writer.store_async()
    await writer.flush_async()
    writer.detach_stream()
    stream.seek(0)

    decoder = await BitmapDecoder.create_async(stream)
    bitmap = await decoder.get_software_bitmap_async()

    engine = OcrEngine.try_create_from_user_profile_languages()
    if engine is None:
        engine = OcrEngine.try_create_from_language(Language("en-US"))
    if engine is None:
        return {"ok": False, "error": "No Windows OCR language pack installed."}

    ocr_result = await engine.recognize_async(bitmap)
    lines = [line.text for line in ocr_result.lines if line.text]
    full_text = "\n".join(lines).strip()
    return {
        "ok": True,
        "engine": "Windows.Media.Ocr (100% Offline)",
        "line_count": len(lines),
        "text": full_text[:16000],
    }


def _capture_png_for_ocr(
    source: str, path: str, tracker: ExternalWindowTracker
) -> tuple[bytes, int, int]:
    ensure_per_monitor_dpi_aware()
    if source == "image_path" and path.strip():
        target = Path(path.strip()).expanduser().resolve()
        with Image.open(target) as im:
            buf = io.BytesIO()
            im.convert("RGBA").save(buf, format="PNG")
            return buf.getvalue(), 0, 0

    with mss.MSS() as sct:
        if source == "active_window":
            tracker._sample_once()
            hwnd = tracker.last_hwnd
            if hwnd:
                wx, wy, ww, wh = get_window_frame_bounds(hwnd)
                if ww > 20 and wh > 20:
                    raw = sct.grab({"left": wx, "top": wy, "width": ww, "height": wh})
                    img = Image.frombytes("RGB", raw.size, raw.bgra, "raw", "BGRX")
                    buf = io.BytesIO()
                    img.save(buf, format="PNG")
                    return buf.getvalue(), wx, wy

        pt = wintypes.POINT()
        mon = sct.monitors[1] if len(sct.monitors) > 1 else sct.monitors[0]
        if ctypes.windll.user32.GetCursorPos(ctypes.byref(pt)):
            cx, cy = int(pt.x), int(pt.y)
            for cand in sct.monitors[1:]:
                if (
                    cand["left"] <= cx < cand["left"] + cand["width"]
                    and cand["top"] <= cy < cand["top"] + cand["height"]
                ):
                    mon = cand
                    break
        raw = sct.grab(mon)
        img = Image.frombytes("RGB", raw.size, raw.bgra, "raw", "BGRX")
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return buf.getvalue(), int(mon["left"]), int(mon["top"])


_KEEP_AWAKE_QUEUE: queue.Queue[tuple[bool, threading.Event, list[bool]]] | None = None
_KEEP_AWAKE_LOCK = threading.Lock()


def _keep_awake_worker(
    work_q: queue.Queue[tuple[bool, threading.Event, list[bool]]],
) -> None:
    while True:
        enabled, done_ev, out_box = work_q.get()
        try:
            flags = (
                (_ES_CONTINUOUS | _ES_SYSTEM_REQUIRED | _ES_DISPLAY_REQUIRED)
                if enabled
                else _ES_CONTINUOUS
            )
            res = ctypes.windll.kernel32.SetThreadExecutionState(ctypes.c_uint(flags))
            out_box.append(bool(res))
        except Exception:
            out_box.append(False)
        finally:
            done_ev.set()


def set_keep_awake_state(enabled: bool) -> bool:
    """Prevent or restore Windows sleep & display idle timeout via a single sticky Win32 thread."""
    global _KEEP_AWAKE_QUEUE
    with _KEEP_AWAKE_LOCK:
        if _KEEP_AWAKE_QUEUE is None:
            _KEEP_AWAKE_QUEUE = queue.Queue()
            threading.Thread(
                target=_keep_awake_worker,
                args=(_KEEP_AWAKE_QUEUE,),
                daemon=True,
                name="jarvis-keep-awake",
            ).start()
        work_q = _KEEP_AWAKE_QUEUE
    done_ev = threading.Event()
    out_box: list[bool] = []
    work_q.put((bool(enabled), done_ev, out_box))
    done_ev.wait(timeout=3.0)
    return bool(out_box[0]) if out_box else False


class _MONITORINFO(ctypes.Structure):
    _fields_ = [
        ("cbSize", wintypes.DWORD),
        ("rcMonitor", wintypes.RECT),
        ("rcWork", wintypes.RECT),
        ("dwFlags", wintypes.DWORD),
    ]


def _get_work_area_for_hwnd(hwnd: int = 0) -> tuple[int, int, int, int]:
    """Return the work area `(x, y, w, h)` of the specific monitor containing `hwnd` (dual-screen safe!)."""
    user32 = ctypes.windll.user32
    user32.MonitorFromWindow.argtypes = [wintypes.HWND, wintypes.DWORD]
    user32.MonitorFromWindow.restype = wintypes.HMONITOR
    user32.GetMonitorInfoW.argtypes = [wintypes.HMONITOR, ctypes.POINTER(_MONITORINFO)]
    user32.GetMonitorInfoW.restype = wintypes.BOOL
    if hwnd:
        hmon = user32.MonitorFromWindow(
            wintypes.HWND(int(hwnd)), 2
        )  # MONITOR_DEFAULTTONEAREST
        if hmon:
            mi = _MONITORINFO()
            mi.cbSize = ctypes.sizeof(_MONITORINFO)
            if user32.GetMonitorInfoW(hmon, ctypes.byref(mi)):
                r = mi.rcWork
                return r.left, r.top, r.right - r.left, r.bottom - r.top
    rect = wintypes.RECT()
    user32.SystemParametersInfoW(0x0030, 0, ctypes.byref(rect), 0)
    return rect.left, rect.top, rect.right - rect.left, rect.bottom - rect.top


def _tile_hwnd(hwnd: int, x: int, y: int, w: int, h: int) -> None:
    user32 = ctypes.windll.user32
    user32.ShowWindow(hwnd, 9)  # SW_RESTORE (unmaximize before SetWindowPos)
    user32.SetWindowPos(hwnd, 0, int(x), int(y), int(w), int(h), 0x0040)


def find_processes_on_port(port: int) -> list[dict[str, Any]]:
    target_port = int(port)
    seen_pids: set[int] = set()
    matches: list[dict[str, Any]] = []
    for conn in psutil.net_connections(kind="inet"):
        if (
            conn.laddr
            and conn.laddr.port == target_port
            and conn.pid
            and conn.pid not in seen_pids
        ):
            seen_pids.add(conn.pid)
            try:
                p = psutil.Process(conn.pid)
                matches.append(
                    {
                        "pid": conn.pid,
                        "name": p.name(),
                        "status": conn.status,
                        "cmdline": " ".join(p.cmdline()[:4]),
                    }
                )
            except Exception:
                matches.append(
                    {"pid": conn.pid, "name": "unknown", "status": conn.status}
                )
    return matches


def register_powertoys_os_tools(
    registry: ToolRegistry,
    config: JarvisConfig,
    tracker: ExternalWindowTracker,
) -> None:
    """Register Offline WinRT OCR, Keep-Awake ('Caffeine'), Window Snap/Virtual Desktops, Port Guard & Theme tools."""

    @registry.register(
        name="offline_screen_ocr",
        description=(
            "Extract text from the active window, full screen, or a local image file in <60ms using Windows' native "
            "offline OCR engine (0 cloud tokens, works 100% without internet). Optionally pass `find_text` to get exact "
            "word bounding boxes `[x, y, w, h]` on screen."
        ),
        parameters={
            "type": "object",
            "properties": {
                "source": {
                    "type": "string",
                    "enum": ["active_window", "full_screen", "image_path"],
                    "description": "Where to capture text from (default 'active_window').",
                },
                "path": {
                    "type": "string",
                    "description": "Local image path when source='image_path'.",
                },
                "find_text": {
                    "type": "string",
                    "description": "Optional word or phrase to locate with screen bounding boxes `[x, y, width, height]`.",
                },
            },
        },
        tier=PermissionTier.AUTO_READ,
    )
    async def offline_screen_ocr(
        source: str = "active_window", path: str = "", find_text: str = ""
    ) -> dict[str, Any]:
        png_bytes, off_x, off_y = await asyncio.to_thread(
            _capture_png_for_ocr, source, path, tracker
        )
        out = await run_winrt_ocr_on_png_bytes(png_bytes)
        if find_text.strip() and out.get("ok"):
            with Image.open(io.BytesIO(png_bytes)) as im:
                lines = await extract_ocr_lines_with_words(im)
            out["matches"] = match_ocr_words_in_lines(
                lines, find_text, find_all=True, offset_x=off_x, offset_y=off_y
            )
        return out

    @registry.register(
        name="toggle_keep_awake",
        description=(
            "Toggle 'Caffeine' Keep-Awake mode so the Windows laptop never sleeps or dims the screen "
            "during long downloads, builds, lectures, or presentations."
        ),
        parameters={
            "type": "object",
            "properties": {
                "enabled": {
                    "type": "boolean",
                    "description": "True to keep PC awake; False to restore normal sleep.",
                },
                "duration_minutes": {
                    "type": "integer",
                    "description": "Optional auto-shutoff minutes (0 = stay awake until turned off).",
                },
            },
            "required": ["enabled"],
        },
        tier=PermissionTier.AUTO_SAFE,
    )
    async def toggle_keep_awake(
        enabled: bool, duration_minutes: int = 0
    ) -> dict[str, Any]:
        ok = await asyncio.to_thread(set_keep_awake_state, bool(enabled))
        config.runtime.keep_awake_enabled = bool(enabled) and ok
        if enabled and duration_minutes > 0:

            async def _auto_off() -> None:
                await asyncio.sleep(max(1, int(duration_minutes)) * 60)
                await asyncio.to_thread(set_keep_awake_state, False)
                config.runtime.keep_awake_enabled = False

            asyncio.create_task(_auto_off())
        return {
            "ok": ok,
            "keep_awake_enabled": config.runtime.keep_awake_enabled,
            "auto_off_minutes": duration_minutes if enabled else 0,
        }

    @registry.register(
        name="arrange_windows_and_desktops",
        description=(
            "Snap/tile windows (left half, right half, side-by-side split, maximize) or manage Windows Virtual Desktops "
            "(create new desktop, switch next/previous virtual desktop) with 0 mouse movement."
        ),
        parameters={
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": [
                        "snap_left",
                        "snap_right",
                        "side_by_side",
                        "maximize",
                        "move_to_other_screen",
                        "new_virtual_desktop",
                        "next_desktop",
                        "prev_desktop",
                    ],
                },
                "window_a": {
                    "type": "string",
                    "description": "Primary window name (e.g. 'Chrome', 'Code').",
                },
                "window_b": {
                    "type": "string",
                    "description": "Right-side window name when action='side_by_side'.",
                },
            },
            "required": ["action"],
        },
        tier=PermissionTier.AUTO_SAFE,
    )
    def arrange_windows_and_desktops(
        action: str, window_a: str = "", window_b: str = ""
    ) -> dict[str, Any]:
        if action == "new_virtual_desktop":
            send_key_chord("ctrl+win+d")
            return {"ok": True, "action": "created_new_virtual_desktop"}
        if action == "next_desktop":
            send_key_chord("ctrl+win+right")
            return {"ok": True, "action": "switched_next_virtual_desktop"}
        if action == "prev_desktop":
            send_key_chord("ctrl+win+left")
            return {"ok": True, "action": "switched_prev_virtual_desktop"}

        hwnd_a, title_a = (
            _find_window_by_query(window_a)
            if window_a.strip()
            else (tracker.last_hwnd, tracker.last_title)
        )
        if not hwnd_a:
            return {
                "ok": False,
                "error": f"Could not find window '{window_a or 'active'}'.",
            }

        if action == "move_to_other_screen":
            force_focus_hwnd(hwnd_a)
            send_key_chord("win+shift+right")
            return {"ok": True, "action": "moved_to_other_monitor", "window": title_a}

        wx, wy, ww, wh = _get_work_area_for_hwnd(hwnd_a)

        if action == "maximize":
            ctypes.windll.user32.ShowWindow(hwnd_a, 3)  # SW_MAXIMIZE
            force_focus_hwnd(hwnd_a)
            return {"ok": True, "action": "maximized", "window": title_a}
        if action == "snap_left":
            _tile_hwnd(hwnd_a, wx, wy, ww // 2, wh)
            return {"ok": True, "action": "snapped_left", "window": title_a}
        if action == "snap_right":
            _tile_hwnd(hwnd_a, wx + ww // 2, wy, ww - ww // 2, wh)
            return {"ok": True, "action": "snapped_right", "window": title_a}

        # side_by_side
        hwnd_b, title_b = (
            _find_window_by_query(window_b) if window_b.strip() else (0, "")
        )
        _tile_hwnd(hwnd_a, wx, wy, ww // 2, wh)
        if hwnd_b:
            _tile_hwnd(hwnd_b, wx + ww // 2, wy, ww - ww // 2, wh)
        return {"ok": True, "left": title_a, "right": title_b or "(unchanged)"}

    @registry.register(
        name="inspect_dev_port",
        description="Inspect which local process/PID is listening on or using a TCP port (e.g. port 3000, 5173, 8000).",
        parameters={
            "type": "object",
            "properties": {
                "port": {"type": "integer", "description": "TCP port number."}
            },
            "required": ["port"],
        },
        tier=PermissionTier.AUTO_READ,
    )
    def inspect_dev_port(port: int) -> dict[str, Any]:
        procs = find_processes_on_port(port)
        return {"port": int(port), "in_use": len(procs) > 0, "processes": procs}

    @registry.register(
        name="kill_dev_port",
        description="Terminate the process bound to a local TCP dev port (e.g. 3000 or 8080). Requires user confirmation.",
        parameters={
            "type": "object",
            "properties": {
                "port": {"type": "integer", "description": "TCP port to free."}
            },
            "required": ["port"],
        },
        tier=PermissionTier.CONFIRM,
        summary_fn=lambda a: (
            f"Terminate process(es) listening on localhost TCP port {a.get('port')}"
        ),
    )
    def kill_dev_port(port: int) -> dict[str, Any]:
        procs = find_processes_on_port(port)
        if not procs:
            return {
                "ok": True,
                "port": port,
                "killed": [],
                "note": "Port was already free.",
            }
        killed: list[dict[str, Any]] = []
        for item in procs:
            try:
                psutil.Process(item["pid"]).terminate()
                killed.append(item)
            except Exception as exc:
                item["error"] = str(exc)
        return {"ok": True, "port": port, "killed": killed}

    @registry.register(
        name="windows_theme_and_network",
        description="Switch Windows 10/11 between Dark Mode and Light Mode, or inspect Wi-Fi SSID & local IP network info.",
        parameters={
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["dark_mode", "light_mode", "network_info"],
                }
            },
            "required": ["action"],
        },
        tier=PermissionTier.AUTO_SAFE,
    )
    def windows_theme_and_network(action: str) -> dict[str, Any]:
        if action in ("dark_mode", "light_mode"):
            light_val = 1 if action == "light_mode" else 0
            key_path = r"Software\Microsoft\Windows\CurrentVersion\Themes\Personalize"
            with winreg.OpenKey(
                winreg.HKEY_CURRENT_USER, key_path, 0, winreg.KEY_SET_VALUE
            ) as key:
                winreg.SetValueEx(
                    key, "AppsUseLightTheme", 0, winreg.REG_DWORD, light_val
                )
                winreg.SetValueEx(
                    key, "SystemUsesLightTheme", 0, winreg.REG_DWORD, light_val
                )
            return {"ok": True, "windows_theme": action}

        # network_info
        local_ip = "127.0.0.1"
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
                s.connect(("8.8.8.8", 80))
                local_ip = s.getsockname()[0]
        except Exception:
            pass

        wifi_ssid = ""
        try:
            proc = subprocess.run(  # noqa: S603
                ["netsh", "wlan", "show", "interfaces"],
                capture_output=True,
                text=True,
                timeout=4.0,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000),
            )
            for line in (proc.stdout or "").splitlines():
                if "SSID" in line and "BSSID" not in line and ":" in line:
                    wifi_ssid = line.split(":", 1)[1].strip()
                    break
        except Exception:
            pass

        return {
            "ok": True,
            "local_ip": local_ip,
            "wifi_ssid": wifi_ssid or "Ethernet/Offline",
        }
