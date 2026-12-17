"""Focus-Safe Windows Desktop Agent: tracks the last external window behind the HUD for reliable typing & hotkeys."""

from __future__ import annotations

import ctypes
import threading
import time
from ctypes import wintypes
from typing import Any, Callable

import psutil
import pyperclip

from openjarvis.security.desktop_guard import (
    _HANDS_OFF_APPS as HANDS_OFF_APPS,
)
from openjarvis.security.desktop_guard import (
    check_hands_off_exe,
)
from openjarvis.win32_hands.input_guard import (
    JARVIS_INPUT_TAG,
    MAX_DRIVE_TYPE_CHARS,
    resolve_pacing,
)
from openjarvis.win32_hands.permissions import PermissionTier, ToolRegistry


def get_hwnd_process_exe(hwnd: int) -> str:
    """Resolve the process executable name (e.g. 'powershell.exe') owning `hwnd`."""
    if not hwnd:
        return ""
    try:
        pid = wintypes.DWORD(0)
        ctypes.windll.user32.GetWindowThreadProcessId(int(hwnd), ctypes.byref(pid))
        if pid.value:
            return psutil.Process(int(pid.value)).name()
    except Exception:
        pass
    return ""


def check_hands_off_title(window_title: str) -> str | None:
    """Return blocked app label if a window title clearly matches a HANDS_OFF terminal/admin/vault app."""
    low_title = (window_title or "").strip().lower()
    if low_title:
        for exe, label in HANDS_OFF_APPS.items():
            if exe in low_title or label.lower() in low_title:
                return label
    return None


def check_hands_off_hwnd(hwnd: int) -> str | None:
    """Return blocked app label if `hwnd` belongs to a HANDS_OFF terminal, admin, or password manager app."""
    blocked = check_hands_off_exe(get_hwnd_process_exe(hwnd))
    if blocked:
        return blocked
    return check_hands_off_title(_get_hwnd_title(hwnd)) if hwnd else None


_DPI_CONFIGURED = False


def ensure_per_monitor_dpi_aware() -> None:
    """Enable Per-Monitor V2 DPI awareness so Win32, UIA, SendInput, and mss share physical pixel coordinates."""
    global _DPI_CONFIGURED
    if _DPI_CONFIGURED:
        return
    _DPI_CONFIGURED = True
    try:
        user32 = ctypes.windll.user32
        user32.SetProcessDpiAwarenessContext.argtypes = [ctypes.c_void_p]
        user32.SetProcessDpiAwarenessContext.restype = wintypes.BOOL
        if user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4)):
            return
    except Exception:
        pass
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
        return
    except Exception:
        pass
    try:
        ctypes.windll.user32.SetProcessDPIAware()
    except Exception:
        pass


class MOUSEINPUT(ctypes.Structure):
    _fields_ = [
        ("dx", wintypes.LONG),
        ("dy", wintypes.LONG),
        ("mouseData", wintypes.DWORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ctypes.c_size_t),
    ]


class KEYBDINPUT(ctypes.Structure):
    _fields_ = [
        ("wVk", wintypes.WORD),
        ("wScan", wintypes.WORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ctypes.c_size_t),
    ]


class HARDWAREINPUT(ctypes.Structure):
    _fields_ = [
        ("uMsg", wintypes.DWORD),
        ("wParamL", wintypes.WORD),
        ("wParamH", wintypes.WORD),
    ]


class _INPUT_UNION(ctypes.Union):
    _fields_ = [
        ("mi", MOUSEINPUT),
        ("ki", KEYBDINPUT),
        ("hi", HARDWAREINPUT),
    ]


class INPUT(ctypes.Structure):
    _fields_ = [
        ("type", wintypes.DWORD),
        ("union", _INPUT_UNION),
    ]


class _LASTINPUTINFO(ctypes.Structure):
    _fields_ = [
        ("cbSize", wintypes.UINT),
        ("dwTime", wintypes.DWORD),
    ]


_INPUT_MOUSE = 0
_INPUT_KEYBOARD = 1
_KEYEVENTF_EXTENDEDKEY = 0x0001
_KEYEVENTF_KEYUP = 0x0002
_KEYEVENTF_UNICODE = 0x0004
_MOUSEEVENTF_LEFTDOWN = 0x0002
_MOUSEEVENTF_LEFTUP = 0x0004
_MOUSEEVENTF_RIGHTDOWN = 0x0008
_MOUSEEVENTF_RIGHTUP = 0x0010
_MOUSEEVENTF_WHEEL = 0x0800
_MOUSEEVENTF_HWHEEL = 0x1000

_KEY_ALIASES: dict[str, str] = {
    "*": "shift+8",
    "multiply": "shift+8",
    "times": "shift+8",
    "+": "shift+=",
    "plus": "shift+=",
    "add": "shift+=",
    "minus": "-",
    "subtract": "-",
    "divide": "/",
    "slash": "/",
    "equals": "=",
    "equal": "=",
    "period": ".",
    "dot": ".",
    "decimal": ".",
    "comma": ",",
    "%": "shift+5",
    "percent": "shift+5",
    "(": "shift+9",
    ")": "shift+0",
    "!": "shift+1",
    "@": "shift+2",
    "#": "shift+3",
    "$": "shift+4",
    "^": "shift+6",
    "&": "shift+7",
    "_": "shift+-",
    "?": "shift+/",
    ":": "shift+;",
    '"': "shift+'",
    "<": "shift+,",
    ">": "shift+.",
    "{": "shift+[",
    "}": "shift+]",
    "|": "shift+\\",
    "~": "shift+`",
    "page_up": "pageup",
    "pgup": "pageup",
    "page_down": "pagedown",
    "pgdn": "pagedown",
    "arrowleft": "left",
    "arrowright": "right",
    "arrowup": "up",
    "arrowdown": "down",
    "spacebar": "space",
    "back": "backspace",
    "del": "delete",
    "forwarddelete": "delete",
    "ins": "insert",
}

_VK_MAP: dict[str, int] = {
    "ctrl": 0x11,
    "control": 0x11,
    "cmd": 0x11,
    "command": 0x11,
    "shift": 0x10,
    "alt": 0x12,
    "opt": 0x12,
    "option": 0x12,
    "win": 0x5B,
    "windows": 0x5B,
    "super": 0x5B,
    "meta": 0x5B,
    "enter": 0x0D,
    "return": 0x0D,
    "tab": 0x09,
    "esc": 0x1B,
    "escape": 0x1B,
    "space": 0x20,
    "backspace": 0x08,
    "delete": 0x2E,
    "insert": 0x2D,
    "up": 0x26,
    "down": 0x28,
    "left": 0x25,
    "right": 0x27,
    "home": 0x24,
    "end": 0x23,
    "pageup": 0x21,
    "pagedown": 0x22,
    "=": 0xBB,
    "-": 0xBD,
    "/": 0xBF,
    ".": 0xBE,
    ",": 0xBC,
    ";": 0xBA,
    "'": 0xDE,
    "[": 0xDB,
    "]": 0xDD,
    "\\": 0xDC,
    "`": 0xC0,
}
for _ch in "abcdefghijklmnopqrstuvwxyz0123456789":
    _VK_MAP[_ch] = ord(_ch.upper())
for _fn_i in range(1, 25):
    _VK_MAP[f"f{_fn_i}"] = 0x6F + _fn_i


def _get_hwnd_title(hwnd: int) -> str:
    if not hwnd:
        return ""
    user32 = ctypes.windll.user32
    length = user32.GetWindowTextLengthW(hwnd)
    if length <= 0:
        return ""
    buf = ctypes.create_unicode_buffer(length + 1)
    user32.GetWindowTextW(hwnd, buf, length + 1)
    return buf.value.strip()


def _is_jarvis_title(title: str) -> bool:
    low = title.lower()
    return "j.a.r.v.i.s" in low or low == "jarvis"


def _safe_notify_listener(cb: Any, title: str) -> None:
    try:
        cb(title)
    except Exception:
        pass


_ENUM_WINDOWS_CB_TYPE = ctypes.WINFUNCTYPE(
    ctypes.c_bool, ctypes.c_void_p, ctypes.c_void_p
)
_WINDOW_AT_POINT_CONFIGURED = False
_ALWAYS_BLOCKED_VAULTS: frozenset[str] = frozenset(
    {
        "1Password",
        "Bitwarden",
        "KeePass",
        "KeePassXC",
        "Dashlane",
        "NordPass",
        "User Account Control",
        "Windows Security",
        "Registry Editor",
    }
)


class ExternalWindowTracker:
    """Continuously tracks the most recent non-JARVIS foreground HWND so HUD clicks never break typing focus."""

    def __init__(self) -> None:
        self.last_hwnd: int = 0
        self.last_title: str = ""
        self._running = False
        self._thread: threading.Thread | None = None
        self._listeners: list[Any] = []

    def add_change_listener(self, callback: Any) -> None:
        if callback not in self._listeners:
            self._listeners.append(callback)

    def remove_change_listener(self, callback: Any) -> None:
        try:
            self._listeners.remove(callback)
        except ValueError:
            pass

    def start(self) -> None:
        if self._running:
            return
        self._running = True
        self._sample_once()
        self._thread = threading.Thread(
            target=self._poll_loop, daemon=True, name="jarvis-focus-tracker"
        )
        self._thread.start()

    def stop(self) -> None:
        self._running = False

    def _sample_once(self) -> None:
        try:
            user32 = ctypes.windll.user32
            hwnd = int(user32.GetForegroundWindow() or 0)
            if hwnd and user32.IsWindowVisible(hwnd):
                title = _get_hwnd_title(hwnd)
                if title and not _is_jarvis_title(title):
                    changed = title != self.last_title
                    self.last_hwnd = hwnd
                    self.last_title = title
                    if changed and self._listeners:
                        for cb in list(self._listeners):
                            _safe_notify_listener(cb, title)
        except Exception:
            pass

    def _poll_loop(self) -> None:
        while self._running:
            self._sample_once()
            time.sleep(0.25)


def _find_window_by_query(query: str) -> tuple[int, str]:
    needle = query.strip().lower()
    if needle in ("google", "chrome", "browser"):
        needle = "chrome"
    elif needle in ("vscode", "code", "vs code"):
        needle = "visual studio code"

    matched: list[tuple[int, str]] = []
    user32 = ctypes.windll.user32

    @_ENUM_WINDOWS_CB_TYPE
    def _enum_cb(hwnd: int, _lparam: int) -> bool:
        if user32.IsWindowVisible(hwnd):
            title = _get_hwnd_title(hwnd)
            if title and not _is_jarvis_title(title) and needle in title.lower():
                matched.append((int(hwnd), title))
                return False
        return True

    user32.EnumWindows(_enum_cb, 0)
    return matched[0] if matched else (0, "")


def _send_inputs(items: list[INPUT]) -> None:
    if not items:
        return
    arr = (INPUT * len(items))(*items)
    sent = ctypes.windll.user32.SendInput(len(items), arr, ctypes.sizeof(INPUT))
    if isinstance(sent, int) and sent != len(items):
        raise PermissionError(
            f"Windows blocked SendInput ({sent}/{len(items)}); target window may be elevated (UIPI)."
        )


def _make_key_input(vk: int = 0, scan: int = 0, flags: int = 0) -> INPUT:
    return INPUT(
        type=_INPUT_KEYBOARD,
        union=_INPUT_UNION(
            ki=KEYBDINPUT(
                wVk=vk, wScan=scan, dwFlags=flags, time=0, dwExtraInfo=JARVIS_INPUT_TAG
            )
        ),
    )


def _make_mouse_input(flags: int, data: int = 0) -> INPUT:
    return INPUT(
        type=_INPUT_MOUSE,
        union=_INPUT_UNION(
            mi=MOUSEINPUT(
                dx=0,
                dy=0,
                mouseData=data & 0xFFFFFFFF,
                dwFlags=flags,
                time=0,
                dwExtraInfo=JARVIS_INPUT_TAG,
            )
        ),
    )


def _alt_tap_for_foreground() -> None:
    """Atomic Alt down+up so Windows permits SetForegroundWindow when called from a background process."""
    _send_inputs(
        [
            _make_key_input(vk=0x12, flags=0),
            _make_key_input(vk=0x12, flags=_KEYEVENTF_KEYUP),
        ]
    )


def force_focus_hwnd(hwnd: int) -> bool:
    """Reliably restore foreground focus to `hwnd` on Windows 10/11 using AttachThreadInput + atomic Alt tap."""
    if not hwnd:
        return False
    user32 = ctypes.windll.user32
    kernel32 = ctypes.windll.kernel32
    if not user32.IsWindow(hwnd):
        return False
    try:
        if user32.IsIconic(hwnd):
            user32.ShowWindow(hwnd, 9)  # SW_RESTORE
        fg_hwnd = user32.GetForegroundWindow()
        fg_tid = user32.GetWindowThreadProcessId(fg_hwnd, None) if fg_hwnd else 0
        cur_tid = kernel32.GetCurrentThreadId()
        attached = False
        if fg_tid and fg_tid != cur_tid:
            attached = bool(user32.AttachThreadInput(cur_tid, fg_tid, True))
        try:
            user32.BringWindowToTop(hwnd)
            ok = bool(user32.SetForegroundWindow(hwnd))
        finally:
            if attached:
                user32.AttachThreadInput(cur_tid, fg_tid, False)
        if not ok or int(user32.GetForegroundWindow() or 0) != int(hwnd):
            _alt_tap_for_foreground()
            user32.BringWindowToTop(hwnd)
            user32.SetForegroundWindow(hwnd)
        time.sleep(0.08)
        return True
    except Exception:
        return False


def _is_extended_vk(vk: int) -> bool:
    return (0x21 <= vk <= 0x28) or vk in (0x2D, 0x2E, 0x5B, 0x5C)


def parse_key_combo(combo: str) -> list[int]:
    """Parse key combos like 'cmd+a', 'shift+tab', 'return', '+', 'page_down' into ordered VK codes."""
    raw = (combo or "").strip().lower().replace(" ", "")
    if not raw:
        return []
    if raw in _KEY_ALIASES:
        raw = _KEY_ALIASES[raw]
    trailing_plus = raw == "+" or raw.endswith("++")
    parts = [p for p in raw.split("+") if p]
    if trailing_plus:
        parts.extend(["shift", "="])
    expanded: list[str] = []
    for p in parts:
        alias = _KEY_ALIASES.get(p)
        if alias:
            expanded.extend(alias.split("+"))
        else:
            expanded.append(p)
    vks: list[int] = []
    for token in expanded:
        vk = _VK_MAP.get(token)
        if vk is None:
            return []
        if vk not in vks:
            vks.append(vk)
    return vks


def unicode_strokes(ch: str) -> list[tuple[int, bool]]:
    """Return `(utf16_unit, is_keyup)` pairs for KEYEVENTF_UNICODE (handles astral/emoji surrogate pairs)."""
    code = ord(ch)
    if code < 0x10000:
        return [(code, False), (code, True)]
    raw = ch.encode("utf-16-le")
    units = [int.from_bytes(raw[i : i + 2], "little") for i in range(0, len(raw), 2)]
    return [(u, False) for u in units] + [(u, True) for u in units]


_CLIPBOARD_LOCK = threading.Lock()


def _release_held_modifiers_for_clean_chord(*, include_ctrl: bool = False) -> None:
    """Release physical/logical modifiers if still held from a global shortcut (e.g. Right Alt / Ctrl+Shift+R)."""
    user32 = ctypes.windll.user32
    to_release: list[INPUT] = []
    vks: tuple[int, ...] = (0x10, 0xA0, 0xA1, 0x12, 0xA4, 0xA5)
    if include_ctrl:
        vks = (*vks, 0x11, 0xA2, 0xA3)
    try:
        for mod_vk in vks:
            if user32.GetAsyncKeyState(mod_vk) & 0x8000:
                ext = _KEYEVENTF_EXTENDEDKEY if _is_extended_vk(mod_vk) else 0
                to_release.append(
                    _make_key_input(vk=mod_vk, flags=ext | _KEYEVENTF_KEYUP)
                )
    except Exception:
        pass
    if to_release:
        _send_inputs(to_release)


def send_key_chord(chord: str) -> bool:
    """Press and deterministically release a virtual-key chord via SendInput (guaranteed no stuck modifier keys)."""
    vks = parse_key_combo(chord)
    if not vks:
        return False
    if 0x10 not in vks and 0x12 not in vks:
        _release_held_modifiers_for_clean_chord()

    pressed: list[int] = []
    try:
        down_events: list[INPUT] = []
        for vk in vks:
            ext = _KEYEVENTF_EXTENDEDKEY if _is_extended_vk(vk) else 0
            down_events.append(_make_key_input(vk=vk, flags=ext))
            pressed.append(vk)
        _send_inputs(down_events)
        time.sleep(0.028)
    finally:
        up_events: list[INPUT] = []
        for vk in reversed(pressed):
            ext = _KEYEVENTF_EXTENDEDKEY if _is_extended_vk(vk) else 0
            up_events.append(_make_key_input(vk=vk, flags=ext | _KEYEVENTF_KEYUP))
        try:
            _send_inputs(up_events)
        except Exception:
            pass
    return True


def type_text_unicode(
    text: str,
    *,
    char_delay: float = 0.006,
    abort_check: Callable[[], str | None] | None = None,
    expected_hwnd: int | None = None,
    pacing: str | None = None,
    enforce_limit: bool = False,
) -> int:
    """Physically type arbitrary Unicode text via SendInput KEYEVENTF_UNICODE without touching clipboard."""
    if enforce_limit and len(text) > MAX_DRIVE_TYPE_CHARS:
        raise ValueError(
            f"Drive typing batch exceeds {MAX_DRIVE_TYPE_CHARS} characters; split into smaller parts."
        )
    if pacing is not None:
        _, preset_char_delay = resolve_pacing(pacing)
        char_delay = max(0.015, preset_char_delay)
    _release_held_modifiers_for_clean_chord(include_ctrl=True)
    count = 0
    for ch in text:
        if abort_check is not None:
            reason = abort_check()
            if reason:
                raise RuntimeError(reason)
        if expected_hwnd:
            fg = int(ctypes.windll.user32.GetForegroundWindow() or 0)
            if fg != int(expected_hwnd):
                raise RuntimeError("Paused — active window changed while typing.")
        if ch == "\r":
            continue
        if ch == "\n":
            send_key_chord("return")
            count += 1
            time.sleep(max(0.015, char_delay))
            continue
        if ch == "\t":
            send_key_chord("tab")
            count += 1
            time.sleep(max(0.015, char_delay))
            continue
        strokes = unicode_strokes(ch)
        inputs = [
            _make_key_input(
                vk=0,
                scan=unit,
                flags=_KEYEVENTF_UNICODE | (_KEYEVENTF_KEYUP if is_up else 0),
            )
            for unit, is_up in strokes
        ]
        _send_inputs(inputs)
        count += 1
        if char_delay > 0:
            time.sleep(char_delay)
    return count


def smooth_move_cursor(
    x: float,
    y: float,
    duration_s: float = 0.14,
    *,
    abort_check: Callable[[], str | None] | None = None,
    pacing: str | None = None,
    on_step: Callable[[int, int], Any] | None = None,
) -> None:
    """Move the physical cursor smoothly in physical pixels so JARVIS visibly travels to the target."""
    ensure_per_monitor_dpi_aware()
    if pacing is not None:
        duration_s, _ = resolve_pacing(pacing)
    if abort_check is not None:
        reason = abort_check()
        if reason:
            raise RuntimeError(reason)
    user32 = ctypes.windll.user32
    pt = wintypes.POINT()
    tx, ty = int(round(x)), int(round(y))
    if not user32.GetCursorPos(ctypes.byref(pt)) or duration_s <= 0.01:
        if on_step is not None:
            on_step(tx, ty)
        user32.SetCursorPos(tx, ty)
        return
    sx, sy = int(pt.x), int(pt.y)
    dist = ((tx - sx) ** 2 + (ty - sy) ** 2) ** 0.5
    if dist < 4:
        if on_step is not None:
            on_step(tx, ty)
        user32.SetCursorPos(tx, ty)
        return
    steps = max(4, min(18, int(duration_s / 0.012)))
    dt = duration_s / steps
    for i in range(1, steps + 1):
        if abort_check is not None:
            reason = abort_check()
            if reason:
                raise RuntimeError(reason)
        t = i / steps
        ease = 1.0 - (1.0 - t) ** 3
        cx = int(round(sx + (tx - sx) * ease))
        cy = int(round(sy + (ty - sy) * ease))
        if on_step is not None:
            on_step(cx, cy)
        user32.SetCursorPos(cx, cy)
        if i < steps:
            time.sleep(dt)


def physical_click_at(
    x: float,
    y: float,
    *,
    button: str = "left",
    smooth: bool = True,
    abort_check: Callable[[], str | None] | None = None,
    pacing: str | None = None,
    on_step: Callable[[int, int], Any] | None = None,
) -> None:
    """Physically glide to `(x, y)` (screen physical pixels) and perform left/right/double click."""
    smooth_move_cursor(
        x,
        y,
        duration_s=0.14 if smooth else 0.0,
        abort_check=abort_check,
        pacing=pacing if smooth else None,
        on_step=on_step,
    )
    time.sleep(0.035)
    if abort_check is not None:
        reason = abort_check()
        if reason:
            raise RuntimeError(reason)
    btn = (button or "left").strip().lower()
    if btn == "right":
        _send_inputs([_make_mouse_input(_MOUSEEVENTF_RIGHTDOWN)])
        time.sleep(0.035)
        _send_inputs([_make_mouse_input(_MOUSEEVENTF_RIGHTUP)])
        time.sleep(0.035)
        return
    clicks = 2 if btn in ("double", "double_click") else 1
    for idx in range(clicks):
        _send_inputs([_make_mouse_input(_MOUSEEVENTF_LEFTDOWN)])
        time.sleep(0.035)
        _send_inputs([_make_mouse_input(_MOUSEEVENTF_LEFTUP)])
        time.sleep(0.045 if idx + 1 < clicks else 0.035)


def physical_wheel_at(x: float, y: float, *, dy: int = 0, dx: int = 0) -> None:
    """Physically move cursor to `(x, y)` and turn vertical/horizontal mouse wheel (`±120` per notch)."""
    smooth_move_cursor(x, y, duration_s=0.09)
    time.sleep(0.03)
    if dy:
        _send_inputs([_make_mouse_input(_MOUSEEVENTF_WHEEL, int(dy) * 120)])
    if dx:
        _send_inputs([_make_mouse_input(_MOUSEEVENTF_HWHEEL, int(dx) * 120)])


def get_last_input_idle_ms() -> int:
    """Milliseconds elapsed since the user's most recent physical mouse or keyboard event."""
    info = _LASTINPUTINFO()
    info.cbSize = ctypes.sizeof(_LASTINPUTINFO)
    if not ctypes.windll.user32.GetLastInputInfo(ctypes.byref(info)):
        return 999_999
    tick = ctypes.windll.kernel32.GetTickCount()
    return int((tick - info.dwTime) & 0xFFFFFFFF)


def window_at_point_hwnd(x: float, y: float) -> int:
    """Return the root top-level HWND directly beneath screen pixel `(x, y)`."""
    global _WINDOW_AT_POINT_CONFIGURED
    user32 = ctypes.windll.user32
    if not _WINDOW_AT_POINT_CONFIGURED:
        user32.WindowFromPoint.argtypes = [wintypes.POINT]
        user32.WindowFromPoint.restype = wintypes.HWND
        user32.GetAncestor.argtypes = [wintypes.HWND, wintypes.UINT]
        user32.GetAncestor.restype = wintypes.HWND
        _WINDOW_AT_POINT_CONFIGURED = True
    pt = wintypes.POINT(int(round(x)), int(round(y)))
    child = user32.WindowFromPoint(pt)
    if not child:
        return 0
    root = user32.GetAncestor(child, 2)  # GA_ROOT
    return int(root or child or 0)


def safe_copy_selection_sync() -> str:
    """Copy highlighted text from the active window via Ctrl+C without returning stale clipboard contents."""
    with _CLIPBOARD_LOCK:
        seq_fn = getattr(getattr(ctypes, "windll", None), "user32", None)
        get_seq = getattr(seq_fn, "GetClipboardSequenceNumber", None)
        seq_before = int(get_seq()) if get_seq else 0

        _release_held_modifiers_for_clean_chord()
        time.sleep(0.015)
        send_key_chord("ctrl+c")

        if get_seq and seq_before:
            deadline = time.monotonic() + 0.18
            changed = False
            while time.monotonic() < deadline:
                time.sleep(0.015)
                if int(get_seq()) != seq_before:
                    changed = True
                    break
            if not changed:
                return ""
        else:
            time.sleep(0.085)

        try:
            return (pyperclip.paste() or "").strip()
        except Exception:
            return ""


def focus_and_paste_text(
    text: str,
    *,
    tracker: ExternalWindowTracker,
    target_window: str = "",
    target_hwnd: int = 0,
    press_enter: bool = False,
    enforce_hands_off: bool = False,
    prev_clipboard: str | None = None,
) -> dict[str, Any]:
    hwnd, title = (int(target_hwnd or 0), tracker.last_title if target_hwnd else "")
    if target_window.strip():
        hwnd, title = _find_window_by_query(target_window)
    if not hwnd:
        tracker._sample_once()
        hwnd, title = tracker.last_hwnd, tracker.last_title
    if not hwnd:
        return {
            "ok": False,
            "error": f"Could not find target window '{target_window or 'previous window'}'.",
        }

    blocked = check_hands_off_hwnd(hwnd) or check_hands_off_title(title)
    if blocked and (enforce_hands_off or blocked in _ALWAYS_BLOCKED_VAULTS):
        return {
            "ok": False,
            "hands_off_blocked": True,
            "error": f"HANDS_OFF safety guard refuses to type into '{blocked}'.",
        }

    with _CLIPBOARD_LOCK:
        if not force_focus_hwnd(hwnd):
            return {"ok": False, "error": f"Could not focus window '{title}'."}

        if prev_clipboard is not None:
            prev_clip = prev_clipboard
        else:
            try:
                prev_clip = pyperclip.paste()
            except Exception:
                prev_clip = ""

        pyperclip.copy(text)
        time.sleep(0.045)
        send_key_chord("ctrl+v")
        # Give Electron / Chromium / Word 180ms to consume WM_PASTE before restoring previous clipboard
        time.sleep(0.18)
        if press_enter:
            send_key_chord("enter")
            time.sleep(0.04)

        if prev_clip and prev_clip != text:
            try:
                pyperclip.copy(prev_clip)
            except Exception:
                pass

    return {
        "ok": True,
        "window": title,
        "typed_chars": len(text),
        "submitted": press_enter,
    }


def switch_chrome_tab_via_shortcut(
    tab_query: str, tracker: ExternalWindowTracker
) -> dict[str, Any]:
    """Zero-extension fallback: use Chrome's native Ctrl+Shift+A tab search to jump to an open tab."""
    hwnd, title = _find_window_by_query("chrome")
    if not hwnd:
        hwnd, title = tracker.last_hwnd, tracker.last_title
    if not hwnd or not force_focus_hwnd(hwnd):
        return {"ok": False, "error": "Google Chrome is not currently open."}

    with _CLIPBOARD_LOCK:
        try:
            prev_clip = pyperclip.paste()
        except Exception:
            prev_clip = ""
        send_key_chord("ctrl+shift+a")
        time.sleep(0.22)
        pyperclip.copy(tab_query)
        time.sleep(0.03)
        send_key_chord("ctrl+v")
        time.sleep(0.18)
        send_key_chord("enter")
        if prev_clip and prev_clip != tab_query:
            try:
                pyperclip.copy(prev_clip)
            except Exception:
                pass
    return {
        "ok": True,
        "switched_via": "chrome_tab_search_shortcut",
        "query": tab_query,
        "window": title,
    }


def register_desktop_agent_tools(
    registry: ToolRegistry, tracker: ExternalWindowTracker
) -> None:
    """Register focus-safe window typing and keyboard shortcut tools."""

    @registry.register(
        name="desktop_interact",
        description=(
            "Focus-safe keyboard interaction with any open Windows app (VS Code, Chrome, Notepad, Explorer, Word, etc.). "
            "Automatically restores focus to the window behind the JARVIS HUD before typing/pasting text or pressing shortcuts."
        ),
        parameters={
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["type_text", "press_shortcut"],
                    "description": "'type_text' pastes Unicode text cleanly into the focused input; 'press_shortcut' taps a hotkey like 'ctrl+t', 'ctrl+w', 'ctrl+tab', 'enter'.",
                },
                "text_or_shortcut": {
                    "type": "string",
                    "description": "Exact text to type (when action='type_text') or hotkey chord like 'ctrl+w' (when action='press_shortcut').",
                },
                "target_window": {
                    "type": "string",
                    "description": "Optional window name substring (e.g. 'Chrome', 'Code', 'Notepad'). Leave empty to target the user's last active window behind the HUD.",
                },
                "press_enter": {
                    "type": "boolean",
                    "description": "Press Enter after typing text (default false; set true to submit search/chat prompts).",
                },
            },
            "required": ["action", "text_or_shortcut"],
        },
        tier=PermissionTier.AUTO_SAFE,
    )
    def desktop_interact(
        action: str,
        text_or_shortcut: str,
        target_window: str = "",
        press_enter: bool = False,
    ) -> dict[str, Any]:
        if action == "press_shortcut":
            if target_window.strip():
                hwnd, title = _find_window_by_query(target_window)
                if not hwnd:
                    return {
                        "ok": False,
                        "error": f"No open window matching '{target_window}'. Refusing to press shortcut into wrong window.",
                    }
            else:
                hwnd, title = tracker.last_hwnd, tracker.last_title
            if hwnd:
                blocked = check_hands_off_hwnd(hwnd) or check_hands_off_title(title)
                if blocked:
                    return {
                        "ok": False,
                        "hands_off_blocked": True,
                        "error": f"HANDS_OFF safety guard refuses to send shortcuts into '{blocked}'.",
                    }
                force_focus_hwnd(hwnd)
            send_key_chord(text_or_shortcut)
            return {"ok": True, "shortcut": text_or_shortcut, "window": title}

        return focus_and_paste_text(
            text_or_shortcut,
            tracker=tracker,
            target_window=target_window,
            press_enter=press_enter,
            enforce_hands_off=True,
        )
