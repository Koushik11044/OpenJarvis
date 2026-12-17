"""Physical Zero-Keyboard Windows App Operator ('hands' Engine): cached UIA, WinRT OCR targeting, & SendInput."""

from __future__ import annotations

import asyncio
import ctypes
import io
import logging
import os
import re
import shutil
import subprocess
import time
from ctypes import wintypes
from pathlib import Path
from typing import Any, Callable

import mss
import psutil
from PIL import Image

from openjarvis.win32_hands.bus import EventBus
from openjarvis.win32_hands.desktop_agent import (
    ExternalWindowTracker,
    _get_hwnd_title,
    _is_jarvis_title,
    check_hands_off_hwnd,
    ensure_per_monitor_dpi_aware,
    force_focus_hwnd,
    get_hwnd_process_exe,
    physical_click_at,
    physical_wheel_at,
    send_key_chord,
    type_text_unicode,
    window_at_point_hwnd,
)
from openjarvis.win32_hands.permissions import (
    PermissionGate,
    PermissionTier,
    ToolDef,
    ToolRegistry,
)

logger = logging.getLogger("jarvis.app_hands")

# ControlType IDs from UIAutomationClient
CT_BUTTON = 50000
CT_CHECKBOX = 50002
CT_COMBOBOX = 50003
CT_EDIT = 50004
CT_HYPERLINK = 50005
CT_IMAGE = 50006
CT_LISTITEM = 50007
CT_LIST = 50008
CT_MENU = 50009
CT_MENUBAR = 50010
CT_MENUITEM = 50011
CT_RADIO = 50013
CT_SLIDER = 50015
CT_SPINNER = 50016
CT_TABITEM = 50019
CT_TEXT = 50020
CT_TREE = 50023
CT_TREEITEM = 50024
CT_CUSTOM = 50025
CT_GROUP = 50026
CT_DATAITEM = 50029
CT_DOCUMENT = 50030
CT_SPLITBUTTON = 50031
CT_WINDOW = 50032
CT_PANE = 50033
CT_TABLE = 50036

_CONTENT_CTS = {
    CT_HYPERLINK,
    CT_TEXT,
    CT_GROUP,
    CT_BUTTON,
    CT_EDIT,
    CT_IMAGE,
    CT_LIST,
    CT_CUSTOM,
    CT_TABLE,
    CT_COMBOBOX,
    CT_CHECKBOX,
}
_FIELD_CTS = {CT_EDIT, CT_COMBOBOX, CT_DOCUMENT}
_DROP_CTS = {CT_COMBOBOX, CT_SPLITBUTTON, CT_EDIT, CT_BUTTON}

_SHELL_CLASSES = {
    "Progman",
    "WorkerW",
    "Shell_TrayWnd",
    "Shell_SecondaryTrayWnd",
    "NotifyIconOverflowWindow",
    "Windows.UI.Core.CoreWindow",
    "XamlExplorerHostIslandWindow",
}
_BROWSER_EXES = {
    "chrome",
    "msedge",
    "brave",
    "firefox",
    "opera",
    "vivaldi",
    "chromium",
    "arc",
    "zen",
    "librewolf",
    "waterfox",
    "floorp",
    "thorium",
}

_RISKY_CLICK_RE = re.compile(
    r"(?:^|[^a-zA-Z0-9_])("
    r"delete|remove|erase|destroy|wipe|reset|deactivate|close\s+(?:my\s+|your\s+)?account|"
    r"cancel\s+(?:my\s+|your\s+|the\s+)?(?:subscription|plan|membership|account|order)|"
    r"unsubscribe|pay|purchase|buy|place\s+(?:the\s+|your\s+)?order|checkout|check\s+out|"
    r"confirm\s+(?:payment|order|purchase|transfer)|send|transfer|withdraw|uninstall|"
    r"empty\s+trash|discard|sign\s+out|log\s+out|logout|format|revoke|publish"
    r")(?![a-zA-Z0-9_])",
    re.I,
)

_JOINERS = {".", "/", ":", "@", "\\"}


def fold_text(s: str) -> str:
    """Normalize UI labels/text for resilient matching (handles Unicode ellipsis and colons)."""
    cleaned = (
        (s or "").lower().replace("\u2026", "...").replace("*", "").replace(":", "")
    )
    return " ".join(cleaned.split())


def is_risky_action_label(label: str) -> bool:
    """Return True if clicking/choosing `label` could delete data, spend money, send messages, or sign out."""
    return bool(_RISKY_CLICK_RE.search(label or ""))


def match_score(low_text: str, low_query: str) -> int:
    """Rank text match quality: 0=exact, 1=whole word/phrase, 2=partial substring inside word."""
    if low_text == low_query:
        return 0
    if not low_query or len(low_query) > len(low_text):
        return 2
    n = len(low_query)
    start = 0
    while True:
        idx = low_text.find(low_query, start)
        if idx < 0:
            return 2
        prev_ch = low_text[idx - 1] if idx > 0 else ""
        next_idx = idx + n
        next_ch = low_text[next_idx] if next_idx < len(low_text) else ""
        before_ok = idx == 0 or not (
            prev_ch.isalnum() or prev_ch == "_" or prev_ch in _JOINERS
        )
        after_ok = next_idx == len(low_text) or (
            not (next_ch.isalnum() or next_ch == "_")
            and not (
                next_ch in _JOINERS
                and next_idx + 1 < len(low_text)
                and low_text[next_idx + 1].isalnum()
            )
        )
        if before_ok and after_ok:
            return 1
        start = idx + 1


def evaluate_type_verdict(before: str | None, now: str | None, typed_text: str) -> str:
    """Check whether typed characters took in an editable field: 'took', 'dropped', or 'unconfirmed'."""
    if not now:
        return "unconfirmed"
    prev = before or ""
    want = fold_text(typed_text)[:40]
    if now == prev and want and want not in fold_text(now):
        return "dropped"
    return "took"


_LAST_CAPTURE_GEOM: dict[int, tuple[int, int, list[int], float]] = {}


def record_capture_geometry(
    hwnd: int, cap_w: int, cap_h: int, src_bounds: list[int] | None
) -> None:
    """Remember screenshot->window scale so `click_at` maps downscaled image pixels back accurately."""
    if cap_w > 0 and cap_h > 0 and src_bounds and len(src_bounds) == 4:
        _LAST_CAPTURE_GEOM[int(hwnd or 0)] = (
            int(cap_w),
            int(cap_h),
            list(src_bounds),
            time.monotonic(),
        )


def resolve_click_coordinates(
    rx: float,
    ry: float,
    win_bounds: list[int],
    hwnd: int,
    *,
    is_global: bool = False,
) -> tuple[float, float]:
    """Convert window-relative (possibly downscaled-screenshot) or global coords into physical screen pixels."""
    if is_global:
        return float(rx), float(ry)
    rec = _LAST_CAPTURE_GEOM.get(int(hwnd))
    if rec and (time.monotonic() - rec[3]) <= 180.0:
        cap_w, cap_h, src_b, _ts = rec
        # Only upscale when capture was genuinely downscaled vs the target window and point lies inside image frame
        if (
            cap_w > 0
            and cap_h > 0
            and src_b[2] > cap_w
            and abs(src_b[2] - int(win_bounds[2])) <= 12
            and 0.0 <= float(rx) <= cap_w + 4
            and 0.0 <= float(ry) <= cap_h + 4
        ):
            rx = float(rx) * (float(win_bounds[2]) / float(cap_w))
            ry = float(ry) * (float(win_bounds[3]) / float(cap_h))
    return float(win_bounds[0]) + float(rx), float(win_bounds[1]) + float(ry)


def normalize_app_step(step: dict[str, Any]) -> dict[str, Any]:
    """Normalize frequent LLM parameter aliases so small schema slips don't abort a multi-step sequence."""
    s = dict(step)
    what = str(s.get("do") or "").strip().lower()
    if what == "click_text" and not s.get("text") and s.get("click_text"):
        s["text"] = s["click_text"]
    if (
        what in ("type", "fill", "set")
        and not s.get("text")
        and s.get("value") is not None
    ):
        s["text"] = str(s["value"])
    if (
        what == "press_button"
        and s.get("key")
        and s.get("id") is None
        and not s.get("field")
    ):
        s["do"] = "key"
    return s


def should_abort_type_step(*, exe: str, verdict: str, foc_is_native: bool) -> bool:
    """Abort only on confirmed native Win32 drop; Chromium/web/multi-box inputs lag or mask UIA values."""
    if verdict != "dropped":
        return False
    stem = (exe or "").strip().lower()
    if stem.endswith(".exe"):
        stem = stem[:-4]
    if stem in _BROWSER_EXES or stem in (
        "msedgewebview2",
        "electron",
        "code",
        "discord",
        "whatsapp",
    ):
        return False
    return bool(foc_is_native)


def pick_nearest_after(
    anchor_rect: list[int], candidates: list[list[int]]
) -> int | None:
    """Return index of candidate rect positioned just at/after `anchor_rect` (for `near` disambiguation)."""
    if not candidates:
        return None
    ax, ay = float(anchor_rect[0]), float(anchor_rect[1])
    below = [i for i, r in enumerate(candidates) if r and r[1] >= ay - 4.0]
    if below:
        return min(
            below,
            key=lambda i: (candidates[i][1] - ay) + abs(candidates[i][0] - ax) * 0.2,
        )
    return min(
        range(len(candidates)),
        key=lambda i: abs(ay - (candidates[i][1] + candidates[i][3])),
    )


def role_word(ct: int, *, editable: bool = False, password: bool = False) -> str | None:
    """Human-readable UIA control role label."""
    if ct == CT_BUTTON:
        return "button"
    if ct == CT_CHECKBOX:
        return "checkbox"
    if ct == CT_COMBOBOX:
        return "combo box" if editable else "dropdown"
    if ct == CT_EDIT:
        return "password field" if password else "text field"
    if ct == CT_DOCUMENT:
        return "text area" if editable else None
    if ct == CT_HYPERLINK:
        return "link"
    if ct == CT_RADIO:
        return "radio"
    if ct == CT_SLIDER:
        return "slider"
    if ct == CT_SPINNER:
        return "stepper"
    if ct == CT_TABITEM:
        return "tab"
    if ct == CT_SPLITBUTTON:
        return "menu button"
    if ct == CT_MENUITEM:
        return "menu item"
    if ct == CT_LISTITEM:
        return "list item"
    if ct == CT_TREEITEM:
        return "tree item"
    if ct == CT_DATAITEM:
        return "item"
    return None


def match_ocr_words_in_lines(
    ocr_lines: list[dict[str, Any]],
    needle: str,
    *,
    find_all: bool = False,
    offset_x: int = 0,
    offset_y: int = 0,
) -> list[dict[str, Any]]:
    """Find word or multi-word phrase matches inside OCR line/word data and return global screen bounds."""
    q_clean = " ".join((needle or "").strip().split())
    if not q_clean:
        return []
    q_low = q_clean.lower()
    q_tokens = [re.sub(r"^[^\w]+|[^\w]+$", "", t.lower()) for t in q_clean.split()]
    q_tokens = [t for t in q_tokens if t]

    hits: list[dict[str, Any]] = []
    for line in ocr_lines:
        words = line.get("words") or []
        line_text = str(line.get("text") or "").strip()
        if not words:
            continue

        matched_rects: list[list[float]] = []
        if len(q_tokens) <= 1:
            target_tok = q_tokens[0] if q_tokens else q_low
            for w in words:
                w_raw = str(w.get("text") or "")
                w_norm = re.sub(r"^[^\w]+|[^\w]+$", "", w_raw.lower())
                if w_norm == target_tok or (
                    len(target_tok) >= 3 and target_tok in w_raw.lower()
                ):
                    matched_rects.append(
                        [float(w["x"]), float(w["y"]), float(w["w"]), float(w["h"])]
                    )
        else:
            norm_words = [
                re.sub(r"^[^\w]+|[^\w]+$", "", str(w.get("text") or "").lower())
                for w in words
            ]
            span = len(q_tokens)
            for idx in range(0, max(0, len(words) - span + 1)):
                if norm_words[idx : idx + span] == q_tokens:
                    seg = words[idx : idx + span]
                    x0 = min(float(w["x"]) for w in seg)
                    y0 = min(float(w["y"]) for w in seg)
                    x1 = max(float(w["x"]) + float(w["w"]) for w in seg)
                    y1 = max(float(w["y"]) + float(w["h"]) for w in seg)
                    matched_rects.append([x0, y0, max(4.0, x1 - x0), max(4.0, y1 - y0)])

        for r in matched_rects:
            hits.append(
                {
                    "text": line_text[:120],
                    "role": "text",
                    "bounds": [
                        int(round(offset_x + r[0])),
                        int(round(offset_y + r[1])),
                        max(8, int(round(r[2]))),
                        max(8, int(round(r[3]))),
                    ],
                }
            )
            if not find_all:
                return hits

    hits.sort(key=lambda m: (m["bounds"][1], m["bounds"][0]))
    return hits if find_all else hits[:1]


# ---------------------------------------------------------------------------
# Win32 Window Discovery, Launch, and PrintWindow Capture
# ---------------------------------------------------------------------------


def _get_window_class(hwnd: int) -> str:
    buf = ctypes.create_unicode_buffer(256)
    ctypes.windll.user32.GetClassNameW(int(hwnd), buf, 256)
    return buf.value


def _is_window_cloaked(hwnd: int) -> bool:
    try:
        cloaked = wintypes.DWORD(0)
        res = ctypes.windll.dwmapi.DwmGetWindowAttribute(
            int(hwnd), 14, ctypes.byref(cloaked), ctypes.sizeof(cloaked)
        )
        return res == 0 and cloaked.value != 0
    except Exception:
        return False


def get_window_frame_bounds(hwnd: int) -> list[int]:
    """Return visible `[x, y, width, height]` in physical pixels (excluding DWM shadow border)."""
    ensure_per_monitor_dpi_aware()
    rect = wintypes.RECT()
    try:
        res = ctypes.windll.dwmapi.DwmGetWindowAttribute(
            int(hwnd), 9, ctypes.byref(rect), ctypes.sizeof(rect)
        )
        if res == 0 and rect.right > rect.left and rect.bottom > rect.top:
            return [
                int(rect.left),
                int(rect.top),
                int(rect.right - rect.left),
                int(rect.bottom - rect.top),
            ]
    except Exception:
        pass
    if ctypes.windll.user32.GetWindowRect(int(hwnd), ctypes.byref(rect)):
        return [
            int(rect.left),
            int(rect.top),
            max(0, int(rect.right - rect.left)),
            max(0, int(rect.bottom - rect.top)),
        ]
    return [0, 0, 0, 0]


def _resolve_uwp_real_pid(hwnd: int, host_pid: int) -> int:
    if _get_window_class(hwnd) != "ApplicationFrameWindow":
        return host_pid
    user32 = ctypes.windll.user32
    found = [host_pid]

    @ctypes.WINFUNCTYPE(ctypes.c_bool, ctypes.c_void_p, ctypes.c_void_p)
    def _child_cb(child_hwnd: int, _lp: int) -> bool:
        cpid = wintypes.DWORD(0)
        user32.GetWindowThreadProcessId(int(child_hwnd), ctypes.byref(cpid))
        if cpid.value and cpid.value != host_pid:
            found[0] = int(cpid.value)
            return False
        return True

    try:
        user32.EnumChildWindows(int(hwnd), _child_cb, 0)
    except Exception:
        pass
    return found[0]


def _window_exe_stem(hwnd: int, pid: int) -> str:
    real_pid = _resolve_uwp_real_pid(hwnd, pid)
    try:
        name = psutil.Process(real_pid).name()
        return name[:-4] if name.lower().endswith(".exe") else name
    except Exception:
        return get_hwnd_process_exe(hwnd).removesuffix(".exe").removesuffix(".EXE")


def _app_matches(app_name: str, exe_stem: str, title: str, want: str) -> bool:
    w = (want or "").strip().lower()
    if w.endswith(".exe"):
        w = w[:-4]
    if not w:
        return False
    if w in ("browser", "web browser", "my browser"):
        return exe_stem.lower() in _BROWSER_EXES
    if w in ("google", "google chrome"):
        w = "chrome"
    elif w in ("vscode", "vs code", "code"):
        w = "code"
    haystacks = [app_name.lower(), exe_stem.lower(), title.lower()]
    return any(h and (h == w or w in h or (len(h) >= 3 and h in w)) for h in haystacks)


def list_visible_windows_sync(
    *, include_minimized: bool = False
) -> list[dict[str, Any]]:
    """Enumerate visible top-level desktop windows front-to-back (excluding JARVIS and Windows shell)."""
    ensure_per_monitor_dpi_aware()
    user32 = ctypes.windll.user32
    my_pid = os.getpid()
    fg_hwnd = int(user32.GetForegroundWindow() or 0)
    fg_pid_val = wintypes.DWORD(0)
    if fg_hwnd:
        user32.GetWindowThreadProcessId(fg_hwnd, ctypes.byref(fg_pid_val))

    results: list[dict[str, Any]] = []
    _GWL_EXSTYLE = -20
    _WS_EX_TOOLWINDOW = 0x00000080

    @ctypes.WINFUNCTYPE(ctypes.c_bool, ctypes.c_void_p, ctypes.c_void_p)
    def _enum_cb(hwnd: int, _lp: int) -> bool:
        try:
            if not user32.IsWindowVisible(hwnd):
                return True
            if not include_minimized and user32.IsIconic(hwnd):
                return True
            if _is_window_cloaked(hwnd):
                return True
            ex_style = int(user32.GetWindowLongW(hwnd, _GWL_EXSTYLE) or 0)
            if ex_style & _WS_EX_TOOLWINDOW:
                return True
            cls = _get_window_class(hwnd)
            if cls in _SHELL_CLASSES:
                return True
            bounds = get_window_frame_bounds(hwnd)
            if not include_minimized and (bounds[2] <= 80 or bounds[3] <= 60):
                return True
            title = _get_hwnd_title(hwnd)
            if _is_jarvis_title(title):
                return True
            pid_d = wintypes.DWORD(0)
            user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid_d))
            raw_pid = int(pid_d.value)
            if raw_pid == my_pid:
                return True
            real_pid = _resolve_uwp_real_pid(hwnd, raw_pid)
            exe = _window_exe_stem(hwnd, raw_pid)
            if exe.lower() in ("jarvis", "electron"):
                if _is_jarvis_title(title) or "j.a.r.v.i.s" in title.lower():
                    return True
            app_label = (
                title
                if (exe.lower() == "applicationframehost" and title)
                else (exe or title or "App")
            )
            results.append(
                {
                    "id": int(hwnd),
                    "pid": real_pid,
                    "app": app_label,
                    "exe": exe,
                    "title": title,
                    "bounds": bounds,
                    "minimized": bool(user32.IsIconic(hwnd)),
                    "front_app": bool(
                        hwnd == fg_hwnd
                        or (fg_pid_val.value and real_pid == int(fg_pid_val.value))
                    ),
                }
            )
        except Exception:
            pass
        return True

    user32.EnumWindows(_enum_cb, 0)
    return results


def _pick_main_window(candidates: list[dict[str, Any]]) -> dict[str, Any] | None:
    if not candidates:
        return None
    max_area = max(
        (max(1, w["bounds"][2] * w["bounds"][3]) for w in candidates), default=1
    )
    for w in candidates:
        area = w["bounds"][2] * w["bounds"][3]
        if w["title"] or area >= max_area * 0.05:
            return w
    return candidates[0]


def launch_app_by_name_sync(app_name: str) -> bool:
    """Launch a desktop or Windows Store/UWP app by name (known paths, Start Menu .lnk, or shell:AppsFolder)."""
    clean = (app_name or "").strip()
    if not clean or any(ch in clean for ch in ("/", "\\", "..")):
        return False

    from openjarvis.win32_hands.windows_os import (
        _BLOCKED_CLI_TOOLS,
        _KNOWN_APPS,
        _find_start_menu_shortcut,
    )

    low = clean.lower()
    if low in _BLOCKED_CLI_TOOLS:
        return False

    known = _KNOWN_APPS.get(low)
    try:
        if known and known.endswith(":"):
            os.startfile(known)  # noqa: S606
            return True
        if known and (Path(known).exists()):
            subprocess.Popen([known], shell=False)  # noqa: S603
            return True
        if known:
            resolved = shutil.which(known)
            subprocess.Popen([resolved or known], shell=False)  # noqa: S603
            return True
        shortcut = _find_start_menu_shortcut(clean)
        if shortcut:
            os.startfile(str(shortcut))  # noqa: S606
            return True
    except Exception:
        pass

    # Store / UWP app fallback via Start Menu Get-StartApps -> shell:AppsFolder
    ps_script = (
        "$n = $env:JARVIS_OPEN_NAME; "
        "$w = [WildcardPattern]::Escape($n); "
        "$all = @(Get-StartApps -ErrorAction SilentlyContinue); "
        "$a = $all | Where-Object { $_.Name -eq $n } | Select-Object -First 1; "
        "if (-not $a) { $a = $all | Where-Object { $_.Name -like ($w + '*') } | Select-Object -First 1 }; "
        "if (-not $a) { $a = $all | Where-Object { $_.Name -like ('*' + $w + '*') } | Select-Object -First 1 }; "
        "if ($a) { Start-Process -FilePath ('shell:AppsFolder\\' + $a.AppID); exit 0 } else { exit 1 }"
    )
    try:
        proc = subprocess.run(  # noqa: S603
            ["powershell", "-NoProfile", "-NonInteractive", "-Command", ps_script],
            env={**os.environ, "JARVIS_OPEN_NAME": clean},
            capture_output=True,
            timeout=6.0,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000),
        )
        return proc.returncode == 0
    except Exception:
        return False


def resolve_target_window_sync(
    target: str,
    tracker: ExternalWindowTracker,
    *,
    allow_launch: bool = False,
) -> dict[str, Any] | None:
    """Resolve `'front'`/`'active'`, `'window:<id>'`, or app/title name (restoring minimized or launching if closed)."""
    ensure_per_monitor_dpi_aware()
    raw = (target or "front").strip()
    low = raw.lower()
    wins = list_visible_windows_sync(include_minimized=False)

    if low in ("", "front", "active", "current"):
        front_matches = [w for w in wins if w.get("front_app")]
        if front_matches:
            return _pick_main_window(front_matches)
        tracker._sample_once()
        if tracker.last_hwnd:
            by_id = [w for w in wins if w["id"] == int(tracker.last_hwnd)]
            if by_id:
                return by_id[0]
        return wins[0] if wins else None

    if low.startswith("window:"):
        try:
            wid = int(raw.split(":", 1)[1].strip())
            for w in list_visible_windows_sync(include_minimized=True):
                if w["id"] == wid:
                    if w["minimized"]:
                        force_focus_hwnd(wid)
                        time.sleep(0.25)
                        w = next(
                            (x for x in list_visible_windows_sync() if x["id"] == wid),
                            w,
                        )
                    return w
        except Exception:
            return None
        return None

    app_q = raw[4:].strip() if low.startswith("app:") else raw
    matched = [w for w in wins if _app_matches(w["app"], w["exe"], w["title"], app_q)]
    if matched:
        return _pick_main_window(matched)

    # Check minimized windows & restore
    all_wins = list_visible_windows_sync(include_minimized=True)
    min_matched = [
        w
        for w in all_wins
        if w["minimized"] and _app_matches(w["app"], w["exe"], w["title"], app_q)
    ]
    if min_matched:
        chosen = min_matched[0]
        force_focus_hwnd(chosen["id"])
        time.sleep(0.35)
        refreshed = [w for w in list_visible_windows_sync() if w["id"] == chosen["id"]]
        return refreshed[0] if refreshed else chosen

    if allow_launch and launch_app_by_name_sync(app_q):
        deadline = time.monotonic() + 5.5
        while time.monotonic() < deadline:
            time.sleep(0.25)
            cur = [
                w
                for w in list_visible_windows_sync()
                if _app_matches(w["app"], w["exe"], w["title"], app_q)
            ]
            if cur:
                time.sleep(0.25)
                return _pick_main_window(cur)
    return None


def capture_window_pixels_sync(hwnd: int) -> tuple[Image.Image, list[int]] | None:
    """Capture a window's pixels via PrintWindow (works behind other windows), falling back to mss."""
    ensure_per_monitor_dpi_aware()
    if not hwnd or not ctypes.windll.user32.IsWindow(int(hwnd)):
        return None

    bounds = get_window_frame_bounds(hwnd)
    wr = wintypes.RECT()
    ctypes.windll.user32.GetWindowRect(int(hwnd), ctypes.byref(wr))
    full_w = int(wr.right - wr.left)
    full_h = int(wr.bottom - wr.top)

    if full_w > 20 and full_h > 20:
        user32 = ctypes.windll.user32
        gdi32 = ctypes.windll.gdi32
        user32.GetDC.argtypes = [wintypes.HWND]
        user32.GetDC.restype = wintypes.HDC
        user32.ReleaseDC.argtypes = [wintypes.HWND, wintypes.HDC]
        user32.ReleaseDC.restype = ctypes.c_int
        user32.PrintWindow.argtypes = [wintypes.HWND, wintypes.HDC, wintypes.UINT]
        user32.PrintWindow.restype = wintypes.BOOL
        gdi32.CreateCompatibleDC.argtypes = [wintypes.HDC]
        gdi32.CreateCompatibleDC.restype = wintypes.HDC
        gdi32.DeleteDC.argtypes = [wintypes.HDC]
        gdi32.DeleteDC.restype = wintypes.BOOL
        gdi32.SelectObject.argtypes = [wintypes.HDC, wintypes.HGDIOBJ]
        gdi32.SelectObject.restype = wintypes.HGDIOBJ
        gdi32.DeleteObject.argtypes = [wintypes.HGDIOBJ]
        gdi32.DeleteObject.restype = wintypes.BOOL
        gdi32.CreateDIBSection.argtypes = [
            wintypes.HDC,
            ctypes.c_void_p,
            wintypes.UINT,
            ctypes.POINTER(ctypes.c_void_p),
            wintypes.HANDLE,
            wintypes.DWORD,
        ]
        gdi32.CreateDIBSection.restype = wintypes.HBITMAP

        screen_dc = user32.GetDC(None)
        mem_dc = gdi32.CreateCompatibleDC(screen_dc)

        class _BITMAPINFOHEADER(ctypes.Structure):
            _fields_ = [
                ("biSize", wintypes.DWORD),
                ("biWidth", wintypes.LONG),
                ("biHeight", wintypes.LONG),
                ("biPlanes", wintypes.WORD),
                ("biBitCount", wintypes.WORD),
                ("biCompression", wintypes.DWORD),
                ("biSizeImage", wintypes.DWORD),
                ("biXPelsPerMeter", wintypes.LONG),
                ("biYPelsPerMeter", wintypes.LONG),
                ("biClrUsed", wintypes.DWORD),
                ("biClrImportant", wintypes.DWORD),
            ]

        bmi = _BITMAPINFOHEADER(
            biSize=ctypes.sizeof(_BITMAPINFOHEADER),
            biWidth=full_w,
            biHeight=-full_h,
            biPlanes=1,
            biBitCount=32,
            biCompression=0,
        )
        bits = ctypes.c_void_p()
        bmp = gdi32.CreateDIBSection(
            mem_dc, ctypes.byref(bmi), 0, ctypes.byref(bits), None, 0
        )
        if bmp:
            old = gdi32.SelectObject(mem_dc, bmp)
            try:
                ok = bool(
                    user32.PrintWindow(int(hwnd), mem_dc, 2)
                )  # PW_RENDERFULLCONTENT
                if ok and bits.value:
                    buf_size = full_w * full_h * 4
                    raw = (ctypes.c_ubyte * buf_size).from_address(bits.value)
                    img = Image.frombuffer(
                        "RGBA", (full_w, full_h), bytes(raw), "raw", "BGRA", 0, 1
                    ).convert("RGB")
                    cx0 = max(0, bounds[0] - wr.left)
                    cy0 = max(0, bounds[1] - wr.top)
                    cx1 = min(full_w, cx0 + max(1, bounds[2]))
                    cy1 = min(full_h, cy0 + max(1, bounds[3]))
                    if cx1 > cx0 + 10 and cy1 > cy0 + 10:
                        img = img.crop((cx0, cy0, cx1, cy1))
                    # Verify PrintWindow did not return an all-black GPU frame
                    sample = img.resize((24, 24)).getdata()
                    if any(px != (0, 0, 0) for px in sample):
                        return img, bounds
            finally:
                gdi32.SelectObject(mem_dc, old)
                gdi32.DeleteObject(bmp)
                gdi32.DeleteDC(mem_dc)
                user32.ReleaseDC(None, screen_dc)
        else:
            gdi32.DeleteDC(mem_dc)
            user32.ReleaseDC(None, screen_dc)

    if bounds[2] > 20 and bounds[3] > 20:
        with mss.MSS() as sct:
            raw = sct.grab(
                {
                    "left": bounds[0],
                    "top": bounds[1],
                    "width": bounds[2],
                    "height": bounds[3],
                }
            )
            img = Image.frombytes("RGB", raw.size, raw.bgra, "raw", "BGRX")
            return img, bounds
    return None


async def extract_ocr_lines_with_words(img: Image.Image) -> list[dict[str, Any]]:
    """Run Windows.Media.Ocr on a PIL image and return lines with per-word bounding boxes."""
    from winsdk.windows.globalization import Language
    from winsdk.windows.graphics.imaging import BitmapDecoder
    from winsdk.windows.media.ocr import OcrEngine
    from winsdk.windows.storage.streams import DataWriter, InMemoryRandomAccessStream

    max_dim = 3600
    scale_back = 1.0
    work_img = img.convert("RGBA")
    if max(work_img.width, work_img.height) > max_dim:
        scale_back = max(work_img.width, work_img.height) / float(max_dim)
        work_img = work_img.resize(
            (
                max(1, int(work_img.width / scale_back)),
                max(1, int(work_img.height / scale_back)),
            ),
            Image.Resampling.BILINEAR,
        )

    buf = io.BytesIO()
    work_img.save(buf, format="PNG")
    png_bytes = buf.getvalue()

    stream = InMemoryRandomAccessStream()
    writer = DataWriter(stream)
    writer.write_bytes(png_bytes)
    await writer.store_async()
    await writer.flush_async()
    writer.detach_stream()
    stream.seek(0)

    decoder = await BitmapDecoder.create_async(stream)
    bitmap = await decoder.get_software_bitmap_async()
    engine = (
        OcrEngine.try_create_from_user_profile_languages()
        or OcrEngine.try_create_from_language(Language("en-US"))
    )
    if engine is None:
        return []

    res = await engine.recognize_async(bitmap)
    lines_out: list[dict[str, Any]] = []
    for line in res.lines:
        words_out: list[dict[str, Any]] = []
        for wd in line.words:
            r = wd.bounding_rect
            words_out.append(
                {
                    "text": wd.text,
                    "x": float(r.x) * scale_back,
                    "y": float(r.y) * scale_back,
                    "w": float(r.width) * scale_back,
                    "h": float(r.height) * scale_back,
                }
            )
        lines_out.append({"text": line.text, "words": words_out})
    return lines_out


def _run_async_from_sync(coro_fn: Callable[[], Any]) -> Any:
    """Run an async helper safely whether called from a worker thread or an already-running event loop."""
    try:
        asyncio.get_running_loop()
        box: list[Any] = []
        import threading

        def _worker() -> None:
            box.append(asyncio.run(coro_fn()))

        t = threading.Thread(target=_worker, daemon=True)
        t.start()
        t.join(timeout=6.0)
        return box[0] if box else []
    except RuntimeError:
        return asyncio.run(coro_fn())


def _extract_ocr_fallback_for_window_sync(
    hwnd: int, win_bounds: list[int]
) -> tuple[list[str], list[dict[str, Any]]]:
    """Run offline WinRT OCR on a window when UIA exposes 0 controls/texts (e.g. Chrome/Electron/canvases)."""
    cap = capture_window_pixels_sync(int(hwnd))
    if not cap:
        return [], []
    img, cbounds = cap
    lines = _run_async_from_sync(lambda: extract_ocr_lines_with_words(img)) or []
    texts: list[str] = []
    ocr_controls: list[dict[str, Any]] = []
    ox, oy = int(cbounds[0]), int(cbounds[1])
    for ln in lines:
        txt = str(ln.get("text") or "").strip()
        if not txt:
            continue
        texts.append(txt[:160])
        b = ln.get("bounds")
        if (
            not isinstance(b, (list, tuple)) or len(b) != 4 or list(b) == [0, 0, 0, 0]
        ) and ln.get("words"):
            words = [w for w in ln["words"] if isinstance(w, dict)]
            if words:
                x0 = min(int(w.get("x", 0)) for w in words)
                y0 = min(int(w.get("y", 0)) for w in words)
                x1 = max(int(w.get("x", 0)) + int(w.get("w", 0)) for w in words)
                y1 = max(int(w.get("y", 0)) + int(w.get("h", 0)) for w in words)
                b = [x0, y0, max(0, x1 - x0), max(0, y1 - y0)]
        b = b or [0, 0, 0, 0]
        if len(b) == 4 and len(ocr_controls) < 60:
            gx, gy, w, h = ox + int(b[0]), oy + int(b[1]), int(b[2]), int(b[3])
            ocr_controls.append(
                {
                    "text": txt[:80],
                    "bounds": [gx, gy, w, h],
                    "rel_center": [
                        int(gx - int(win_bounds[0]) + w / 2.0),
                        int(gy - int(win_bounds[1]) + h / 2.0),
                    ],
                }
            )
    return texts[:70], ocr_controls


def ocr_find_in_target_sync(
    query: str,
    *,
    hwnd: int = 0,
    find_all: bool = False,
    custom_image: Image.Image | None = None,
) -> list[dict[str, Any]]:
    """Find screen-pixel bounding boxes of visible text inside `hwnd` (or primary screen / `custom_image`)."""
    offset_x, offset_y = 0, 0
    img = custom_image
    if img is None and hwnd:
        cap = capture_window_pixels_sync(hwnd)
        if cap:
            img, bounds = cap
            offset_x, offset_y = bounds[0], bounds[1]
    if img is None:
        with mss.MSS() as sct:
            mon = sct.monitors[1] if len(sct.monitors) > 1 else sct.monitors[0]
            pt = wintypes.POINT()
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
            offset_x, offset_y = int(mon["left"]), int(mon["top"])

    async def _run() -> list[dict[str, Any]]:
        lines = await extract_ocr_lines_with_words(img)
        return match_ocr_words_in_lines(
            lines, query, find_all=find_all, offset_x=offset_x, offset_y=offset_y
        )

    return _run_async_from_sync(_run) or []


# ---------------------------------------------------------------------------
# Deep Cached UIAutomation Tree & Multi-Step Physical/UIA Operator
# ---------------------------------------------------------------------------


def _rect_intersects(a: list[int], b: list[int]) -> bool:
    x0 = max(a[0], b[0])
    y0 = max(a[1], b[1])
    x1 = min(a[0] + a[2], b[0] + b[2])
    y1 = min(a[1] + a[3], b[1] + b[3])
    return x1 > x0 and y1 > y0


def _rect_intersection_area(a: list[int], b: list[int]) -> int:
    x0 = max(a[0], b[0])
    y0 = max(a[1], b[1])
    x1 = min(a[0] + a[2], b[0] + b[2])
    y1 = min(a[1] + a[3], b[1] + b[3])
    return max(0, x1 - x0) * max(0, y1 - y0)


def _node_rect(raw_rect: Any) -> list[int] | None:
    try:
        left, top, right, bottom = (
            int(raw_rect.left),
            int(raw_rect.top),
            int(raw_rect.right),
            int(raw_rect.bottom),
        )
        if right <= left or bottom <= top:
            return None
        return [left, top, right - left, bottom - top]
    except Exception:
        return None


def _read_uia_tree_nodes_sync(
    uia: Any,
    uia_mod: Any,
    root_el: Any,
    *,
    max_nodes: int = 6000,
    max_depth: int = 40,
) -> list[dict[str, Any]]:
    """Read deep UIA subtree via single cached round-trip with automatic ControlViewWalker fallback."""
    nodes: list[dict[str, Any]] = []

    def _extract_cached(el: Any, parent: int | None) -> dict[str, Any]:
        ct = int(el.CachedControlType or 0)
        name = (el.CachedName or "").strip()
        help_txt = (el.CachedHelpText or "").strip()
        aid = (el.CachedAutomationId or "").strip()
        bounds = _node_rect(el.CachedBoundingRectangle)
        enabled = bool(el.CachedIsEnabled)
        focused = bool(el.CachedHasKeyboardFocus)
        focusable = bool(el.CachedIsKeyboardFocusable)
        password = bool(el.CachedIsPassword)
        val_avail = bool(el.CachedIsValuePatternAvailable)
        val_ro = bool(el.CachedValueIsReadOnly)
        val_str = (el.CachedValueValue or "") if val_avail else ""
        invoke = bool(el.CachedIsInvokePatternAvailable)
        toggle = bool(el.CachedIsTogglePatternAvailable)
        select = bool(el.CachedIsSelectionItemPatternAvailable)
        expand = bool(el.CachedIsExpandCollapsePatternAvailable)
        text_pat = bool(el.CachedIsTextPatternAvailable)
        return {
            "el": el,
            "ct": ct,
            "name": name,
            "help": help_txt,
            "aid": aid,
            "value": val_str,
            "bounds": bounds,
            "enabled": enabled,
            "focused": focused,
            "focusable": focusable,
            "password": password,
            "editable": val_avail and not val_ro,
            "invoke": invoke,
            "toggle": toggle,
            "select": select,
            "expand": expand,
            "text_pat": text_pat,
            "parent": parent,
            "kids": [],
            "web": False,
            "web_root": False,
            "text_area": False,
        }

    used_cache = False
    try:
        cr = uia.CreateCacheRequest()
        for prop_id in (
            uia_mod.UIA_ControlTypePropertyId,
            uia_mod.UIA_NamePropertyId,
            uia_mod.UIA_AutomationIdPropertyId,
            uia_mod.UIA_BoundingRectanglePropertyId,
            uia_mod.UIA_IsEnabledPropertyId,
            uia_mod.UIA_HasKeyboardFocusPropertyId,
            uia_mod.UIA_IsKeyboardFocusablePropertyId,
            uia_mod.UIA_IsPasswordPropertyId,
            uia_mod.UIA_HelpTextPropertyId,
            uia_mod.UIA_ValueValuePropertyId,
            uia_mod.UIA_IsValuePatternAvailablePropertyId,
            uia_mod.UIA_ValueIsReadOnlyPropertyId,
            uia_mod.UIA_IsInvokePatternAvailablePropertyId,
            uia_mod.UIA_IsTogglePatternAvailablePropertyId,
            uia_mod.UIA_IsSelectionItemPatternAvailablePropertyId,
            uia_mod.UIA_IsExpandCollapsePatternAvailablePropertyId,
            uia_mod.UIA_IsTextPatternAvailablePropertyId,
        ):
            cr.AddProperty(prop_id)
        cr.TreeScope = uia_mod.TreeScope_Subtree
        cached_root = root_el.BuildUpdatedCache(cr)
        stack: list[tuple[Any, int | None, int]] = [(cached_root, None, 0)]
        while stack and len(nodes) < max_nodes:
            el, parent, depth = stack.pop()
            idx = len(nodes)
            nodes.append(_extract_cached(el, parent))
            if parent is not None:
                nodes[parent]["kids"].append(idx)
            if depth < max_depth:
                try:
                    kids = el.GetCachedChildren()
                    if kids:
                        k_len = int(kids.Length)
                        for j in range(k_len - 1, -1, -1):
                            child = kids.GetElement(j)
                            if child is not None:
                                stack.append((child, idx, depth + 1))
                except Exception:
                    pass
        used_cache = True
    except Exception:
        nodes.clear()

    if not used_cache:
        walker = uia.ControlViewWalker
        stack_fb: list[tuple[Any, int | None, int]] = [(root_el, None, 0)]
        while stack_fb and len(nodes) < min(1500, max_nodes):
            el, parent, depth = stack_fb.pop()
            try:
                ct = int(el.CurrentControlType or 0)
                name = (el.CurrentName or "").strip()
                help_txt = (el.CurrentHelpText or "").strip()
                aid = (el.CurrentAutomationId or "").strip()
                bounds = _node_rect(el.CurrentBoundingRectangle)
                enabled = bool(el.CurrentIsEnabled)
                focused = bool(el.CurrentHasKeyboardFocus)
                focusable = bool(el.CurrentIsKeyboardFocusable)
                password = bool(el.CurrentIsPassword)
                val_avail = bool(
                    el.GetCurrentPropertyValue(
                        uia_mod.UIA_IsValuePatternAvailablePropertyId
                    )
                )
                val_ro = bool(
                    el.GetCurrentPropertyValue(uia_mod.UIA_ValueIsReadOnlyPropertyId)
                )
                val_str = ""
                if val_avail and not password:
                    v = el.GetCurrentPropertyValue(uia_mod.UIA_ValueValuePropertyId)
                    val_str = str(v or "")
                invoke = bool(
                    el.GetCurrentPropertyValue(
                        uia_mod.UIA_IsInvokePatternAvailablePropertyId
                    )
                )
                toggle = bool(
                    el.GetCurrentPropertyValue(
                        uia_mod.UIA_IsTogglePatternAvailablePropertyId
                    )
                )
                select = bool(
                    el.GetCurrentPropertyValue(
                        uia_mod.UIA_IsSelectionItemPatternAvailablePropertyId
                    )
                )
                expand = bool(
                    el.GetCurrentPropertyValue(
                        uia_mod.UIA_IsExpandCollapsePatternAvailablePropertyId
                    )
                )
                text_pat = bool(
                    el.GetCurrentPropertyValue(
                        uia_mod.UIA_IsTextPatternAvailablePropertyId
                    )
                )
            except Exception:
                continue

            idx = len(nodes)
            nodes.append(
                {
                    "el": el,
                    "ct": ct,
                    "name": name,
                    "help": help_txt,
                    "aid": aid,
                    "value": val_str,
                    "bounds": bounds,
                    "enabled": enabled,
                    "focused": focused,
                    "focusable": focusable,
                    "password": password,
                    "editable": val_avail and not val_ro,
                    "invoke": invoke,
                    "toggle": toggle,
                    "select": select,
                    "expand": expand,
                    "text_pat": text_pat,
                    "parent": parent,
                    "kids": [],
                    "web": False,
                    "web_root": False,
                    "text_area": False,
                }
            )
            if parent is not None:
                nodes[parent]["kids"].append(idx)
            if depth < min(18, max_depth):
                try:
                    children: list[Any] = []
                    ch = walker.GetFirstChildElement(el)
                    while ch is not None and len(children) < 80:
                        children.append(ch)
                        ch = walker.GetNextSiblingElement(ch)
                    for ch_item in reversed(children):
                        stack_fb.append((ch_item, idx, depth + 1))
                except Exception:
                    pass

    # Tag web roots vs editable text_areas (Notepad / Word / rich text editors)
    has_content = [False] * len(nodes)
    for i in range(len(nodes) - 1, -1, -1):
        p = nodes[i]["parent"]
        if p is not None and (has_content[i] or nodes[i]["ct"] in _CONTENT_CTS):
            has_content[p] = True

    for i, n in enumerate(nodes):
        web_root = n["ct"] == CT_DOCUMENT and has_content[i]
        text_area = (
            n["ct"] == CT_DOCUMENT
            and not web_root
            and (n["editable"] or (n["text_pat"] and n["focusable"]))
        )
        p = n["parent"]
        web = bool(p is not None and (nodes[p]["web"] or nodes[p]["web_root"]))
        n["web_root"] = web_root
        n["text_area"] = text_area
        n["web"] = web

    return nodes


def _is_field_node(n: dict[str, Any]) -> bool:
    return (
        n["ct"] == CT_EDIT
        or (n["ct"] == CT_COMBOBOX and n["editable"])
        or n["text_area"]
    )


def _node_role(n: dict[str, Any]) -> str | None:
    if n["ct"] in (CT_LISTITEM, CT_TREEITEM, CT_DATAITEM) and not (
        n["select"] or n["invoke"] or n["expand"] or n["toggle"]
    ):
        return None
    return role_word(
        n["ct"],
        editable=n["text_area"] if n["ct"] == CT_DOCUMENT else n["editable"],
        password=n["password"],
    )


def _nearby_label(nodes: list[dict[str, Any]], idx: int) -> str:
    cur = idx
    for _ in range(3):
        p = nodes[cur]["parent"]
        if p is None:
            return ""
        kids = nodes[p]["kids"]
        if cur not in kids:
            return ""
        pos = kids.index(cur)
        for sib in reversed(kids[:pos]):
            stack = [(sib, 0)]
            while stack:
                e_idx, d = stack.pop()
                nd = nodes[e_idx]
                if _is_field_node(nd) or _node_role(nd) is not None:
                    break
                txt = nd["name"].strip()
                if nd["ct"] == CT_TEXT and len(txt) >= 2:
                    return txt[:60]
                if d < 3:
                    stack.extend((k, d + 1) for k in reversed(nd["kids"]))
        cur = p
    return ""


def _walk_controls_from_nodes(
    nodes: list[dict[str, Any]], view_rect: list[int], limit: int = 220
) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    vis: list[tuple[dict[str, Any], dict[str, Any]]] = []
    hidden: list[tuple[dict[str, Any], dict[str, Any]]] = []

    for i, n in enumerate(nodes):
        if len(vis) >= limit:
            break
        role = _node_role(n)
        b = n["bounds"]
        if not role or not b or b[2] <= 1 or b[3] <= 1 or not n["enabled"]:
            continue

        label = n["name"] or n["help"] or n["aid"]
        if not label and _is_field_node(n):
            label = _nearby_label(nodes, i)
        if _is_field_node(n) and not n["name"] and n["help"] and label == n["help"]:
            near = _nearby_label(nodes, i)
            if near and near != n["help"]:
                label = f"{near} ({n['help']})"

        info: dict[str, Any] = {
            "role": role,
            "label": label[:80],
            "bounds": b,
        }
        if not n["password"] and n["value"]:
            info["value"] = n["value"][:80]
        if n["focused"]:
            info["focused"] = True

        area = max(1, b[2] * b[3])
        if _rect_intersection_area(view_rect, b) >= area * 0.5:
            vis.append((n, info))
        elif len(hidden) < 40:
            info["offscreen"] = True
            hidden.append((n, info))

    combined = vis + hidden[: max(0, limit - len(vis))]
    out: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for idx, (node, info) in enumerate(combined, start=1):
        info["id"] = idx
        out.append((node, info))
    return out


def _scan_text_from_nodes(
    nodes: list[dict[str, Any]], view_rect: list[int]
) -> tuple[list[str], list[str]]:
    on_items: list[tuple[int, int, str]] = []
    off_items: list[tuple[int, str]] = []
    seen_on: set[str] = set()
    seen_off: set[str] = set()

    for n in nodes:
        if n["ct"] != CT_TEXT or not n["bounds"]:
            continue
        line = " ".join(n["name"].split())
        if len(line) < 2:
            continue
        line = line[:160]
        b = n["bounds"]
        if _rect_intersects(view_rect, b):
            if line not in seen_on:
                seen_on.add(line)
                on_items.append((b[1], b[0], line))
        elif b[3] > 1 and line not in seen_off:
            seen_off.add(line)
            off_items.append((b[1], line))

    on_items.sort(key=lambda t: (t[0] // 5, t[1]))
    off_items.sort(key=lambda t: t[0])

    texts: list[str] = []
    total = 0
    for _, _, line in on_items:
        if total + len(line) > 4500:
            break
        texts.append(line)
        total += len(line) + 1

    elsewhere: list[str] = []
    total_off = 0
    for _, line in off_items:
        if total_off + len(line) > 3000:
            break
        elsewhere.append(line)
        total_off += len(line) + 1

    return texts, elsewhere


def _find_text_nodes(
    nodes: list[dict[str, Any]],
    view_rect: list[int],
    query: str,
    *,
    include_hidden: bool = True,
    limit: int = 8,
) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    q = (query or "").strip().lower().replace("\u2026", "...")
    if not q:
        return []
    hits: list[tuple[int, bool, int, dict[str, Any], dict[str, Any]]] = []
    for n in nodes:
        b = n["bounds"]
        if not b or b[2] <= 1 or b[3] <= 1:
            continue
        if not include_hidden and not _rect_intersects(view_rect, b):
            continue
        matched_str = ""
        for cand in (n["value"], n["name"], n["help"]):
            if cand and q in cand.lower().replace("\u2026", "..."):
                matched_str = cand
                break
        if not matched_str:
            continue
        score = match_score(matched_str.strip().lower().replace("\u2026", "..."), q)
        label_type = ("exact", "word", "partial")[score]
        hits.append(
            (
                score,
                not n["web"],
                b[2] * b[3],
                n,
                {
                    "text": matched_str[:80],
                    "match": label_type,
                    "bounds": b,
                },
            )
        )
    hits.sort(key=lambda item: (item[0], item[1], item[2]))
    return [(item[3], item[4]) for item in hits[:limit]]


def _safe_uia_nodes_for_hwnd(
    uia: Any,
    uia_mod: Any,
    hwnd: int,
) -> tuple[Any | None, list[dict[str, Any]]]:
    """Attach UIAutomation safely; COM failures return `(None, [])` so OCR fallback still runs."""
    try:
        root = uia.ElementFromHandle(int(hwnd))
    except Exception:
        return None, []
    if not root:
        return None, []
    try:
        return root, _read_uia_tree_nodes_sync(uia, uia_mod, root)
    except Exception:
        return root, []


def read_window_sync(
    target: str,
    tracker: ExternalWindowTracker,
    *,
    controls_only: bool = False,
    allow_launch: bool = True,
) -> dict[str, Any]:
    """Read interactive UI controls, visible page text, and off-screen text for any desktop window."""
    win = resolve_target_window_sync(target, tracker, allow_launch=allow_launch)
    if not win:
        return {"ok": False, "error": f"No open window found matching '{target}'."}

    import comtypes
    import comtypes.client

    comtypes.CoInitialize()
    try:
        uia_mod = comtypes.client.GetModule("UIAutomationCore.dll")
        uia = comtypes.client.CreateObject(
            uia_mod.CUIAutomation, interface=uia_mod.IUIAutomation
        )
        root, nodes = _safe_uia_nodes_for_hwnd(uia, uia_mod, int(win["id"]))
        walked = (
            _walk_controls_from_nodes(nodes, win["bounds"], limit=220) if nodes else []
        )
        controls = [info for _, info in walked]
        if controls_only:
            if not root:
                return {
                    "ok": False,
                    "window": win,
                    "error": "Could not attach UIAutomation to window.",
                }
            return {"ok": True, "window": win, "controls": controls}

        texts, elsewhere = (
            _scan_text_from_nodes(nodes, win["bounds"]) if nodes else ([], [])
        )
        ocr_controls: list[dict[str, Any]] = []
        note = ""
        is_browser = str(win.get("exe") or "").lower() in _BROWSER_EXES
        if not controls or (is_browser and not texts and len(controls) <= 8):
            ocr_texts, ocr_controls = _extract_ocr_fallback_for_window_sync(
                int(win["id"]), win["bounds"]
            )
            if ocr_texts and not texts:
                texts = ocr_texts
            if ocr_controls:
                note = (
                    "UIA exposed 0 page controls, so offline OCR extracted visible `texts` and clickable "
                    "`ocr_controls` (`rel_center` window-relative x/y). Prefer `act_in_app` with `click_text` "
                    "or `click_at` using `rel_center`."
                )
            elif not controls:
                note = "This app exposes no UI controls. Use `capture_screen` or `act_in_app` (`click_text` uses OCR, or `click_at` coordinates)."

        if not root and not texts and not ocr_controls:
            return {
                "ok": False,
                "window": win,
                "error": "Could not attach UIAutomation to window.",
            }

        res_payload: dict[str, Any] = {
            "ok": True,
            "window": win,
            "control_count": len(controls),
            "controls": controls,
            "texts": texts,
            "elsewhere": elsewhere,
            "note": note,
        }
        if ocr_controls:
            _LAST_CAPTURE_GEOM.pop(int(win["id"]), None)
            res_payload["ocr_controls"] = ocr_controls
        return res_payload
    finally:
        comtypes.CoUninitialize()


# ---------------------------------------------------------------------------
# UIA Element Manipulation Helpers
# ---------------------------------------------------------------------------


def _uia_press(el: Any, uia_mod: Any) -> bool:
    for pid, iface_name in (
        (10000, "IUIAutomationInvokePattern"),
        (10015, "IUIAutomationTogglePattern"),
        (10010, "IUIAutomationSelectionItemPattern"),
        (10005, "IUIAutomationExpandCollapsePattern"),
    ):
        try:
            pat = el.GetCurrentPattern(pid)
            if pat:
                iface = pat.QueryInterface(getattr(uia_mod, iface_name))
                if pid == 10000:
                    iface.Invoke()
                elif pid == 10015:
                    iface.Toggle()
                elif pid == 10010:
                    iface.Select()
                else:
                    iface.Expand()
                return True
        except Exception:
            continue
    return False


def _uia_expand_or_collapse(el: Any, uia_mod: Any, *, expand: bool) -> bool:
    try:
        pat = el.GetCurrentPattern(10005)
        if pat:
            iface = pat.QueryInterface(uia_mod.IUIAutomationExpandCollapsePattern)
            if expand:
                iface.Expand()
            else:
                iface.Collapse()
            return True
    except Exception:
        pass
    return False


def _uia_scroll_into_view(el: Any, uia_mod: Any) -> bool:
    try:
        pat = el.GetCurrentPattern(10017)  # UIA_ScrollItemPatternId
        if pat:
            pat.QueryInterface(uia_mod.IUIAutomationScrollItemPattern).ScrollIntoView()
            return True
    except Exception:
        pass
    return False


def _uia_set_value(el: Any, uia_mod: Any, text: str) -> bool:
    try:
        pat = el.GetCurrentPattern(10002)
        if pat:
            pat.QueryInterface(uia_mod.IUIAutomationValuePattern).SetValue(text)
            return True
    except Exception:
        pass
    return False


def _uia_read_value(el: Any, uia_mod: Any) -> str | None:
    try:
        pat = el.GetCurrentPattern(10002)
        if pat:
            return str(
                pat.QueryInterface(uia_mod.IUIAutomationValuePattern).CurrentValue or ""
            )
    except Exception:
        pass
    try:
        tpat = el.GetCurrentPattern(10014)  # UIA_TextPatternId
        if tpat:
            rng = tpat.QueryInterface(uia_mod.IUIAutomationTextPattern).DocumentRange
            if rng:
                return str(rng.GetText(4000) or "")
    except Exception:
        pass
    return None


def _uia_live_rect(el: Any) -> list[int] | None:
    try:
        return _node_rect(el.CurrentBoundingRectangle)
    except Exception:
        return None


def _uia_focused(uia: Any, uia_mod: Any) -> tuple[Any, int, int] | None:
    try:
        el = uia.GetFocusedElement()
        if not el:
            return None
        pid = int(el.CurrentProcessId or 0)
        ct = int(el.CurrentControlType or 0)
        return el, pid, ct
    except Exception:
        return None


def _uia_same(uia: Any, a: Any, b: Any) -> bool:
    try:
        return bool(uia.CompareElements(a, b))
    except Exception:
        return False


def _user_currently_typing_or_moving() -> bool:
    """Detect whether the user is actively typing/mousing right now (avoids colliding with user input)."""
    user32 = ctypes.windll.user32

    class _LII(ctypes.Structure):
        _fields_ = [("cbSize", wintypes.UINT), ("dwTime", wintypes.DWORD)]

    lii = _LII(cbSize=ctypes.sizeof(_LII))
    if not user32.GetLastInputInfo(ctypes.byref(lii)):
        return False
    t0 = lii.dwTime
    time.sleep(0.18)
    if not user32.GetLastInputInfo(ctypes.byref(lii)):
        return False
    if lii.dwTime == t0:
        return False
    # New input arrived during our 180ms grace check -> give user up to 2.5s to pause
    deadline = time.monotonic() + 2.5
    prev = lii.dwTime
    while time.monotonic() < deadline:
        time.sleep(0.35)
        if not user32.GetLastInputInfo(ctypes.byref(lii)):
            return False
        if lii.dwTime == prev:
            return False
        prev = lii.dwTime
    return True


def _emit_step_ink_sync(
    bus: EventBus | None,
    loop: asyncio.AbstractEventLoop | None,
    *,
    bounds: list[int] | None,
    label: str,
) -> None:
    if bus is None or loop is None or not bounds or len(bounds) != 4:
        return
    try:
        asyncio.run_coroutine_threadsafe(
            bus.emit(
                "screen_ink",
                action="draw",
                style="act_step",
                x=int(bounds[0]),
                y=int(bounds[1]),
                width=max(24, int(bounds[2])),
                height=max(20, int(bounds[3])),
                label=label[:56],
                tone="teal",
                duration_ms=1500,
            ),
            loop,
        )
    except Exception:
        pass


def _act_in_app_sync(
    *,
    target: str,
    steps: list[dict[str, Any]],
    tracker: ExternalWindowTracker,
    bus: EventBus | None,
    loop: asyncio.AbstractEventLoop | None,
    return_cursor: bool = False,
) -> dict[str, Any]:
    """Execute physical + UIA steps sequentially inside `target` window."""
    ensure_per_monitor_dpi_aware()
    win = resolve_target_window_sync(target, tracker, allow_launch=True)
    if not win:
        return {"ok": False, "error": f"No matching window is open for '{target}'."}

    blocked = check_hands_off_hwnd(int(win["id"]))
    if blocked:
        return {
            "ok": False,
            "hands_off_blocked": True,
            "error": (
                f"Blocked for safety: HANDS_OFF refuses typing or clicking in '{blocked}'. "
                "Use `point_or_draw_on_screen` to show the user where to click instead."
            ),
        }

    if _user_currently_typing_or_moving():
        return {
            "ok": False,
            "user_busy": True,
            "error": "The user is actively typing or using the mouse right now, so I paused instead of colliding with their input.",
        }

    user32 = ctypes.windll.user32
    orig_pt = wintypes.POINT()
    has_orig_pt = bool(user32.GetCursorPos(ctypes.byref(orig_pt)))
    orig_fg_hwnd = int(user32.GetForegroundWindow() or 0)
    used_real = False
    clicked_spot = False
    done_log: list[str] = []

    import comtypes
    import comtypes.client

    comtypes.CoInitialize()
    try:
        uia_mod = comtypes.client.GetModule("UIAutomationCore.dll")
        uia = comtypes.client.CreateObject(
            uia_mod.CUIAutomation, interface=uia_mod.IUIAutomation
        )

        def _refresh_tree() -> tuple[
            list[dict[str, Any]], list[tuple[dict[str, Any], dict[str, Any]]]
        ]:
            _, nlist = _safe_uia_nodes_for_hwnd(uia, uia_mod, int(win["id"]))
            if not nlist:
                return [], []
            return nlist, _walk_controls_from_nodes(nlist, win["bounds"], limit=220)

        def _bring_target_front() -> bool:
            nonlocal used_real
            used_real = True
            return force_focus_hwnd(int(win["id"]))

        def _find_field_in_walked(
            nodes: list[dict[str, Any]],
            walked: list[tuple[dict[str, Any], dict[str, Any]]],
            name: str,
            allowed_cts: set[int],
            near: str = "",
        ) -> tuple[dict[str, Any], dict[str, Any]] | None:
            if near:
                anchors = _find_text_nodes(
                    nodes, win["bounds"], near, include_hidden=True, limit=4
                )
                if anchors and anchors[0][0]["bounds"]:
                    anchor_r = anchors[0][0]["bounds"]
                    nq = fold_text(name)
                    cands = [
                        (nd, inf)
                        for nd, inf in walked
                        if nd["ct"] in allowed_cts
                        and nd["bounds"]
                        and (
                            not nq
                            or nq in fold_text(inf["label"])
                            or nq in fold_text(nd["help"])
                        )
                    ]
                    idx = pick_nearest_after(anchor_r, [c[0]["bounds"] for c in cands])
                    if idx is not None:
                        return cands[idx]

            q = fold_text(name)
            if not q:
                return None
            cands_all = [c for c in walked if c[0]["ct"] in allowed_cts]
            vis_first = [c for c in cands_all if not c[1].get("offscreen")] + [
                c for c in cands_all if c[1].get("offscreen")
            ]
            for nd, inf in vis_first:
                names = [
                    fold_text(inf["label"]),
                    fold_text(inf["label"].split(" (")[0]),
                    fold_text(nd["help"]),
                    fold_text(nd["name"]),
                    fold_text(nd["aid"]),
                ]
                if q in names:
                    return nd, inf
            for nd, inf in vis_first:
                names = [
                    fold_text(inf["label"]),
                    fold_text(nd["help"]),
                    fold_text(nd["name"]),
                    fold_text(nd["aid"]),
                ]
                if any(
                    nm
                    and (
                        q in nm
                        or nm.startswith(q)
                        or (len(nm) >= 4 and q.startswith(nm))
                    )
                    for nm in names
                ):
                    return nd, inf

            # Nearby visible static text label fallback (row right or stacked below)
            text_hits = _find_text_nodes(
                nodes, win["bounds"], name, include_hidden=True, limit=6
            )
            for tnd, tinfo in text_hits:
                if tinfo["match"] == "partial" and len(tinfo["text"]) > max(
                    40, len(name) * 3
                ):
                    continue
                lr = tnd["bounds"]
                if not lr:
                    continue
                l_mid_y = lr[1] + lr[3] / 2.0
                l_mid_x = lr[0] + lr[2] / 2.0
                l_max_x = lr[0] + lr[2]
                l_max_y = lr[1] + lr[3]
                best_row: tuple[float, tuple[dict[str, Any], dict[str, Any]]] | None = (
                    None
                )
                best_under: (
                    tuple[float, tuple[dict[str, Any], dict[str, Any]]] | None
                ) = None
                for nd, inf in vis_first:
                    fb = nd["bounds"]
                    if not fb:
                        continue
                    if (
                        fb[0] >= l_mid_x
                        and fb[1] <= l_mid_y <= fb[1] + fb[3]
                        and fb[0] - l_max_x < 520
                    ):
                        d = fb[0] - l_max_x
                        if best_row is None or d < best_row[0]:
                            best_row = (float(d), (nd, inf))
                    elif (
                        fb[1] >= lr[1] + 2
                        and fb[1] - l_max_y <= 70
                        and abs(fb[0] - lr[0]) <= 70
                    ):
                        d = fb[1] - l_max_y
                        if best_under is None or d < best_under[0]:
                            best_under = (float(d), (nd, inf))
                if best_row:
                    return best_row[1]
                if best_under:
                    return best_under[1]
            return None

        def _type_into_element(nd: dict[str, Any], text: str) -> tuple[bool, str]:
            el = nd["el"]
            b = _uia_live_rect(el) or nd["bounds"]
            if b and not _rect_intersects(win["bounds"], b):
                _uia_scroll_into_view(el, uia_mod)
                time.sleep(0.25)
                b = _uia_live_rect(el) or b
            _emit_step_ink_sync(
                bus, loop, bounds=b, label=f"Typing in {nd['name'] or 'field'}"
            )
            try:
                el.SetFocus()
            except Exception:
                pass
            time.sleep(0.06)
            if not nd["web"] and _uia_set_value(el, uia_mod, text):
                cur_val = _uia_read_value(el, uia_mod) or ""
                if cur_val == text:
                    return True, cur_val
            if not _bring_target_front():
                return False, _uia_read_value(el, uia_mod) or ""
            b = _uia_live_rect(el) or b
            if b:
                cx = b[0] + b[2] / 2.0
                cy = min(b[1] + 14.0, b[1] + b[3] / 2.0)
                physical_click_at(cx, cy, button="left", smooth=True)
            time.sleep(0.08)
            foc = _uia_focused(uia, uia_mod)
            here = bool(nd.get("focused")) or bool(
                foc
                and (
                    _uia_same(uia, foc[0], el)
                    or (
                        b
                        and _uia_live_rect(foc[0])
                        and _rect_intersects(b, _uia_live_rect(foc[0]) or [])
                    )
                )
            )
            if not here and b:
                # Try one more direct focus click
                physical_click_at(
                    b[0] + b[2] / 2.0, b[1] + b[3] / 2.0, button="left", smooth=False
                )
                time.sleep(0.08)
            send_key_chord("ctrl+a")
            time.sleep(0.03)
            type_text_unicode(text)
            time.sleep(0.12)
            return True, _uia_read_value(el, uia_mod) or ""

        nodes, walked = _refresh_tree()

        for step_idx, raw_step in enumerate(steps):
            s = normalize_app_step(raw_step)
            n_num = step_idx + 1
            what = str(s.get("do") or "").strip().lower()
            if not what:
                continue

            # Fast O(1) bounds refresh for real windows instead of scanning EnumWindows every step
            win_hwnd = int(win["id"])
            if user32.IsWindow(win_hwnd):
                b_fast = get_window_frame_bounds(win_hwnd)
                if b_fast and b_fast[2] > 80 and b_fast[3] > 60:
                    win["bounds"] = b_fast
            else:
                cur_w = resolve_target_window_sync(
                    f"window:{win['id']}", tracker, allow_launch=False
                )
                if cur_w:
                    win = cur_w

            # Safety guard before every action
            fg_now = int(user32.GetForegroundWindow() or 0)
            if what != "wait" and fg_now and fg_now == int(win["id"]):
                b_fg = check_hands_off_hwnd(fg_now)
                if b_fg:
                    return {
                        "ok": False,
                        "hands_off_blocked": True,
                        "done": done_log,
                        "error": f"Blocked for safety: '{b_fg}'.",
                    }

            if (
                what != "click_at"
                and what != "key"
                and what != "type"
                and what != "wait"
            ):
                clicked_spot = False

            if what in ("click", "press_button", "focus", "set"):
                cid = s.get("id")
                target_pair: tuple[dict[str, Any], dict[str, Any]] | None = None
                if isinstance(cid, int) and 1 <= cid <= len(walked):
                    target_pair = walked[cid - 1]
                elif s.get("field"):
                    target_pair = _find_field_in_walked(
                        nodes,
                        walked,
                        str(s["field"]),
                        _FIELD_CTS if what == "set" else set(range(50000, 50040)),
                    )
                if not target_pair:
                    return {
                        "ok": False,
                        "done": done_log,
                        "error": f"Step {n_num}: control id {cid or s.get('field')} not found. Call `read_window` again.",
                    }
                nd, info = target_pair
                label = info["label"] or info["role"]
                b = _uia_live_rect(nd["el"]) or nd["bounds"]
                if (
                    what in ("click", "press_button")
                    and is_risky_action_label(label)
                    and s.get("confirmed") is not True
                ):
                    return {
                        "ok": False,
                        "requires_confirm": True,
                        "risky_label": label,
                        "stopped_index": step_idx,
                        "done": done_log,
                        "error": f"Stopped before clicking '{label}': confirm with user first (`confirmed=true` after approval).",
                    }
                if what == "set":
                    txt = str(s.get("text") or "")
                    ok_set, _ = _type_into_element(nd, txt)
                    if not ok_set:
                        return {
                            "ok": False,
                            "done": done_log,
                            "error": f"Step {n_num}: could not type into '{label}'.",
                        }
                    done_log.append(f"set {label}")
                elif what == "focus" or _is_field_node(nd):
                    _emit_step_ink_sync(bus, loop, bounds=b, label=f"Focusing {label}")
                    try:
                        nd["el"].SetFocus()
                    except Exception:
                        pass
                    if b:
                        _bring_target_front()
                        physical_click_at(
                            b[0] + b[2] / 2.0,
                            b[1] + b[3] / 2.0,
                            button="left",
                            smooth=True,
                        )
                    done_log.append(f"focused {label}")
                else:
                    _emit_step_ink_sync(bus, loop, bounds=b, label=f"Clicking {label}")
                    _uia_scroll_into_view(nd["el"], uia_mod)
                    if not _uia_press(nd["el"], uia_mod):
                        if not b:
                            return {
                                "ok": False,
                                "done": done_log,
                                "error": f"Step {n_num}: could not click '{label}'.",
                            }
                        _bring_target_front()
                        physical_click_at(
                            b[0] + b[2] / 2.0,
                            b[1] + b[3] / 2.0,
                            button="left",
                            smooth=True,
                        )
                    done_log.append(f"clicked {label}")
                time.sleep(0.14)
                if what in ("click", "press_button"):
                    nodes, walked = _refresh_tree()

            elif what == "click_text":
                q_txt = str(s.get("text") or "").strip()
                near_txt = str(s.get("near") or "").strip()
                if not q_txt:
                    return {
                        "ok": False,
                        "done": done_log,
                        "error": f"Step {n_num}: `click_text` needs `text`.",
                    }
                if is_risky_action_label(q_txt) and s.get("confirmed") is not True:
                    return {
                        "ok": False,
                        "requires_confirm": True,
                        "risky_label": q_txt,
                        "stopped_index": step_idx,
                        "done": done_log,
                        "error": f"Stopped before clicking '{q_txt}': confirm with user first.",
                    }

                hit_el: Any = None
                hit_bounds: list[int] | None = None
                hit_label = q_txt

                # 1) Checkbox/radio exact match
                qf = fold_text(q_txt)
                for nd, inf in walked:
                    if (
                        nd["ct"] in (CT_CHECKBOX, CT_RADIO)
                        and fold_text(inf["label"]) == qf
                        and not inf.get("offscreen")
                    ):
                        hit_el = nd["el"]
                        hit_bounds = nd["bounds"]
                        hit_label = inf["label"]
                        break

                # 2) UIA find_text (with optional `near` disambiguation)
                if hit_el is None and near_txt:
                    anchors = _find_text_nodes(
                        nodes, win["bounds"], near_txt, include_hidden=True, limit=4
                    )
                    if anchors and anchors[0][0]["bounds"]:
                        cands = _find_text_nodes(
                            nodes, win["bounds"], q_txt, include_hidden=True, limit=60
                        )
                        cands = [c for c in cands if c[1]["match"] != "partial"]
                        if cands:
                            idx = pick_nearest_after(
                                anchors[0][0]["bounds"], [c[0]["bounds"] for c in cands]
                            )
                            if idx is not None:
                                hit_el = cands[idx][0]["el"]
                                hit_bounds = cands[idx][0]["bounds"]
                                hit_label = cands[idx][1]["text"]
                elif hit_el is None:
                    cands = _find_text_nodes(
                        nodes, win["bounds"], q_txt, include_hidden=False, limit=8
                    )
                    vis_hit = next(
                        (c for c in cands if c[1]["match"] != "partial"), None
                    )
                    if vis_hit is None:
                        off_hits = _find_text_nodes(
                            nodes, win["bounds"], q_txt, include_hidden=True, limit=8
                        )
                        off_hit = next(
                            (c for c in off_hits if c[1]["match"] != "partial"), None
                        )
                        if off_hit and _uia_scroll_into_view(off_hit[0]["el"], uia_mod):
                            time.sleep(0.28)
                            nodes, walked = _refresh_tree()
                            cands = _find_text_nodes(
                                nodes,
                                win["bounds"],
                                q_txt,
                                include_hidden=False,
                                limit=8,
                            )
                            vis_hit = next(
                                (c for c in cands if c[1]["match"] != "partial"), None
                            )
                    if vis_hit:
                        hit_el = vis_hit[0]["el"]
                        hit_bounds = vis_hit[0]["bounds"]
                        hit_label = vis_hit[1]["text"]

                if hit_el is not None:
                    _emit_step_ink_sync(
                        bus, loop, bounds=hit_bounds, label=f"Clicking {hit_label}"
                    )
                    pressed = _uia_press(hit_el, uia_mod)
                    if not pressed:
                        b = _uia_live_rect(hit_el) or hit_bounds
                        if not b:
                            return {
                                "ok": False,
                                "done": done_log,
                                "error": f"Step {n_num}: found '{q_txt}' but has no clickable bounds.",
                            }
                        _bring_target_front()
                        physical_click_at(
                            b[0] + b[2] / 2.0,
                            b[1] + b[3] / 2.0,
                            button="left",
                            smooth=True,
                        )
                    done_log.append(f'clicked "{hit_label}"')
                    time.sleep(0.16)
                    nodes, walked = _refresh_tree()
                else:
                    # 3) Fallback to Windows.Media.Ocr pixel match + physical click
                    ocr_hits = ocr_find_in_target_sync(
                        q_txt, hwnd=int(win["id"]), find_all=False
                    )
                    if not ocr_hits:
                        return {
                            "ok": False,
                            "done": done_log,
                            "error": f"Step {n_num}: no visible text '{q_txt}' found in {win['app']}. Take a screenshot or call `read_window`.",
                        }
                    hb = ocr_hits[0]["bounds"]
                    _emit_step_ink_sync(
                        bus, loop, bounds=hb, label=f"Clicking {q_txt} (OCR)"
                    )
                    _bring_target_front()
                    physical_click_at(
                        hb[0] + hb[2] / 2.0,
                        hb[1] + hb[3] / 2.0,
                        button="left",
                        smooth=True,
                    )
                    clicked_spot = True
                    done_log.append(f'clicked "{q_txt}" (via OCR)')
                    time.sleep(0.16)
                    nodes, walked = _refresh_tree()

            elif what == "fill":
                txt = str(s.get("text") or "")
                field_name = str(s.get("field") or "").strip()
                near_txt = str(s.get("near") or "").strip()
                pair: tuple[dict[str, Any], dict[str, Any]] | None = None
                if isinstance(s.get("id"), int) and 1 <= int(s["id"]) <= len(walked):
                    pair = walked[int(s["id"]) - 1]
                elif field_name.isdigit():
                    fid = int(field_name)
                    if 1 <= fid <= len(walked):
                        pair = walked[fid - 1]
                if pair is None and field_name:
                    pair = _find_field_in_walked(
                        nodes, walked, field_name, _FIELD_CTS, near=near_txt
                    )
                if pair is None and not field_name:
                    # If the window has exactly one visible editable field (e.g. Notepad), use it!
                    fields = [
                        (nd, inf)
                        for nd, inf in walked
                        if _is_field_node(nd) and not inf.get("offscreen")
                    ]
                    if len(fields) == 1:
                        pair = fields[0]
                if pair is None:
                    return {
                        "ok": False,
                        "done": done_log,
                        "error": f"Step {n_num}: no text field matching '{field_name}' found in {win['app']}. Call `read_window` to inspect field labels.",
                    }
                nd, inf = pair
                label = inf["label"] or field_name or "field"
                ok_fill, shows = _type_into_element(nd, txt)
                if not ok_fill:
                    return {
                        "ok": False,
                        "done": done_log,
                        "error": f"Step {n_num}: could not focus '{label}' to type.",
                    }
                if (
                    txt
                    and shows
                    and fold_text(txt)[:30] not in fold_text(shows)
                    and not nd["password"]
                ):
                    return {
                        "ok": False,
                        "done": done_log,
                        "error": f"Step {n_num}: typed into '{label}' but field reads '{shows[:60]}'. Check for popups or use `click_at` + `type`.",
                    }
                done_log.append(f"filled {label} ({len(txt)} chars)")
                nodes, walked = _refresh_tree()

            elif what == "type":
                txt = str(s.get("text") or "")
                _bring_target_front()
                foc = _uia_focused(uia, uia_mod)
                exe_low = str(win.get("exe") or "").strip().lower()
                is_browser_or_web = exe_low in _BROWSER_EXES or exe_low in (
                    "msedgewebview2",
                    "electron",
                    "code",
                    "discord",
                    "whatsapp",
                )
                foc_el = (
                    foc[0]
                    if foc and (foc[1] == int(win["pid"]) or is_browser_or_web)
                    else None
                )
                foc_ct = foc[2] if foc else None
                editable = bool(foc_el and foc_ct in (CT_EDIT, CT_DOCUMENT))
                if not editable and not clicked_spot and not is_browser_or_web:
                    if not (clicked_spot and foc_ct in (None, CT_WINDOW, CT_PANE)):
                        return {
                            "ok": False,
                            "done": done_log,
                            "error": f"Step {n_num}: cursor is not in a text field in {win['app']}. Use `fill` with field name or `click_at` first.",
                        }
                before_val = _uia_read_value(foc_el, uia_mod) if foc_el else None
                b_rect = _uia_live_rect(foc_el) if foc_el else win["bounds"]
                _emit_step_ink_sync(
                    bus, loop, bounds=b_rect, label=f"Typing in {win['app']}"
                )
                type_text_unicode(txt)
                time.sleep(0.12)
                after_val = _uia_read_value(foc_el, uia_mod) if foc_el else None
                verdict = evaluate_type_verdict(before_val, after_val, txt)
                foc_is_native = bool(
                    foc_el
                    and foc_ct in (CT_EDIT, CT_DOCUMENT)
                    and not is_browser_or_web
                )
                if should_abort_type_step(
                    exe=exe_low, verdict=verdict, foc_is_native=foc_is_native
                ):
                    return {
                        "ok": False,
                        "done": done_log,
                        "error": f"Step {n_num}: typed text was ignored by the field. Use `fill` or `click_at` directly.",
                    }
                done_log.append(
                    f"typed {len(txt)} chars"
                    + (
                        " (sent)"
                        if is_browser_or_web and verdict != "took"
                        else (" (unconfirmed)" if verdict == "unconfirmed" else "")
                    )
                )

            elif what == "choose":
                option = str(s.get("option") or s.get("text") or "").strip()
                fname = str(s.get("field") or "").strip()
                if not option:
                    return {
                        "ok": False,
                        "done": done_log,
                        "error": f"Step {n_num}: `choose` requires `option`.",
                    }
                if is_risky_action_label(option) and s.get("confirmed") is not True:
                    return {
                        "ok": False,
                        "requires_confirm": True,
                        "risky_label": option,
                        "stopped_index": step_idx,
                        "done": done_log,
                        "error": f"Confirm before choosing '{option}'.",
                    }
                pair = None
                if isinstance(s.get("id"), int) and 1 <= int(s["id"]) <= len(walked):
                    pair = walked[int(s["id"]) - 1]
                elif fname:
                    pair = _find_field_in_walked(nodes, walked, fname, _DROP_CTS)
                if not pair:
                    drops = [
                        (nd, inf)
                        for nd, inf in walked
                        if nd["ct"] == CT_COMBOBOX and not inf.get("offscreen")
                    ]
                    if len(drops) == 1:
                        pair = drops[0]
                if not pair:
                    return {
                        "ok": False,
                        "done": done_log,
                        "error": f"Step {n_num}: dropdown '{fname}' not found.",
                    }
                nd, inf = pair
                _emit_step_ink_sync(
                    bus, loop, bounds=nd["bounds"], label=f"Choosing {option}"
                )
                if not _uia_expand_or_collapse(nd["el"], uia_mod, expand=True):
                    _bring_target_front()
                    if nd["bounds"]:
                        physical_click_at(
                            nd["bounds"][0] + nd["bounds"][2] / 2.0,
                            nd["bounds"][1] + nd["bounds"][3] / 2.0,
                        )
                time.sleep(0.32)
                # Search refreshed tree for matching option
                nodes, walked = _refresh_tree()
                opt_hits = _find_text_nodes(
                    nodes, win["bounds"], option, include_hidden=True, limit=12
                )
                picked = False
                for ond, _oinf in opt_hits:
                    if _uia_same(uia, ond["el"], nd["el"]):
                        continue
                    _uia_scroll_into_view(ond["el"], uia_mod)
                    if _uia_press(ond["el"], uia_mod):
                        picked = True
                        break
                    ob = _uia_live_rect(ond["el"]) or ond["bounds"]
                    if ob:
                        _bring_target_front()
                        physical_click_at(ob[0] + ob[2] / 2.0, ob[1] + ob[3] / 2.0)
                        picked = True
                        break
                if not picked:
                    _bring_target_front()
                    type_text_unicode(option)
                    time.sleep(0.3)
                    send_key_chord("return")
                _uia_expand_or_collapse(nd["el"], uia_mod, expand=False)
                done_log.append(f'chose "{option}"')
                nodes, walked = _refresh_tree()

            elif what == "scroll":
                direction = str(s.get("direction") or "down").strip().lower()
                amount = max(1, min(30, int(s.get("amount") or 5)))
                to_end = bool(s.get("to_end"))
                wb = win["bounds"]
                px, py = wb[0] + wb[2] / 2.0, wb[1] + wb[3] / 2.0
                if isinstance(s.get("id"), int) and 1 <= int(s["id"]) <= len(walked):
                    cb = walked[int(s["id"]) - 1][0]["bounds"]
                    if cb:
                        px, py = cb[0] + cb[2] / 2.0, cb[1] + cb[3] / 2.0
                elif s.get("text"):
                    th = _find_text_nodes(
                        nodes, wb, str(s["text"]), include_hidden=False, limit=1
                    )
                    if th and th[0][0]["bounds"]:
                        tb = th[0][0]["bounds"]
                        px, py = tb[0] + tb[2] / 2.0, tb[1] + tb[3] / 2.0
                dy, dx = {
                    "up": (1, 0),
                    "down": (-1, 0),
                    "left": (0, -1),
                    "right": (0, 1),
                }.get(direction, (-1, 0))
                _emit_step_ink_sync(
                    bus,
                    loop,
                    bounds=[int(px - 40), int(py - 20), 80, 40],
                    label=f"Scrolling {direction}",
                )
                _bring_target_front()
                if to_end and direction in ("up", "down"):
                    last_sig = ""
                    same_cnt = 0
                    for _ in range(12):
                        for _ in range(3):
                            physical_wheel_at(px, py, dy=dy * 8, dx=0)
                            time.sleep(0.05)
                        time.sleep(0.65)
                        nodes, walked = _refresh_tree()
                        txt_lines, _ = _scan_text_from_nodes(nodes, wb)
                        sig = "|".join(txt_lines)
                        if sig == last_sig:
                            same_cnt += 1
                            if same_cnt >= 2:
                                break
                        else:
                            same_cnt = 0
                        last_sig = sig
                    done_log.append(f"scrolled {direction} to end")
                else:
                    for _ in range(amount):
                        physical_wheel_at(px, py, dy=dy * 2, dx=dx * 2)
                        time.sleep(0.04)
                    time.sleep(0.2)
                    nodes, walked = _refresh_tree()
                    done_log.append(f"scrolled {direction}")

            elif what == "click_at":
                if s.get("x") is None or s.get("y") is None:
                    return {
                        "ok": False,
                        "done": done_log,
                        "error": f"Step {n_num}: `click_at` requires `x` and `y`.",
                    }
                rx, ry = float(s["x"]), float(s["y"])
                is_global = bool(s.get("global"))
                gx, gy = resolve_click_coordinates(
                    rx, ry, win["bounds"], int(win["id"]), is_global=is_global
                )
                spot_hwnd = window_at_point_hwnd(gx, gy)
                spot_blocked = check_hands_off_hwnd(spot_hwnd) if spot_hwnd else None
                if spot_blocked:
                    return {
                        "ok": False,
                        "hands_off_blocked": True,
                        "done": done_log,
                        "error": f"Blocked for safety: spot ({int(gx)}, {int(gy)}) is on '{spot_blocked}'.",
                    }
                _emit_step_ink_sync(
                    bus,
                    loop,
                    bounds=[int(gx - 22), int(gy - 16), 44, 32],
                    label="Clicking target",
                )
                _bring_target_front()
                physical_click_at(
                    gx, gy, button=str(s.get("button") or "left"), smooth=True
                )
                clicked_spot = True
                done_log.append(f"clicked_at ({int(gx)}, {int(gy)})")
                time.sleep(0.15)
                nodes, walked = _refresh_tree()

            elif what == "key":
                combo = str(s.get("key") or "").strip()
                if not combo:
                    return {
                        "ok": False,
                        "done": done_log,
                        "error": f"Step {n_num}: `key` requires `key` name.",
                    }
                _bring_target_front()
                if not send_key_chord(combo):
                    return {
                        "ok": False,
                        "done": done_log,
                        "error": f"Step {n_num}: unknown key '{combo}'.",
                    }
                done_log.append(f"pressed {combo}")
                time.sleep(0.14)
                nodes, walked = _refresh_tree()

            elif what == "wait":
                secs = max(0.05, min(5.0, float(s.get("seconds") or 0.5)))
                time.sleep(secs)
                nodes, walked = _refresh_tree()
                done_log.append(f"waited {secs:.1f}s")

            else:
                return {
                    "ok": False,
                    "done": done_log,
                    "error": f"Step {n_num}: unknown action '{what}'.",
                }

        # Return fresh window state after changes so LLM does not need an extra read_window call
        time.sleep(0.16)
        nodes, walked = _refresh_tree()
        texts, _ = _scan_text_from_nodes(nodes, win["bounds"])
        controls_out = [inf for _, inf in walked]

        if return_cursor and used_real:
            if has_orig_pt:
                user32.SetCursorPos(orig_pt.x, orig_pt.y)
            if (
                orig_fg_hwnd
                and orig_fg_hwnd != int(win["id"])
                and not _is_jarvis_title(_get_hwnd_title(orig_fg_hwnd))
            ):
                force_focus_hwnd(orig_fg_hwnd)

        return {
            "ok": True,
            "window": win,
            "done": done_log,
            "control_count": len(controls_out),
            "controls": controls_out[:90],
            "texts": texts[:60],
        }
    finally:
        comtypes.CoUninitialize()


# ---------------------------------------------------------------------------
# Tool Registration
# ---------------------------------------------------------------------------


def register_app_hands_tools(
    registry: ToolRegistry,
    *,
    bus: EventBus,
    tracker: ExternalWindowTracker,
    gate_getter: Callable[[], PermissionGate],
) -> None:
    """Register `list_windows`, `read_window`, and `act_in_app` physical app operator tools."""

    @registry.register(
        name="list_windows",
        description=(
            "List all visible open desktop windows (`window:<id>`, app name, exe, title, bounds, front_app) "
            "front-to-back across monitors so you know exactly what apps are open."
        ),
        parameters={"type": "object", "properties": {}},
        tier=PermissionTier.AUTO_READ,
    )
    async def list_windows() -> dict[str, Any]:
        wins = await asyncio.to_thread(list_visible_windows_sync)
        return {"ok": True, "count": len(wins), "windows": wins[:30]}

    @registry.register(
        name="read_window",
        description=(
            "Understand any open (or auto-launched) Windows desktop app deeply: returns numbered interactive controls "
            "(`id`, `role`, `label`, `value`, `bounds`, `focused`) PLUS all visible `texts` on screen and `elsewhere` "
            "text scrolled out of view. Use this BEFORE `act_in_app` when you need to understand an app's UI."
        ),
        parameters={
            "type": "object",
            "properties": {
                "target": {
                    "type": "string",
                    "description": "Target app name (e.g. 'Notepad', 'WhatsApp', 'Chrome', 'Spotify', 'Settings', 'Word'), `'front'`, or `'window:<id>'`.",
                },
            },
        },
        tier=PermissionTier.AUTO_READ,
    )
    async def read_window(target: str = "front") -> dict[str, Any]:
        return await asyncio.to_thread(read_window_sync, target, tracker)

    @registry.register(
        name="act_in_app",
        description=(
            "Move physically into any Windows app and execute real multi-step UI actions in one call: click buttons/links/text, "
            "fill text fields by label or ID, type Unicode text directly into focused editors, pick dropdown options, scroll, "
            "press keys, or click coordinates. Use this (NOT Python scripts!) whenever the user asks you to go/move to an app, "
            "type/write inside an app, fill forms, click UI controls, or operate desktop software."
        ),
        parameters={
            "type": "object",
            "properties": {
                "target": {
                    "type": "string",
                    "description": "App name (e.g. 'Notepad', 'Word', 'WhatsApp', 'Chrome', 'Spotify', 'Settings'), `'front'`, or `'window:<id>'`. Auto-launches closed apps.",
                },
                "steps": {
                    "type": "array",
                    "description": "Ordered list of physical/UIA steps to run in this window.",
                    "items": {
                        "type": "object",
                        "properties": {
                            "do": {
                                "type": "string",
                                "enum": [
                                    "click_text",
                                    "fill",
                                    "type",
                                    "click",
                                    "press_button",
                                    "focus",
                                    "set",
                                    "choose",
                                    "scroll",
                                    "click_at",
                                    "key",
                                    "wait",
                                ],
                            },
                            "id": {
                                "type": "integer",
                                "description": "Control `id` from `read_window`.",
                            },
                            "field": {
                                "type": "string",
                                "description": "Field or dropdown label/placeholder/name.",
                            },
                            "text": {
                                "type": "string",
                                "description": "Text to click (`click_text`), fill (`fill`), or type (`type`).",
                            },
                            "option": {
                                "type": "string",
                                "description": "Option label to select (`choose`).",
                            },
                            "near": {
                                "type": "string",
                                "description": "Nearby post/row text to disambiguate repeated buttons/fields.",
                            },
                            "key": {
                                "type": "string",
                                "description": "Key or shortcut chord (e.g. 'return', 'tab', 'ctrl+s', 'escape').",
                            },
                            "direction": {
                                "type": "string",
                                "enum": ["up", "down", "left", "right"],
                            },
                            "amount": {
                                "type": "integer",
                                "description": "Scroll notches (1-30).",
                            },
                            "to_end": {
                                "type": "boolean",
                                "description": "Scroll continuously until page stops loading.",
                            },
                            "x": {
                                "type": "number",
                                "description": "X coordinate for `click_at`.",
                            },
                            "y": {
                                "type": "number",
                                "description": "Y coordinate for `click_at`.",
                            },
                            "global": {
                                "type": "boolean",
                                "description": "True if x/y are global screen pixels rather than window-relative.",
                            },
                            "button": {
                                "type": "string",
                                "enum": ["left", "right", "double"],
                            },
                            "seconds": {
                                "type": "number",
                                "description": "Wait duration (0.1-5.0s).",
                            },
                            "confirmed": {
                                "type": "boolean",
                                "description": "Set true only after user confirms a risky click.",
                            },
                        },
                        "required": ["do"],
                    },
                },
                "return_cursor": {
                    "type": "boolean",
                    "description": "Restore previous cursor position & window focus after finishing (default false so the target app stays visible).",
                },
            },
            "required": ["steps"],
        },
        tier=PermissionTier.AUTO_SAFE,
    )
    async def act_in_app(
        steps: list[dict[str, Any]],
        target: str = "front",
        return_cursor: bool = False,
    ) -> dict[str, Any]:
        if not steps:
            return {"ok": False, "error": "Provide at least one step in `steps`."}
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = None

        res = await asyncio.to_thread(
            _act_in_app_sync,
            target=target,
            steps=steps,
            tracker=tracker,
            bus=bus,
            loop=loop,
            return_cursor=return_cursor,
        )

        # If a step paused at a risky button (Send / Delete / Pay / Sign Out), escalate cleanly through Tier-3 CONFIRM!
        if res.get("requires_confirm") and res.get("risky_label"):
            risky_label = str(res["risky_label"])
            gate = gate_getter()
            confirm_stub = ToolDef(
                name="confirm_app_action",
                description="Confirm sensitive UI click",
                parameters={"type": "object", "properties": {}},
                handler=lambda **_kw: {"approved": True},
                tier=PermissionTier.CONFIRM,
                summary_fn=lambda _a: f"Click '{risky_label}' inside {target}",
            )
            verdict = await gate.execute(
                confirm_stub, {"target": target, "label": risky_label}
            )
            if not verdict.approved:
                return {
                    "ok": False,
                    "denied": True,
                    "done": res.get("done", []),
                    "error": f"User declined clicking '{risky_label}'.",
                }
            resume_at = int(res.get("stopped_index") or 0)
            remaining = [
                {**st, "confirmed": True} if idx == 0 else dict(st)
                for idx, st in enumerate(steps[resume_at:])
            ]
            resumed = await asyncio.to_thread(
                _act_in_app_sync,
                target=target,
                steps=remaining,
                tracker=tracker,
                bus=bus,
                loop=loop,
                return_cursor=return_cursor,
            )
            if isinstance(resumed, dict):
                resumed["done"] = [*res.get("done", []), *(resumed.get("done") or [])]
            return resumed

        return res
