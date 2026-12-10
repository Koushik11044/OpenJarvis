"""VoiceOS-Class 1-Key Smart Context Router + 100% Hookless `Right Alt` Hold-to-Talk & Double-Tap Hands-Free.

Uses read-only `GetAsyncKeyState(VK_RMENU)` polling instead of `SetWindowsHookExW(WH_KEYBOARD_LL)` so
JARVIS NEVER intercepts, delays, or blocks physical keystrokes anywhere on Windows.
"""

from __future__ import annotations

import asyncio
import ctypes
import logging
import re
import threading
import time
from typing import Any, Callable, Coroutine

import numpy as np

from openjarvis.voice_desktop.audio_utils import (
    frame_rms,
    mic_meter_level,
    pcm16_to_wav,
)
from openjarvis.voice_desktop.dictation import DictationController
from openjarvis.win32_hands.bus import EventBus
from openjarvis.win32_hands.config import JarvisConfig
from openjarvis.win32_hands.desktop_agent import ExternalWindowTracker

logger = logging.getLogger("jarvis.smart_trigger")

_AGENT_PREFIX_RE = re.compile(r"^(?:hey\s+)?jarvis[\s,.:!-]*(.+)$", re.I | re.S)
_REWRITE_VERB_RE = re.compile(
    r"^(?:please\s+)?(?:rewrite|polish|fix\s+grammar|summarize|translate|shorten|expand|make\s+(?:this|it)|turn\s+(?:this|it)\s+into|convert\s+(?:this|it)|format\s+(?:this|it))\b",
    re.I,
)

_VK_RMENU = (
    0xA5  # Right Alt (also maps to AltGr = LControl + RMenu on en-IN / intl layouts)
)
_VK_LCONTROL = 0xA2
_VK_RCONTROL = 0xA3
_VK_LMENU = 0xA4
_VK_SHIFT = 0x10
_VK_TAB = 0x09
_VK_DELETE = 0x2E
_VK_LWIN = 0x5B
_VK_RWIN = 0x5C
_VK_F4 = 0x73
_VK_V = 0x56
_BLOCKING_CHORD_VKS = (_VK_SHIFT, _VK_LWIN, _VK_RWIN, _VK_TAB, _VK_DELETE, _VK_F4)
_TYPING_CHORD_VKS = (
    _VK_LMENU,
    *range(0x30, 0x3A),  # 0-9
    *range(0x41, 0x5B),  # A-Z
    0xBA,
    0xBB,
    0xBC,
    0xBD,
    0xBE,
    0xBF,
    0xC0,
    0xDB,
    0xDC,
    0xDD,
    0xDE,
)

_SMART_TRIGGER_VKS = {
    "right_alt": _VK_RMENU,
    "right_ctrl": _VK_RCONTROL,
    "f8": 0x77,
    "caps_lock": 0x14,
}

_TRIGGER_KEY_LABELS = {
    "right_alt": "Right Alt",
    "right_ctrl": "Right Ctrl",
    "f8": "F8",
    "caps_lock": "Caps Lock",
}


def is_altgr_typing_chord_down(user32: Any) -> bool:
    """Detect active alphanumeric/punctuation or Left Alt chords to avoid AltGr false triggers."""
    try:
        return any(
            bool(user32.GetAsyncKeyState(vk) & 0x8000) for vk in _TYPING_CHORD_VKS
        )
    except Exception:
        return False


def resolve_smart_key_effective_down(
    *,
    primary_down: bool,
    lctrl_down: bool,
    blocking_chord_down: bool,
    lctrl_preheld: bool,
    using_right_alt: bool = True,
) -> bool:
    """Detect physical Right Alt even on Windows en-IN/AltGr layouts (which pair LControl+RMenu)."""
    if not primary_down or blocking_chord_down:
        return False
    if using_right_alt and lctrl_down and lctrl_preheld:
        return False
    return True


def inspect_focused_surface_sync() -> dict[str, Any]:
    """Query UIAutomation in <8ms to detect if the focused element is an editable text input or has selected text."""
    try:
        import comtypes
        import comtypes.client

        comtypes.CoInitialize()
        try:
            uia_mod = comtypes.client.GetModule("UIAutomationCore.dll")
            uia = comtypes.client.CreateObject(
                uia_mod.CUIAutomation, interface=uia_mod.IUIAutomation
            )
            el = uia.GetFocusedElement()
            if not el:
                return {"is_editable": False, "has_selection": False, "control_type": 0}

            ctype = int(el.CurrentControlType or 0)
            # 50004=Edit, 50030=Document
            is_editable = ctype in (50004, 50030)
            if not is_editable:
                vp = el.GetCurrentPattern(10002)  # UIA_ValuePatternId
                if vp:
                    try:
                        val_iface = vp.QueryInterface(uia_mod.IUIAutomationValuePattern)
                        is_editable = not bool(val_iface.CurrentIsReadOnly)
                    except Exception:
                        pass

            has_selection = False
            tp = el.GetCurrentPattern(10014)  # UIA_TextPatternId
            if tp:
                try:
                    txt_iface = tp.QueryInterface(uia_mod.IUIAutomationTextPattern)
                    ranges = txt_iface.GetSelection()
                    if ranges and ranges.Length > 0:
                        sel_txt = (ranges.GetElement(0).GetText(120) or "").strip()
                        has_selection = len(sel_txt) > 0
                except Exception:
                    pass

            return {
                "is_editable": is_editable,
                "has_selection": has_selection,
                "control_type": ctype,
            }
        finally:
            comtypes.CoUninitialize()
    except Exception:
        return {"is_editable": False, "has_selection": False, "control_type": 0}


def classify_smart_voice_intent(
    transcript: str, *, is_editable: bool, has_selection: bool
) -> tuple[str, str]:
    """Decide ('agent' | 'rewrite' | 'dictate', payload_text) from focus context + speech."""
    cleaned = transcript.strip()
    if not cleaned:
        return "none", ""

    m_agent = _AGENT_PREFIX_RE.match(cleaned)
    if m_agent:
        return "agent", m_agent.group(1).strip()

    if has_selection and _REWRITE_VERB_RE.match(cleaned):
        return "rewrite", cleaned

    if is_editable:
        return "dictate", cleaned

    return "agent", cleaned


class SmartHoldTrigger:
    """100% Hookless `Right Alt` monitor via `GetAsyncKeyState` (0% risk of blocking OS keyboard input)."""

    def __init__(
        self,
        *,
        config: JarvisConfig,
        bus: EventBus,
        tracker: ExternalWindowTracker,
        dictation: DictationController,
        on_agent_command: Callable[[str], Coroutine[Any, Any, Any]],
        on_barge_in: Callable[[], Coroutine[Any, Any, Any]] | None = None,
        mic_release_fn: Callable[[float], Any] | None = None,
    ) -> None:
        self.config = config
        self.bus = bus
        self.tracker = tracker
        self.dictation = dictation
        self.on_agent_command = on_agent_command
        self.on_barge_in = on_barge_in
        self.mic_release_fn = mic_release_fn

        self._loop: asyncio.AbstractEventLoop | None = None
        self._poll_thread: threading.Thread | None = None
        self._running = False

        # Key state machine
        self._key_down = False
        self._press_time = 0.0
        self._last_tap_up_time = 0.0
        self._hands_free_locked = False
        self._ignore_next_release = False
        self._lctrl_only_since: float | None = None

        # Audio capture state
        self._capturing = False
        self._capture_id = 0
        self._dispatch_capture_id = 0
        self._stream_lock = threading.Lock()
        self._frames_lock = threading.Lock()
        self._frames: list[np.ndarray] = []
        self._cap_start = 0.0
        self._surface_ctx: dict[str, Any] = {
            "is_editable": False,
            "has_selection": False,
        }
        self._surface_ready = threading.Event()
        self._target_hwnd = 0
        self._target_title = ""

    def start(self, loop: asyncio.AbstractEventLoop) -> None:
        if self._running:
            return
        self._running = True
        self._loop = loop
        self._poll_thread = threading.Thread(
            target=self._poll_key_state_loop,
            daemon=True,
            name="jarvis-right-alt-poller",
        )
        self._poll_thread.start()

    def stop(self) -> None:
        self._running = False
        self._capturing = False

    def _trigger_label(self) -> str:
        key_name = (self.config.smart_trigger_key or "right_alt").strip().lower()
        return _TRIGGER_KEY_LABELS.get(key_name, "Right Alt")

    def cancel_active(self) -> bool:
        """Abort any active hold or hands-free capture cleanly (prevents mic contention)."""
        was_active = bool(self._capturing or self._hands_free_locked or self._key_down)
        self._capture_id += 1
        self._capturing = False
        self._hands_free_locked = False
        self._key_down = False
        self._ignore_next_release = False
        with self._frames_lock:
            self._frames = []
        return was_active

    def process_key_state_tick(self, is_down: bool, now: float) -> str | None:
        """Pure state-machine transition for a single poll tick (returns transition name for testing)."""
        if is_down and not self._key_down:
            self._key_down = True
            self._press_time = now
            if self._hands_free_locked:
                self._hands_free_locked = False
                self._ignore_next_release = True
                self._finish_capture_and_route()
                return "hands_free_stop"
            if (now - self._last_tap_up_time) <= 0.32:
                self._hands_free_locked = True
                self._begin_capture(hands_free=True)
                return "hands_free_start"
            self._begin_capture(hands_free=False)
            return "hold_start"

        if not is_down and self._key_down:
            self._key_down = False
            if self._ignore_next_release:
                self._ignore_next_release = False
                return None
            held = now - self._press_time
            if not self._hands_free_locked:
                if held < 0.24:
                    self._last_tap_up_time = now
                    self._capturing = False
                    with self._frames_lock:
                        self._frames = []
                    if self._loop:
                        asyncio.run_coroutine_threadsafe(
                            self.bus.set_status(
                                "idle",
                                "Ready",
                                dnd=self.config.runtime.dnd_enabled,
                                tts=self.config.runtime.tts_enabled,
                                wake_word=self.config.runtime.wake_word_enabled,
                            ),
                            self._loop,
                        )
                    return "tap_armed"
                self._finish_capture_and_route()
                return "hold_release_dispatch"
        return None

    def _poll_key_state_loop(self) -> None:
        user32 = ctypes.windll.user32
        user32.GetAsyncKeyState.argtypes = [ctypes.c_int]
        user32.GetAsyncKeyState.restype = ctypes.c_short

        while self._running:
            try:
                if self.config.runtime.hold_key_enabled:
                    now = time.monotonic()
                    key_name = (
                        (self.config.smart_trigger_key or "right_alt").strip().lower()
                    )
                    primary_vk = _SMART_TRIGGER_VKS.get(key_name, _VK_RMENU)
                    primary_down = bool(user32.GetAsyncKeyState(primary_vk) & 0x8000)
                    lctrl_down = bool(user32.GetAsyncKeyState(_VK_LCONTROL) & 0x8000)

                    # Track whether Left Ctrl was already held BEFORE Right Alt (intentional Ctrl+Alt chord)
                    if lctrl_down and not primary_down:
                        if self._lctrl_only_since is None:
                            self._lctrl_only_since = now
                    elif not lctrl_down:
                        self._lctrl_only_since = None

                    lctrl_preheld = bool(
                        self._lctrl_only_since is not None
                        and (now - self._lctrl_only_since) >= 0.015
                    )
                    block_vks = list(_BLOCKING_CHORD_VKS)
                    if primary_vk != _VK_RCONTROL:
                        block_vks.append(_VK_RCONTROL)
                    blocking_down = any(
                        bool(user32.GetAsyncKeyState(vk) & 0x8000) for vk in block_vks
                    )
                    if lctrl_down and bool(user32.GetAsyncKeyState(_VK_V) & 0x8000):
                        blocking_down = True
                    if primary_vk == _VK_RMENU and is_altgr_typing_chord_down(user32):
                        blocking_down = True

                    effective_down = resolve_smart_key_effective_down(
                        primary_down=primary_down,
                        lctrl_down=lctrl_down,
                        blocking_chord_down=blocking_down,
                        lctrl_preheld=lctrl_preheld,
                        using_right_alt=(primary_vk == _VK_RMENU),
                    )
                    self.process_key_state_tick(effective_down, now)
                    hot = (
                        self._key_down
                        or self._capturing
                        or (now - self._last_tap_up_time) < 0.5
                    )
                    sleep_s = 0.015 if hot else 0.02
                else:
                    if self._key_down or self._capturing or self._hands_free_locked:
                        self._key_down = False
                        self._capturing = False
                        self._hands_free_locked = False
                        self._ignore_next_release = False
                    sleep_s = 0.25
            except Exception as exc:
                logger.debug("Smart-trigger poll tick error: %s", exc)
                sleep_s = 0.05
            time.sleep(sleep_s)

    def _begin_capture(self, hands_free: bool = False) -> None:
        if self._capturing:
            return
        self._capture_id += 1
        my_id = self._capture_id
        with self._frames_lock:
            self._frames = []
        self._cap_start = time.monotonic()
        self._capturing = True
        self._surface_ctx = {"is_editable": False, "has_selection": False}
        self._surface_ready.clear()
        trig_label = self._trigger_label()

        def _probe_surface() -> None:
            try:
                self.tracker._sample_once()
                hwnd = self.tracker.last_hwnd
                title = self.tracker.last_title
                ctx = inspect_focused_surface_sync()
                if self._capture_id != my_id:
                    return
                self._target_hwnd = hwnd
                self._target_title = title
                self._surface_ctx = ctx
                if self._loop and self._capturing and ctx.get("is_editable"):
                    if not hands_free and (time.monotonic() - self._cap_start) < 0.11:
                        return
                    asyncio.run_coroutine_threadsafe(
                        self.bus.set_status(
                            "dictating",
                            f"Hands-free dictation (tap {trig_label} to finish)..."
                            if hands_free
                            else f"Hold {trig_label} & speak (dictating to app)...",
                            dnd=self.config.runtime.dnd_enabled,
                            tts=self.config.runtime.tts_enabled,
                            wake_word=self.config.runtime.wake_word_enabled,
                        ),
                        self._loop,
                    )
            finally:
                if self._capture_id == my_id:
                    self._surface_ready.set()

        def _cap_worker() -> None:
            import sounddevice as sd

            if not hands_free:
                debounce_until = time.monotonic() + 0.11
                while time.monotonic() < debounce_until:
                    if not self._capturing or self._capture_id != my_id:
                        return
                    time.sleep(0.015)
                if not self._capturing or self._capture_id != my_id:
                    return

            if (
                self._loop is not None
                and self.on_barge_in is not None
                and not self._loop.is_closed()
            ):
                try:
                    asyncio.run_coroutine_threadsafe(self.on_barge_in(), self._loop)
                except RuntimeError:
                    pass

            local_frames: list[np.ndarray] = []
            detail = (
                f"Hands-free active (tap {trig_label} to finish)..."
                if hands_free
                else f"Hold {trig_label} & speak (release to finish)..."
            )
            if self._loop and self._capturing and self._capture_id == my_id:
                asyncio.run_coroutine_threadsafe(
                    self.bus.set_status(
                        "dictating"
                        if self._surface_ctx.get("is_editable")
                        else "listening",
                        detail,
                        dnd=self.config.runtime.dnd_enabled,
                        tts=self.config.runtime.tts_enabled,
                        wake_word=self.config.runtime.wake_word_enabled,
                    ),
                    self._loop,
                )

            timed_out = False
            try:
                if self.mic_release_fn is not None:
                    self.mic_release_fn(0.4)
                with self._stream_lock:
                    with sd.InputStream(
                        samplerate=16000,
                        channels=1,
                        dtype="int16",
                        blocksize=1280,
                        device=self.config.mic_device_index,
                    ) as stream:
                        tail_deadline: float | None = None
                        while self._capture_id == my_id:
                            now_loop = time.monotonic()
                            if (now_loop - self._cap_start) >= 60.0:
                                timed_out = True
                                break
                            if not self._capturing:
                                if tail_deadline is None:
                                    tail_deadline = now_loop + 0.14
                                elif now_loop >= tail_deadline:
                                    break
                            data, _ = stream.read(1280)
                            chunk = data[:, 0].copy()
                            local_frames.append(chunk)
                            with self._frames_lock:
                                if self._capture_id == my_id:
                                    self._frames.append(chunk)
                            rms = frame_rms(chunk)
                            if self._loop and not self._loop.is_closed():
                                asyncio.run_coroutine_threadsafe(
                                    self.bus.emit(
                                        "audio_level",
                                        source="mic",
                                        level=round(mic_meter_level(rms), 3),
                                    ),
                                    self._loop,
                                )
            except Exception as exc:
                logger.debug("Hold-to-talk mic error: %s", exc)
            finally:
                if self._loop and not self._loop.is_closed():
                    try:
                        asyncio.run_coroutine_threadsafe(
                            self.bus.emit("audio_level", source="mic", level=0.0),
                            self._loop,
                        )
                    except RuntimeError:
                        pass
                should_dispatch = self._dispatch_capture_id == my_id or (
                    timed_out and self._capture_id == my_id
                )
                if should_dispatch:
                    if timed_out:
                        self._hands_free_locked = False
                        self._capturing = False
                    if self._loop and local_frames and not self._loop.is_closed():
                        dur = max(0.2, time.monotonic() - self._cap_start)
                        asyncio.run_coroutine_threadsafe(
                            self._dispatch_audio(
                                local_frames,
                                dur,
                                surface_ready_ev=self._surface_ready,
                                capture_id=my_id,
                            ),
                            self._loop,
                        )
                    elif self._loop and not self._loop.is_closed():
                        asyncio.run_coroutine_threadsafe(
                            self.bus.set_status(
                                "idle",
                                "Ready",
                                dnd=self.config.runtime.dnd_enabled,
                                tts=self.config.runtime.tts_enabled,
                                wake_word=self.config.runtime.wake_word_enabled,
                            ),
                            self._loop,
                        )

        if self._loop is not None:
            threading.Thread(
                target=_probe_surface, daemon=True, name="jarvis-smart-uia"
            ).start()
            threading.Thread(
                target=_cap_worker, daemon=True, name="jarvis-smart-cap"
            ).start()

    def _finish_capture_and_route(self) -> None:
        if not self._capturing:
            return
        self._dispatch_capture_id = self._capture_id
        self._capturing = False
        if self._loop is None:
            with self._frames_lock:
                self._frames = []

    async def _dispatch_audio(
        self,
        frames: list[np.ndarray],
        duration_sec: float,
        *,
        surface_ctx: dict[str, Any] | None = None,
        target_hwnd: int | None = None,
        target_title: str | None = None,
        surface_ready_ev: threading.Event | None = None,
        capture_id: int | None = None,
    ) -> None:
        try:
            pcm = np.concatenate(frames)
            if pcm.size < 1600:
                return
            win = 1280
            if pcm.size >= win:
                blocks = (
                    pcm[: pcm.size - (pcm.size % win)]
                    .reshape(-1, win)
                    .astype(np.float32)
                )
                p92_rms = float(
                    np.percentile(np.sqrt(np.mean(blocks * blocks, axis=1)), 92)
                )
            else:
                p92_rms = frame_rms(pcm)
            if p92_rms < 45.0:
                return
            wav_bytes = pcm16_to_wav(pcm, sample_rate=16000, normalize=True)

            await self.bus.set_status(
                "thinking",
                "Routing smart voice turn...",
                dnd=self.config.runtime.dnd_enabled,
                tts=self.config.runtime.tts_enabled,
                wake_word=self.config.runtime.wake_word_enabled,
            )

            ev = surface_ready_ev or self._surface_ready
            await asyncio.to_thread(ev.wait, 0.35)
            if surface_ctx is not None and surface_ready_ev is None:
                snap_ctx = surface_ctx
            elif capture_id is None or self._capture_id == capture_id:
                snap_ctx = dict(self._surface_ctx)
            else:
                snap_ctx = surface_ctx or {"is_editable": False, "has_selection": False}
            snap_hwnd = self._target_hwnd if not target_hwnd else target_hwnd
            snap_title = self._target_title if not target_title else target_title

            raw_txt = await self.dictation.stt.transcribe_wav(wav_bytes)
            if not raw_txt.strip():
                return

            intent, payload_txt = classify_smart_voice_intent(
                raw_txt,
                is_editable=bool(snap_ctx.get("is_editable")),
                has_selection=bool(snap_ctx.get("has_selection")),
            )
            if intent == "rewrite":
                await self.bus.emit("voice_transcript", text=raw_txt)
                await self.dictation.rewrite_active_selection(payload_txt)
            elif intent == "dictate":
                await self.dictation.process_wav_and_paste(
                    wav_bytes,
                    target_hwnd=snap_hwnd,
                    target_title=snap_title,
                    duration_sec=duration_sec,
                    raw_text=raw_txt,
                )
            elif intent == "agent" and payload_txt:
                await self.bus.emit("voice_transcript", text=payload_txt)
                await self.on_agent_command(payload_txt)
        finally:
            await self.bus.set_status(
                "idle",
                "Ready",
                dnd=self.config.runtime.dnd_enabled,
                tts=self.config.runtime.tts_enabled,
                wake_word=self.config.runtime.wake_word_enabled,
            )
