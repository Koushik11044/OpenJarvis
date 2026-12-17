"""Wispr-Flow & VoiceOS Dictation Engine: Snippets, Per-App Styles, Self-Learning Dictionary, Paste-Last & Undo."""

from __future__ import annotations

import asyncio
import ctypes
import logging
import re
import threading
import time
from difflib import SequenceMatcher
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable, Coroutine

import numpy as np
import pyperclip

from openjarvis.voice_desktop.audio_utils import (
    adaptive_speech_threshold,
    frame_rms,
    mic_meter_level,
    pcm16_to_wav,
)
from openjarvis.voice_desktop.stt import STTProvider
from openjarvis.win32_hands.bus import EventBus
from openjarvis.win32_hands.config import VOICE_CACHE_DIR, JarvisConfig
from openjarvis.win32_hands.desktop_agent import (
    ExternalWindowTracker,
    focus_and_paste_text,
    force_focus_hwnd,
    safe_copy_selection_sync,
)
from openjarvis.win32_hands.llm_compat import LLMRouter
from openjarvis.win32_hands.memory_store import MemoryStore
from openjarvis.win32_hands.permissions import PermissionTier, ToolRegistry
from openjarvis.win32_hands.undo_manager import UndoManager

logger = logging.getLogger("jarvis.dictation")

_FILLER_RE = re.compile(
    r"(?:^|\b)(?:(?:um+|uh+|erm+|hmm+)\b|like,\s+you\s+know,)(?:\s*,?\s*)",
    re.I,
)
_SELF_CORRECTION_RE = re.compile(
    r"([^,.!?]+?),\s*(wait\s+no|actually\s+no|no\s+wait|scratch\s+that|sorry\s+I\s+mean|I\s+mean)\s*,?\s*([^,.!?]+)",
    re.I,
)
_SNIPPET_PREFIX_RE = re.compile(
    r"^(?:please\s+)?(?:insert|paste|expand|type\s+snippet)\s+(.+?)[.!?]*$",
    re.I,
)
_TRAILING_PUNCT_RE = re.compile(r"[.!?]+$")
_WORD_TOKEN_RE = re.compile(r"[A-Za-z][A-Za-z0-9_-]{2,}")
_MULTI_SPACE_RE = re.compile(r"\s{2,}")
_COMMON_WORDS = {
    "the",
    "and",
    "for",
    "that",
    "this",
    "with",
    "from",
    "have",
    "will",
    "your",
    "what",
    "when",
    "where",
    "there",
    "their",
    "about",
    "would",
    "could",
    "should",
}


def _apply_self_correction(match: re.Match[str]) -> str:
    before = match.group(1).strip()
    cue = match.group(2).strip().lower()
    after = match.group(3).strip()
    if "scratch" in cue or not before:
        return after

    after_words = after.split()
    before_words = before.split()
    if not after_words:
        return before

    first_w = after_words[0].lower()
    for idx in range(len(before_words) - 1, -1, -1):
        if before_words[idx].lower() == first_w:
            prefix = " ".join(before_words[:idx])
            return f"{prefix} {after}".strip()

    n = min(len(before_words), max(1, len(after_words)))
    prefix = " ".join(before_words[:-n])
    return f"{prefix} {after}".strip()


def detect_app_tone(window_title: str) -> str:
    low = window_title.lower()
    if any(
        k in low
        for k in (
            "visual studio code",
            "cursor",
            "antigravity",
            "pycharm",
            "powershell",
            "terminal",
            "cmd",
        )
    ):
        return "code"
    if any(k in low for k in ("whatsapp", "discord", "slack", "teams", "messenger")):
        return "chat"
    if any(
        k in low
        for k in ("gmail", "outlook", "mail", "word", "docs", "notion", "linkedin")
    ):
        return "email_doc"
    return "general"


@lru_cache(maxsize=256)
def _compile_term_pattern(term: str) -> re.Pattern[str]:
    return re.compile(rf"\b{re.escape(term)}\b", re.I)


def match_voice_snippet(spoken_text: str, snippets: list[dict[str, Any]]) -> str | None:
    """Match 'insert <trigger>' or exact '<trigger>' against saved voice snippets (<1ms, 0 tokens)."""
    cleaned = _TRAILING_PUNCT_RE.sub("", spoken_text.strip()).strip().lower()
    if not cleaned or not snippets:
        return None
    m = _SNIPPET_PREFIX_RE.match(spoken_text.strip())
    candidate = m.group(1).strip().lower() if m else cleaned
    for item in snippets:
        trig = str(item.get("trigger_phrase") or "").strip().lower()
        if trig and (candidate == trig or cleaned == trig):
            return str(item.get("expansion_text") or "")
    return None


def extract_auto_learned_words(pasted_text: str, edited_text: str) -> list[str]:
    """VoiceOS-style post-paste diff: detect 1-2 spelling/proper-noun fixes made by the user right after paste."""
    p_words = _WORD_TOKEN_RE.findall(pasted_text)
    e_words = _WORD_TOKEN_RE.findall(edited_text)
    if not p_words or not e_words or abs(len(p_words) - len(e_words)) > 2:
        return []

    matcher = SequenceMatcher(
        None, [w.lower() for w in p_words], [w.lower() for w in e_words]
    )
    learned: list[str] = []
    replacements = 0
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            for off in range(i2 - i1):
                old_w = p_words[i1 + off]
                new_w = e_words[j1 + off]
                if (
                    old_w != new_w
                    and new_w.lower() not in _COMMON_WORDS
                    and len(new_w) >= 3
                ):
                    replacements += 1
                    learned.append(new_w)
        elif tag == "replace" and (i2 - i1) == 1 and (j2 - j1) == 1:
            replacements += 1
            old_w = p_words[i1]
            new_w = e_words[j1]
            sim = SequenceMatcher(None, old_w.lower(), new_w.lower()).ratio()
            if (
                sim >= 0.55
                and old_w != new_w
                and new_w.lower() not in _COMMON_WORDS
                and len(new_w) >= 3
            ):
                learned.append(new_w)
        elif tag in ("insert", "delete") and max(i2 - i1, j2 - j1) > 1:
            return []

    return learned if 1 <= replacements <= 3 else []


def heuristic_cleanup_dictation(
    raw_text: str,
    custom_terms: list[dict[str, Any]] | None = None,
) -> str:
    text = raw_text.strip()
    if not text:
        return ""

    text = _FILLER_RE.sub(" ", text)
    for _ in range(3):
        next_txt = _SELF_CORRECTION_RE.sub(_apply_self_correction, text)
        if next_txt == text:
            break
        text = next_txt

    for entry in custom_terms or []:
        term = str(entry.get("term") or "").strip()
        if len(term) >= 2:
            pat = _compile_term_pattern(term)
            text = pat.sub(lambda _m, _t=term: _t, text)

    text = _MULTI_SPACE_RE.sub(" ", text).strip(" ,")
    if text and text[0].islower():
        text = text[0].upper() + text[1:]
    return text


def _read_focused_uia_value_sync() -> str:
    """Read current text value of the focused UIAutomation control (for 6s post-paste self-learning)."""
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
                return ""
            vp = el.GetCurrentPattern(10002)  # UIA_ValuePatternId
            if vp:
                val = vp.QueryInterface(uia_mod.IUIAutomationValuePattern).CurrentValue
                return (val or "").strip()
        finally:
            comtypes.CoUninitialize()
    except Exception:
        pass
    return ""


def _save_wav_to_cache(wav_bytes: bytes) -> str:
    VOICE_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    path = VOICE_CACHE_DIR / f"voice_{int(time.time() * 1000)}.wav"
    path.write_bytes(wav_bytes)
    clips = sorted(
        VOICE_CACHE_DIR.glob("voice_*.wav"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    for old in clips[15:]:
        old.unlink(missing_ok=True)
    return str(path)


class DictationController:
    """Universal Wispr/VoiceOS dictation, snippets, per-app styles, post-paste auto-learn, and Paste-Last failsafe."""

    def __init__(
        self,
        *,
        config: JarvisConfig,
        bus: EventBus,
        store: MemoryStore,
        stt: STTProvider,
        llm: LLMRouter,
        tracker: ExternalWindowTracker,
        undo_manager: UndoManager | None = None,
        on_barge_in: Callable[[], Coroutine[Any, Any, Any]] | None = None,
        mic_release_fn: Callable[[float], Any] | None = None,
    ) -> None:
        self.config = config
        self.bus = bus
        self.store = store
        self.stt = stt
        self.llm = llm
        self.tracker = tracker
        self.undo_manager = undo_manager
        self.on_barge_in = on_barge_in
        self.mic_release_fn = mic_release_fn
        self._recording = False
        self._started_at: float = 0.0
        self._target_hwnd: int = 0
        self._target_title: str = ""
        self._thread: threading.Thread | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._toggle_lock = asyncio.Lock()
        self._rewrite_lock = asyncio.Lock()

    @property
    def is_recording(self) -> bool:
        return self._recording

    async def polish_dictation_text(self, raw_text: str, window_title: str) -> str:
        # 1) Instant <1ms Voice Snippet Expansion (0 LLM tokens!)
        snip = match_voice_snippet(raw_text, self.store.list_voice_snippets())
        if snip is not None:
            return snip

        terms = self.store.list_dictionary_terms()
        cleaned = heuristic_cleanup_dictation(raw_text, terms)
        if not cleaned:
            return ""

        custom_app_rule = self.store.match_writing_context_for_window(window_title)
        if not custom_app_rule and len(cleaned.split()) <= 5:
            return cleaned

        if (
            self.llm.active_provider_name() == "unconfigured"
            or self.config.runtime.offline_mode
        ):
            return cleaned

        tone = detect_app_tone(window_title)
        tone_rule = {
            "code": "Target is a code editor/IDE: preserve technical identifiers, camelCase/snake_case, and concise developer phrasing.",
            "chat": "Target is a messaging app: keep natural, crisp conversational punctuation.",
            "email_doc": "Target is email/document: use clean, polished professional sentences and grammar.",
            "general": "Use clean, natural punctuation and grammar.",
        }[tone]
        if custom_app_rule:
            tone_rule += f" Custom user rule for this app: {custom_app_rule}"

        vocab_str = ", ".join(t["term"] for t in terms[:35]) if terms else "None"
        sys_prompt = (
            "You are a silent Wispr-Flow / VoiceOS dictation auto-editor. "
            "Clean up the spoken dictation: remove filler words (um, uh), resolve spoken self-corrections, "
            f"fix punctuation, and preserve exact meaning. {tone_rule} "
            f"Personal dictionary spellings: {vocab_str}. "
            "Output ONLY the final ready-to-type text — NEVER add quotes or commentary."
        )
        try:
            resp = await asyncio.wait_for(
                self.llm.complete(
                    system_prompt=sys_prompt,
                    conversation=[{"role": "user", "content": cleaned}],
                    tools=[],
                ),
                timeout=2.2,
            )
            out = (resp.text or "").strip().strip('"')
            return out or cleaned
        except Exception as exc:
            logger.debug("Dictation LLM polish skipped, using fast heuristic: %s", exc)
            return cleaned

    def _schedule_post_paste_autolearn(
        self, pasted_text: str, *, target_hwnd: int = 0
    ) -> None:
        if len(pasted_text) < 4 or len(pasted_text) > 600:
            return

        async def _check_later() -> None:
            await asyncio.sleep(6.0)
            if target_hwnd:
                try:
                    fg = int(ctypes.windll.user32.GetForegroundWindow() or 0)
                    if fg and fg != target_hwnd:
                        return
                except Exception:
                    pass
            after_val = await asyncio.to_thread(_read_focused_uia_value_sync)
            if not after_val or after_val == pasted_text:
                return
            # Compare trailing window if field had prior text
            tail = after_val[-len(pasted_text) - 40 :]
            learned = extract_auto_learned_words(
                pasted_text,
                tail if len(after_val) > len(pasted_text) + 30 else after_val,
            )
            for word in learned:
                self.store.upsert_dictionary_term(word, hint="auto-learned from edit")
                logger.info("Auto-learned dictionary spelling: %s", word)

        try:
            asyncio.create_task(_check_later())
        except RuntimeError:
            pass

    async def process_wav_and_paste(
        self,
        wav_bytes: bytes,
        *,
        target_hwnd: int,
        target_title: str,
        duration_sec: float,
        raw_text: str | None = None,
    ) -> dict[str, Any]:
        wav_path = await asyncio.to_thread(_save_wav_to_cache, wav_bytes)
        raw_txt = (
            raw_text
            if raw_text is not None
            else await self.stt.transcribe_wav(wav_bytes)
        )
        if not raw_txt.strip():
            return {"ok": False, "reason": "empty_speech", "wav_path": wav_path}

        await self.bus.emit("voice_transcript", text=raw_txt)
        polished = await self.polish_dictation_text(raw_txt, target_title)
        sid = self.store.record_voice_session(
            mode="dictation",
            raw_text=raw_txt,
            final_text=polished,
            app_title=target_title,
            wav_path=wav_path,
            duration_sec=duration_sec,
        )
        if polished:
            if target_hwnd:
                self.tracker.last_hwnd = target_hwnd
                self.tracker.last_title = target_title
            if self.undo_manager is not None:
                self.undo_manager.push_window_paste_undo(
                    target_hwnd, target_title, "", self.tracker
                )
            await asyncio.to_thread(
                focus_and_paste_text,
                polished,
                tracker=self.tracker,
                target_hwnd=target_hwnd,
                press_enter=False,
            )
            self._schedule_post_paste_autolearn(polished, target_hwnd=target_hwnd)
        return {"ok": True, "session_id": sid, "raw": raw_txt, "pasted": polished}

    async def paste_last_transcript(self) -> dict[str, Any]:
        """Ctrl+Alt+V Failsafe: paste the most recent voice dictation into the currently active window."""
        last = self.store.get_voice_session()
        if not last or not last.get("final_text"):
            return {
                "ok": False,
                "error": "No recent dictation transcript available to paste.",
            }
        text = str(last["final_text"])
        self.tracker._sample_once()
        res = await asyncio.to_thread(
            focus_and_paste_text,
            text,
            tracker=self.tracker,
            press_enter=False,
        )
        return {**res, "session_id": last["id"], "pasted_text": text[:160]}

    async def retranscribe_session(self, session_id: int) -> dict[str, Any]:
        """Re-run STT + polish on a cached WAV recording if Wi-Fi glitched earlier."""
        sess = self.store.get_voice_session(session_id)
        if not sess:
            return {"ok": False, "error": f"Voice session #{session_id} not found."}
        wav_p = Path(str(sess.get("wav_path") or ""))
        if not wav_p.exists():
            return {"ok": False, "error": "Cached audio clip is no longer on disk."}
        raw_txt = await self.stt.transcribe_wav(wav_p.read_bytes())
        if not raw_txt.strip():
            return {"ok": False, "error": "Retranscription returned empty text."}
        polished = await self.polish_dictation_text(
            raw_txt, str(sess.get("app_title") or "")
        )
        self.store.update_voice_session_text(session_id, raw_txt, polished)
        try:
            pyperclip.copy(polished)
        except Exception:
            pass
        return {
            "ok": True,
            "session_id": session_id,
            "final_text": polished,
            "copied_to_clipboard": True,
        }

    async def toggle_dictation(self) -> dict[str, Any]:
        async with self._toggle_lock:
            if self._recording:
                self._recording = False
                return {"ok": True, "status": "stopping_and_typing"}

            if self.on_barge_in is not None:
                try:
                    await self.on_barge_in()
                except Exception:
                    pass
            self.tracker._sample_once()
            self._target_hwnd = self.tracker.last_hwnd
            self._target_title = self.tracker.last_title
            self._started_at = time.monotonic()
            self._recording = True
            self._loop = asyncio.get_running_loop()

            await self.bus.set_status(
                "dictating",
                f"Dictating into {self._target_title[:36] or 'active app'}...",
                dnd=self.config.runtime.dnd_enabled,
                tts=self.config.runtime.tts_enabled,
                wake_word=self.config.runtime.wake_word_enabled,
            )
            self._thread = threading.Thread(
                target=self._record_worker,
                daemon=True,
                name="jarvis-wispr-dictation",
            )
            self._thread.start()
            return {"ok": True, "status": "dictating", "target": self._target_title}

    def _record_worker(self) -> None:
        import sounddevice as sd

        sample_rate = 16000
        block_size = 1280
        local_frames: list[np.ndarray] = []
        heard_speech = False
        silent_blocks = 0
        noise_floor = 35.0
        target_hwnd = self._target_hwnd
        target_title = self._target_title

        is_speech_silero: Callable[[np.ndarray], bool | None] | None = None
        reset_silero_vad: Callable[[], Any] | None = None
        try:
            from openjarvis.voice_desktop.sherpa_runtime import (
                is_speech_silero as _is_speech_silero,
            )
            from openjarvis.voice_desktop.sherpa_runtime import (
                reset_silero_vad as _reset_silero_vad,
            )

            is_speech_silero = _is_speech_silero
            reset_silero_vad = _reset_silero_vad
        except Exception:
            pass

        try:
            if reset_silero_vad is not None:
                try:
                    reset_silero_vad()
                except Exception:
                    pass
            if self.mic_release_fn is not None:
                self.mic_release_fn(0.4)
            with sd.InputStream(
                samplerate=sample_rate,
                channels=1,
                dtype="int16",
                blocksize=block_size,
                device=self.config.mic_device_index,
            ) as stream:
                while self._recording and (time.monotonic() - self._started_at) < 45.0:
                    data, _ = stream.read(block_size)
                    chunk = data[:, 0].copy()
                    local_frames.append(chunk)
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
                    silero_speech: bool | None = None
                    if is_speech_silero is not None:
                        try:
                            silero_speech = is_speech_silero(
                                chunk.astype(np.float32) / 32768.0
                            )
                        except Exception:
                            silero_speech = None
                    thresh = adaptive_speech_threshold(noise_floor)
                    if silero_speech is True:
                        is_voiced = rms >= max(14.0, noise_floor * 1.15)
                    elif silero_speech is False:
                        is_voiced = rms >= (thresh * 1.7)
                    else:
                        is_voiced = rms >= thresh

                    if is_voiced:
                        heard_speech = True
                        silent_blocks = 0
                    elif heard_speech:
                        silent_blocks += 1
                        if silent_blocks >= 32:
                            break
                    else:
                        if rms >= 5.0:
                            noise_floor = noise_floor * 0.92 + min(rms, 90.0) * 0.08
        except Exception as exc:
            logger.warning("Dictation mic stream error: %s", exc)
        finally:
            if reset_silero_vad is not None:
                try:
                    reset_silero_vad()
                except Exception:
                    pass
            self._recording = False
            dur = max(0.2, time.monotonic() - self._started_at)
            if self._loop and not self._loop.is_closed():
                try:
                    asyncio.run_coroutine_threadsafe(
                        self.bus.emit("audio_level", source="mic", level=0.0),
                        self._loop,
                    )
                except RuntimeError:
                    pass
                asyncio.run_coroutine_threadsafe(
                    self._finalize_and_paste(
                        local_frames if heard_speech else [],
                        dur,
                        target_hwnd=target_hwnd,
                        target_title=target_title,
                    ),
                    self._loop,
                )

    async def _finalize_and_paste(
        self,
        frames: list[np.ndarray],
        duration_sec: float,
        *,
        target_hwnd: int = 0,
        target_title: str = "",
    ) -> None:
        try:
            if not frames:
                return
            wav_bytes = pcm16_to_wav(frames, sample_rate=16000, normalize=True)

            await self.bus.set_status(
                "thinking",
                "Polishing dictation...",
                dnd=self.config.runtime.dnd_enabled,
                tts=self.config.runtime.tts_enabled,
                wake_word=self.config.runtime.wake_word_enabled,
            )
            await self.process_wav_and_paste(
                wav_bytes,
                target_hwnd=target_hwnd or self._target_hwnd,
                target_title=target_title or self._target_title,
                duration_sec=duration_sec,
            )
        finally:
            await self.bus.set_status(
                "idle",
                "Ready",
                dnd=self.config.runtime.dnd_enabled,
                tts=self.config.runtime.tts_enabled,
                wake_word=self.config.runtime.wake_word_enabled,
            )

    async def rewrite_active_selection(
        self,
        instruction: str = (
            "Polish grammar, clarity, and flow while preserving exact intent."
        ),
    ) -> dict[str, Any]:
        async with self._rewrite_lock:
            return await self._rewrite_active_selection_impl(instruction)

    async def _rewrite_active_selection_impl(self, instruction: str) -> dict[str, Any]:
        self.tracker._sample_once()
        target_hwnd = self.tracker.last_hwnd
        target_title = self.tracker.last_title
        prev_clip = ""
        try:
            prev_clip = pyperclip.paste() or ""
        except Exception:
            prev_clip = ""

        if target_hwnd:
            await asyncio.to_thread(force_focus_hwnd, target_hwnd)
        selected = await asyncio.to_thread(safe_copy_selection_sync)
        if not selected:
            if prev_clip:
                try:
                    pyperclip.copy(prev_clip)
                except Exception:
                    pass
            return {"ok": False, "reason": "empty_selection"}

        await self.bus.set_status(
            "thinking",
            "Rewriting selection in-place...",
            dnd=self.config.runtime.dnd_enabled,
            tts=self.config.runtime.tts_enabled,
            wake_word=self.config.runtime.wake_word_enabled,
        )
        pasted_ok = False
        try:
            custom_rule = self.store.match_writing_context_for_window(target_title)
            extra = f" App-specific style rule: {custom_rule}" if custom_rule else ""
            resp = await self.llm.complete(
                system_prompt=(
                    "You are an in-place ghostwriter. Rewrite the user's highlighted text following the instruction."
                    f"{extra} Output ONLY the replacement text — no quotes or commentary."
                ),
                conversation=[
                    {
                        "role": "user",
                        "content": f"Instruction: {instruction}\n\nSelected Text:\n{selected[:5000]}",
                    }
                ],
                tools=[],
            )
            rewritten = (resp.text or "").strip()
            if not rewritten:
                return {"ok": False, "reason": "empty_rewrite"}

            if self.undo_manager is not None:
                self.undo_manager.push_window_paste_undo(
                    target_hwnd, target_title, selected, self.tracker
                )

            if target_hwnd:
                self.tracker.last_hwnd = target_hwnd
                self.tracker.last_title = target_title
            await asyncio.to_thread(
                focus_and_paste_text,
                rewritten,
                tracker=self.tracker,
                target_hwnd=target_hwnd,
                press_enter=False,
                prev_clipboard=prev_clip,
            )
            pasted_ok = True
            return {
                "ok": True,
                "original_chars": len(selected),
                "rewritten_chars": len(rewritten),
            }
        finally:
            if not pasted_ok and prev_clip:
                try:
                    pyperclip.copy(prev_clip)
                except Exception:
                    pass
            await self.bus.set_status(
                "idle",
                "Ready",
                dnd=self.config.runtime.dnd_enabled,
                tts=self.config.runtime.tts_enabled,
                wake_word=self.config.runtime.wake_word_enabled,
            )


def register_dictation_tools(registry: ToolRegistry, store: MemoryStore) -> None:
    """Register Personal Voice Dictionary, Per-App Writing Styles, and Voice Snippet tools."""

    @registry.register(
        name="manage_voice_dictionary",
        description=(
            "Add, list, or remove custom spellings in the user's Personal Voice Dictionary "
            "(names, acronyms, Indian/regional titles, technical jargon) for accurate STT & dictation."
        ),
        parameters={
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": ["add", "remove", "list"]},
                "term": {
                    "type": "string",
                    "description": "Exact preferred spelling (e.g. 'Veera Soora', 'FastAPI').",
                },
                "hint": {
                    "type": "string",
                    "description": "Optional pronunciation or category note.",
                },
            },
            "required": ["action"],
        },
        tier=PermissionTier.AUTO_SAFE,
    )
    def manage_voice_dictionary(
        action: str, term: str = "", hint: str = ""
    ) -> dict[str, Any]:
        if action == "add":
            if not term.strip():
                return {"ok": False, "error": "term is required."}
            store.upsert_dictionary_term(term, hint)
            return {
                "ok": True,
                "added": term.strip(),
                "total": len(store.list_dictionary_terms()),
            }
        if action == "remove":
            return {"ok": store.remove_dictionary_term(term), "removed": term.strip()}
        terms = store.list_dictionary_terms()
        return {"count": len(terms), "terms": terms}

    @registry.register(
        name="manage_writing_contexts",
        description=(
            "Set, list, or remove custom per-app writing/dictation rules ('In WhatsApp keep casual lowercase', "
            "'In Gmail sign off with Best, Kalyan', 'In VS Code write concise specs')."
        ),
        parameters={
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": ["set", "remove", "list"]},
                "app_pattern": {
                    "type": "string",
                    "description": "App or site name substring (e.g. 'WhatsApp', 'Gmail', 'Code').",
                },
                "style_rule": {
                    "type": "string",
                    "description": "Formatting/tone instruction for that app.",
                },
            },
            "required": ["action"],
        },
        tier=PermissionTier.AUTO_SAFE,
    )
    def manage_writing_contexts(
        action: str, app_pattern: str = "", style_rule: str = ""
    ) -> dict[str, Any]:
        if action in ("set", "add"):
            if not app_pattern.strip() or not style_rule.strip():
                return {
                    "ok": False,
                    "error": "Both app_pattern and style_rule are required.",
                }
            store.upsert_writing_context(app_pattern, style_rule)
            return {
                "ok": True,
                "app_pattern": app_pattern.strip(),
                "style_rule": style_rule.strip(),
            }
        if action == "remove":
            return {
                "ok": store.remove_writing_context(app_pattern),
                "removed": app_pattern.strip(),
            }
        items = store.list_writing_contexts()
        return {"count": len(items), "writing_contexts": items}

    @registry.register(
        name="manage_voice_snippets",
        description=(
            "Save, list, or remove instant 0-token voice text expanders ('When I say insert my github, "
            "type https://github.com/...')."
        ),
        parameters={
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": ["set", "add", "remove", "list"]},
                "trigger_phrase": {
                    "type": "string",
                    "description": "Spoken trigger phrase (e.g. 'my github', 'email signoff').",
                },
                "expansion_text": {
                    "type": "string",
                    "description": "Full text pasted instantly when triggered.",
                },
            },
            "required": ["action"],
        },
        tier=PermissionTier.AUTO_SAFE,
    )
    def manage_voice_snippets(
        action: str, trigger_phrase: str = "", expansion_text: str = ""
    ) -> dict[str, Any]:
        if action in ("set", "add"):
            if not trigger_phrase.strip() or not expansion_text:
                return {
                    "ok": False,
                    "error": "Both trigger_phrase and expansion_text are required.",
                }
            store.upsert_voice_snippet(trigger_phrase, expansion_text)
            return {
                "ok": True,
                "trigger_phrase": trigger_phrase.strip(),
                "chars": len(expansion_text),
            }
        if action == "remove":
            return {
                "ok": store.remove_voice_snippet(trigger_phrase),
                "removed": trigger_phrase.strip(),
            }
        snips = store.list_voice_snippets()
        return {"count": len(snips), "snippets": snips}
