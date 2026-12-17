"""100% Local CPU Microphone Listener: Push-to-Talk, VAD speech capture, and optional Wake Word."""

from __future__ import annotations

import asyncio
import logging
import queue
import threading
import time
from collections import deque
from typing import Any, Callable, Coroutine

import numpy as np
import sounddevice as sd
from freefall.audio.early import EarlyTranscriber
from freefall.audio.vad import EnergyVAD

from openjarvis.voice_desktop.audio_utils import (
    adaptive_speech_threshold,
    frame_rms,
    mic_meter_level,
    pcm16_to_wav,
)
from openjarvis.voice_desktop.stt import STTProvider
from openjarvis.win32_hands.bus import EventBus
from openjarvis.win32_hands.config import JarvisConfig

logger = logging.getLogger("jarvis.voice")

SAMPLE_RATE = 16000
FRAME_SAMPLES = 1280  # 80ms frame (matches openWakeWord native frame size)


def _duck_master_volume(duck_to: float = 0.14) -> float | None:
    """Temporarily lower Windows speaker volume while mic is listening so music doesn't drown out speech."""
    try:
        import comtypes
        from pycaw.pycaw import AudioUtilities

        comtypes.CoInitialize()
        try:
            vol = AudioUtilities.GetSpeakers().EndpointVolume
            if vol.GetMute():
                return None
            prev = float(vol.GetMasterVolumeLevelScalar())
            if prev > (duck_to + 0.06):
                vol.SetMasterVolumeLevelScalar(duck_to, None)
                return prev
        finally:
            comtypes.CoUninitialize()
    except Exception:
        pass
    return None


def _restore_master_volume(prev_scalar: float | None) -> None:
    if prev_scalar is None:
        return
    try:
        import comtypes
        from pycaw.pycaw import AudioUtilities

        comtypes.CoInitialize()
        try:
            vol = AudioUtilities.GetSpeakers().EndpointVolume
            vol.SetMasterVolumeLevelScalar(min(1.0, max(0.0, prev_scalar)), None)
        finally:
            comtypes.CoUninitialize()
    except Exception:
        pass


def _play_wake_earcon() -> None:
    """Play a subtle 65ms ascending two-note sci-fi wake confirmation chime."""
    try:
        sr = 24000
        t1 = np.linspace(0, 0.03, int(sr * 0.03), endpoint=False)
        t2 = np.linspace(0, 0.035, int(sr * 0.035), endpoint=False)
        tone1 = np.sin(2 * np.pi * 587.33 * t1) * np.hanning(len(t1))
        tone2 = np.sin(2 * np.pi * 880.0 * t2) * np.hanning(len(t2))
        wave_f32 = np.concatenate([tone1, tone2]) * 0.18
        pcm = (wave_f32 * 32767).astype(np.int16)
        with sd.OutputStream(samplerate=sr, channels=1, dtype="int16") as out:
            out.write(pcm)
    except Exception:
        pass


class _LoopSTTBridge:
    """Adapt async `STTProvider.transcribe_wav` onto Freefall's `EarlyTranscriber` interface."""

    def __init__(self, stt: STTProvider) -> None:
        self._stt = stt

    async def transcribe(self, pcm: bytes, rate: int) -> str:
        arr = np.frombuffer(pcm[: (len(pcm) // 2) * 2], dtype=np.int16)
        if not arr.size:
            return ""
        wav_bytes = pcm16_to_wav([arr], sample_rate=rate)
        return (await self._stt.transcribe_wav(wav_bytes)) or ""


class VoiceListener:
    """Manages idle CPU wake-word monitoring + Push-to-Talk + silence-detected utterance capture."""

    def __init__(
        self,
        *,
        config: JarvisConfig,
        bus: EventBus,
        stt: STTProvider,
        on_utterance: Callable[[str], Coroutine[None, None, str]],
        on_barge_in: Callable[[], Coroutine[None, None, None]],
        is_external_mic_busy: Callable[[], bool] | None = None,
    ) -> None:
        self.config = config
        self.bus = bus
        self.stt = stt
        self.on_utterance = on_utterance
        self.on_barge_in = on_barge_in
        self.is_external_mic_busy = is_external_mic_busy

        self._running = False
        self._ptt_trigger = threading.Event()
        self._stop_capture = threading.Event()
        self._mic_idle_ev = threading.Event()
        self._mic_idle_ev.set()
        self._capturing = False
        self._thread: threading.Thread | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._oww_model = None
        self._last_wake_ts = 0.0
        self._followup_until = 0.0
        self._followup_ready_at = 0.0
        self._followup_skip_duck = False
        self._noise_floor = 35.0

    def wait_mic_released(self, timeout: float = 0.4) -> bool:
        """Wait briefly for VoiceListener to close its input stream."""
        return self._mic_idle_ev.wait(timeout)

    def _emit_async(self, coro: Coroutine[Any, Any, Any]) -> None:
        loop = self._loop
        if loop is None or loop.is_closed():
            coro.close()
            return
        try:
            asyncio.run_coroutine_threadsafe(coro, loop)
        except RuntimeError:
            coro.close()

    def start(self, loop: asyncio.AbstractEventLoop) -> None:
        if self._running:
            return
        self._loop = loop
        self._running = True
        self._thread = threading.Thread(
            target=self._audio_worker, daemon=True, name="jarvis-mic"
        )
        self._thread.start()

    def stop(self) -> None:
        self._running = False
        self._followup_until = 0.0
        self._stop_capture.set()

    def arm_followup_window(
        self, duration: float | None = None, *, skip_duck: bool = False
    ) -> None:
        """Open a brief hands-free conversational follow-up window right after JARVIS speaks."""
        secs = duration if duration is not None else self.config.followup_window_seconds
        self._followup_skip_duck = bool(skip_duck)
        if secs > 0 and not self.config.runtime.dnd_enabled:
            now = time.monotonic()
            self._followup_ready_at = now + 0.30
            self._followup_until = self._followup_ready_at + float(secs)
        else:
            self._followup_ready_at = 0.0
            self._followup_until = 0.0

    def cancel_followup_window(self) -> None:
        self._followup_ready_at = 0.0
        self._followup_until = 0.0

    async def trigger_push_to_talk(self) -> dict[str, str]:
        """Toggle Push-to-Talk: starts capture if idle, finishes early if already listening."""
        if self._capturing or self._ptt_trigger.is_set():
            self._ptt_trigger.clear()
            self._stop_capture.set()
            return {"status": "stopping_capture"}
        await self.on_barge_in()
        self._stop_capture.clear()
        self._ptt_trigger.set()
        return {"status": "listening"}

    def _try_load_wakeword(self) -> None:
        try:
            import inspect
            import shutil
            from pathlib import Path

            import openwakeword  # type: ignore[import-not-found]
            from openwakeword.model import Model  # type: ignore[import-not-found]

            from openjarvis.win32_hands.config import ROOT_DIR

            target = self.config.wake_word_model.strip() or "hey_jarvis"
            res_models_dir = (
                Path(openwakeword.__file__).resolve().parent / "resources" / "models"
            )
            res_models_dir.mkdir(parents=True, exist_ok=True)
            needed_prefix = target.split("_v")[0]
            if (
                not any(res_models_dir.glob(f"{needed_prefix}*.onnx"))
                or not (res_models_dir / "melspectrogram.onnx").exists()
            ):
                legacy_models_dir = (
                    ROOT_DIR
                    / "backend"
                    / ".venv"
                    / "Lib"
                    / "site-packages"
                    / "openwakeword"
                    / "resources"
                    / "models"
                )
                if legacy_models_dir.is_dir():
                    for src_file in legacy_models_dir.glob("*.onnx"):
                        dst_file = res_models_dir / src_file.name
                        if not dst_file.exists():
                            shutil.copy2(src_file, dst_file)
                if not any(res_models_dir.glob(f"{needed_prefix}*.onnx")):
                    from openwakeword import (
                        utils as oww_utils,  # type: ignore[import-not-found]
                    )

                    oww_utils.download_models([target])

            sig = inspect.signature(Model.__init__)

            if "wakeword_model_paths" in sig.parameters:
                models_map = getattr(openwakeword, "models", {}) or {}
                entry = models_map.get(target)
                if isinstance(entry, dict) and entry.get("model_path"):
                    model_paths = [entry["model_path"]]
                else:
                    model_paths = [
                        p
                        for p in openwakeword.get_pretrained_model_paths()
                        if target in p
                    ]
                self._oww_model = Model(
                    wakeword_model_paths=model_paths,
                    vad_threshold=0.20,
                )
            else:
                try:
                    self._oww_model = Model(
                        wakeword_models=[target],
                        inference_framework="onnx",
                        vad_threshold=0.20,
                    )
                except TypeError:
                    self._oww_model = Model(
                        wakeword_models=[target],
                        inference_framework="onnx",
                    )
            logger.info("Loaded local CPU wake-word model: %s", target)
        except Exception as exc:
            logger.info(
                "Wake-word engine optional/not active (%s) — Push-to-Talk & HUD Mic ready.",
                exc,
            )
            self._oww_model = None

    def _audio_worker(self) -> None:
        audio_q: queue.Queue[np.ndarray] = queue.Queue(maxsize=120)
        oww_next_retry = 0.0
        stream: sd.InputStream | None = None
        mic_unavailable_warned = False

        def callback(
            indata: np.ndarray, _frames: int, _time_info: object, _status: object
        ) -> None:
            try:
                audio_q.put_nowait(indata[:, 0].copy())
            except queue.Full:
                pass

        def _close_stream() -> None:
            nonlocal stream
            if stream is not None:
                try:
                    stream.stop()
                    stream.close()
                except Exception:
                    pass
                stream = None
            self._mic_idle_ev.set()

        def _ensure_stream() -> bool:
            nonlocal stream, mic_unavailable_warned
            if stream is not None:
                return True
            try:
                self._mic_idle_ev.clear()
                s = sd.InputStream(
                    samplerate=SAMPLE_RATE,
                    channels=1,
                    dtype="int16",
                    blocksize=FRAME_SAMPLES,
                    device=self.config.mic_device_index,
                    callback=callback,
                )
                s.start()
                stream = s
                mic_unavailable_warned = False
                logger.info("Local microphone stream active at %d Hz", SAMPLE_RATE)
                return True
            except Exception as exc:
                self._mic_idle_ev.set()
                if not mic_unavailable_warned:
                    logger.warning(
                        "No microphone available (%s). Text HUD remains fully active.",
                        exc,
                    )
                    mic_unavailable_warned = True
                return False

        preroll: deque[np.ndarray] = deque(
            maxlen=6
        )  # 0.48s pre-roll so first words never clip
        try:
            while self._running:
                now_mono = time.monotonic()
                ext_busy = bool(
                    self.is_external_mic_busy and self.is_external_mic_busy()
                )
                wants_ww = bool(
                    self.config.runtime.wake_word_enabled
                    and not self.config.runtime.dnd_enabled
                    and not ext_busy
                )
                wants_followup = bool(
                    now_mono < self._followup_until
                    and self.bus.state == "idle"
                    and not self.config.runtime.dnd_enabled
                    and not ext_busy
                )
                wants_mic = (
                    wants_ww or wants_followup or self._ptt_trigger.is_set()
                ) and not ext_busy
                if not wants_mic:
                    if stream is not None:
                        _close_stream()
                        preroll.clear()
                    if ext_busy or self._ptt_trigger.is_set():
                        time.sleep(0.08)
                    else:
                        self._ptt_trigger.wait(timeout=0.12)
                    continue

                if wants_ww and self._oww_model is None and now_mono >= oww_next_retry:
                    oww_next_retry = now_mono + 30.0
                    self._try_load_wakeword()

                if not _ensure_stream():
                    self._ptt_trigger.clear()
                    time.sleep(1.0)
                    continue

                try:
                    frame = audio_q.get(timeout=0.2)
                    preroll.append(frame)
                except queue.Empty:
                    if self._ptt_trigger.is_set():
                        self._ptt_trigger.clear()
                        self._followup_until = 0.0
                        self._capture_and_dispatch(
                            audio_q, initial_frames=list(preroll)
                        )
                        preroll.clear()
                    continue

                if self._ptt_trigger.is_set():
                    self._ptt_trigger.clear()
                    self._followup_until = 0.0
                    self._capture_and_dispatch(audio_q, initial_frames=list(preroll))
                    preroll.clear()
                    continue

                # Conversational follow-up window (respecting 300ms post-TTS echo cooldown)
                now_mono = time.monotonic()
                if (
                    self._followup_ready_at <= now_mono < self._followup_until
                    and self.bus.state == "idle"
                    and not self.config.runtime.dnd_enabled
                    and not ext_busy
                ):
                    remaining = max(1.2, self._followup_until - now_mono)
                    self._followup_until = 0.0
                    self._followup_ready_at = 0.0
                    preroll.clear()
                    while not audio_q.empty():
                        try:
                            audio_q.get_nowait()
                        except queue.Empty:
                            break
                    self._capture_and_dispatch(
                        audio_q,
                        initial_frames=[],
                        max_wait_override=remaining,
                        is_followup=True,
                    )
                    self._last_wake_ts = time.monotonic()
                    continue

                rms_idle = frame_rms(frame)
                if self.bus.state == "idle" and 3.0 < rms_idle < 80.0:
                    self._noise_floor = self._noise_floor * 0.96 + rms_idle * 0.04

                # Continuous Local CPU Wake-Word prediction (avoid resetting ring mid-utterance)
                if (
                    self._oww_model is not None
                    and wants_ww
                    and self.bus.state == "idle"
                    and (time.monotonic() - self._last_wake_ts) > 1.5
                ):
                    scores = self._oww_model.predict(frame)
                    triggered = any(
                        float(score) >= self.config.wake_word_threshold
                        for score in scores.values()
                    )
                    if triggered:
                        logger.info("Wake word triggered: %s", scores)
                        self._oww_model.reset()
                        preroll.clear()
                        if (
                            self.config.runtime.wake_chime_enabled
                            and not self.config.runtime.dnd_enabled
                        ):
                            _play_wake_earcon()
                            time.sleep(0.14)
                            while not audio_q.empty():
                                try:
                                    audio_q.get_nowait()
                                except queue.Empty:
                                    break
                        self._capture_and_dispatch(audio_q, initial_frames=[])
                        self._last_wake_ts = time.monotonic()
        finally:
            _close_stream()

    def _capture_and_dispatch(
        self,
        audio_q: queue.Queue[np.ndarray],
        initial_frames: list[np.ndarray] | None = None,
        *,
        max_wait_override: float | None = None,
        is_followup: bool = False,
    ) -> None:
        if not self._loop:
            return
        self._stop_capture.clear()
        self._capturing = True

        try:
            from openjarvis.voice_desktop.sherpa_runtime import reset_silero_vad

            reset_silero_vad()
        except Exception:
            pass

        self._emit_async(
            self.bus.set_status(
                "listening",
                "Listening for follow-up..."
                if is_followup
                else "Listening... speak now",
                dnd=self.config.runtime.dnd_enabled,
                tts=self.config.runtime.tts_enabled,
                wake_word=self.config.runtime.wake_word_enabled,
            )
        )

        frames: list[np.ndarray] = []
        rolling_lead: deque[np.ndarray] = deque(list(initial_frames or ()), maxlen=6)

        prev_vol: float | None = None
        skip_duck = bool(is_followup and self._followup_skip_duck)
        self._followup_skip_duck = False
        if self.config.runtime.auto_duck_audio and not skip_duck:
            prev_vol = _duck_master_volume(0.14)

        speech_detected = False
        voiced_frames = 0
        min_voiced_frames = 3 if is_followup else 1
        silence_frames = 0
        start_ts = time.monotonic()
        noise_floor = self._noise_floor
        max_silence_after_speech = (
            11  # ~0.88s natural pause tolerance prevents mid-sentence chop
        )
        max_wait_for_speech = (
            max_wait_override if max_wait_override is not None else 5.0
        )
        max_total_duration = 22.0

        fan_vad = EnergyVAD(
            rate=SAMPLE_RATE,
            start_ms=80,
            hangover_ms=max(850, int(max_silence_after_speech * 80)),
            noise_escape_ms=750,
            noise_escape_db=10.0,
            noise_steady_db=6.0,
        )
        early_mode = getattr(self.config, "early_stt_mode", "auto")
        is_local_stt = not bool(getattr(self.config, "groq_api_key", ""))
        use_early = early_mode == "on" or (early_mode == "auto" and is_local_stt)
        early_tx = (
            EarlyTranscriber(
                stt=_LoopSTTBridge(self.stt),
                rate=SAMPLE_RATE,
                pause_ms=250,
            )
            if use_early
            else None
        )

        try:
            while self._running and not self._stop_capture.is_set():
                elapsed = time.monotonic() - start_ts
                if elapsed > max_total_duration:
                    break
                if not speech_detected and elapsed > max_wait_for_speech:
                    break

                try:
                    chunk = audio_q.get(timeout=0.12)
                except queue.Empty:
                    continue

                raw_pcm = chunk.astype(np.int16).tobytes()
                rms = frame_rms(chunk)
                speech_rms_threshold = adaptive_speech_threshold(noise_floor)
                level = mic_meter_level(rms)
                self._emit_async(
                    self.bus.emit("audio_level", source="mic", level=round(level, 3))
                )

                try:
                    from openjarvis.voice_desktop.sherpa_runtime import is_speech_silero

                    silero_speech = is_speech_silero(chunk.astype(np.float32) / 32768.0)
                except Exception:
                    silero_speech = None

                if silero_speech is True:
                    min_silero_rms = (
                        max(45.0, noise_floor * 1.8)
                        if is_followup
                        else max(22.0, noise_floor * 1.3)
                    )
                    is_voiced = rms >= min_silero_rms
                elif silero_speech is False:
                    is_voiced = rms >= (speech_rms_threshold * 1.8)
                else:
                    is_voiced = rms >= speech_rms_threshold

                vad_events = fan_vad.feed(raw_pcm, emit_speech=False)
                fan_escaped = any(ev.kind == "end" for ev in vad_events) and (
                    fan_vad._steady_samples * 1000
                    >= fan_vad.noise_escape_ms * SAMPLE_RATE
                )

                if is_voiced:
                    if not speech_detected:
                        voiced_frames += 1
                        rolling_lead.append(chunk)
                        if voiced_frames >= min_voiced_frames:
                            speech_detected = True
                            frames.extend(rolling_lead)
                            rolling_lead.clear()
                    else:
                        frames.append(chunk)
                    silence_frames = 0
                elif speech_detected:
                    frames.append(chunk)
                    silence_frames += 1
                    if fan_escaped:
                        noise_floor = max(
                            noise_floor, min(95.0, speech_rms_threshold * 0.92)
                        )
                        break
                    if silence_frames >= max_silence_after_speech:
                        break
                else:
                    if rms >= 5.0:
                        noise_floor = noise_floor * 0.92 + min(rms, 90.0) * 0.08
                    rolling_lead.append(chunk)
                    voiced_frames = 0

                if (
                    early_tx is not None
                    and speech_detected
                    and frames
                    and self._loop
                    and not self._loop.is_closed()
                ):
                    snapshot_bytes = b"".join(
                        f.astype(np.int16).tobytes() for f in frames
                    )
                    try:
                        self._loop.call_soon_threadsafe(
                            early_tx.feed, raw_pcm, snapshot_bytes
                        )
                    except RuntimeError:
                        pass
        finally:
            self._noise_floor = noise_floor
            self._capturing = False
            try:
                from openjarvis.voice_desktop.sherpa_runtime import reset_silero_vad

                reset_silero_vad()
            except Exception:
                pass
            _restore_master_volume(prev_vol)
            self._emit_async(self.bus.emit("audio_level", source="mic", level=0.0))

        if not frames or not speech_detected:
            if early_tx is not None and self._loop and not self._loop.is_closed():
                try:
                    self._loop.call_soon_threadsafe(early_tx.cancel)
                except RuntimeError:
                    pass
            self._emit_async(
                self.bus.set_status(
                    "idle",
                    "Ready" if is_followup else "No speech detected",
                    dnd=self.config.runtime.dnd_enabled,
                    tts=self.config.runtime.tts_enabled,
                    wake_word=self.config.runtime.wake_word_enabled,
                )
            )
            return

        wav_bytes = pcm16_to_wav(frames)
        self._emit_async(
            self._transcribe_and_run(
                wav_bytes, is_followup=is_followup, early_tx=early_tx
            )
        )

    async def _transcribe_and_run(
        self,
        wav_bytes: bytes,
        *,
        is_followup: bool = False,
        early_tx: EarlyTranscriber | None = None,
    ) -> None:
        try:
            await self.bus.set_status(
                "thinking",
                "Transcribing speech...",
                dnd=self.config.runtime.dnd_enabled,
                tts=self.config.runtime.tts_enabled,
                wake_word=self.config.runtime.wake_word_enabled,
            )
            transcript = ""
            if early_tx is not None:
                try:
                    transcript = (await early_tx.take()) or ""
                except Exception:
                    transcript = ""
            if not transcript:
                transcript = await self.stt.transcribe_wav(
                    wav_bytes, is_followup=is_followup
                )
            if not transcript:
                await self.bus.set_status(
                    "idle",
                    "Could not hear clearly",
                    dnd=self.config.runtime.dnd_enabled,
                    tts=self.config.runtime.tts_enabled,
                    wake_word=self.config.runtime.wake_word_enabled,
                )
                return
            await self.bus.emit("voice_transcript", text=transcript)
            await self.on_utterance(transcript)
        except Exception as exc:
            logger.exception("Voice transcription/utterance failed: %s", exc)
            await self.bus.set_status(
                "idle",
                "Ready",
                dnd=self.config.runtime.dnd_enabled,
                tts=self.config.runtime.tts_enabled,
                wake_word=self.config.runtime.wake_word_enabled,
            )
