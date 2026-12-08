"""Granola-Style Bot-Free Live Meeting & Lecture Scribe via Windows WASAPI Speaker Loopback."""

from __future__ import annotations

import asyncio
import io
import logging
import queue
import threading
import time
import wave
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from openjarvis.voice_desktop.stt import STTProvider
from openjarvis.win32_hands.bus import EventBus
from openjarvis.win32_hands.config import MEETINGS_DIR
from openjarvis.win32_hands.memory_store import MemoryStore
from openjarvis.win32_hands.permissions import PermissionTier, ToolRegistry

logger = logging.getLogger("jarvis.meeting_scribe")


def pcm_float_or_int16_to_16k_wav(
    samples: np.ndarray, src_rate: int, channels: int
) -> tuple[bytes, float]:
    """Downmix multi-channel loopback audio to 16kHz mono int16 WAV bytes + normalized RMS."""
    if samples.size == 0:
        return b"", 0.0
    if channels > 1:
        usable = (samples.size // channels) * channels
        mono = samples[:usable].reshape(-1, channels).astype(np.float32).mean(axis=1)
    else:
        mono = samples.astype(np.float32)

    # Normalize int16 scale if needed
    max_abs = float(np.max(np.abs(mono))) if mono.size else 0.0
    if max_abs > 2.0:
        mono = mono / 32768.0

    rms = float(np.sqrt(np.mean(mono**2))) if mono.size else 0.0
    if src_rate != 16000 and mono.size > 16:
        target_len = max(1, int(round(mono.size * 16000.0 / float(src_rate))))
        x_old = np.linspace(0.0, 1.0, num=mono.size, endpoint=False)
        x_new = np.linspace(0.0, 1.0, num=target_len, endpoint=False)
        mono = np.interp(x_new, x_old, mono).astype(np.float32)

    pcm16 = np.clip(mono * 32767.0, -32768, 32767).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(pcm16.tobytes())
    return buf.getvalue(), rms


class SystemAudioScribe:
    """Captures laptop speaker/headphone audio via WASAPI loopback (0 bots joining Zoom/Meet/Teams)."""

    def __init__(
        self,
        *,
        stt: STTProvider,
        store: MemoryStore,
        bus: EventBus,
    ) -> None:
        self.stt = stt
        self.store = store
        self.bus = bus
        self._running = False
        self._session_title = ""
        self._session_file: Path | None = None
        self._lines: list[tuple[str, str]] = []
        self._thread: threading.Thread | None = None
        self._loop: asyncio.AbstractEventLoop | None = None

    @property
    def is_active(self) -> bool:
        return self._running

    def start_session(self, title: str = "Live Session") -> dict[str, Any]:
        if self._running:
            return {
                "ok": True,
                "already_running": True,
                "title": self._session_title,
                "transcript_file": str(self._session_file),
                "segments_captured": len(self._lines),
            }
        MEETINGS_DIR.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        safe_title = (
            "".join(c if c.isalnum() or c in " _-" else "" for c in title).strip()
            or "Session"
        )
        self._session_title = safe_title
        self._session_file = MEETINGS_DIR / f"{stamp}_{safe_title.replace(' ', '_')}.md"
        self._session_file.write_text(
            f"# {safe_title} — Live Transcript ({datetime.now().strftime('%Y-%m-%d %H:%M')})\n\n",
            encoding="utf-8",
        )
        self._lines = []
        self._chunk_seq = 0
        self._running = True
        try:
            self._loop = asyncio.get_running_loop()
        except RuntimeError:
            self._loop = None

        self._thread = threading.Thread(
            target=self._loopback_worker, daemon=True, name="jarvis-wasapi-scribe"
        )
        self._thread.start()
        return {
            "ok": True,
            "status": "recording_system_audio",
            "title": safe_title,
            "transcript_file": str(self._session_file),
            "note": "Bot-free WASAPI loopback active — transcribing speaker/headphone audio every ~18s.",
        }

    def stop_session(self) -> dict[str, Any]:
        was_running = self._running
        self._running = False
        if self._session_file and self._lines:
            self.store.replace_kb_chunks_for_source(
                str(self._session_file),
                self._session_title,
                self._lines,
            )
        return {
            "ok": True,
            "stopped": was_running,
            "title": self._session_title,
            "transcript_file": str(self._session_file) if self._session_file else "",
            "segments_captured": len(self._lines),
            "recent_transcript": self.get_transcript_text(max_chars=6000),
        }

    def get_transcript_text(self, max_chars: int = 8000) -> str:
        joined = "\n".join(f"[{ts}] {txt}" for ts, txt in self._lines)
        return joined[-max_chars:]

    def _loopback_worker(self) -> None:
        try:
            import pyaudiowpatch as pyaudio
        except Exception as exc:
            logger.warning("pyaudiowpatch unavailable for loopback scribe: %s", exc)
            self._running = False
            return

        pa = pyaudio.PyAudio()
        stream = None
        try:
            loopback_dev = pa.get_default_wasapi_loopback()
            rate = int(loopback_dev.get("defaultSampleRate", 48000))
            channels = max(1, int(loopback_dev.get("maxInputChannels", 2)))
            chunk_frames = 2048

            pcm_q: queue.Queue[np.ndarray] = queue.Queue(maxsize=400)

            def _pa_callback(
                in_data: bytes, _frame_count: int, _time_info: Any, _status: Any
            ) -> tuple[None, int]:
                if in_data:
                    arr_cb = np.frombuffer(in_data, dtype=np.int16).copy()
                    try:
                        pcm_q.put_nowait(arr_cb)
                    except queue.Full:
                        pass
                return (None, pyaudio.paContinue)

            stream = pa.open(
                format=pyaudio.paInt16,
                channels=channels,
                rate=rate,
                input=True,
                input_device_index=int(loopback_dev["index"]),
                frames_per_buffer=chunk_frames,
                stream_callback=_pa_callback,
            )
            stream.start_stream()

            buf_arrays: list[np.ndarray] = []
            window_start = time.monotonic()

            while self._running:
                try:
                    arr = pcm_q.get(timeout=0.25)
                    buf_arrays.append(arr)
                except queue.Empty:
                    pass

                if (time.monotonic() - window_start) >= 18.0:
                    combined = (
                        np.concatenate(buf_arrays)
                        if buf_arrays
                        else np.array([], dtype=np.int16)
                    )
                    buf_arrays = []
                    window_start = time.monotonic()
                    wav_bytes, rms = pcm_float_or_int16_to_16k_wav(
                        combined, rate, channels
                    )
                    if (
                        rms >= 0.008
                        and wav_bytes
                        and self._loop
                        and not self._loop.is_closed()
                    ):
                        asyncio.run_coroutine_threadsafe(
                            self._transcribe_and_append(wav_bytes), self._loop
                        )

            while not pcm_q.empty():
                try:
                    buf_arrays.append(pcm_q.get_nowait())
                except queue.Empty:
                    break
            if buf_arrays:
                combined = np.concatenate(buf_arrays)
                if combined.size >= (rate * channels):
                    wav_bytes, rms = pcm_float_or_int16_to_16k_wav(
                        combined, rate, channels
                    )
                    if (
                        rms >= 0.008
                        and wav_bytes
                        and self._loop
                        and not self._loop.is_closed()
                    ):
                        asyncio.run_coroutine_threadsafe(
                            self._transcribe_and_append(wav_bytes), self._loop
                        )
        except Exception as exc:
            logger.warning("WASAPI loopback scribe stopped: %s", exc)
        finally:
            self._running = False
            if stream is not None:
                try:
                    stream.stop_stream()
                    stream.close()
                except Exception:
                    pass
            pa.terminate()

    async def _transcribe_and_append(self, wav_bytes: bytes) -> None:
        try:
            txt = (await self.stt.transcribe_wav(wav_bytes)).strip()
            if len(txt) < 3:
                return
            ts = datetime.now().strftime("%H:%M:%S")
            self._lines.append((ts, txt))
            if len(self._lines) > 2000:
                self._lines = self._lines[-2000:]
            seq = getattr(self, "_chunk_seq", len(self._lines) - 1)
            self._chunk_seq = seq + 1
            if self._session_file:
                with self._session_file.open("a", encoding="utf-8") as f:
                    f.write(f"- **[{ts}]** {txt}\n")
                if hasattr(self.store, "append_kb_chunk"):
                    self.store.append_kb_chunk(
                        str(self._session_file),
                        self._session_title,
                        ts,
                        txt,
                        chunk_index=seq,
                    )
                else:
                    self.store.replace_kb_chunks_for_source(
                        str(self._session_file),
                        self._session_title,
                        self._lines,
                    )
        except Exception as exc:
            logger.debug("Loopback chunk transcription skipped: %s", exc)


def register_meeting_scribe_tools(
    registry: ToolRegistry, scribe: SystemAudioScribe
) -> None:
    """Register bot-free system audio lecture/meeting transcription tools."""

    @registry.register(
        name="meeting_lecture_scribe",
        description=(
            "Bot-free live Meeting, Zoom/Meet/Teams, & Lecture Scribe (captures laptop speaker/headphone audio "
            "locally via WASAPI loopback with zero bots joining the call). Actions: 'start' begins live background "
            "transcription; 'get_transcript' retrieves recent spoken content to summarize or answer questions; "
            "'status' checks recording state; 'stop' finishes and indexes the session."
        ),
        parameters={
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["start", "stop", "status", "get_transcript"],
                    "description": "Scribe operation.",
                },
                "title": {
                    "type": "string",
                    "description": "Optional session/lecture title when action='start' (e.g. 'OS Lecture 5').",
                },
                "max_chars": {
                    "type": "integer",
                    "description": "Max recent transcript characters to return (default 8000).",
                },
            },
            "required": ["action"],
        },
        tier=PermissionTier.AUTO_SAFE,
    )
    async def meeting_lecture_scribe(
        action: str, title: str = "Live Lecture", max_chars: int = 8000
    ) -> dict[str, Any]:
        if action == "start":
            return scribe.start_session(title=title)
        if action == "stop":
            return scribe.stop_session()
        if action == "status":
            return {
                "active": scribe.is_active,
                "title": scribe._session_title,
                "segments_captured": len(scribe._lines),
                "transcript_file": str(scribe._session_file)
                if scribe._session_file
                else "",
            }
        return {
            "active": scribe.is_active,
            "title": scribe._session_title,
            "segments_captured": len(scribe._lines),
            "transcript_file": str(scribe._session_file)
            if scribe._session_file
            else "",
            "transcript": scribe.get_transcript_text(
                max_chars=max(500, min(20000, int(max_chars)))
            ),
        }
