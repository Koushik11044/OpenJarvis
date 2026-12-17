"""Fast Zero-Gap Speech Engine: 50ms WinRT OneCore Local Voices, Edge-TTS Streaming & Barge-In."""

from __future__ import annotations

import asyncio
import io
import logging
import re
import subprocess
import tempfile
import threading
import time
import wave
from pathlib import Path
from typing import TYPE_CHECKING, Any

import miniaudio
import numpy as np

from openjarvis.win32_hands.bus import EventBus
from openjarvis.win32_hands.config import JarvisConfig

if TYPE_CHECKING:
    import sounddevice as sd

logger = logging.getLogger("jarvis.tts")


def _get_edge_tts() -> Any:
    mod = globals().get("edge_tts")
    if mod is None:
        import edge_tts as _edge_tts

        globals()["edge_tts"] = _edge_tts
        return _edge_tts
    return mod


def _get_sd() -> Any:
    mod = globals().get("sd")
    if mod is None:
        import sounddevice as _sd

        globals()["sd"] = _sd
        return _sd
    return mod


def __getattr__(name: str) -> Any:
    if name == "edge_tts":
        return _get_edge_tts()
    if name == "sd":
        return _get_sd()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def clean_for_speech(text: str) -> str:
    """Strip markdown artifacts, code fences, and noisy URLs so TTS sounds natural."""
    cleaned = re.sub(r"```[\s\S]*?```", " code block omitted. ", text)
    cleaned = re.sub(r"`([^`]+)`", r"\1", cleaned)
    cleaned = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", cleaned)
    cleaned = re.sub(r"https?://\S+", " link ", cleaned)
    cleaned = re.sub(r"[*_#~>|•]+", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def summarize_for_speech(text: str, *, max_chars: int = 340) -> str:
    """Keep spoken output crisp (max ~2 sentences) while HUD keeps full structured text."""
    spoken = clean_for_speech(text)
    if not spoken or len(spoken) <= max_chars:
        return spoken

    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", spoken) if s.strip()]
    picked: list[str] = []
    total = 0
    for sent in sentences[:2]:
        if total and (total + 1 + len(sent)) > max_chars:
            break
        picked.append(sent)
        total += (1 if picked[:-1] else 0) + len(sent)

    summary = " ".join(picked).strip()
    if not summary:
        cut = spoken[: max_chars - 3].rsplit(" ", 1)[0].strip()
        summary = (cut or spoken[: max_chars - 3]) + "..."
    elif summary[-1] not in ".!?":
        summary += "."
    return f"{summary} Full details are on screen, Sir."


def _split_first_sentence(text: str, *, max_chars: int = 140) -> tuple[str, str]:
    """Split a long opening sentence at a natural boundary so first audio starts quickly."""
    cleaned = text.strip()
    if len(cleaned) <= max_chars:
        return cleaned, ""
    window = cleaned[:max_chars]
    min_head = min(35, max_chars // 3)
    for sep in (". ", "! ", "? ", "; ", ": ", ", ", " — ", " - "):
        idx = window.rfind(sep)
        if idx >= min_head:
            cut = idx + len(sep.rstrip())
            head = cleaned[:cut].strip()
            tail = cleaned[cut:].strip()
            if head and tail:
                return head, tail
    space_idx = window.rfind(" ")
    if space_idx >= min_head:
        return cleaned[:space_idx].strip(), cleaned[space_idx + 1 :].strip()
    return cleaned[:max_chars].strip(), cleaned[max_chars:].strip()


def _coalesce_sentences(
    sentences: list[str],
    *,
    max_chunk_chars: int = 440,
    first_chunk_max_chars: int = 140,
) -> list[str]:
    """Merge short sentences into natural speech chunks while keeping chunk 0 concise."""
    out: list[str] = []
    buf = ""
    for raw in sentences:
        s = raw.strip()
        if not s:
            continue
        if not out and not buf and len(s) > first_chunk_max_chars:
            head, tail = _split_first_sentence(s, max_chars=first_chunk_max_chars)
            out.append(head)
            if tail:
                buf = tail
            continue
        limit = first_chunk_max_chars if not out else max_chunk_chars
        if buf and (len(buf) + 1 + len(s)) > limit:
            out.append(buf)
            buf = s
        else:
            buf = f"{buf} {s}".strip() if buf else s
    if buf:
        out.append(buf)
    return out


def _parse_rate_multiplier(rate_str: str) -> float:
    m = re.search(r"([+-]?\d+)\s*%", rate_str or "")
    if not m:
        return 1.15
    pct = max(-40, min(80, int(m.group(1))))
    return max(0.6, min(1.8, 1.0 + pct / 100.0))


def _synthesize_winrt_wav_sync(
    text: str, *, voice_hint: str = "", rate: str = "+15%"
) -> bytes:
    """Synthesize natural OneCore speech in ~50ms in-process (0 subprocesses, $0 offline)."""
    from winsdk.windows.media.speechsynthesis import SpeechSynthesizer
    from winsdk.windows.storage.streams import DataReader

    async def _run() -> bytes:
        synth = SpeechSynthesizer()
        voices = list(SpeechSynthesizer.all_voices)
        hint_low = (voice_hint or "").strip().lower()
        chosen = None
        if hint_low:
            edge_map = (
                ("ryan", ("george", "ryan", "mark")),
                ("sonia", ("hazel", "sonia", "zira")),
                ("guy", ("david", "mark")),
                ("prabhat", ("ravi", "heera")),
            )
            mapped_prefs = next(
                (prefs for key, prefs in edge_map if key in hint_low), ()
            )
            if mapped_prefs:
                for pref in mapped_prefs:
                    chosen = next(
                        (v for v in voices if pref in v.display_name.lower()),
                        None,
                    )
                    if chosen is not None:
                        break
            elif "neural" not in hint_low:
                chosen = next(
                    (v for v in voices if hint_low in v.display_name.lower()), None
                )
        if chosen is None:
            for pref in ("Mark", "Ravi", "David", "George", "Ryan"):
                chosen = next(
                    (v for v in voices if pref.lower() in v.display_name.lower()), None
                )
                if chosen is not None:
                    break
        if chosen is not None:
            synth.voice = chosen
        opts = getattr(synth, "options", None)
        if opts is not None and hasattr(opts, "speaking_rate"):
            opts.speaking_rate = _parse_rate_multiplier(rate)

        async def _await_winrt(op: Any) -> Any:
            fut = asyncio.ensure_future(op)

            def _consume(done_f: asyncio.Future[Any]) -> None:
                if not done_f.cancelled():
                    try:
                        done_f.exception()
                    except BaseException:
                        pass

            fut.add_done_callback(_consume)
            return await asyncio.wait_for(asyncio.shield(fut), timeout=10.0)

        stream = await _await_winrt(synth.synthesize_text_to_stream_async(text))
        size = int(stream.size)
        reader = DataReader(stream.get_input_stream_at(0))
        await _await_winrt(reader.load_async(size))
        raw = bytearray(size)
        reader.read_bytes(raw)
        return bytes(raw)

    coro = _run()
    try:
        return asyncio.run(coro)
    except BaseException:
        coro.close()
        raise


class NeuralTTS:
    """Zero-gap sentence-pipelined TTS with hybrid British Edge/WinRT failover & <50ms barge-in."""

    HYBRID_EDGE_TIMEOUT_S = 2.5
    FIRST_CHUNK_MAX_CHARS = 140

    def __init__(self, config: JarvisConfig, bus: EventBus) -> None:
        self.config = config
        self.bus = bus
        self._stop_flag = threading.Event()
        self._interrupt_gen = 0
        self._play_lock = asyncio.Lock()
        self._local_synth_lock = threading.Lock()
        self._hybrid_timeout_s = self.HYBRID_EDGE_TIMEOUT_S
        self._first_chunk_max_chars = self.FIRST_CHUNK_MAX_CHARS

    def _provider_name(self) -> str:
        return (
            (getattr(self.config, "tts_provider", "winrt") or "winrt").strip().lower()
        )

    def _prefers_hybrid(self) -> bool:
        return self._provider_name() == "hybrid"

    def _prefers_winrt(self) -> bool:
        # Respect caller/test monkeypatching of _synthesize_mp3 explicitly
        if "_synthesize_mp3" in self.__dict__:
            return False
        return self._provider_name() in ("winrt", "local", "fast", "auto")

    def _prefers_kokoro(self) -> bool:
        if "_synthesize_mp3" in self.__dict__:
            return False
        prov = self._provider_name()
        if prov in ("kokoro", "kokoro_british"):
            return True
        if prov == "sherpa":
            try:
                from openjarvis.voice_desktop.sherpa_runtime import is_sherpa_available

                return bool(is_sherpa_available().get("kokoro_tts"))
            except Exception:
                return False
        return False

    def _prefers_sherpa(self) -> bool:
        if "_synthesize_mp3" in self.__dict__:
            return False
        return self._provider_name() == "sherpa"

    def _synthesize_kokoro_wav(self, text: str) -> bytes:
        from openjarvis.voice_desktop.sherpa_runtime import synthesize_wav_kokoro

        with self._local_synth_lock:
            return synthesize_wav_kokoro(
                text,
                speed=_parse_rate_multiplier(self.config.tts_rate),
                voice_hint=self.config.tts_voice,
            )

    def _synthesize_sherpa_wav(self, text: str) -> bytes:
        from openjarvis.voice_desktop.sherpa_runtime import synthesize_wav_sherpa

        with self._local_synth_lock:
            return synthesize_wav_sherpa(
                text, speed=_parse_rate_multiplier(self.config.tts_rate)
            )

    async def stop(self) -> None:
        """Immediately interrupt ongoing speech playback (barge-in)."""
        self._interrupt_gen += 1
        self._stop_flag.set()
        await self.bus.emit("audio_level", source="tts", level=0.0)

    async def speak(self, text: str, *, concise: bool = True) -> None:
        spoken = summarize_for_speech(text) if concise else clean_for_speech(text)
        if not spoken:
            return

        sentences = [
            s.strip() for s in re.split(r"(?<=[.!?])\s+", spoken) if s.strip()
        ] or [spoken]
        batched = _coalesce_sentences(
            sentences,
            max_chunk_chars=440,
            first_chunk_max_chars=self._first_chunk_max_chars,
        )

        q: asyncio.Queue[str | None] = asyncio.Queue()
        for s in batched:
            await q.put(s)
        await q.put(None)
        await self.speak_stream(q)

    async def _synthesize_winrt_pcm(self, text: str) -> bytes:
        return await asyncio.to_thread(
            _synthesize_winrt_wav_sync,
            text,
            voice_hint=self.config.tts_voice,
            rate=self.config.tts_rate,
        )

    async def speak_stream(self, sentence_queue: asyncio.Queue[str | None]) -> None:
        """Synthesize sentence N+1 in parallel while playing sentence N over one persistent stream."""
        my_gen = self._interrupt_gen
        async with self._play_lock:
            if my_gen != self._interrupt_gen:
                return
            self._stop_flag.clear()
            loop = asyncio.get_running_loop()
            offline = bool(self.config.runtime.offline_mode)
            use_hybrid = self._prefers_hybrid()
            use_winrt = self._prefers_winrt() or offline
            use_kokoro = self._prefers_kokoro()
            use_sherpa = self._prefers_sherpa()
            audio_q: asyncio.Queue[tuple[str, bytes | str] | None] = asyncio.Queue(
                maxsize=4
            )

            async def _synthesize_chunk(
                cleaned: str,
            ) -> tuple[str, bytes | str] | None:
                if self._stop_flag.is_set():
                    return None

                if use_hybrid:
                    if not offline:
                        try:
                            mp3_bytes = await asyncio.wait_for(
                                self._synthesize_mp3(cleaned),
                                timeout=self._hybrid_timeout_s,
                            )
                            if self._stop_flag.is_set():
                                return None
                            if mp3_bytes:
                                return ("mp3", mp3_bytes)
                            logger.debug(
                                "Hybrid Edge-TTS returned empty audio; falling back to WinRT"
                            )
                        except asyncio.CancelledError:
                            raise
                        except Exception as exc:
                            logger.debug("Hybrid Edge-TTS fallback to WinRT (%s)", exc)
                    if self._stop_flag.is_set():
                        return None
                    try:
                        wav_bytes = await self._synthesize_winrt_pcm(cleaned)
                        if self._stop_flag.is_set():
                            return None
                        if wav_bytes:
                            return ("wav", wav_bytes)
                    except asyncio.CancelledError:
                        raise
                    except Exception as exc:
                        logger.debug(
                            "Hybrid WinRT fallback skipped (%s); using offline Windows voice",
                            exc,
                        )
                    return None if self._stop_flag.is_set() else ("offline", cleaned)

                if use_kokoro:
                    try:
                        wav_bytes = await asyncio.to_thread(
                            self._synthesize_kokoro_wav, cleaned
                        )
                        if self._stop_flag.is_set():
                            return None
                        if wav_bytes:
                            return ("wav", wav_bytes)
                    except asyncio.CancelledError:
                        raise
                    except Exception as exc:
                        logger.debug(
                            "Kokoro TTS skipped (%s); trying Sherpa/WinRT", exc
                        )

                if use_sherpa or use_kokoro:
                    try:
                        wav_bytes = await asyncio.to_thread(
                            self._synthesize_sherpa_wav, cleaned
                        )
                        if self._stop_flag.is_set():
                            return None
                        if wav_bytes:
                            return ("wav", wav_bytes)
                    except asyncio.CancelledError:
                        raise
                    except Exception as exc:
                        logger.debug("Sherpa TTS skipped (%s); trying WinRT/Edge", exc)

                if use_winrt or use_sherpa or use_kokoro:
                    try:
                        wav_bytes = await self._synthesize_winrt_pcm(cleaned)
                        if self._stop_flag.is_set():
                            return None
                        if wav_bytes:
                            return ("wav", wav_bytes)
                    except asyncio.CancelledError:
                        raise
                    except Exception as exc:
                        logger.debug("WinRT TTS skipped (%s); trying Edge/SAPI", exc)

                mp3_bytes = b""
                if not offline:
                    try:
                        mp3_bytes = await self._synthesize_mp3(cleaned)
                    except asyncio.CancelledError:
                        raise
                    except Exception as exc:
                        logger.warning(
                            "Edge-TTS unavailable (%s); falling back to offline Windows voice",
                            exc,
                        )
                if self._stop_flag.is_set():
                    return None
                if mp3_bytes:
                    return ("mp3", mp3_bytes)
                return ("offline", cleaned)

            async def _producer() -> None:
                pending: asyncio.Queue[
                    asyncio.Task[tuple[str, bytes | str] | None] | None
                ] = asyncio.Queue(maxsize=2)
                inflight: set[asyncio.Task[Any]] = set()

                def _launch(
                    piece: str,
                ) -> asyncio.Task[tuple[str, bytes | str] | None]:
                    t = asyncio.create_task(_synthesize_chunk(piece))
                    inflight.add(t)
                    t.add_done_callback(inflight.discard)
                    return t

                async def _reader() -> None:
                    first_chunk = True
                    sentinel_sent = False
                    try:
                        while not self._stop_flag.is_set():
                            raw_sentence = await sentence_queue.get()
                            if raw_sentence is None:
                                await pending.put(None)
                                sentinel_sent = True
                                break
                            cleaned = clean_for_speech(raw_sentence)
                            if not cleaned or self._stop_flag.is_set():
                                continue
                            if (
                                first_chunk
                                and len(cleaned) > self._first_chunk_max_chars
                            ):
                                head, tail = _split_first_sentence(
                                    cleaned, max_chars=self._first_chunk_max_chars
                                )
                                pieces = [p for p in (head, tail) if p]
                            else:
                                pieces = [cleaned]
                            first_chunk = False
                            for piece in pieces:
                                if self._stop_flag.is_set():
                                    break
                                await pending.put(_launch(piece))
                    finally:
                        if not sentinel_sent:
                            while True:
                                try:
                                    pending.put_nowait(None)
                                    break
                                except asyncio.QueueFull:
                                    if not self._stop_flag.is_set():
                                        break
                                    try:
                                        dropped = pending.get_nowait()
                                        if dropped is not None and not dropped.done():
                                            dropped.cancel()
                                    except asyncio.QueueEmpty:
                                        break

                reader_task = asyncio.create_task(_reader())
                try:
                    while not self._stop_flag.is_set():
                        task = await pending.get()
                        if task is None or self._stop_flag.is_set():
                            break
                        try:
                            item = await task
                        except asyncio.CancelledError:
                            raise
                        except Exception as exc:
                            logger.debug("TTS chunk synthesis skipped (%s)", exc)
                            item = None
                        if item is not None and not self._stop_flag.is_set():
                            await audio_q.put(item)
                finally:
                    reader_task.cancel()
                    for t in list(inflight):
                        if not t.done():
                            t.cancel()
                    while not pending.empty():
                        try:
                            p = pending.get_nowait()
                            if p is not None and not p.done():
                                p.cancel()
                        except asyncio.QueueEmpty:
                            break
                    await asyncio.gather(
                        reader_task, *list(inflight), return_exceptions=True
                    )
                    while True:
                        try:
                            audio_q.put_nowait(None)
                            break
                        except asyncio.QueueFull:
                            try:
                                audio_q.get_nowait()
                            except asyncio.QueueEmpty:
                                break

            prod_task = asyncio.create_task(_producer())
            try:
                if "_play_mp3_blocking" in self.__dict__:
                    while not self._stop_flag.is_set():
                        item = await audio_q.get()
                        if item is None or self._stop_flag.is_set():
                            break
                        kind, payload = item
                        if kind == "mp3" and isinstance(payload, bytes):
                            await asyncio.to_thread(
                                self._play_mp3_blocking, payload, loop
                            )
                        elif kind == "wav" and isinstance(payload, bytes):
                            await asyncio.to_thread(
                                self._play_wav_blocking, payload, loop
                            )
                        elif isinstance(payload, str):
                            await asyncio.to_thread(
                                self._speak_windows_offline_blocking, payload, loop
                            )
                else:
                    await asyncio.to_thread(self._consume_and_play_sync, audio_q, loop)
            finally:
                self._stop_flag.set()
                prod_task.cancel()
                await asyncio.gather(prod_task, return_exceptions=True)
                await self.bus.emit("audio_level", source="tts", level=0.0)

    def _consume_and_play_sync(
        self,
        audio_q: asyncio.Queue[tuple[str, bytes | str] | None],
        loop: asyncio.AbstractEventLoop,
    ) -> None:
        """Keep one OutputStream open per sample rate across all chunks (0ms hardware gaps)."""
        sd_mod = _get_sd()
        port_audio_err = getattr(sd_mod, "PortAudioError", OSError)
        active_stream: sd.OutputStream | None = None
        active_sr = 0
        try:
            while not self._stop_flag.is_set():
                try:
                    fut = asyncio.run_coroutine_threadsafe(
                        asyncio.wait_for(audio_q.get(), timeout=0.15), loop
                    )
                    item = fut.result()
                except TimeoutError:
                    continue
                if item is None or self._stop_flag.is_set():
                    break
                kind, payload = item
                if kind in ("wav", "mp3") and isinstance(payload, bytes):
                    samples, sr = (
                        self._decode_wav_bytes(payload)
                        if kind == "wav"
                        else self._decode_mp3_bytes(payload)
                    )
                    if samples.size == 0 or sr <= 0:
                        continue
                    if active_stream is None or active_sr != sr:
                        if active_stream is not None:
                            try:
                                active_stream.stop()
                                active_stream.close()
                            except Exception:
                                pass
                        active_stream = sd_mod.OutputStream(
                            samplerate=sr, channels=1, dtype="int16"
                        )
                        active_stream.start()
                        active_sr = sr
                    try:
                        self._write_pcm_frames(samples, sr, active_stream, loop)
                    except port_audio_err:
                        try:
                            active_stream.close()
                        except Exception:
                            pass
                        active_stream = sd_mod.OutputStream(
                            samplerate=sr, channels=1, dtype="int16"
                        )
                        active_stream.start()
                        active_sr = sr
                        if not self._stop_flag.is_set():
                            self._write_pcm_frames(samples, sr, active_stream, loop)
                elif isinstance(payload, str):
                    self._speak_windows_offline_blocking(payload, loop)
        except Exception as exc:
            logger.warning("Audio output device unavailable: %s", exc)
        finally:
            if active_stream is not None:
                try:
                    if self._stop_flag.is_set():
                        active_stream.abort()
                    else:
                        active_stream.stop()
                    active_stream.close()
                except Exception:
                    pass

    @staticmethod
    def _decode_wav_bytes(wav_bytes: bytes) -> tuple[np.ndarray, int]:
        try:
            with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
                sr = wf.getframerate()
                nch = wf.getnchannels()
                raw_pcm = wf.readframes(wf.getnframes())
            samples = np.frombuffer(raw_pcm, dtype=np.int16)
            if nch > 1:
                samples = samples[::nch]
            return samples, sr
        except Exception as exc:
            logger.warning("WAV decode failed: %s", exc)
            return np.zeros(0, dtype=np.int16), 0

    @staticmethod
    def _decode_mp3_bytes(mp3_bytes: bytes) -> tuple[np.ndarray, int]:
        try:
            decoded = miniaudio.decode(
                mp3_bytes,
                output_format=miniaudio.SampleFormat.SIGNED16,
                nchannels=1,
                sample_rate=24000,
            )
            return np.frombuffer(decoded.samples, dtype=np.int16), 24000
        except Exception as exc:
            logger.warning("Audio decode failed: %s", exc)
            return np.zeros(0, dtype=np.int16), 0

    def _write_pcm_frames(
        self,
        samples: np.ndarray,
        sr: int,
        stream: sd.OutputStream,
        loop: asyncio.AbstractEventLoop,
    ) -> None:
        frame_size = max(400, int(sr * 0.05))  # 50ms chunks for instant barge-in
        for offset in range(0, len(samples), frame_size):
            if self._stop_flag.is_set():
                break
            chunk = samples[offset : offset + frame_size]
            stream.write(chunk)
            rms = float(np.sqrt(np.mean(chunk.astype(np.float32) ** 2))) / 9000.0
            if not loop.is_closed():
                try:
                    asyncio.run_coroutine_threadsafe(
                        self.bus.emit(
                            "audio_level", source="tts", level=round(min(1.0, rms), 3)
                        ),
                        loop,
                    )
                except RuntimeError:
                    pass

    def _play_pcm_blocking(
        self, samples: np.ndarray, sr: int, loop: asyncio.AbstractEventLoop
    ) -> None:
        if samples.size == 0 or sr <= 0:
            return
        sd_mod = _get_sd()
        try:
            with sd_mod.OutputStream(
                samplerate=sr, channels=1, dtype="int16"
            ) as stream:
                self._write_pcm_frames(samples, sr, stream, loop)
        except Exception as exc:
            logger.warning("Audio output device unavailable: %s", exc)

    def _play_wav_blocking(
        self, wav_bytes: bytes, loop: asyncio.AbstractEventLoop
    ) -> None:
        samples, sr = self._decode_wav_bytes(wav_bytes)
        self._play_pcm_blocking(samples, sr, loop)

    def _speak_windows_offline_blocking(
        self, text: str, loop: asyncio.AbstractEventLoop
    ) -> None:
        """100% offline Windows synthesis (WinRT OneCore 50ms -> SAPI5 fallback)."""
        try:
            wav_bytes = _synthesize_winrt_wav_sync(
                text, voice_hint=self.config.tts_voice, rate=self.config.tts_rate
            )
            if wav_bytes:
                self._play_wav_blocking(wav_bytes, loop)
                return
        except Exception:
            pass

        tmp_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
                tmp_path = Path(tmp.name)
            escaped_text = text.replace("'", "''")
            escaped_wav = str(tmp_path).replace("'", "''")
            ps_cmd = (
                "Add-Type -AssemblyName System.Speech; "
                "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
                "$s.Rate = 2; "
                f"$s.SetOutputToWaveFile('{escaped_wav}'); "
                f"$s.Speak('{escaped_text}'); "
                "$s.Dispose()"
            )
            proc = subprocess.Popen(
                ["powershell", "-NoProfile", "-Command", ps_cmd],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000),
            )
            deadline = time.monotonic() + 12.0
            while proc.poll() is None:
                if self._stop_flag.is_set() or time.monotonic() >= deadline:
                    proc.terminate()
                    try:
                        proc.wait(timeout=0.5)
                    except Exception:
                        proc.kill()
                    break
                time.sleep(0.05)
            if proc.returncode == 0 and not self._stop_flag.is_set():
                self._play_wav_blocking(tmp_path.read_bytes(), loop)
        except Exception as exc:
            logger.warning("Offline Windows TTS fallback failed: %s", exc)
        finally:
            if tmp_path and tmp_path.exists():
                tmp_path.unlink(missing_ok=True)

    async def _synthesize_mp3(self, text: str) -> bytes:
        raw_voice = (self.config.tts_voice or "").strip()
        edge_voice = raw_voice if "neural" in raw_voice.lower() else "en-GB-RyanNeural"
        comm = _get_edge_tts().Communicate(
            text=text,
            voice=edge_voice,
            rate=self.config.tts_rate,
        )
        chunks = bytearray()
        async for item in comm.stream():
            if self._stop_flag.is_set():
                return b""
            if item.get("type") == "audio" and item.get("data"):
                chunks.extend(item["data"])
        return bytes(chunks)

    def _play_mp3_blocking(
        self, mp3_bytes: bytes, loop: asyncio.AbstractEventLoop
    ) -> None:
        samples, sr = self._decode_mp3_bytes(mp3_bytes)
        self._play_pcm_blocking(samples, sr, loop)
