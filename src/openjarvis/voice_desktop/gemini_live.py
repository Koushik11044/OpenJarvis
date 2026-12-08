"""Google Gemini Live (v1alpha) Real-Time Full-Duplex Audio + 1-FPS Delta Screen Co-Pilot."""

from __future__ import annotations

import asyncio
import io
import logging
import queue
import threading
import time
from typing import Any, Callable

import mss
import numpy as np
from PIL import Image

from openjarvis.win32_hands.bus import EventBus
from openjarvis.win32_hands.config import JarvisConfig
from openjarvis.win32_hands.vision import _find_active_monitor_bbox

logger = logging.getLogger("jarvis.gemini_live")

_LIVE_MODEL_CANDIDATES = (
    "gemini-3.1-flash-live-preview",
    "gemini-2.5-flash-native-audio-latest",
    "gemini-2.5-flash-native-audio-preview-09-2025",
)


def capture_active_screen_jpeg_and_thumb() -> tuple[bytes, np.ndarray]:
    """Capture active monitor (dual-screen aware) as 1280px JPEG + 64x36 grayscale delta thumbnail."""
    with mss.MSS() as sct:
        mon = _find_active_monitor_bbox(sct)
        raw = sct.grab(mon)
        img = Image.frombytes("RGB", raw.size, raw.bgra, "raw", "BGRX")

    thumb = np.asarray(img.convert("L").resize((64, 36)), dtype=np.float32)
    if img.width > 1280:
        ratio = 1280.0 / float(img.width)
        img = img.resize((1280, int(img.height * ratio)), Image.Resampling.BILINEAR)

    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=74)
    return buf.getvalue(), thumb


class GeminiLiveCopilot:
    """Bidirectional native audio + delta screen-share Co-Pilot using existing GEMINI_API_KEY."""

    def __init__(
        self,
        config: JarvisConfig,
        bus: EventBus,
        *,
        mic_release_fn: Callable[[float], Any] | None = None,
    ) -> None:
        self.config = config
        self.bus = bus
        self.mic_release_fn = mic_release_fn
        self._active = False
        self._task: asyncio.Task[None] | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._out_q: queue.Queue[bytes | None] = queue.Queue(maxsize=128)
        self._active_model = ""

    @property
    def is_active(self) -> bool:
        return self._active

    async def toggle(self) -> dict[str, Any]:
        if self._active:
            await self.stop()
            return {"ok": True, "active": False}
        if not self.config.gemini_api_key:
            return {
                "ok": False,
                "active": False,
                "error": "GEMINI_API_KEY is not configured.",
            }
        self._active = True
        self.config.runtime.live_copilot_active = True
        self._task = asyncio.create_task(self._session_runner())
        return {"ok": True, "active": True, "mode": "gemini_live_screen_audio"}

    async def stop(self) -> None:
        self._active = False
        self.config.runtime.live_copilot_active = False
        self._flush_audio_out()
        try:
            self._out_q.put_nowait(None)
        except queue.Full:
            pass
        if self._task and not self._task.done():
            self._task.cancel()
            try:
                await asyncio.wait_for(
                    asyncio.gather(self._task, return_exceptions=True), timeout=2.0
                )
            except Exception:
                pass
        await self.bus.emit("audio_level", source="mic", level=0.0)
        await self.bus.emit("audio_level", source="tts", level=0.0)
        await self.bus.set_status(
            "idle",
            "Live Co-Pilot ended",
            dnd=self.config.runtime.dnd_enabled,
            tts=self.config.runtime.tts_enabled,
            wake_word=self.config.runtime.wake_word_enabled,
        )

    def _flush_audio_out(self) -> None:
        while not self._out_q.empty():
            try:
                self._out_q.get_nowait()
            except queue.Empty:
                break

    async def _session_runner(self) -> None:
        from google import genai
        from google.genai import types

        client = genai.Client(
            api_key=self.config.gemini_api_key,
            http_options={"api_version": "v1alpha"},
        )
        live_cfg = types.LiveConnectConfig(
            response_modalities=[types.Modality.AUDIO],
            system_instruction=types.Content(
                parts=[
                    types.Part.from_text(
                        text=(
                            "You are J.A.R.V.I.S. in Live Co-Pilot mode, watching the user's active monitor in real time "
                            "and conversing naturally. Keep spoken guidance concise, sharp, and immediately helpful."
                        )
                    )
                ]
            ),
        )

        try:
            self._loop = asyncio.get_running_loop()
            for model_id in _LIVE_MODEL_CANDIDATES:
                if not self._active:
                    break
                session_q: queue.Queue[bytes | None] = queue.Queue(maxsize=128)
                self._out_q = session_q
                play_thread: threading.Thread | None = None
                tasks: list[asyncio.Task[None]] = []
                try:
                    async with client.aio.live.connect(
                        model=model_id, config=live_cfg
                    ) as session:
                        self._active_model = model_id
                        await self.bus.set_status(
                            "listening",
                            f"LIVE CO-PILOT ({model_id}) — Watching Screen & Mic",
                            dnd=self.config.runtime.dnd_enabled,
                            tts=self.config.runtime.tts_enabled,
                            wake_word=self.config.runtime.wake_word_enabled,
                        )
                        play_thread = threading.Thread(
                            target=self._speaker_worker,
                            args=(session_q,),
                            daemon=True,
                            name="jarvis-live-spk",
                        )
                        play_thread.start()

                        tasks = [
                            asyncio.create_task(self._stream_mic_loop(session)),
                            asyncio.create_task(
                                self._stream_screen_delta_loop(session)
                            ),
                            asyncio.create_task(self._receive_loop(session)),
                        ]
                        done, pending = await asyncio.wait(
                            tasks, return_when=asyncio.FIRST_COMPLETED
                        )
                        for pt in pending:
                            pt.cancel()
                        if pending:
                            await asyncio.gather(*pending, return_exceptions=True)
                        for dt in done:
                            exc = dt.exception()
                            if exc is not None and not isinstance(
                                exc, asyncio.CancelledError
                            ):
                                raise exc
                        break
                except asyncio.CancelledError:
                    for tk in tasks:
                        tk.cancel()
                    if tasks:
                        await asyncio.gather(*tasks, return_exceptions=True)
                    break
                except Exception as exc:
                    for tk in tasks:
                        tk.cancel()
                    if tasks:
                        await asyncio.gather(*tasks, return_exceptions=True)
                    logger.warning(
                        "Gemini Live model '%s' ended/failed (%s); trying next...",
                        model_id,
                        exc,
                    )
                    continue
                finally:
                    try:
                        session_q.put_nowait(None)
                    except queue.Full:
                        pass
                    if play_thread is not None and play_thread.is_alive():
                        await asyncio.to_thread(play_thread.join, 1.5)
        finally:
            self._active = False
            self.config.runtime.live_copilot_active = False
            try:
                self._out_q.put_nowait(None)
            except queue.Full:
                pass
            await self.bus.emit("audio_level", source="mic", level=0.0)
            await self.bus.emit("audio_level", source="tts", level=0.0)
            await self.bus.set_status(
                "idle",
                "Ready",
                dnd=self.config.runtime.dnd_enabled,
                tts=self.config.runtime.tts_enabled,
                wake_word=self.config.runtime.wake_word_enabled,
            )

    def _speaker_worker(self, out_q: queue.Queue[bytes | None] | None = None) -> None:
        import sounddevice as sd

        q = out_q or self._out_q
        try:
            with sd.OutputStream(samplerate=24000, channels=1, dtype="int16") as out:
                while self._active:
                    try:
                        chunk = q.get(timeout=0.4)
                    except queue.Empty:
                        continue
                    if chunk is None:
                        break
                    arr = np.frombuffer(chunk, dtype=np.int16)
                    if arr.size:
                        out.write(arr)
        except Exception as exc:
            logger.debug("Live speaker output ended: %s", exc)
        finally:
            if self._loop and not self._loop.is_closed():
                try:
                    asyncio.run_coroutine_threadsafe(
                        self.bus.emit("audio_level", source="tts", level=0.0),
                        self._loop,
                    )
                except RuntimeError:
                    pass

    async def _stream_mic_loop(self, session: Any) -> None:
        import sounddevice as sd

        mic_q: asyncio.Queue[bytes] = asyncio.Queue(maxsize=32)
        loop = asyncio.get_running_loop()

        def _mic_cb(indata: np.ndarray, _frames: int, _time: Any, _status: Any) -> None:
            if not self._active or loop.is_closed():
                return
            raw = indata[:, 0].copy().tobytes()
            rms = float(np.sqrt(np.mean(indata[:, 0].astype(np.float32) ** 2))) / 4500.0
            try:
                loop.call_soon_threadsafe(
                    lambda: mic_q.put_nowait(raw) if not mic_q.full() else None
                )
                if rms > 0.06:
                    asyncio.run_coroutine_threadsafe(
                        self.bus.emit("audio_level", source="mic", level=min(1.0, rms)),
                        loop,
                    )
            except RuntimeError:
                pass

        from google.genai import types

        try:
            if self.mic_release_fn is not None:
                await asyncio.to_thread(self.mic_release_fn, 0.4)
            with sd.InputStream(
                samplerate=16000,
                channels=1,
                dtype="int16",
                blocksize=1600,
                device=self.config.mic_device_index,
                callback=_mic_cb,
            ):
                while self._active:
                    try:
                        pcm_bytes = await asyncio.wait_for(mic_q.get(), timeout=0.5)
                    except asyncio.TimeoutError:
                        continue
                    await session.send_realtime_input(
                        audio=types.Blob(
                            data=pcm_bytes, mime_type="audio/pcm;rate=16000"
                        )
                    )
        finally:
            await self.bus.emit("audio_level", source="mic", level=0.0)

    async def _stream_screen_delta_loop(self, session: Any) -> None:
        from google.genai import types

        last_thumb: np.ndarray | None = None
        last_sent_ts = 0.0

        while self._active:
            try:
                jpeg_bytes, thumb = await asyncio.to_thread(
                    capture_active_screen_jpeg_and_thumb
                )
                now = time.monotonic()
                diff = (
                    float(np.mean(np.abs(thumb - last_thumb)))
                    if last_thumb is not None
                    else 999.0
                )
                # Send frame only when screen visibly changed (>4.5 mean gray diff) or every 12s
                if diff >= 4.5 or (now - last_sent_ts) >= 12.0:
                    last_thumb = thumb
                    last_sent_ts = now
                    await session.send_realtime_input(
                        media=types.Blob(data=jpeg_bytes, mime_type="image/jpeg")
                    )
            except Exception as exc:
                logger.debug("Live screen frame skipped: %s", exc)
            await asyncio.sleep(1.1)

    async def _receive_loop(self, session: Any) -> None:
        while self._active:
            got_any = False
            async for resp in session.receive():
                got_any = True
                sc = getattr(resp, "server_content", None)
                if sc is None:
                    continue
                if getattr(sc, "interrupted", False):
                    self._flush_audio_out()
                    await self.bus.emit("audio_level", source="tts", level=0.0)
                    continue
                if getattr(sc, "turn_complete", False):
                    await self.bus.emit("audio_level", source="tts", level=0.0)
                mt = getattr(sc, "model_turn", None)
                if mt and mt.parts:
                    for part in mt.parts:
                        inline = getattr(part, "inline_data", None)
                        if inline and inline.data:
                            try:
                                self._out_q.put_nowait(inline.data)
                            except queue.Full:
                                pass
                            await self.bus.emit("audio_level", source="tts", level=0.45)
            if not got_any:
                break
