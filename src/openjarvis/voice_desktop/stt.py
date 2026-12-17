"""Speech-to-Text adapter: Groq Whisper Turbo (~150ms), Gemini Audio, + Offline Windows System.Speech fallback."""

from __future__ import annotations

import asyncio
import io
import logging
import re
import subprocess
import tempfile
import threading
import wave
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any

import httpx
import numpy as np

from openjarvis.win32_hands.config import JarvisConfig
from openjarvis.win32_hands.llm_compat import LLMRouter

if TYPE_CHECKING:
    from openjarvis.win32_hands.memory_store import MemoryStore

logger = logging.getLogger("jarvis.stt")
_FW_LOCK = threading.Lock()
_FW_CACHE: Any | None = None
_LOCAL_STT_LOCK = threading.Lock()

_PHANTOM_CAPTIONS_RE = re.compile(
    r"(?:thanks?\s+for\s+watching|thank\s+you\s+for\s+watching|subtitles\s+by|amara\.org|please\s+subscribe|以上です|ご視聴ありがとうございました|字幕|mbc\s*뉴스|시청해\s*주셔서\s*감사합니다)",
    re.I,
)
_SILENCE_HALLUCINATIONS = frozenset(
    {
        "thank you",
        "thank you very much",
        "thanks a lot",
        "you",
        "bye",
        "bye bye",
        "pfff",
        "puh",
        "uh",
        "um",
        "hmm",
        "so",
        "the",
        "a",
        "i",
    }
)
_SOFT_HALLUCINATIONS = frozenset({"thanks", "okay"})


def _wav_pcm_rms(wav_bytes: bytes) -> float | None:
    """Return raw PCM16 RMS from a RIFF WAV buffer, or None for non-WAV synthetic bytes."""
    if len(wav_bytes) < 44 or wav_bytes[:4] != b"RIFF":
        return None
    try:
        with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
            if wf.getsampwidth() != 2:
                return None
            pcm = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16)
            if pcm.size == 0:
                return 0.0
            arr = pcm.astype(np.float32, copy=False)
            return float(np.sqrt(np.mean(arr * arr)))
    except Exception:
        return None


def clean_stt_transcript(
    text: str,
    *,
    wav_bytes: bytes = b"",
    max_no_speech_prob: float | None = None,
    avg_logprob: float | None = None,
    is_followup: bool = False,
) -> str:
    """Filter Whisper silence hallucinations and noise artifacts while preserving real short replies."""
    cleaned = (text or "").strip()
    if not cleaned:
        return ""
    norm = re.sub(r"[\s.,!?;:\"'`~…-]+", " ", cleaned).strip().lower()
    if not norm:
        return ""
    if _PHANTOM_CAPTIONS_RE.search(norm) or _PHANTOM_CAPTIONS_RE.search(cleaned):
        return ""
    if norm in _SOFT_HALLUCINATIONS:
        if (max_no_speech_prob is not None and max_no_speech_prob >= 0.55) or (
            avg_logprob is not None and avg_logprob <= -0.75
        ):
            return ""
    elif norm in _SILENCE_HALLUCINATIONS:
        if is_followup:
            return ""
        if max_no_speech_prob is not None and max_no_speech_prob >= 0.22:
            return ""
        if avg_logprob is not None and avg_logprob <= -0.55:
            return ""
        wav_rms = _wav_pcm_rms(wav_bytes) if wav_bytes else None
        if wav_rms is not None and wav_rms < 120.0:
            return ""
        if bool(wav_bytes) and len(wav_bytes) < 24000:
            return ""
    return cleaned


def _get_cached_faster_whisper() -> Any | None:
    """Lazily instantiate and reuse one local FasterWhisperBackend instance."""
    global _FW_CACHE
    with _FW_LOCK:
        if _FW_CACHE is not None:
            return _FW_CACHE
        from openjarvis.speech.faster_whisper import FasterWhisperBackend

        fw = FasterWhisperBackend(model_size="base", device="cpu", compute_type="int8")
        if fw.health():
            _FW_CACHE = fw
        return _FW_CACHE


class STTProvider:
    """Transcribes 16kHz WAV or OGG audio using Groq Whisper Turbo, Gemini Audio, OpenAI, or Offline Windows Speech."""

    def __init__(self, config: JarvisConfig, store: MemoryStore | None = None) -> None:
        self.config = config
        self.store = store
        self._http: httpx.AsyncClient | None = None
        self._http_loop: asyncio.AbstractEventLoop | None = None
        self._gemini_client: Any | None = None
        self._gemini_client_key: str = ""

    def _build_vocab_prompt(self) -> str:
        base = "JARVIS, Google Chrome, Gemini, YouTube, VS Code, GitHub, Python, PDF"
        if self.store is None:
            return base + "."
        try:
            terms = [
                t["term"]
                for t in self.store.list_dictionary_terms()[:40]
                if t.get("term")
            ]
            if terms:
                return f"{base}, {', '.join(terms)}."
        except Exception:
            pass
        return base + "."

    def _get_http(self) -> httpx.AsyncClient:
        loop = asyncio.get_running_loop()
        if self._http is None or self._http.is_closed or self._http_loop is not loop:
            self._http = httpx.AsyncClient(
                timeout=20.0,
                limits=httpx.Limits(
                    max_keepalive_connections=6, keepalive_expiry=120.0
                ),
            )
            self._http_loop = loop
        return self._http

    async def transcribe_wav(
        self,
        wav_bytes: bytes,
        *,
        filename: str = "speech.wav",
        mime_type: str = "audio/wav",
        is_followup: bool = False,
        cancel_check: Callable[[], bool] | None = None,
    ) -> str:
        def _cancelled() -> bool:
            return bool(cancel_check is not None and cancel_check())

        if not wav_bytes or _cancelled():
            return ""

        if not self.config.runtime.offline_mode:
            if self.config.groq_api_key:
                try:
                    txt = await self._transcribe_groq(
                        wav_bytes,
                        filename=filename,
                        mime_type=mime_type,
                        is_followup=is_followup,
                    )
                    return "" if _cancelled() else txt
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    if _cancelled():
                        return ""
                    logger.warning("Groq STT failed, trying fallback: %s", exc)

            if _cancelled():
                return ""

            if self.config.gemini_api_key:
                try:
                    gem_txt = await self._transcribe_gemini(
                        wav_bytes, mime_type=mime_type
                    )
                    if _cancelled():
                        return ""
                    return clean_stt_transcript(
                        gem_txt, wav_bytes=wav_bytes, is_followup=is_followup
                    )
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    if _cancelled():
                        return ""
                    logger.warning("Gemini audio STT failed: %s", exc)

            if _cancelled():
                return ""

            if self.config.openai_api_key:
                try:
                    oai_txt = await self._transcribe_openai(
                        wav_bytes, filename=filename, mime_type=mime_type
                    )
                    if _cancelled():
                        return ""
                    return clean_stt_transcript(
                        oai_txt, wav_bytes=wav_bytes, is_followup=is_followup
                    )
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    if _cancelled():
                        return ""
                    logger.warning("OpenAI STT failed: %s", exc)

        if _cancelled():
            return ""

        # Local sherpa-onnx Moonshine CPU primary offline (fast ONNX)
        if mime_type == "audio/wav":
            raw_sh = await asyncio.to_thread(self._transcribe_sherpa, wav_bytes)
            if _cancelled():
                return ""
            sh_txt = clean_stt_transcript(
                raw_sh,
                wav_bytes=wav_bytes,
                is_followup=is_followup,
            )
            if sh_txt:
                return sh_txt

        if _cancelled():
            return ""

        # OpenJarvis local Faster-Whisper offline engine fallback
        if mime_type == "audio/wav":
            raw_fw = await asyncio.to_thread(self._transcribe_faster_whisper, wav_bytes)
            if _cancelled():
                return ""
            fw_txt = clean_stt_transcript(
                raw_fw,
                wav_bytes=wav_bytes,
                is_followup=is_followup,
            )
            if fw_txt:
                return fw_txt

        if _cancelled():
            return ""

        # Zero-Internet Survival Mode: built-in Windows .NET System.Speech offline recognizer
        if mime_type == "audio/wav":
            raw_off = await asyncio.to_thread(
                self._transcribe_windows_offline, wav_bytes
            )
            if _cancelled():
                return ""
            offline_txt = clean_stt_transcript(
                raw_off,
                wav_bytes=wav_bytes,
                is_followup=is_followup,
            )
            if offline_txt:
                return offline_txt

        return ""

    def _transcribe_faster_whisper(self, wav_bytes: bytes) -> str:
        try:
            with _LOCAL_STT_LOCK:
                fw = _get_cached_faster_whisper()
                if fw is not None:
                    try:
                        res = fw.transcribe(
                            wav_bytes,
                            format="wav",
                            language="en",
                            hotwords=self._build_vocab_prompt(),
                        )
                    except TypeError:
                        res = fw.transcribe(wav_bytes, format="wav")
                    return (getattr(res, "text", "") or "").strip()
        except Exception as exc:
            logger.debug("Faster-Whisper fallback skipped: %s", exc)
        return ""

    @staticmethod
    def _transcribe_sherpa(wav_bytes: bytes) -> str:
        try:
            from openjarvis.voice_desktop.sherpa_runtime import transcribe_wav_sherpa

            with _LOCAL_STT_LOCK:
                return transcribe_wav_sherpa(wav_bytes)
        except Exception as exc:
            logger.debug("Sherpa STT fallback skipped: %s", exc)
            return ""

    async def _transcribe_groq(
        self,
        wav_bytes: bytes,
        *,
        filename: str = "speech.wav",
        mime_type: str = "audio/wav",
        is_followup: bool = False,
    ) -> str:
        client = self._get_http()
        resp = await client.post(
            "https://api.groq.com/openai/v1/audio/transcriptions",
            headers={"Authorization": f"Bearer {self.config.groq_api_key}"},
            data={
                "model": "whisper-large-v3-turbo",
                "language": "en",
                "temperature": "0",
                "response_format": "verbose_json",
                "prompt": self._build_vocab_prompt(),
            },
            files={"file": (filename, wav_bytes, mime_type)},
        )
        resp.raise_for_status()
        payload = resp.json()
        segments = [s for s in (payload.get("segments") or []) if isinstance(s, dict)]
        text_probs = [
            float(s["no_speech_prob"])
            for s in segments
            if s.get("no_speech_prob") is not None and (s.get("text") or "").strip()
        ]
        all_probs = [
            float(s["no_speech_prob"])
            for s in segments
            if s.get("no_speech_prob") is not None
        ]
        logprobs = [
            float(s["avg_logprob"])
            for s in segments
            if s.get("avg_logprob") is not None and (s.get("text") or "").strip()
        ]
        probs = text_probs or all_probs
        if probs and min(probs) >= 0.55:
            return ""
        best_logprob: float | None = max(logprobs) if logprobs else None
        if best_logprob is not None and best_logprob <= -0.95:
            return ""
        seg_prob: float | None = min(probs) if probs else None
        return clean_stt_transcript(
            payload.get("text") or "",
            wav_bytes=wav_bytes,
            max_no_speech_prob=seg_prob,
            avg_logprob=best_logprob,
            is_followup=is_followup,
        )

    @staticmethod
    def _transcribe_windows_offline(wav_bytes: bytes) -> str:
        """Offline fallback using built-in Windows .NET System.Speech (0 MB model download)."""
        tmp_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
                tf.write(wav_bytes)
                tmp_path = Path(tf.name)
            ps_script = (
                "Add-Type -AssemblyName System.Speech; "
                "$rec = New-Object System.Speech.Recognition.SpeechRecognitionEngine; "
                "$rec.LoadGrammar((New-Object System.Speech.Recognition.DictationGrammar)); "
                f"$rec.SetInputToWaveFile('{str(tmp_path).replace(chr(39), chr(39) * 2)}'); "
                "$chunks = @(); while ($r = $rec.Recognize()) { if ($r.Text) { $chunks += $r.Text } }; "
                "if ($chunks.Count -gt 0) { [Console]::Out.Write(($chunks -join ' ')) }; "
                "$rec.Dispose()"
            )
            proc = subprocess.run(  # noqa: S603
                [
                    "powershell.exe",
                    "-NoProfile",
                    "-NonInteractive",
                    "-Command",
                    ps_script,
                ],
                capture_output=True,
                text=True,
                timeout=8.0,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000),
            )
            return (proc.stdout or "").strip()
        except Exception as exc:
            logger.debug("Offline Windows System.Speech fallback unavailable: %s", exc)
            return ""
        finally:
            if tmp_path and tmp_path.exists():
                try:
                    tmp_path.unlink()
                except Exception:
                    pass

    async def _transcribe_gemini(
        self, wav_bytes: bytes, *, mime_type: str = "audio/wav"
    ) -> str:
        from google import genai
        from google.genai import types

        if (
            self._gemini_client is None
            or self._gemini_client_key != self.config.gemini_api_key
        ):
            self._gemini_client = genai.Client(
                api_key=self.config.gemini_api_key,
                http_options=types.HttpOptions(
                    timeout=20000,
                    retry_options=types.HttpRetryOptions(attempts=1),
                ),
            )
            self._gemini_client_key = self.config.gemini_api_key
        client = self._gemini_client
        candidates = LLMRouter._gemini_candidates(self.config.gemini_model)

        last_exc: Exception | None = None
        for model_name in candidates:
            try:
                resp = await client.aio.models.generate_content(
                    model=model_name,
                    contents=[
                        types.Part.from_text(
                            text="Transcribe the spoken user command in this audio verbatim. Return ONLY the spoken words, or an empty string if there is no speech."
                        ),
                        types.Part.from_bytes(data=wav_bytes, mime_type=mime_type),
                    ],
                    config=types.GenerateContentConfig(temperature=0.0),
                )
                return (resp.text or "").strip()
            except Exception as exc:
                last_exc = exc
                logger.warning(
                    "Gemini STT model '%s' failed (%s); trying fallback...",
                    model_name,
                    exc,
                )
        if last_exc is not None:
            raise last_exc
        return ""

    async def _transcribe_openai(
        self,
        wav_bytes: bytes,
        *,
        filename: str = "speech.wav",
        mime_type: str = "audio/wav",
    ) -> str:
        client = self._get_http()
        resp = await client.post(
            "https://api.openai.com/v1/audio/transcriptions",
            headers={"Authorization": f"Bearer {self.config.openai_api_key}"},
            data={"model": "whisper-1"},
            files={"file": (filename, wav_bytes, mime_type)},
        )
        resp.raise_for_status()
        return (resp.json().get("text") or "").strip()

    async def aclose(self) -> None:
        if self._http is not None and not self._http.is_closed:
            try:
                await self._http.aclose()
            except Exception:
                pass
            self._http = None
