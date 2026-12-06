"""Lazy 100% Offline CPU Voice Runtime (`sherpa-onnx`: Silero VAD + Moonshine STT + VITS TTS)."""

from __future__ import annotations

import io
import os
from pathlib import Path
import threading
from typing import Any
import wave

import numpy as np

_LOCK = threading.Lock()
_VAD_INFER_LOCK = threading.Lock()
_ASR_CACHE: Any | None = None
_ASR_CHECKED_DIR: Path | None = None
_TTS_CACHE: Any | None = None
_TTS_CHECKED_DIR: Path | None = None
_VAD_CACHE: Any | None = None
_VAD_CHECKED_DIR: Path | None = None


def get_voice_models_dir() -> Path:
    return Path(os.environ.get("JARVIS_VOICE_MODELS_DIR", r"E:\jarvis-stack\models\voice"))


def is_sherpa_available() -> dict[str, bool]:
    base = get_voice_models_dir()
    try:
        import sherpa_onnx  # noqa: F401
        has_pkg = True
    except Exception:
        has_pkg = False
    moon_dir = base / "sherpa-onnx-moonshine-tiny-en-int8"
    vctk_dir = base / "vits-vctk"
    return {
        "package": has_pkg,
        "silero_vad": has_pkg and (base / "silero_vad.onnx").exists(),
        "moonshine_stt": has_pkg and (moon_dir / "encode.int8.onnx").exists() and (moon_dir / "tokens.txt").exists(),
        "vctk_tts": has_pkg and (vctk_dir / "lexicon.txt").exists() and (
            (vctk_dir / "vits-vctk.int8.onnx").exists() or (vctk_dir / "vits-vctk.onnx").exists()
        ),
    }


def _get_moonshine_recognizer() -> Any | None:
    global _ASR_CACHE, _ASR_CHECKED_DIR
    models_root = get_voice_models_dir()
    with _LOCK:
        if _ASR_CACHE is not None and _ASR_CHECKED_DIR == models_root:
            return _ASR_CACHE
        if _ASR_CHECKED_DIR == models_root:
            return None
        _ASR_CACHE = None
        _ASR_CHECKED_DIR = models_root
        try:
            import sherpa_onnx

            base = models_root / "sherpa-onnx-moonshine-tiny-en-int8"
            pre = base / "preprocess.onnx"
            enc = base / "encode.int8.onnx"
            udec = base / "uncached_decode.int8.onnx"
            cdec = base / "cached_decode.int8.onnx"
            tok = base / "tokens.txt"
            if not all(p.exists() for p in (pre, enc, udec, cdec, tok)):
                return None
            _ASR_CACHE = sherpa_onnx.OfflineRecognizer.from_moonshine(
                preprocessor=str(pre),
                encoder=str(enc),
                uncached_decoder=str(udec),
                cached_decoder=str(cdec),
                tokens=str(tok),
                num_threads=2,
            )
            return _ASR_CACHE
        except Exception:
            return None


def _get_vits_tts() -> Any | None:
    global _TTS_CACHE, _TTS_CHECKED_DIR
    models_root = get_voice_models_dir()
    with _LOCK:
        if _TTS_CACHE is not None and _TTS_CHECKED_DIR == models_root:
            return _TTS_CACHE
        if _TTS_CHECKED_DIR == models_root:
            return None
        _TTS_CACHE = None
        _TTS_CHECKED_DIR = models_root
        try:
            import sherpa_onnx

            base = models_root / "vits-vctk"
            model_file = base / "vits-vctk.int8.onnx"
            if not model_file.exists():
                model_file = base / "vits-vctk.onnx"
            lex = base / "lexicon.txt"
            tok = base / "tokens.txt"
            if not all(p.exists() for p in (model_file, lex, tok)):
                return None
            cfg = sherpa_onnx.OfflineTtsConfig(
                model=sherpa_onnx.OfflineTtsModelConfig(
                    vits=sherpa_onnx.OfflineTtsVitsModelConfig(
                        model=str(model_file),
                        lexicon=str(lex),
                        tokens=str(tok),
                    ),
                    num_threads=2,
                )
            )
            _TTS_CACHE = sherpa_onnx.OfflineTts(cfg)
            return _TTS_CACHE
        except Exception:
            return None


def _get_silero_vad() -> Any | None:
    global _VAD_CACHE, _VAD_CHECKED_DIR
    models_root = get_voice_models_dir()
    with _LOCK:
        if _VAD_CACHE is not None and _VAD_CHECKED_DIR == models_root:
            return _VAD_CACHE
        if _VAD_CHECKED_DIR == models_root:
            return None
        _VAD_CACHE = None
        _VAD_CHECKED_DIR = models_root
        try:
            import sherpa_onnx

            vad_path = models_root / "silero_vad.onnx"
            if not vad_path.exists():
                return None
            cfg = sherpa_onnx.VadModelConfig(
                silero_vad=sherpa_onnx.SileroVadModelConfig(model=str(vad_path)),
                sample_rate=16000,
                num_threads=1,
            )
            _VAD_CACHE = sherpa_onnx.VadModel.create(cfg)
            return _VAD_CACHE
        except Exception:
            return None


def is_speech_silero(pcm_float32: np.ndarray) -> bool | None:
    """Optional Silero VAD check on a 16kHz mono float32 frame (chunked to 512 samples); returns None when unavailable."""
    vad = _get_silero_vad()
    if vad is None:
        return None
    try:
        arr = np.asarray(pcm_float32, dtype=np.float32).reshape(-1)
        if arr.size == 0:
            return False
        with _VAD_INFER_LOCK:
            if arr.size < 512:
                win = np.zeros(512, dtype=np.float32)
                win[: arr.size] = arr
                return bool(vad.is_speech(win))
            for idx in range(0, arr.size - 511, 512):
                if vad.is_speech(arr[idx : idx + 512]):
                    return True
            if arr.size % 512 != 0:
                return bool(vad.is_speech(arr[-512:]))
            return False
    except Exception:
        return None


def transcribe_wav_sherpa(wav_bytes: bytes) -> str:
    """Offline CPU transcription via lazy `sherpa-onnx` Moonshine tiny-en int8."""
    if not wav_bytes:
        return ""
    rec = _get_moonshine_recognizer()
    if rec is None:
        return ""
    try:
        with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
            sr = int(wf.getframerate())
            nch = int(wf.getnchannels())
            raw = wf.readframes(wf.getnframes())
        samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
        if nch > 1:
            samples = samples[::nch]
        if samples.size == 0 or sr <= 0:
            return ""
        stream = rec.create_stream()
        stream.accept_waveform(sr, samples)
        rec.decode_stream(stream)
        return (getattr(stream.result, "text", "") or "").strip()
    except Exception:
        return ""


def synthesize_wav_sherpa(text: str, *, speed: float = 1.0, sid: int = 0) -> bytes:
    """Offline CPU speech synthesis via lazy `sherpa-onnx` VITS-VCTK into mono PCM16 WAV bytes."""
    clean = (text or "").strip()
    if not clean:
        return b""
    tts = _get_vits_tts()
    if tts is None:
        return b""
    try:
        aud = tts.generate(clean, sid=int(sid), speed=float(max(0.6, min(1.8, speed))))
        samples = np.asarray(getattr(aud, "samples", ()), dtype=np.float32)
        sr = int(getattr(aud, "sample_rate", 0) or 0)
        if samples.size == 0 or sr <= 0:
            return b""
        pcm16 = np.clip(samples * 32767.0, -32768, 32767).astype(np.int16)
        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(pcm16.tobytes())
        return buf.getvalue()
    except Exception:
        return b""


__all__ = [
    "get_voice_models_dir",
    "is_sherpa_available",
    "is_speech_silero",
    "synthesize_wav_sherpa",
    "transcribe_wav_sherpa",
]
