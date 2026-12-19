"""Lazy 100% Offline CPU Voice Runtime (`sherpa-onnx`: Silero VAD + Moonshine STT + VITS TTS)."""

from __future__ import annotations

import io
import os
import re
import threading
import time
import wave
from pathlib import Path
from typing import Any

import numpy as np

_LOCK = threading.Lock()
_VAD_INFER_LOCK = threading.Lock()
_ASR_CACHE: Any | None = None
_ASR_CHECKED_DIR: Path | None = None
_ASR_RETRY_AT = 0.0
_TTS_CACHE: Any | None = None
_TTS_CHECKED_DIR: Path | None = None
_TTS_RETRY_AT = 0.0
_KOKORO_CACHE: Any | None = None
_KOKORO_CHECKED_DIR: Path | None = None
_KOKORO_RETRY_AT = 0.0
_VAD_CACHE: Any | None = None
_VAD_CHECKED_DIR: Path | None = None
_VAD_RETRY_AT = 0.0
_VAD_RESIDUAL = np.zeros(0, dtype=np.float32)


def _repo_root() -> Path:
    env_root = os.environ.get("JARVIS_ROOT_DIR", "").strip()
    if env_root:
        return Path(env_root).resolve()
    here = Path(__file__).resolve()
    for anc in here.parents:
        if (anc / "local-stack").is_dir() or (
            (anc / "hud").is_dir() and (anc / "OpenJarvis").is_dir()
        ):
            return anc
    return here.parents[4]


def get_voice_models_dir() -> Path:
    explicit = os.environ.get("JARVIS_VOICE_MODELS_DIR", "").strip()
    if explicit:
        return Path(explicit)
    candidates: list[Path] = []
    models_dir = os.environ.get("JARVIS_MODELS_DIR", "").strip()
    if models_dir:
        candidates.append(Path(models_dir) / "voice")
    candidates.append(_repo_root() / "local-stack" / "models" / "voice")
    candidates.append(Path(r"E:\jarvis-stack\models\voice"))
    for cand in candidates:
        if cand.is_dir():
            return cand
    return candidates[0]


def get_kokoro_models_dir() -> Path:
    explicit = os.environ.get("KOKORO_MODEL_DIR", "").strip()
    if explicit:
        return Path(explicit)
    return get_voice_models_dir() / "kokoro-en-v0_19"


KOKORO_VOICES: dict[str, int] = {
    "af_heart": 0,
    "af_bella": 1,
    "am_adam": 5,
    "am_michael": 6,
    "bf_emma": 7,
    "bf_isabella": 8,
    "bm_george": 9,
    "bm_lewis": 10,
}


def resolve_kokoro_sid(voice_hint: str = "") -> int:
    """Resolve voice name/hint into Kokoro-82M speaker ID (defaults to British male bm_george=9)."""
    hint = (voice_hint or "").strip().lower()
    if not hint:
        return KOKORO_VOICES["bm_george"]
    if hint.isdigit():
        return max(0, int(hint))
    if hint in KOKORO_VOICES:
        return KOKORO_VOICES[hint]
    for k, sid in KOKORO_VOICES.items():
        if k in hint or k.split("_", 1)[-1] in hint:
            return sid
    if any(w in hint for w in ("sonia", "friday", "hazel", "emma", "female", "zira")):
        return KOKORO_VOICES["bf_emma"]
    if "isabella" in hint:
        return KOKORO_VOICES["bf_isabella"]
    if "lewis" in hint:
        return KOKORO_VOICES["bm_lewis"]
    if any(w in hint for w in ("guy", "michael", "david")):
        return KOKORO_VOICES["am_michael"]
    if "adam" in hint:
        return KOKORO_VOICES["am_adam"]
    if "bella" in hint:
        return KOKORO_VOICES["af_bella"]
    return KOKORO_VOICES["bm_george"]


def is_sherpa_available() -> dict[str, bool]:
    base = get_voice_models_dir()
    try:
        import sherpa_onnx  # noqa: F401

        has_pkg = True
    except Exception:
        has_pkg = False
    moon_dir = base / "sherpa-onnx-moonshine-tiny-en-int8"
    vctk_dir = base / "vits-vctk"
    kokoro_dir = get_kokoro_models_dir()
    return {
        "package": has_pkg,
        "silero_vad": has_pkg and (base / "silero_vad.onnx").exists(),
        "moonshine_stt": has_pkg
        and (moon_dir / "encode.int8.onnx").exists()
        and (moon_dir / "tokens.txt").exists(),
        "vctk_tts": has_pkg
        and (vctk_dir / "lexicon.txt").exists()
        and (
            (vctk_dir / "vits-vctk.int8.onnx").exists()
            or (vctk_dir / "vits-vctk.onnx").exists()
        ),
        "kokoro_tts": has_pkg
        and (kokoro_dir / "model.onnx").exists()
        and (kokoro_dir / "voices.bin").exists()
        and (kokoro_dir / "tokens.txt").exists()
        and (kokoro_dir / "espeak-ng-data").is_dir(),
    }


def _get_moonshine_recognizer() -> Any | None:
    global _ASR_CACHE, _ASR_CHECKED_DIR, _ASR_RETRY_AT
    models_root = get_voice_models_dir()
    now = time.monotonic()
    with _LOCK:
        if _ASR_CACHE is not None and _ASR_CHECKED_DIR == models_root:
            return _ASR_CACHE
        if _ASR_CHECKED_DIR == models_root and now < _ASR_RETRY_AT:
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
                _ASR_RETRY_AT = now + 30.0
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
            _ASR_RETRY_AT = now + 30.0
            return None


def _get_vits_tts() -> Any | None:
    global _TTS_CACHE, _TTS_CHECKED_DIR, _TTS_RETRY_AT
    models_root = get_voice_models_dir()
    now = time.monotonic()
    with _LOCK:
        if _TTS_CACHE is not None and _TTS_CHECKED_DIR == models_root:
            return _TTS_CACHE
        if _TTS_CHECKED_DIR == models_root and now < _TTS_RETRY_AT:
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
                _TTS_RETRY_AT = now + 30.0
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
            _TTS_RETRY_AT = now + 30.0
            return None


def _get_silero_vad() -> Any | None:
    global _VAD_CACHE, _VAD_CHECKED_DIR, _VAD_RETRY_AT
    models_root = get_voice_models_dir()
    now = time.monotonic()
    with _LOCK:
        if _VAD_CACHE is not None and _VAD_CHECKED_DIR == models_root:
            return _VAD_CACHE
        if _VAD_CHECKED_DIR == models_root and now < _VAD_RETRY_AT:
            return None
        _VAD_CACHE = None
        _VAD_CHECKED_DIR = models_root
        try:
            import sherpa_onnx

            vad_path = models_root / "silero_vad.onnx"
            if not vad_path.exists():
                _VAD_RETRY_AT = now + 30.0
                return None
            cfg = sherpa_onnx.VadModelConfig(
                silero_vad=sherpa_onnx.SileroVadModelConfig(
                    model=str(vad_path),
                    min_silence_duration=0.25,
                    min_speech_duration=0.10,
                ),
                sample_rate=16000,
                num_threads=1,
            )
            _VAD_CACHE = sherpa_onnx.VadModel.create(cfg)
            return _VAD_CACHE
        except Exception:
            _VAD_RETRY_AT = now + 30.0
            return None


def reset_silero_vad() -> None:
    """Clear Silero VAD internal RNN state and residual frame buffer between captures."""
    global _VAD_RESIDUAL
    with _VAD_INFER_LOCK:
        _VAD_RESIDUAL = np.zeros(0, dtype=np.float32)
        if _VAD_CACHE is not None:
            try:
                _VAD_CACHE.reset()
            except Exception:
                pass


def is_speech_silero(pcm_float32: np.ndarray) -> bool | None:
    """Silero VAD check on 16kHz float32 audio (consumes all non-overlapping 512-sample windows)."""
    global _VAD_RESIDUAL
    vad = _get_silero_vad()
    if vad is None:
        return None
    try:
        arr = np.asarray(pcm_float32, dtype=np.float32).reshape(-1)
        if arr.size == 0:
            return False
        with _VAD_INFER_LOCK:
            buf = np.concatenate((_VAD_RESIDUAL, arr)) if _VAD_RESIDUAL.size else arr
            usable = (buf.size // 512) * 512
            if usable == 0:
                _VAD_RESIDUAL = buf.copy()
                return False
            any_speech = False
            for idx in range(0, usable, 512):
                if vad.is_speech(buf[idx : idx + 512]):
                    any_speech = True
            _VAD_RESIDUAL = (
                buf[usable:].copy()
                if usable < buf.size
                else np.zeros(0, dtype=np.float32)
            )
            return any_speech
    except Exception:
        return None


_ONES = (
    "zero",
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "ten",
    "eleven",
    "twelve",
    "thirteen",
    "fourteen",
    "fifteen",
    "sixteen",
    "seventeen",
    "eighteen",
    "nineteen",
)
_TENS = (
    "",
    "",
    "twenty",
    "thirty",
    "forty",
    "fifty",
    "sixty",
    "seventy",
    "eighty",
    "ninety",
)


def _int_to_words(n: int) -> str:
    if n < 0:
        return "minus " + _int_to_words(-n)
    if n < 20:
        return _ONES[n]
    if n < 100:
        t, r = divmod(n, 10)
        return _TENS[t] + (f" {_ONES[r]}" if r else "")
    if n < 1000:
        h, r = divmod(n, 100)
        return f"{_ONES[h]} hundred" + (f" {_int_to_words(r)}" if r else "")
    if n < 1000000:
        th, r = divmod(n, 1000)
        return f"{_int_to_words(th)} thousand" + (f" {_int_to_words(r)}" if r else "")
    return " ".join(_ONES[int(ch)] for ch in str(n))


def _verbalize_numbers_for_vits(text: str) -> str:
    """Expand numbers/percentages for lexicon-based `vits-vctk` so digits aren't dropped as OOV."""
    out = re.sub(r"(\d)\s*%", r"\1 percent", text)
    out = re.sub(
        r"\b(\d+)\.(\d+)\b",
        lambda m: (
            f"{_int_to_words(int(m.group(1)))} point {' '.join(_ONES[int(d)] for d in m.group(2))}"
        ),
        out,
    )
    out = re.sub(r"\b\d{1,6}\b", lambda m: _int_to_words(int(m.group(0))), out)
    return out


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


def _get_kokoro_tts() -> Any | None:
    global _KOKORO_CACHE, _KOKORO_CHECKED_DIR, _KOKORO_RETRY_AT
    kokoro_dir = get_kokoro_models_dir()
    now = time.monotonic()
    with _LOCK:
        if _KOKORO_CACHE is not None and _KOKORO_CHECKED_DIR == kokoro_dir:
            return _KOKORO_CACHE
        if _KOKORO_CHECKED_DIR == kokoro_dir and now < _KOKORO_RETRY_AT:
            return None
        _KOKORO_CACHE = None
        _KOKORO_CHECKED_DIR = kokoro_dir
        try:
            import sherpa_onnx

            model_p = kokoro_dir / "model.onnx"
            voices_p = kokoro_dir / "voices.bin"
            tokens_p = kokoro_dir / "tokens.txt"
            data_p = kokoro_dir / "espeak-ng-data"
            lex_p = kokoro_dir / "lexicon.txt"
            if not lex_p.exists():
                for alt_lex in (
                    "lexicon-gb-en.txt",
                    "lexicon-us-en.txt",
                    "lexicon-en-us.txt",
                ):
                    cand = kokoro_dir / alt_lex
                    if cand.exists():
                        lex_p = cand
                        break
            if not (
                model_p.exists()
                and voices_p.exists()
                and tokens_p.exists()
                and data_p.is_dir()
            ):
                _KOKORO_RETRY_AT = now + 30.0
                return None
            cfg = sherpa_onnx.OfflineTtsConfig(
                model=sherpa_onnx.OfflineTtsModelConfig(
                    kokoro=sherpa_onnx.OfflineTtsKokoroModelConfig(
                        model=str(model_p),
                        voices=str(voices_p),
                        tokens=str(tokens_p),
                        lexicon=str(lex_p) if lex_p.exists() else "",
                        data_dir=str(data_p),
                    ),
                    num_threads=2,
                    provider="cpu",
                )
            )
            _KOKORO_CACHE = sherpa_onnx.OfflineTts(cfg)
            return _KOKORO_CACHE
        except Exception:
            _KOKORO_RETRY_AT = now + 30.0
            return None


def synthesize_wav_kokoro(
    text: str, *, speed: float = 1.0, voice_hint: str = ""
) -> bytes:
    """Offline Studio British neural speech synthesis via lazy `kokoro-en-v0_19` into PCM16 WAV bytes."""
    clean = (text or "").strip()
    if not clean:
        return b""
    tts = _get_kokoro_tts()
    if tts is None:
        return b""
    try:
        sid = resolve_kokoro_sid(voice_hint)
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


def synthesize_wav_sherpa(text: str, *, speed: float = 1.0, sid: int = 0) -> bytes:
    """Offline CPU speech synthesis via lazy `sherpa-onnx` VITS-VCTK into mono PCM16 WAV bytes."""
    clean = _verbalize_numbers_for_vits((text or "").strip())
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
    "KOKORO_VOICES",
    "get_kokoro_models_dir",
    "get_voice_models_dir",
    "is_sherpa_available",
    "is_speech_silero",
    "reset_silero_vad",
    "resolve_kokoro_sid",
    "synthesize_wav_kokoro",
    "synthesize_wav_sherpa",
    "transcribe_wav_sherpa",
]
