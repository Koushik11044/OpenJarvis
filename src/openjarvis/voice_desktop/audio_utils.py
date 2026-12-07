"""Shared microphone DSP utilities: adaptive noise-floor VAD, soft AGC normalization & WAV encoding."""

from __future__ import annotations

import io
import wave

import numpy as np


def frame_rms(pcm: np.ndarray) -> float:
    """Compute exact RMS amplitude of int16/float PCM samples."""
    if pcm.size == 0:
        return 0.0
    arr = pcm.astype(np.float32, copy=False)
    return float(np.sqrt(np.mean(arr * arr)))


def mic_meter_level(rms: float) -> float:
    """Scale raw int16 RMS smoothly for HUD waveform animation at normal speaking volume."""
    return min(1.0, max(0.0, float(rms) / 1500.0))


def adaptive_speech_threshold(
    noise_floor: float,
    *,
    min_thresh: float = 65.0,
    max_thresh: float = 210.0,
) -> float:
    """Derive dynamic VAD trigger threshold from recent ambient noise RMS (works without shouting)."""
    clamped_floor = max(10.0, min(90.0, float(noise_floor)))
    return max(min_thresh, min(max_thresh, clamped_floor * 2.3 + 32.0))


def normalize_pcm16_for_stt(
    pcm: np.ndarray,
    *,
    target_rms: float = 3200.0,
    max_gain: float = 14.0,
    min_active_rms: float = 18.0,
    sample_rate: int = 16000,
) -> np.ndarray:
    """Remove DC offset and gently apply AGC + soft peak limiting without wiping short speech."""
    if pcm.size == 0:
        return pcm.astype(np.int16, copy=False)

    arr = pcm.astype(np.float32)
    arr -= float(np.mean(arr))

    win = max(320, int(sample_rate * 0.08))
    if arr.size >= win:
        trim = arr.size - (arr.size % win)
        blocks = arr[:trim].reshape(-1, win)
        block_rms = np.sqrt(np.mean(blocks * blocks, axis=1))
        active_rms = float(np.percentile(block_rms, 92))
        peak_rms = float(np.max(block_rms))
    else:
        active_rms = float(np.sqrt(np.mean(arr * arr)))
        peak_rms = active_rms

    if peak_rms < min_active_rms:
        return np.zeros(arr.shape, dtype=np.int16)

    effective_rms = max(active_rms, peak_rms * 0.65, 1.0)
    gain = min(max_gain, max(1.0, float(target_rms) / effective_rms))
    if gain > 1.05:
        arr *= gain

    # Soft ceiling at ~28500 avoids harsh hard-clipping artifacts on loud transients
    peak = float(np.max(np.abs(arr))) if arr.size else 0.0
    if peak > 28500.0:
        arr = 28500.0 * np.tanh(arr / 28500.0)

    return np.clip(arr, -32767.0, 32767.0).astype(np.int16)


def pcm16_to_wav(
    pcm_chunks: list[np.ndarray] | np.ndarray,
    sample_rate: int = 16000,
    *,
    normalize: bool = True,
) -> bytes:
    """Concatenate PCM16 chunks, optionally normalize quiet speech, and serialize to WAV bytes."""
    if isinstance(pcm_chunks, np.ndarray):
        merged = pcm_chunks.astype(np.int16, copy=False)
    else:
        merged = (
            np.concatenate(pcm_chunks, axis=0).astype(np.int16, copy=False)
            if pcm_chunks
            else np.zeros(0, dtype=np.int16)
        )
    if normalize and merged.size > 0:
        merged = normalize_pcm16_for_stt(merged, sample_rate=sample_rate)

    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(merged.tobytes())
    return buf.getvalue()
