"""CPU unit tests for furiosa_opt_engine.qwen3_asr.RustMelExtractor and PreparedMel."""

from __future__ import annotations

import struct

import numpy as np
import pytest

import furiosa_opt_engine as engine


def _make_pcm16_wav(samples: np.ndarray, *, sample_rate: int = 16000, channels: int = 1) -> bytes:
    pcm = np.asarray(samples, dtype="<i2").tobytes()
    byte_rate = sample_rate * channels * 2
    block_align = channels * 2
    fmt = struct.pack(
        "<4sIHHIIHH", b"fmt ", 16, 1, channels, sample_rate, byte_rate, block_align, 16
    )
    data = struct.pack("<4sI", b"data", len(pcm)) + pcm
    riff = struct.pack("<4sI4s", b"RIFF", 4 + len(fmt) + len(data), b"WAVE")
    return riff + fmt + data


def test_prepared_mel_from_u16_array() -> None:
    arr = np.zeros((16, 128), dtype=np.uint16)
    pm = engine.qwen3_asr.PreparedMel.from_u16_array(arr, 12)
    assert pm.feat_len == 12

    with pytest.raises(ValueError):
        engine.qwen3_asr.PreparedMel.from_u16_array(arr, 20)
    with pytest.raises(ValueError):
        engine.qwen3_asr.PreparedMel.from_u16_array(np.zeros((16, 64), dtype=np.uint16), 12)


def test_rust_mel_extractor_f32_and_wav() -> None:
    filters = np.zeros((128, 201), dtype=np.float32)
    for m in range(128):
        filters[m, min(200, m + 1)] = 1.0
    ext = engine.qwen3_asr.RustMelExtractor(filters)

    t = np.arange(16000, dtype=np.float32) / 16000.0
    wav_f32 = np.ascontiguousarray(0.25 * np.sin(2.0 * np.pi * 440.0 * t), dtype=np.float32)
    pm, fl = ext.extract_f32(wav_f32)
    assert pm.feat_len == fl == 100

    pcm16 = np.round(wav_f32 * 32767.0).astype("<i2")
    wav_bytes = _make_pcm16_wav(pcm16, sample_rate=16000, channels=1)
    res = ext.extract_wav(wav_bytes)
    assert res is not None
    pm_wav, fl_wav, dur = res
    assert pm_wav.feat_len == fl_wav == 100
    assert dur == pytest.approx(1.0, abs=1e-4)

    stereo = np.stack([pcm16, pcm16], axis=1).reshape(-1)
    res_stereo = ext.extract_wav(_make_pcm16_wav(stereo, sample_rate=16000, channels=2))
    assert res_stereo is not None
    assert res_stereo[1] == 100

    # Non-16kHz WAV falls back cleanly by returning None.
    assert ext.extract_wav(_make_pcm16_wav(pcm16, sample_rate=8000, channels=1)) is None

    with pytest.raises(ValueError):
        engine.qwen3_asr.RustMelExtractor(np.zeros((64, 201), dtype=np.float32))
