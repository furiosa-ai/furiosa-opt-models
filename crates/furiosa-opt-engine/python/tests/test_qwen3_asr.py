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


def _f32_to_bf16_u16(arr: np.ndarray) -> np.ndarray:
    """Round-to-nearest-even float32 -> BF16 uint16 matching half::bf16::from_f32."""
    u32 = np.asarray(arr, dtype=np.float32).view(np.uint32)
    is_nan = (u32 & 0x7FFFFFFF) > 0x7F800000
    rounding = 0x7FFF + ((u32 >> 16) & 1)
    rounded = ((u32 + rounding) >> 16).astype(np.uint16)
    nan_bits = ((u32 >> 16) | 0x0040).astype(np.uint16)
    return np.where(is_nan, nan_bits, rounded)


def test_prepared_mel_from_u16_array() -> None:
    arr = np.zeros((16, 128), dtype=np.uint16)
    pm = engine.qwen3_asr.PreparedMel.from_u16_array(arr, 12)
    assert pm.feat_len == 12
    assert pm.to_u16_array().shape == (12, 128)

    with pytest.raises(ValueError):
        engine.qwen3_asr.PreparedMel.from_u16_array(arr, 20)
    with pytest.raises(ValueError):
        engine.qwen3_asr.PreparedMel.from_u16_array(np.zeros((16, 64), dtype=np.uint16), 12)


def test_prepared_mel_from_f32_ct_and_bf16_u16_ct() -> None:
    rng = np.random.default_rng(42)
    mel_ct_f32 = np.ascontiguousarray(rng.standard_normal((128, 37)).astype(np.float32))
    feat_len = 29

    pm_f32 = engine.qwen3_asr.PreparedMel.from_f32_ct(mel_ct_f32, feat_len)
    assert pm_f32.feat_len == feat_len
    expected_tc_u16 = _f32_to_bf16_u16(mel_ct_f32[:, :feat_len].T)
    np.testing.assert_array_equal(pm_f32.to_u16_array(), expected_tc_u16)

    mel_ct_u16 = np.ascontiguousarray(_f32_to_bf16_u16(mel_ct_f32))
    pm_u16 = engine.qwen3_asr.PreparedMel.from_bf16_u16_ct(mel_ct_u16, feat_len)
    assert pm_u16.feat_len == feat_len
    np.testing.assert_array_equal(pm_u16.to_u16_array(), expected_tc_u16)

    # Empty feat_len=0 works cleanly.
    assert engine.qwen3_asr.PreparedMel.from_f32_ct(mel_ct_f32, 0).feat_len == 0
    assert engine.qwen3_asr.PreparedMel.from_bf16_u16_ct(mel_ct_u16, 0).feat_len == 0

    # Validation errors on wrong mel dimension or insufficient frames.
    with pytest.raises(ValueError):
        engine.qwen3_asr.PreparedMel.from_f32_ct(mel_ct_f32, 40)
    with pytest.raises(ValueError):
        engine.qwen3_asr.PreparedMel.from_f32_ct(np.zeros((64, 37), dtype=np.float32), 10)
    with pytest.raises(ValueError):
        engine.qwen3_asr.PreparedMel.from_bf16_u16_ct(mel_ct_u16, 40)
    with pytest.raises(ValueError):
        engine.qwen3_asr.PreparedMel.from_bf16_u16_ct(np.zeros((64, 37), dtype=np.uint16), 10)


def test_rust_mel_extractor_f32_wav_and_ct_u16_parity() -> None:
    filters = np.zeros((128, 201), dtype=np.float32)
    for m in range(128):
        filters[m, min(200, m + 1)] = 1.0
    ext = engine.qwen3_asr.RustMelExtractor(filters)

    t = np.arange(16000, dtype=np.float32) / 16000.0
    wav_f32 = np.ascontiguousarray(0.25 * np.sin(2.0 * np.pi * 440.0 * t), dtype=np.float32)
    pm, fl = ext.extract_f32(wav_f32)
    assert pm.feat_len == fl == 100

    # extract_f32_ct_u16 must be 100% bit-exact with extract_f32 (transposed [128, T]).
    ct_u16, fl_ct = ext.extract_f32_ct_u16(wav_f32)
    assert fl_ct == fl == 100
    assert ct_u16.dtype == np.uint16
    assert ct_u16.shape == (128, 100)
    assert ct_u16.flags["C_CONTIGUOUS"]
    np.testing.assert_array_equal(ct_u16.T, pm.to_u16_array())

    # Round-trip ct_u16 -> PreparedMel.from_bf16_u16_ct matches extract_f32 bit-for-bit.
    pm_roundtrip = engine.qwen3_asr.PreparedMel.from_bf16_u16_ct(ct_u16, fl_ct)
    np.testing.assert_array_equal(pm_roundtrip.to_u16_array(), pm.to_u16_array())

    # Short audio (< 1 hop) returns empty [128, 0] array.
    empty_ct, empty_fl = ext.extract_f32_ct_u16(np.zeros((80,), dtype=np.float32))
    assert empty_fl == 0
    assert empty_ct.shape == (128, 0)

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
