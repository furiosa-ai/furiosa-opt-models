"""Opt-in end-to-end MiniMax H3 generation through SGLang Diffusion."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest
from integrations.conftest import Device


@pytest.mark.h3
def test_sglang_generates_t2va_on_four_rngd_chips(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    selected = os.environ.get("FURIOSA_H3_CHECKPOINT")
    if not selected:
        pytest.fail("--h3 requires FURIOSA_H3_CHECKPOINT to name the pinned local checkpoint")
    checkpoint = Path(selected).resolve()
    if checkpoint.name != "FL2VA":
        checkpoint /= "FL2VA"
    if not checkpoint.is_dir():
        pytest.fail(f"FL2VA checkpoint directory missing at {checkpoint}", pytrace=False)
    for parent in (checkpoint, *checkpoint.parents):
        if (
            parent.parent.name == "snapshots"
            and parent.name != "42ed227ee7df40d41602854ae760620d6eb651fe"
        ):
            pytest.fail("local H3 snapshot revision differs from the pinned profile", pytrace=False)

    monkeypatch.setenv("SGLANG_DIFFUSION_PLATFORM_OVERRIDE", "cpu")
    monkeypatch.setenv("SGLANG_EXTERNAL_MODEL_PACKAGE", "furiosa_opt_sglang.minimax_h3")

    from sglang.multimodal_gen.runtime.entrypoints.diffusion_generator import DiffGenerator

    with Device.open(4) as device, device.bind():
        generator = DiffGenerator.from_pretrained(
            model_path=str(checkpoint),
            backend="sglang",
            num_gpus=1,
            batching_max_size=1,
        )
        try:
            result = generator.generate(
                {
                    "prompt": "A paper lantern floats over a quiet lake at dusk.",
                    "task": "t2va",
                    "conditions": [],
                    "target": {
                        "short_edge": 768,
                        "aspect_ratio": "16:9",
                        "duration_seconds": 5.0,
                    },
                    "num_inference_steps": 50,
                    "flow_shift": 12.0,
                    "audio_flow_shift": 3.0,
                    "seed": 424242424251,
                }
            )
        finally:
            generator.shutdown()
    assert result is not None
    assert result.frames is not None and len(result.frames) == 124
    assert result.audio is not None
    assert result.size == (768, 1344, 124)
    frames = np.stack([np.asarray(frame) for frame in result.frames])
    assert frames.shape == (124, 768, 1344, 3)
    assert frames.dtype == np.uint8
    assert frames.min() < frames.max()
    audio = np.asarray(result.audio)
    assert audio.shape == (2, 165_600)
    assert np.issubdtype(audio.dtype, np.floating)
    assert np.isfinite(audio).all()
    assert np.any(audio != 0)
