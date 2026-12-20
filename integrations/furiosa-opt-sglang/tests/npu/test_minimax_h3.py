"""Opt-in end-to-end MiniMax H3 generation through SGLang Diffusion."""

from __future__ import annotations

from pathlib import Path

import pytest
from integrations.conftest import Device, Inventory

REVISION = Inventory.load().revisions["MiniMaxAI/MiniMax-H3"]


@pytest.mark.local_checkpoint
@pytest.mark.model(name="MiniMaxAI/MiniMax-H3")
def test_sglang_generates_t2va_on_four_rngd_chips(
    local_checkpoint: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    checkpoint = local_checkpoint
    if not (checkpoint / "model_index.json").is_file():
        checkpoint /= "FL2VA"
    if not checkpoint.is_dir():
        pytest.fail(f"FL2VA checkpoint directory missing at {checkpoint}", pytrace=False)
    for parent in (checkpoint, *checkpoint.parents):
        if parent.parent.name == "snapshots" and parent.name != REVISION:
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
    assert result.size == (768, 1344, 124)
    # DiffGenerator validates finalized media before returning its file-path result.
    assert result.output_file_path is not None
    output = Path(result.output_file_path)
    assert output.is_file()
    assert output.stat().st_size > 0
