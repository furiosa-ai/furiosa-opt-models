"""Opt-in full FL2VA text-to-video-and-audio generation through SGLang Diffusion."""

from __future__ import annotations

from pathlib import Path
from typing import Final

import pytest
from tests.integrations import media
from tests.integrations.device import Device
from tests.integrations.inventory import INVENTORY

from furiosa_opt_sglang.diffusion.inputs import CHIPS

MODEL: Final = "MiniMaxAI/MiniMax-H3"

pytestmark = pytest.mark.checkpoint(id=MODEL, source="local")


def test_t2va_generation(checkpoint: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    generation = INVENTORY.generation(MODEL)
    expected = generation["media"]
    monkeypatch.setenv("SGLANG_DIFFUSION_PLATFORM_OVERRIDE", "cpu")
    monkeypatch.setenv("SGLANG_EXTERNAL_MODEL_PACKAGE", "furiosa_opt_sglang.diffusion")

    from sglang.multimodal_gen.runtime.entrypoints.diffusion_generator import DiffGenerator

    with Device.open(CHIPS) as device, device.bind():
        generator = DiffGenerator.from_pretrained(
            model_path=str(checkpoint),
            backend="sglang",
            num_gpus=1,
            batching_max_size=1,
        )
        try:
            result = generator.generate(dict(generation["request"]))
        finally:
            generator.shutdown()
    assert result is not None
    assert result.size == (expected["height"], expected["width"], expected["frames"])
    # DiffGenerator validates finalized media before returning its file-path result.
    assert result.output_file_path is not None
    media.check(Path(result.output_file_path), expected)
