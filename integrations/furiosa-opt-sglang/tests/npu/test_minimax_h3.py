"""Opt-in end-to-end MiniMax H3 generation through SGLang Diffusion."""

from __future__ import annotations

from pathlib import Path

import pytest
from tests.integrations.conftest import Device
from tests.integrations.diffusion import PROFILE, assert_generated_media, checkpoint, t2va_request


@pytest.mark.local_checkpoint
@pytest.mark.model(name="MiniMaxAI/MiniMax-H3")
def test_t2va_generation(
    local_checkpoint: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = checkpoint(local_checkpoint)

    monkeypatch.setenv("SGLANG_DIFFUSION_PLATFORM_OVERRIDE", "cpu")
    monkeypatch.setenv("SGLANG_EXTERNAL_MODEL_PACKAGE", "furiosa_opt_sglang.diffusion")

    from sglang.multimodal_gen.runtime.entrypoints.diffusion_generator import DiffGenerator

    with Device.open(4) as device, device.bind():
        generator = DiffGenerator.from_pretrained(
            model_path=str(path),
            backend="sglang",
            num_gpus=1,
            batching_max_size=1,
        )
        try:
            result = generator.generate(t2va_request())
        finally:
            generator.shutdown()
    assert result is not None
    assert result.size == PROFILE
    # DiffGenerator validates finalized media before returning its file-path result.
    assert result.output_file_path is not None
    output = Path(result.output_file_path)
    assert_generated_media(output)
