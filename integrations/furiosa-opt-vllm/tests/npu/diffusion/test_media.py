"""Opt-in full FL2VA text-to-video-and-audio generation through vLLM-Omni."""

from __future__ import annotations

from pathlib import Path
from typing import Final

import pytest
from tests.integrations import media
from tests.integrations.device import Device
from tests.integrations.inventory import INVENTORY

from furiosa_opt_vllm.diffusion.inputs import CHIPS

MODEL: Final = "MiniMaxAI/MiniMax-H3"

pytestmark = pytest.mark.checkpoint(id=MODEL, source="local")


def test_t2va_generation(checkpoint: Path, tmp_path: Path) -> None:
    from vllm_omni.entrypoints.omni import Omni
    from vllm_omni.inputs.data import OmniDiffusionSamplingParams

    generation = INVENTORY.generation(MODEL)
    request, expected = generation["request"], generation["media"]
    sampling = OmniDiffusionSamplingParams(
        height=expected["height"],
        width=expected["width"],
        num_frames=expected["frames"],
        fps=expected["fps"],
        num_inference_steps=request["num_inference_steps"],
        seed=request["seed"],
        output_type="np",
        extra_args={
            "task": request["task"],
            "target": request["target"],
            "flow_shift": request["flow_shift"],
            "audio_flow_shift": request["audio_flow_shift"],
            "preencode_mp4": True,
        },
    )
    with Device.open(CHIPS) as device, device.bind():
        generator = Omni(
            model=str(checkpoint),
            model_class_name="MiniMaxH3Pipeline",
            task_type="t2va",
            trust_remote_code=True,
            enforce_eager=True,
            max_num_seqs=1,
        )
        try:
            results = generator.generate(request["prompt"], sampling, use_tqdm=False)
        finally:
            generator.close()
    assert isinstance(results, list) and len(results) == 1
    result = results[0]
    assert result.finished
    videos = result.images
    assert isinstance(videos, list) and len(videos) == 1
    assert isinstance(videos[0], bytes) and videos[0]
    output = tmp_path / "generated.mp4"
    output.write_bytes(videos[0])
    media.check(output, expected)
