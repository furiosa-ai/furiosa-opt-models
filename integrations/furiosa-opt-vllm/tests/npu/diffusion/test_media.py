"""Opt-in full FL2VA text-to-video-and-audio generation through vLLM-Omni."""

from __future__ import annotations

from pathlib import Path

import pytest
from tests.integrations.conftest import Device
from tests.integrations.diffusion import (
    FPS,
    JIT_SCRIPT_DEPRECATION,
    PROFILE,
    assert_generated_media,
    checkpoint,
    t2va_request,
)

from furiosa_opt_vllm.diffusion.inputs import CHIPS


@pytest.mark.filterwarnings(JIT_SCRIPT_DEPRECATION)
@pytest.mark.local_checkpoint
@pytest.mark.model(name="MiniMaxAI/MiniMax-H3")
def test_t2va_generation(local_checkpoint: Path, tmp_path: Path) -> None:
    from vllm_omni.entrypoints.omni import Omni
    from vllm_omni.inputs.data import OmniDiffusionSamplingParams

    path = checkpoint(local_checkpoint)
    request = t2va_request()
    sampling = OmniDiffusionSamplingParams(
        height=PROFILE[0],
        width=PROFILE[1],
        num_frames=PROFILE[2],
        fps=FPS,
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
            model=str(path),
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
    assert_generated_media(output)
