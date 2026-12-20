"""Opt-in Wan generation through the native SGLang output path."""

import json
from pathlib import Path

import av
import numpy as np
import pytest
from integrations.conftest import Device


@pytest.mark.local_checkpoint
@pytest.mark.parametrize(
    "tag",
    [
        pytest.param(
            "Wan-AI/Wan2.1-T2V-14B-Diffusers",
            marks=pytest.mark.model(name="Wan-AI/Wan2.1-T2V-14B-Diffusers"),
        ),
        pytest.param(
            "Wan-AI/Wan2.2-T2V-A14B-Diffusers",
            marks=pytest.mark.model(name="Wan-AI/Wan2.2-T2V-A14B-Diffusers"),
        ),
    ],
)
def test_wan_reuses_worker_across_video_lengths(
    local_checkpoint: Path, tag: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    index = json.loads((local_checkpoint / "model_index.json").read_bytes())
    dual = bool(index.get("transformer_2"))
    if dual != ("Wan2.2" in tag):
        pytest.skip("local checkpoint belongs to the other Wan profile")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("SGLANG_DIFFUSION_PLATFORM_OVERRIDE", "cpu")
    monkeypatch.setenv("SGLANG_EXTERNAL_MODEL_PACKAGE", "furiosa_opt_sglang.diffusion")
    from sglang.multimodal_gen import DiffGenerator

    with Device.open(4) as device, device.bind():
        generator = DiffGenerator.from_pretrained(
            model_path=str(local_checkpoint), backend="sglang", num_gpus=1, batching_max_size=1
        )
        try:

            def generate(frames: int, name: str) -> np.ndarray:
                result = generator.generate(
                    {
                        "prompt": "A kite flies above a beach",
                        "negative_prompt": "blur",
                        "width": 832,
                        "height": 480,
                        "num_frames": frames,
                        "fps": 16,
                        "num_inference_steps": 3 if dual else 2,
                        "seed": 0,
                        "output_file_name": name,
                    }
                )
                assert result is not None and result.output_file_path is not None
                with av.open(str(result.output_file_path)) as video:
                    pixels = np.stack(
                        [frame.to_ndarray(format="rgb24") for frame in video.decode(video=0)]
                    )
                assert pixels.shape == (frames, 480, 832, 3)
                assert pixels.min() < pixels.max()
                return pixels

            short = generate(9, "wan-short-first")
            generate(81, "wan-long")
            assert np.array_equal(short, generate(9, "wan-short-replay"))
        finally:
            generator.shutdown()
