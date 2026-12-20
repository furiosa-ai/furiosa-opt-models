"""Opt-in generation from a local Wan 2.1 or 2.2 T2V checkpoint."""

import json
import os
from contextlib import ExitStack, closing
from pathlib import Path

import numpy as np
import numpy.typing as npt
import pytest
from integrations.conftest import Device


@pytest.mark.filterwarnings("ignore:`torch.jit.script` is deprecated:DeprecationWarning")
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
def test_wan_omni_reuses_worker_across_video_lengths(
    local_checkpoint: Path, tag: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    checkpoint = local_checkpoint
    if not (checkpoint / "model_index.json").is_file():
        pytest.fail("--checkpoint must name a local Wan Diffusers snapshot")
    index = json.loads((Path(checkpoint) / "model_index.json").read_bytes())
    if bool(index.get("transformer_2")) != ("Wan2.2" in tag):
        pytest.skip("local checkpoint belongs to the other Wan profile")
    # At shift 12 two steps stop above the switch. Three exercise both experts.
    steps = 3 if index.get("transformer_2") else 2
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")

    from vllm_omni.entrypoints.omni import Omni
    from vllm_omni.inputs.data import OmniDiffusionSamplingParams, OmniTextPrompt

    import furiosa_opt_engine as engine

    with ExitStack() as stack:
        count = engine.diffusion.Model.WAN21.profile.chips
        if "FURIOSA_VISIBLE_CHIPS" in os.environ:
            try:
                selected = [int(chip) for chip in os.environ["FURIOSA_VISIBLE_CHIPS"].split(",")]
            except ValueError:
                pytest.fail("Wan requires four explicit FURIOSA_VISIBLE_CHIPS")
            if len(selected) != count or len(set(selected)) != count or min(selected) < 0:
                pytest.fail("Wan requires four distinct nonnegative FURIOSA_VISIBLE_CHIPS")
        else:
            device = stack.enter_context(Device.open(count))
            stack.enter_context(device.bind())

        omni = Omni(
            model=str(Path(checkpoint).resolve()),
            enforce_eager=True,
            max_num_seqs=1,
            stage_init_timeout=900,
            init_timeout=900,
        )
        _ = stack.enter_context(closing(omni))

        def generate(frames: int) -> npt.NDArray[np.float32]:
            prompt = OmniTextPrompt(prompt="A kite flies above a beach", negative_prompt="blur")
            params = OmniDiffusionSamplingParams(
                width=832, height=480, num_frames=frames, fps=16, num_inference_steps=steps, seed=0
            )
            [result] = omni.generate(prompt, params, use_tqdm=False)
            assert result.finished and result.final_output_type == "video"
            [clip] = result.images
            video = np.asarray(clip)
            assert video.shape == (1, frames, 480, 832, 3)
            assert video.dtype == np.float32
            assert 0 <= video.min() < video.max() <= 1
            return video

        # Replaying the short request after the long one checks both seed and decoder state.
        short = generate(9).copy()
        _ = generate(81)
        assert np.array_equal(short, generate(9))
