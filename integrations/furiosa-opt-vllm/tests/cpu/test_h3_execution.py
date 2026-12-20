"""Compare adapter noise with the pre-refactor native H3 input contract."""

import pytest
import torch
from vllm_omni.diffusion.models.minimax_h3.packed_tokens import minimax_h3_patchify_video_latent
from vllm_omni.diffusion.models.minimax_h3.pipeline_minimax_h3 import MiniMaxH3Pipeline

from furiosa_opt_vllm.omni.h3 import seeded_noise


@pytest.mark.parametrize("seed", [0, 424242424251])
def test_independent_native_modality_noise_is_preserved(seed: int) -> None:
    native = object.__new__(MiniMaxH3Pipeline)
    previous_video, previous_audio = native._initial_noise(
        seed=seed, latent_t=2, latent_h=2, latent_w=2, audio_t=3
    )
    video, audio = seeded_noise(((1, 24, 2, 2, 2), (2, 3, 32)), seed)
    packed = minimax_h3_patchify_video_latent(video, patch_size=(1, 2, 2))
    assert torch.equal(packed, previous_video)
    assert torch.equal(audio.reshape(-1, 32), previous_audio)
