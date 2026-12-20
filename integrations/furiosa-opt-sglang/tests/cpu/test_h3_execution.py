"""Compare adapter noise with the pre-refactor native H3 input contract."""

from types import SimpleNamespace

import pytest
import torch
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3 import (
    constants,
    packed_tokens,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.stages import (  # noqa: E501
    latent_preparation,
)

from furiosa_opt_sglang.minimax_h3.pipeline import seeded_noise


@pytest.mark.parametrize("seed", [0, 424242424251])
def test_independent_native_modality_noise_is_preserved(seed: int) -> None:
    native = object.__new__(latent_preparation.MiniMaxH3LatentPreparationStage)
    batch = SimpleNamespace(extra={})
    plan = SimpleNamespace(
        seed=seed,
        shape={
            "geometry": "resolved_v2",
            "height": 32,
            "width": 32,
            "video_latent_t": 2,
            "audio_latent_t": 3,
        },
    )
    native._prepare_denoise_state_from_plan(batch, plan)
    previous = batch.extra[constants.MINIMAX_H3_DENOISE_STATE_EXTRA_KEY]
    video, audio = seeded_noise(((1, 24, 2, 2, 2), (2, 3, 32)), seed)
    packed = packed_tokens.minimax_h3_patchify_video_latent(video, patch_size=(1, 2, 2))
    assert torch.equal(packed, previous["initial_video_rows"])
    assert torch.equal(audio.reshape(-1, 32), previous["initial_audio_rows"])
