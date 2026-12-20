"""Native H3 request/noise/output contracts, without loading a checkpoint."""

from types import SimpleNamespace

import pytest
import torch
from integrations.diffusion import capture_requests
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3 import (
    constants,
    packed_tokens,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.stages import (  # noqa: E501
    latent_preparation,
)

from furiosa_opt_sglang.minimax_h3.pipeline import seeded_noise


@pytest.fixture(autouse=True)
def _typed_request_capture(monkeypatch: pytest.MonkeyPatch) -> None:
    capture_requests(monkeypatch)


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


def test_precomputed_native_encoder_output_preserves_hidden_states_and_tags() -> None:
    from unittest.mock import MagicMock, Mock, patch

    import numpy as np

    from furiosa_opt_sglang.minimax_h3.pipeline import _GenerationStage

    hidden = torch.arange(3 * 5120, dtype=torch.float32).reshape(3, 5120).to(torch.bfloat16)
    tags = torch.tensor([1, 1, 1], dtype=torch.int64)
    generate = Mock(
        return_value=SimpleNamespace(
            video=np.zeros((1, 3, 2, 2, 2), dtype=np.float32),
            audio=np.zeros((1, 2, 8), dtype=np.float32),
            audio_sample_rate=32000,
            trajectory_latents=None,
            trajectory_timesteps=None,
        )
    )
    owner = SimpleNamespace(
        profile=SimpleNamespace(rates=(24, 32000), noise_shapes=((1, 24, 2, 2, 2), (2, 3, 32))),
        generate=generate,
    )
    # No tokenizer is available: the supplied native embedding must be retained.
    stage = object.__new__(_GenerationStage)
    stage.owner = owner
    stage.profile = owner.profile
    stage.tokenizer = object()
    stage.progress_bar = MagicMock()
    batch = SimpleNamespace(
        extra={
            constants.MINIMAX_H3_TEXT_EMBEDDINGS_EXTRA_KEY: {
                "positive": {"hidden_states": hidden, "text_token_tags": tags}
            }
        },
        seed=17,
        num_inference_steps=50,
        return_trajectory_latents=False,
        metrics=None,
        usage=None,
    )
    plan = SimpleNamespace(seed=17, flow_shift=12.0, audio_flow_shift=3.0)
    server = SimpleNamespace(
        pipeline_config=SimpleNamespace(post_decoding=lambda video, _args: video)
    )
    with patch(
        "furiosa_opt_sglang.minimax_h3.pipeline.resolved_plan.minimax_h3_plan_from_batch",
        return_value=plan,
    ):
        stage.forward(batch, server)
    checkpoint = generate.call_args.kwargs["checkpoint"]
    assert callable(checkpoint)
    progress = stage.progress_bar.return_value.__enter__.return_value
    progress.n = 0
    checkpoint(50, 50)
    assert progress.total == 50
    progress.update.assert_called_once_with(50)
    accepted = generate.call_args.args[0]
    assert accepted.kind == "h3"
    assert "tokens" not in accepted.kwargs
    assert accepted.kwargs["token_tags"] == [1, 1, 1]
    prompt = accepted.kwargs["encoded_prompt"]
    assert prompt.dtype == "bfloat16" and prompt.shape == [3, 5120]
    assert np.array_equal(prompt.numpy(), hidden.float().numpy())
