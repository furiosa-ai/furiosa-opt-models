"""Compare adapter noise with the pre-refactor native H3 input contract."""

import pytest
import torch
from integrations.diffusion import capture_requests
from vllm_omni.diffusion.models.minimax_h3.packed_tokens import minimax_h3_patchify_video_latent
from vllm_omni.diffusion.models.minimax_h3.pipeline_minimax_h3 import MiniMaxH3Pipeline

from furiosa_opt_vllm.omni.h3 import seeded_noise


@pytest.fixture(autouse=True)
def _typed_request_capture(monkeypatch: pytest.MonkeyPatch) -> None:
    capture_requests(monkeypatch)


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


@pytest.mark.parametrize("choice", ["step_execution", "streaming_output"])
def test_whole_request_startup_refuses_native_step_modes(choice: str) -> None:
    from vllm_omni.diffusion.data import OmniDiffusionConfig

    from furiosa_opt_vllm.omni.pipeline import build

    config = OmniDiffusionConfig.from_kwargs(
        model="not-downloaded/checkpoint",
        model_class_name="MiniMaxH3Pipeline",
        enforce_eager=True,
        **{choice: True},
    )
    with pytest.raises(NotImplementedError, match="whole requests"):
        build(od_config=config)


@pytest.mark.parametrize("cache", [False, True], ids=["uncached", "tea-cache"])
def test_precomputed_native_encoder_output_preserves_hidden_states_and_tags(cache: bool) -> None:
    from types import SimpleNamespace
    from unittest.mock import Mock

    import numpy as np
    from torch import nn
    from vllm_omni.diffusion.data import OmniDiffusionConfig
    from vllm_omni.diffusion.request import OmniDiffusionRequest
    from vllm_omni.diffusion.worker.request_batch import DiffusionRequestBatch
    from vllm_omni.inputs.data import OmniDiffusionSamplingParams
    from vllm_omni.model_executor.models.minimax_h3.conditioning import MiniMaxH3EncoderConditioning

    from furiosa_opt_vllm.omni.h3 import H3Pipeline

    hidden = torch.arange(3 * 5120, dtype=torch.float32).reshape(3, 5120).to(torch.bfloat16)
    tags = torch.tensor([1, 1, 1], dtype=torch.int64)
    conditioning = MiniMaxH3EncoderConditioning(
        hidden_states=hidden,
        token_tags=tags,
        task="t2va",
        height=768,
        width=1344,
        num_frames=124,
        latent_t=37,
        audio_t=207,
    )
    generate = Mock(
        return_value=SimpleNamespace(
            video=np.zeros((1, 3, 2, 2, 2), dtype=np.float32),
            audio=np.zeros((1, 2, 8), dtype=np.float32),
        )
    )
    owner = SimpleNamespace(
        profile=SimpleNamespace(
            output_shape=(1, 3, 124, 768, 1344),
            rates=(24, 32000),
            steps=50,
            noise_shapes=((1, 24, 37, 2, 2), (2, 207, 32)),
        ),
        generate=generate,
    )
    # No tokenizer or textual prompt exists on this native handoff.
    pipeline = H3Pipeline(
        owner,
        nn.Module(),
        OmniDiffusionConfig(
            model_class_name="MiniMaxH3Pipeline",
            cache_backend="tea_cache" if cache else None,
            cache_config={"rel_l1_thresh": 0.25, "coefficients": [1.0, 2.0, 3.0, 4.0, 5.0]}
            if cache
            else None,
        ),
    )
    request = OmniDiffusionRequest(
        prompt={"additional_information": {"encoder_output": conditioning.to_omni_payload()}},
        sampling_params=OmniDiffusionSamplingParams(seed=17),
        request_id="encoded",
    )
    pipeline.forward(DiffusionRequestBatch([request]))
    accepted = generate.call_args.args[0]
    assert accepted.kind == "h3"
    assert accepted.kwargs.get("cache_enabled", False) is cache
    if cache:
        assert accepted.kwargs["cache_threshold"] == 0.25
        assert accepted.kwargs["cache_coefficients"] == [1.0, 2.0, 3.0, 4.0, 5.0]
    assert "tokens" not in accepted.kwargs
    assert accepted.kwargs["token_tags"] == [1, 1, 1]
    prompt = accepted.kwargs["encoded_prompt"]
    assert prompt.dtype == "bfloat16" and prompt.shape == [3, 5120]
    assert np.array_equal(prompt.numpy(), hidden.float().numpy())


def test_source_media_is_refused_before_engine_execution() -> None:
    from types import SimpleNamespace
    from unittest.mock import Mock

    from torch import nn
    from vllm_omni.diffusion.data import OmniDiffusionConfig
    from vllm_omni.diffusion.request import OmniDiffusionRequest
    from vllm_omni.diffusion.worker.request_batch import DiffusionRequestBatch
    from vllm_omni.errors import OmniClientError
    from vllm_omni.inputs.data import OmniDiffusionSamplingParams

    from furiosa_opt_vllm.omni.h3 import H3Pipeline

    generate = Mock()
    pipeline = H3Pipeline(
        SimpleNamespace(generate=generate, profile=SimpleNamespace()),
        nn.Module(),
        OmniDiffusionConfig(),
    )
    request = OmniDiffusionRequest(
        prompt={"prompt": "a lake", "multi_modal_data": {"source_video": "unused.mp4"}},
        sampling_params=OmniDiffusionSamplingParams(),
        request_id="media",
    )
    with pytest.raises(OmniClientError, match="source media"):
        pipeline.forward(DiffusionRequestBatch([request]))
    generate.assert_not_called()
