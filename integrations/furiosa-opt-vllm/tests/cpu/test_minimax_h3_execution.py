"""Native H3 request/noise/output and step-protocol contracts, without a checkpoint."""

import pytest
import torch
from integrations.diffusion import capture_requests
from vllm_omni.diffusion.models.minimax_h3.packed_tokens import minimax_h3_patchify_video_latent
from vllm_omni.diffusion.models.minimax_h3.pipeline_minimax_h3 import MiniMaxH3Pipeline

from furiosa_opt_vllm.omni.minimax_h3.pipeline import seeded_noise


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


def test_native_streaming_output_remains_refused() -> None:
    from vllm_omni.diffusion.data import OmniDiffusionConfig

    from furiosa_opt_vllm.omni.pipeline import build

    config = OmniDiffusionConfig.from_kwargs(
        model="not-downloaded/checkpoint",
        model_class_name="MiniMaxH3Pipeline",
        enforce_eager=True,
        streaming_output=True,
    )
    with pytest.raises(NotImplementedError, match="streaming output"):
        build(od_config=config)


def test_native_step_configuration_preserves_runner_cache_restriction() -> None:
    from vllm_omni.diffusion.data import OmniDiffusionConfig

    from furiosa_opt_vllm.omni.pipeline import normalize_and_validate_options

    config = OmniDiffusionConfig.from_kwargs(
        model_class_name="MiniMaxH3Pipeline", enforce_eager=True, step_execution=True
    )
    normalize_and_validate_options(config, None)
    config.cache_backend = "tea_cache"
    with pytest.raises(NotImplementedError, match="step execution does not support cache_backend"):
        normalize_and_validate_options(config, None)


def test_raw_text_request_uses_the_native_t2va_presentation() -> None:
    from types import SimpleNamespace
    from unittest.mock import Mock

    from torch import nn
    from vllm_omni.diffusion.data import OmniDiffusionConfig
    from vllm_omni.diffusion.request import OmniDiffusionRequest
    from vllm_omni.diffusion.worker.request_batch import DiffusionRequestBatch
    from vllm_omni.inputs.data import OmniDiffusionSamplingParams

    from furiosa_opt_vllm.omni.minimax_h3.pipeline import H3Pipeline

    owner = SimpleNamespace(
        profile=SimpleNamespace(
            output_shape=(1, 3, 124, 768, 1344),
            steps=50,
            noise_shapes=((1, 24, 37, 2, 2), (2, 207, 32)),
        )
    )
    presentation = nn.Module()
    presentation.tokenizer = Mock(return_value={"input_ids": [17, 23]})
    presentation.processor = SimpleNamespace(image_processor=SimpleNamespace(merge_size=2))
    pipeline = H3Pipeline(
        owner, presentation, OmniDiffusionConfig(model_class_name="MiniMaxH3Pipeline")
    )
    prompt = "  A lantern above a lake.  "
    request = OmniDiffusionRequest(
        prompt=prompt,
        sampling_params=OmniDiffusionSamplingParams(
            height=768,
            width=1344,
            num_frames=124,
            seed=17,
            extra_args={"task": "t2va", "target": {"aspect_ratio": "16:9"}},
        ),
        request_id="text",
    )
    accepted = pipeline._request(DiffusionRequestBatch([request]))
    assert accepted.kind == "h3" and accepted.kwargs["tokens"] == [17, 23]
    presentation.tokenizer.assert_called_once_with(prompt, add_special_tokens=False)


@pytest.mark.parametrize("cache", [False, True], ids=["uncached", "tea-cache"])
def test_precomputed_native_encoder_output_preserves_hidden_states_and_tags(
    cache: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    from types import SimpleNamespace
    from unittest.mock import Mock

    import numpy as np
    from torch import nn
    from vllm_omni.diffusion import cancellation
    from vllm_omni.diffusion.data import OmniDiffusionConfig
    from vllm_omni.diffusion.request import OmniDiffusionRequest
    from vllm_omni.diffusion.worker.request_batch import DiffusionRequestBatch
    from vllm_omni.inputs.data import OmniDiffusionSamplingParams
    from vllm_omni.model_executor.models.minimax_h3.conditioning import MiniMaxH3EncoderConditioning

    from furiosa_opt_vllm.omni.minimax_h3.pipeline import H3Pipeline

    check_cancellation = Mock()
    monkeypatch.setattr(cancellation, "check_request_cancellation", check_cancellation)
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
    checkpoint = generate.call_args.kwargs["checkpoint"]
    assert callable(checkpoint)
    check_cancellation.assert_called_once_with()
    cancelled = LookupError("request cancelled")
    check_cancellation.side_effect = cancelled
    with pytest.raises(LookupError) as caught:
        checkpoint(1, 50)
    assert caught.value is cancelled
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

    from furiosa_opt_vllm.omni.minimax_h3.pipeline import H3Pipeline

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


def test_native_step_protocol_keeps_velocity_rows_and_session_identity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from types import SimpleNamespace
    from unittest.mock import Mock

    import numpy as np
    from torch import nn
    from vllm_omni.diffusion.data import OmniDiffusionConfig
    from vllm_omni.diffusion.models.interface import supports_step_execution
    from vllm_omni.diffusion.worker.utils import StepRequestState
    from vllm_omni.inputs.data import OmniDiffusionSamplingParams

    from furiosa_opt_vllm.omni.minimax_h3.pipeline import H3Pipeline

    rows = np.zeros((3, 96), dtype=np.float32)
    velocity = np.full_like(rows, 2.0)
    output = SimpleNamespace(
        video=np.zeros((1, 3, 2, 2, 2), dtype=np.float32),
        audio=np.zeros((1, 2, 8), dtype=np.float32),
    )
    session = Mock(timesteps=[0.0, 0.5], latents=SimpleNamespace(video_rows=rows))
    session.predict.return_value = SimpleNamespace(
        video_velocity=velocity, audio_velocity=np.ones((2, 32), dtype=np.float32)
    )
    session.advance.return_value = (1, 2)
    session.decode.return_value = output
    owner = SimpleNamespace(
        profile=SimpleNamespace(output_shape=(1, 3, 124, 768, 1344), rates=(24, 32000)),
        begin=Mock(return_value=session),
    )
    pipeline = H3Pipeline(
        owner,
        nn.Module(),
        OmniDiffusionConfig(model_class_name="MiniMaxH3Pipeline", step_execution=True),
    )
    accepted = object()
    monkeypatch.setattr(pipeline, "_request", lambda _: accepted)
    state = StepRequestState(
        request_id="first", sampling=OmniDiffusionSamplingParams(seed=17), prompt="lake"
    )
    assert supports_step_execution(pipeline)
    assert pipeline.prepare_encode(state) is state
    assert tuple(state.latents.shape) == (3, 96)
    predicted = pipeline.denoise_step(SimpleNamespace(states=[state]))
    assert tuple(predicted.shape) == (3, 96) and torch.equal(predicted, torch.from_numpy(velocity))
    pipeline.step_scheduler(state, predicted)
    assert state.step_index == 1
    assert np.array_equal(session.advance.call_args.args[0], velocity)
    second = StepRequestState(request_id="second", sampling=state.sampling)
    second.extra.update(state.extra)
    with pytest.raises(ValueError, match="matching Engine session"):
        pipeline.session(second)
    assert pipeline.post_decode(state).output is not None
    session.cancel.assert_called_once()
    with pytest.raises(ValueError, match="matching Engine session"):
        pipeline.session(state)
