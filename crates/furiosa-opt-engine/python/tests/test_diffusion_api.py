"""Common diffusion facade and model-typed request metadata, without a device."""

from pathlib import Path

import numpy as np
import pytest

import furiosa_opt_engine as engine


def test_one_native_pipeline_and_no_public_model_pipeline_aliases() -> None:
    api = engine.diffusion
    assert all(
        callable(getattr(api.Pipeline, method))
        for method in ("check", "inspect", "load", "begin", "generate")
    )
    assert "Pipeline" in api.__all__ and "GenerationRequest" in api.__all__
    assert all(not hasattr(api, name) for name in ("minimax_h3", "wan", "_h3"))
    assert api.Pipeline.__name__ == "Pipeline"


def test_model_profiles_supply_shape_and_sampling_without_device() -> None:
    api = engine.diffusion
    h3 = api.Model.H3.profile
    assert isinstance(h3, api.H3Profile)
    assert h3.noise_shapes == ((1, 24, 37, 48, 84), (2, 207, 32))
    assert h3.rates == (24, 32000) and h3.steps == 50
    for model, steps, shift, guidance, low in [
        (api.Model.WAN21, 50, 3.0, 5.0, None),
        (api.Model.WAN22, 40, 12.0, 4.0, 3.0),
    ]:
        profile = model.profile
        assert isinstance(profile, api.WanProfile)
        assert profile.frames == (9, 81) and profile.output_size == (832, 480)
        assert (profile.steps, profile.flow_shift, profile.guidance, profile.guidance_2) == (
            steps,
            shift,
            guidance,
            low,
        )
        assert profile.noise_shape(9) == (16, 3, 60, 104)


def test_wan_tagged_request_constructor_checks_noise_shape() -> None:
    api = engine.diffusion
    request = api.GenerationRequest.wan(
        [1], [1], np.zeros((16, 3, 60, 104), dtype=np.float32), num_frames=9, num_inference_steps=2
    )
    assert request.kind == "wan"
    with pytest.raises(ValueError, match="shape"):
        api.GenerationRequest.wan([1], [1], np.zeros((1, 1, 1, 1), dtype=np.float32), num_frames=9)
    with pytest.raises(ValueError, match="9 or 81 frames"):
        api.GenerationRequest.wan(
            [1], [1], np.zeros((16, 3, 60, 104), dtype=np.float32), num_frames=10
        )


def test_diffusion_public_package_is_exported_from_engine() -> None:
    assert engine.diffusion.__name__ == "furiosa_opt_engine.diffusion"
    assert "diffusion" in engine.__all__


def test_public_check_rejects_missing_h3_component_documents(tmp_path: Path) -> None:
    checkpoint = engine.Checkpoint(tmp_path, config={"_class_name": "MiniMaxH3Pipeline"})
    with pytest.raises(ValueError, match="model_index.json"):
        engine.diffusion.Pipeline.check(checkpoint)


def test_h3_tagged_constructor_accepts_tokens_and_rejects_invalid_text_choices() -> None:
    api = engine.diffusion
    profile = api.Model.H3.profile
    assert isinstance(profile, api.H3Profile)
    video = engine.HostTensor.from_dlpack(np.zeros(profile.noise_shapes[0], dtype=np.float32))
    audio = engine.HostTensor.from_dlpack(np.zeros(profile.noise_shapes[1], dtype=np.float32))
    request = api.GenerationRequest.h3(video, audio, tokens=[1], num_inference_steps=1)
    assert request.kind == "h3"
    with pytest.raises(ValueError, match="exactly one"):
        api.GenerationRequest.h3(video, audio)
    encoded = engine.HostTensor([[1.0] * 5120], dtype="bfloat16")
    with pytest.raises(ValueError, match="exactly one"):
        api.GenerationRequest.h3(video, audio, tokens=[1], encoded_prompt=encoded, token_tags=[1])
    with pytest.raises(ValueError, match="video-role tag 0"):
        api.GenerationRequest.h3(video, audio, encoded_prompt=encoded, token_tags=[0])


def test_external_h3_request_and_distinct_step_latent_carriers() -> None:
    api = engine.diffusion
    assert api.GenerationRequest.h3_external(tokens=[1], steps=1).kind == "h3"
    with pytest.raises(ValueError, match="at least one prediction"):
        api.GenerationRequest.h3_external(tokens=[1], steps=0)
    profile = api.Model.H3.profile
    assert isinstance(profile, api.H3Profile)
    video = engine.HostTensor.from_dlpack(np.zeros(profile.row_shapes[0], dtype=np.float32))
    audio = engine.HostTensor.from_dlpack(np.zeros(profile.row_shapes[1], dtype=np.float32))
    step = api.H3StepInput(video, audio, (0.0, 0.0))
    latents = api.H3Latents(video, audio)
    assert isinstance(step, api.H3StepInput) and isinstance(latents, api.H3Latents)
    assert not isinstance(latents, api.H3Prediction)
    assert latents.video_rows.shape == profile.row_shapes[0]
    with pytest.raises(ValueError, match="finite"):
        api.H3StepInput(video, audio, (float("nan"), 0.0))
    with pytest.raises(ValueError, match="row shapes"):
        api.H3Latents(audio, video)
    assert all(
        callable(getattr(api.Session, method))
        for method in ("step", "predict", "advance", "decode", "cancel")
    )
