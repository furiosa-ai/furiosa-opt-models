"""Paired Wan request/noise/output contract, without loading a checkpoint."""

from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import numpy as np
import pytest
import torch
from integrations.diffusion import canonical_video, capture_requests
from transformers import T5Tokenizer

from furiosa_opt_sglang.wan.pipeline import _GenerateStage, validate_request


@pytest.fixture(autouse=True)
def _typed_request_capture(monkeypatch: pytest.MonkeyPatch) -> None:
    capture_requests(monkeypatch)


@pytest.mark.parametrize("boundary_ratio", [None, 0.875])
def test_wan_prompt_pair_noise_defaults_and_video(boundary_ratio: float | None) -> None:
    tokenizer = T5Tokenizer(
        vocab=[("<pad>", 0.0), ("</s>", 0.0), ("<unk>", 0.0), ("▁red", 0.0), ("▁blue", 0.0)],
        extra_ids=0,
    )
    rgb = np.linspace(-1, 1, 9 * 2 * 4 * 3, dtype=np.float32).reshape(9, 2, 4, 3)
    generate = Mock(
        return_value=SimpleNamespace(
            video=canonical_video(rgb),
            audio=None,
            audio_sample_rate=None,
            trajectory_latents=None,
            trajectory_timesteps=None,
        )
    )
    import furiosa_opt_engine as engine

    owner = SimpleNamespace(
        profile=engine.diffusion.Model.wan(boundary_ratio).profile,
        noise_shape=lambda _frames: (16, 3, 60, 104),
        generate=generate,
    )
    stage = object.__new__(_GenerateStage)
    stage.owner = owner
    stage.tokenizer = tokenizer
    stage.sampling = owner.profile
    stage.progress_bar = MagicMock()
    params = SimpleNamespace(
        prompt="red blue " * 300,
        negative_prompt="blue red " * 300,
        num_outputs_per_prompt=1,
        task_type="t2v",
        image_path=None,
        video_path=None,
        condition_inputs=None,
        num_frames=9,
        width=832,
        height=480,
        num_inference_steps=None,
        guidance_scale=5.0 if boundary_ratio is None else 4.0,
        guidance_scale_2=5.0 if boundary_ratio is None else 3.0,
        guidance_rescale=0.0,
        flow_shift=None,
        enable_teacache=False,
        enable_cache_dit=False,
        enable_spectrum=False,
        quality=None,
        true_cfg_scale=None,
        diffusers_kwargs={},
        return_trajectory_latents=False,
        return_trajectory_decoded=False,
    )
    batch = SimpleNamespace(
        sampling_params=params,
        generator=torch.Generator().manual_seed(0),
        prompt_embeds=[],
        negative_prompt_embeds=[],
        latents=None,
        max_sequence_length=None,
        metrics=None,
        usage=None,
    )
    server = SimpleNamespace(
        pipeline_config=SimpleNamespace(post_decoding=lambda value, _args: value)
    )
    output = stage.forward(batch, server)
    accepted = generate.call_args.args[0]
    assert accepted.kind == "wan"
    positive, negative, noise = accepted.args
    assert positive == [3, 4] * 255 + [3, 1]
    assert negative == [4, 3] * 255 + [4, 1]
    kwargs = accepted.kwargs
    checkpoint = generate.call_args.kwargs["checkpoint"]
    assert callable(checkpoint)
    steps = 50 if boundary_ratio is None else 40
    assert kwargs == {"num_frames": 9, "num_inference_steps": steps}
    expected = torch.randn(
        (1, 16, 3, 60, 104), generator=torch.Generator().manual_seed(0), dtype=torch.float32
    )
    assert np.array_equal(noise, expected[0].numpy())
    assert np.array_equal(
        output.output.numpy(), (np.moveaxis(rgb, -1, 0)[None] + np.float32(1)) / np.float32(2)
    )
    progress = stage.progress_bar.return_value.__enter__.return_value
    progress.n = 0
    checkpoint(steps, steps)
    assert progress.total == steps
    progress.update.assert_called_once_with(steps)
    params.guidance_scale_2 = None
    assert validate_request(batch, stage.sampling)[1] == steps
    params.guidance_scale_2 = 4.0 if boundary_ratio is None else 2.0
    with pytest.raises(NotImplementedError, match="guidance_scale_2"):
        stage.forward(batch, server)
    params.guidance_scale_2 = None
    batch.negative_prompt_embeds = [torch.zeros(1)]
    with pytest.raises(NotImplementedError, match="text and a noise seed"):
        stage.forward(batch, server)
    generate.assert_called_once()


def test_wan_loader_refuses_h3_before_tokenizer_or_device(monkeypatch: pytest.MonkeyPatch) -> None:
    from types import SimpleNamespace
    from unittest.mock import Mock

    from transformers import T5Tokenizer

    import furiosa_opt_engine as engine
    from furiosa_opt_sglang.wan.pipeline import FuriosaWanPipeline

    owner = object.__new__(FuriosaWanPipeline)
    owner.model_path = "/unused/checkpoint"
    owner._load_config = Mock(return_value={"_class_name": "MiniMaxH3Pipeline"})
    monkeypatch.setattr(engine, "Checkpoint", lambda _path: object())
    monkeypatch.setattr(
        engine.diffusion,
        "Pipeline",
        SimpleNamespace(inspect=Mock(return_value=engine.diffusion.Model.H3.profile)),
    )
    device = Mock()
    tokenizer = Mock()
    monkeypatch.setattr(engine, "Device", device)
    monkeypatch.setattr(T5Tokenizer, "from_pretrained", tokenizer)
    with pytest.raises(ValueError, match="Wan checkpoint"):
        owner.load_modules(SimpleNamespace())
    device.assert_not_called()
    tokenizer.assert_not_called()
