"""SGLang Diffusion routing and engine-adapter contracts."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from integrations.conftest import Inventory

import furiosa_opt_models as engine
from furiosa_opt_sglang.diffusion import adapter as h3_modules
from furiosa_opt_sglang.diffusion import config as h3_config
from furiosa_opt_sglang.diffusion import pipeline as h3_pipeline
from furiosa_opt_sglang.diffusion.adapter import (
    _AudioDecoderModule,
    _TextEncoderModule,
    _TransformerModule,
    _VideoDecoderModule,
)
from furiosa_opt_sglang.diffusion.config import normalize_and_validate_options
from furiosa_opt_sglang.diffusion.inputs import PreparedStep


def test_h3_registration(tmp_path: Path) -> None:
    script = """
import json, os
from pathlib import Path
from types import SimpleNamespace
from sglang.multimodal_gen.registry import get_model_info
from furiosa_opt_sglang.diffusion import FuriosaMiniMaxH3Pipeline, FuriosaMiniMaxH3PipelineConfig

root = Path(os.environ["H3_TEST_ROOT"])
paths = ["MiniMaxAI/MiniMax-H3", "MiniMax/MiniMax-H3"]
components = {
    "text_encoder": ["transformers", "MiniMaxH3Qwen3VLHFEncoder"],
    "tokenizer": ["transformers", "Qwen2TokenizerFast"],
    "video_vae": ["diffusers", "MiniMaxH3VideoVAE"],
    "audio_vae": ["diffusers", "MiniMaxH3AudioVAE"],
    "transformer": ["diffusers", "MiniMaxH3DiTModel"],
    "processor": ["transformers", "Qwen3VLProcessor"],
}
for name in ("models--MiniMaxAI--MiniMax-H3/snapshots/test/FL2VA", "MiniMax-H3/FL2VA"):
    checkpoint = root / name
    checkpoint.mkdir(parents=True)
    for component in components:
        (checkpoint / component).mkdir()
    (checkpoint / "model_index.json").write_text(json.dumps({
        "_class_name": "MiniMaxH3Pipeline", "_diffusers_version": "0.32.2",
        **components,
        "_minimax_h3": {
            "schema_version": 1, "partition": "fl2va", "tasks": ["t2va", "fl2va"],
            "task_aliases": {}, "sigma_shift_scales": {"video": 12.0, "audio": 3.0},
        },
    }))
    paths.append(str(checkpoint))
    (checkpoint.parent / "model_index.json").write_text(json.dumps({
        "_class_name": "MiniMaxH3ModularPipeline", "_diffusers_version": "0.36.0.dev0",
    }))
    paths.append(str(checkpoint.parent))
for path in paths:
    info = get_model_info(path, backend="sglang")
    assert info is not None, path
    assert info.pipeline_cls is FuriosaMiniMaxH3Pipeline, path
    assert info.pipeline_config_cls is FuriosaMiniMaxH3PipelineConfig, path
    if Path(path).is_dir():
        pipeline = object.__new__(FuriosaMiniMaxH3Pipeline)
        pipeline.model_path = path
        pipeline.server_args = SimpleNamespace(
            model_variant=None, model_subfolder=None, revision=None
        )
        pipeline._model_index = None
        assert pipeline._load_config()["_minimax_h3"]["partition"] == "fl2va"
        expected = Path(path) if Path(path).name == "FL2VA" else Path(path) / "FL2VA"
        assert pipeline.model_path == str(expected)
"""
    environment = os.environ | {
        "SGLANG_EXTERNAL_MODEL_PACKAGE": "furiosa_opt_sglang.diffusion",
        "H3_TEST_ROOT": str(tmp_path),
    }
    result = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, env=environment
    )
    assert result.returncode == 0, result.stderr


_REAL_FROM_DLPACK = engine.Tensor.from_dlpack


class _FakeTensor:
    def __init__(self, value: torch.Tensor, *, on: object | None = None) -> None:
        self.value = value
        self.on = on

    def to_device(self, device: object) -> _FakeTensor:
        return _FakeTensor(self.value.clone(), on=device)

    def to_host(self, device: object) -> engine.Tensor[engine.host.Dram]:
        assert self.on is device
        return _REAL_FROM_DLPACK(self.value)


class _Component:
    def __init__(self, output: object) -> None:
        self.output = output
        self.calls: list[tuple[tuple[object, ...], dict[str, object]]] = []

    def forward(self, *args: object, **kwargs: object) -> object:
        self.calls.append((args, kwargs))
        return self.output


def _decoded(component: _Component, device: object) -> list[tuple[object, dict[str, object]]]:
    """The latents and options of `component`'s calls, each of which ran on `device`."""
    calls: list[tuple[object, dict[str, object]]] = []
    for (used, latents), options in component.calls:
        assert used is device
        assert isinstance(latents, _FakeTensor) and latents.on is device
        calls.append((latents.value.tolist(), options))
    return calls


def test_component_ownership(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(engine.Tensor, "from_dlpack", staticmethod(_FakeTensor))
    device = object()
    ids = torch.tensor([1, 2], dtype=torch.int64)
    rows = [[1.0, -1.0, 0.0, 0.0], [-1.0, 1.0, 0.0, 0.0]]
    text_component = _Component(_FakeTensor(torch.tensor(rows, dtype=torch.bfloat16), on=device))
    text = _TextEncoderModule(text_component, device)
    encoded = text.encode_ids(ids)
    assert isinstance(encoded, torch.Tensor) and encoded.dtype == torch.bfloat16
    assert encoded.tolist() == rows
    (((used, token_tensor), options),) = text_component.calls
    assert used is device and not options
    assert isinstance(token_tensor, _FakeTensor) and token_tensor.on is device
    assert token_tensor.value.dtype == torch.int32 and token_tensor.value.tolist() == [1, 2]

    latents = torch.tensor([[0.5, 1.5]])
    frames = torch.arange(1 * 3 * 4 * 2 * 2, dtype=torch.float32).reshape(1, 3, 4, 2, 2)
    video_component = _Component(_FakeTensor(frames, on=device))
    video = _VideoDecoderModule(video_component, device, processor=object())
    assert video.prepare_decoder_autocast_weights(torch.bfloat16) == 0
    with pytest.raises(ValueError, match="fp16 or bf16"):
        video.prepare_decoder_autocast_weights(torch.float32)
    trimmed = video.decode_base(latents, frame_num=2)
    assert isinstance(trimmed, torch.Tensor) and torch.equal(trimmed, frames[:, :, -2:])
    full = video.decode_base(latents, on_frames=None)
    assert isinstance(full, torch.Tensor) and torch.equal(full, frames)
    assert _decoded(video_component, device) == [
        ([[0.5, 1.5]], {}),
        ([[0.5, 1.5]], {}),
    ]
    with pytest.raises(NotImplementedError, match="image decoding is not supported"):
        video.decode_base(latents, process_image=True)
    with pytest.raises(ValueError, match="frame_num"):
        video.decode_base(latents, frame_num=0)
    with pytest.raises(NotImplementedError, match="does not stream frames"):
        video.decode_base(latents, on_frames=lambda _: None)
    with pytest.raises(NotImplementedError, match="video decoder options"):
        video.decode_base(latents, unsupported=True)

    audio_component = _Component(
        _FakeTensor(torch.zeros((1, 2, 4), dtype=torch.float32), on=device)
    )
    audio = _AudioDecoderModule(audio_component, device, sample_rate=32_000)
    decoded = audio.decode(latents)
    assert isinstance(decoded, torch.Tensor) and decoded.shape == (1, 2, 4)
    assert audio.sample_rate == 32_000
    assert _decoded(audio_component, device) == [([[0.5, 1.5]], {})]
    with pytest.raises(NotImplementedError, match="audio decoder options"):
        audio.forward(latents, unsupported=True)


def test_transformer_adapter(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: list[dict[str, object]] = []

    placed: list[object] = []

    class _Step:
        def prompt(self) -> object:
            return captured[-1]["prompt_embeds"]

        def input(self, dev: object) -> object:
            return captured[-1]["prompt_embeds"]

        def to_device(self, dev: object) -> dict[str, object]:
            return {"dev": dev, **captured[-1]}

        def select(self, output: SimpleNamespace, dev: object) -> tuple[torch.Tensor, torch.Tensor]:
            return (
                torch.from_dlpack(output.video.to_host(dev)),
                torch.from_dlpack(output.audio.to_host(dev)),
            )

    def _prepare(**kwargs: object) -> _Step:
        captured.append(kwargs)
        return _Step()

    monkeypatch.setattr(h3_modules, "transformer_inputs", _prepare)
    device = object()
    component = _Component(
        SimpleNamespace(
            video=_FakeTensor(torch.tensor([0.25], dtype=torch.float32), on=device),
            audio=_FakeTensor(torch.tensor([0.5], dtype=torch.float32), on=device),
        )
    )

    def _metadata(prompt: object) -> SimpleNamespace:
        placed.append(prompt)
        return SimpleNamespace(to_device=lambda _device: prompt)

    component.metadata = _metadata
    transformer = _TransformerModule(component, device)
    assert transformer.prepare_adaln_plans([torch.tensor([0.5])]) is None
    tags = torch.tensor([1], dtype=torch.int64)
    positions = torch.zeros((1, 1, 3), dtype=torch.float32)
    call = dict(
        x=torch.zeros((1, 1, 96)),
        audio_x=torch.zeros((1, 1, 32)),
        img_position_ids=positions,
        block_token_tags=tags,
        block_combined_indices=torch.zeros((1,), dtype=torch.int64),
        local_embedding_layout={"unused": True},
        prompt_embeds="first",
    )
    output = transformer(**call)
    assert [velocity.tolist() for velocity in output] == [[0.25], [0.5]]
    (((used, observed, metadata), options),) = component.calls
    assert used is device and not options
    assert observed["token_tags"] is tags
    assert observed["img_position_ids"].dtype == torch.float64
    assert "block_combined_indices" not in observed
    assert "local_embedding_layout" not in observed
    assert metadata == "first"
    _ = transformer(**call)
    _ = transformer(**call | {"prompt_embeds": "second"})
    assert placed == ["first", "second"]

    with pytest.raises(NotImplementedError, match="subblock_sparse_query_block_mask"):
        transformer(subblock_sparse_query_block_mask=object())
    with pytest.raises(NotImplementedError, match="adaln_cache_slot"):
        transformer(adaln_cache_slot=torch.tensor(0))


def test_step_selects_and_masks_rows() -> None:
    """A step returns the video rows its indices name, in their order and as often as they name
    them, and every audio row, with zeros for the rows its masks leave out."""
    operand = engine.Tensor([0])
    step = PreparedStep(
        time=operand,
        condition=operand,
        video=operand,
        audio=operand,
        position=operand,
        video_indices=[3, 1, 3, 0],
        video_mask=[True, True, False, True],
        audio_mask=[False, True, True],
    )
    device = object()
    video = torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0]])
    audio = torch.tensor([[-1.0, -2.0], [-3.0, -4.0], [-5.0, -6.0]])
    output = SimpleNamespace(
        video=_FakeTensor(video, on=device), audio=_FakeTensor(audio, on=device)
    )
    selected, heard = step.select(output, device)
    assert selected.tolist() == [[7.0, 8.0], [3.0, 4.0], [0.0, 0.0], [1.0, 2.0]]
    assert heard.tolist() == [[0.0, 0.0], [-3.0, -4.0], [-5.0, -6.0]]


def test_t2va_task_refusal() -> None:
    from furiosa_opt_sglang.diffusion.pipeline import _T2VAProfileStage

    batch = SimpleNamespace(
        sampling_params=SimpleNamespace(
            task="ref2va",
            num_outputs_per_prompt=1,
            quality="lossless",
            enable_cache_dit=False,
            enable_spectrum=False,
        )
    )
    with pytest.raises(NotImplementedError, match="only task=t2va"):
        stage = object.__new__(_T2VAProfileStage)
        _ = stage.forward(batch, SimpleNamespace())

    batch.sampling_params.task = "t2va"
    batch.sampling_params.quality = "high"
    with pytest.raises(NotImplementedError, match="quality='high'"):
        _ = stage.forward(batch, SimpleNamespace())


def _server_args(**updates: object) -> SimpleNamespace:
    options: dict[str, object] = {
        "num_gpus": 1,
        "dp_size": 1,
        "nnodes": 1,
        "batching_max_size": 1,
        "enable_torch_compile": False,
        "regional_compile": False,
        "comfyui_mode": False,
        "cache_dit_config": None,
        "model_variant": None,
        "model_subfolder": None,
        "revision": None,
        "component_paths": {},
        "component_weights_paths": {},
        "component_quantizations": {},
        "component_precisions": {},
        "component_direct_gpu_weight_loading": {},
        "transformer_weights_path": None,
        "quantization": None,
        "lora_path": None,
        "minimax_h3_adaln_cache_path": None,
        "minimax_h3_adaln_online": False,
        "explicit_residency_mode": lambda _: None,
        "is_explicit_layerwise_offload_component": lambda _: False,
        "should_cpu_offload_component": lambda _: False,
        "should_start_component_on_cpu": lambda _: False,
        "use_fsdp_inference": False,
        "enable_cfg_parallel": False,
        "direct_gpu_weight_loading": False,
        "enable_breakable_cuda_graph": False,
        "tp_size": None,
        "sp_degree": None,
        "ring_degree": None,
        "ulysses_degree": None,
        "pipeline_config": SimpleNamespace(resolve_transformer_attention_backend=lambda _: None),
        "attention_backend": None,
        "component_attention_backends": None,
        "component_attention_backend_roles": None,
    }
    options.update(updates)
    return SimpleNamespace(**options)


def test_profile_revision_and_option_refusals(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(h3_config.current_platform, "is_cpu", lambda: True)
    options = _server_args()
    normalize_and_validate_options(options)
    assert options.revision == Inventory.load().revisions["MiniMaxAI/MiniMax-H3"]

    assert options.model_variant is None and options.model_subfolder is None
    for selectors in (
        {"model_variant": "fl2va"},
        {"model_subfolder": "FL2VA"},
        {"model_variant": "fl2va", "model_subfolder": "FL2VA"},
        {"model_variant": ""},
        {"model_subfolder": " "},
    ):
        with pytest.raises(ValueError, match="model_path; omit redundant selectors"):
            normalize_and_validate_options(_server_args(**selectors))

    normalize_and_validate_options(_server_args(component_quantizations={"transformer": None}))

    options = _server_args(component_weights_paths={"transformer": "/tmp/override.safetensors"})
    with pytest.raises(NotImplementedError, match="weight overrides"):
        normalize_and_validate_options(options)
    with pytest.raises(NotImplementedError, match="transformer_weights_path"):
        normalize_and_validate_options(
            _server_args(transformer_weights_path="/tmp/override.safetensors")
        )
    with pytest.raises(NotImplementedError, match="quantization"):
        normalize_and_validate_options(_server_args(quantization="int8"))

    with pytest.raises(NotImplementedError, match="requires revision"):
        normalize_and_validate_options(_server_args(revision="main"))
    with pytest.raises(ValueError, match="one active request"):
        normalize_and_validate_options(_server_args(batching_max_size=2))

    options = _server_args(should_start_component_on_cpu=lambda name: name == "transformer")
    with pytest.raises(NotImplementedError, match="component offloading"):
        normalize_and_validate_options(options)

    with pytest.raises(NotImplementedError, match="compilation"):
        normalize_and_validate_options(_server_args(regional_compile=True))
    with pytest.raises(NotImplementedError, match="ComfyUI"):
        normalize_and_validate_options(_server_args(comfyui_mode=True))

    from sglang.multimodal_gen.runtime.layers.attention import selector

    monkeypatch.setattr(selector, "get_global_forced_attn_backend", lambda: None)
    config = h3_config.FuriosaMiniMaxH3PipelineConfig()
    assert (
        config.resolve_transformer_attention_backend(
            _server_args(component_attention_backends="transformer=fa")
        )
        is None
    )
    with pytest.raises(ValueError, match="transformer component attention backend"):
        config.resolve_transformer_attention_backend(
            _server_args(component_attention_backends="transformer=torch_sdpa")
        )
    with pytest.raises(ValueError, match="component=backend"):
        config.resolve_transformer_attention_backend(
            _server_args(component_attention_backends="invalid")
        )


def test_vae_config_without_weights(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from sglang.multimodal_gen.runtime.utils import hf_diffusers_utils

    from furiosa_opt_sglang.diffusion.config import configure_vaes

    loaded_paths: list[str] = []

    def read_config(*, component_path: str) -> dict[str, object]:
        loaded_paths.append(component_path)
        if component_path.endswith("video_vae"):
            return {"component": "video_vae", "source_path": "source"}
        if component_path.endswith("source"):
            return {"use_3d_conv": True, "pixel_norm_type": "simple"}
        return {"component": component_path.rsplit("/", 1)[-1]}

    monkeypatch.setattr(hf_diffusers_utils, "get_diffusers_component_config", read_config)

    class Config:
        def __init__(self) -> None:
            self.updated: dict[str, object] | None = None
            self.initialized = False
            self.arch_config = SimpleNamespace(
                temporal_compression_ratio=4,
                spatial_compression_ratio=16,
                vae_clip_length=17,
                vae_token_drop=3,
            )

        def update_model_arch(self, model_config: dict[str, object]) -> None:
            self.updated = model_config

        def post_init(self) -> None:
            self.initialized = True

    video_config = Config()
    audio_config = Config()
    server_args = SimpleNamespace(
        pipeline_config=SimpleNamespace(
            vae_config=video_config,
            audio_vae_config=audio_config,
        )
    )
    pipeline = SimpleNamespace(
        _resolve_component_path=lambda _args, _module, _load: f"/checkpoint/{_module}"
    )

    processor = configure_vaes(pipeline, server_args)

    assert loaded_paths == [
        "/checkpoint/video_vae",
        "/checkpoint/video_vae/source",
        "/checkpoint/audio_vae",
    ]
    expected_video = {
        "component": "video_vae",
        "source_path": "source",
        "use_3d_conv": True,
        "pixel_norm_type": "simple",
    }
    assert video_config.updated == expected_video and video_config.initialized
    assert audio_config.updated == {"component": "audio_vae"} and audio_config.initialized
    assert processor.use_3d_conv is True
    assert processor.transform.mean == (0.5, 0.5, 0.5)


@pytest.mark.parametrize(
    "shape",
    [(1024, 768, 124, 24), (1344, 768, 121, 24), (1344, 768, 124, 30)],
)
def test_shape_precedes_encoding(
    shape: tuple[int, int, int, int], monkeypatch: pytest.MonkeyPatch
) -> None:
    params = SimpleNamespace(
        task="t2va",
        num_outputs_per_prompt=1,
        quality="lossless",
        enable_cache_dit=False,
        enable_spectrum=False,
        conditions=[],
    )
    plan = SimpleNamespace(
        shape=dict(zip(("width", "height", "frame_count", "fps"), shape, strict=True))
    )
    monkeypatch.setattr(h3_pipeline.resolved_plan, "minimax_h3_plan_from_batch", lambda _: plan)
    stage = object.__new__(h3_pipeline._T2VAProfileStage)
    with pytest.raises(NotImplementedError, match="1344x768, 124 frames at 24 FPS"):
        stage.forward(SimpleNamespace(sampling_params=params), _server_args())
    plan.shape.update(width=1344, height=768, frame_count=124, fps=24)
    batch = SimpleNamespace(sampling_params=params)
    assert stage.forward(batch, _server_args()) is batch


def test_video_postprocessor_config() -> None:
    from furiosa_opt_sglang.diffusion.config import video_processor

    options = SimpleNamespace(
        pipeline_config=SimpleNamespace(
            vae_config=SimpleNamespace(
                arch_config=SimpleNamespace(
                    temporal_compression_ratio=4,
                    spatial_compression_ratio=16,
                    vae_clip_length=17,
                    vae_token_drop=3,
                )
            )
        )
    )
    processor = video_processor(
        options,
        {
            "isolated_last_frame": True,
            "latent_patch_size": 2,
            "crop_mode": "center",
            "pixel_norm_type": "simple",
            "use_3d_conv": True,
        },
    )
    assert processor.isolated_last_frame is True
    assert processor.latent_patch_size == 2
    assert processor.crop_mode == "center"
    assert processor.transform.mean == (0.5, 0.5, 0.5)
    assert processor.use_3d_conv is True
    assert processor.tokens_chunk_size == 5
    assert processor.token_overlap == 2
    assert processor.frame_overlap == 5


def test_placement_precedes_checkpoint_load(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(h3_config.current_platform, "is_cpu", lambda: True)

    def unavailable(*_args: object) -> object:
        raise IndexError("not enough visible chips")

    def checkpoint_must_not_load(*_args: object) -> None:
        pytest.fail("checkpoint loading started before chip placement was validated")

    monkeypatch.setattr(engine, "Placement", SimpleNamespace(visible=unavailable, PE_COUNT=8))
    monkeypatch.setattr(h3_pipeline.MiniMaxH3Pipeline, "__init__", checkpoint_must_not_load)
    with pytest.raises(IndexError, match="not enough visible chips"):
        h3_pipeline.FuriosaMiniMaxH3Pipeline("/unavailable/checkpoint", _server_args())


def test_profile_stage_follows_input_validation(monkeypatch: pytest.MonkeyPatch) -> None:
    from sglang.multimodal_gen.runtime.pipelines_core.stages import base

    monkeypatch.setattr(base, "get_global_server_args", lambda: SimpleNamespace())

    class FollowingStage(h3_pipeline.PipelineStage):
        def forward(self, batch: object, server_args: object) -> object:
            return batch

    owner = object.__new__(h3_pipeline.FuriosaMiniMaxH3Pipeline)
    owner.modules = {}
    owner._stages = []
    owner._stage_name_mapping = {}
    owner._should_add_stage_for_role = lambda *_: True
    validation = h3_pipeline.InputValidationStage()
    following = FollowingStage()
    owner.add_stage(validation, "validation")
    owner.add_stage(following, "following")
    assert owner._stages[0] is validation
    assert isinstance(owner._stages[1], h3_pipeline._T2VAProfileStage)
    assert owner._stages[2] is following
    assert list(owner._stage_name_mapping.values()) == owner._stages
