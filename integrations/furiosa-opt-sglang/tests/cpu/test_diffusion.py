"""SGLang Diffusion routing and engine-adapter contracts."""

from __future__ import annotations

import os
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import numpy as np
import pytest
import torch

from furiosa_opt_sglang.minimax_h3 import _EngineModule, validate_options


def test_external_model_package_routes_h3_ids_and_local_checkpoints(tmp_path: Path) -> None:
    script = """
import json, os
from pathlib import Path
from sglang.multimodal_gen.registry import get_model_info
from furiosa_opt_sglang.minimax_h3 import FuriosaMiniMaxH3Pipeline, FuriosaMiniMaxH3PipelineConfig

root = Path(os.environ["H3_TEST_ROOT"])
paths = ["MiniMaxAI/MiniMax-H3", "MiniMax/MiniMax-H3"]
for name in ("models--MiniMaxAI--MiniMax-H3/snapshots/test/FL2VA", "MiniMax-H3/FL2VA"):
    checkpoint = root / name
    checkpoint.mkdir(parents=True)
    (checkpoint / "model_index.json").write_text(json.dumps({"_class_name": "MiniMaxH3Pipeline"}))
    paths.append(str(checkpoint))
for path in paths:
    info = get_model_info(path, backend="sglang")
    assert info is not None, path
    assert info.pipeline_cls is FuriosaMiniMaxH3Pipeline, path
    assert info.pipeline_config_cls is FuriosaMiniMaxH3PipelineConfig, path
"""
    environment = os.environ | {
        "SGLANG_EXTERNAL_MODEL_PACKAGE": "furiosa_opt_sglang.minimax_h3",
        "H3_TEST_ROOT": str(tmp_path),
    }
    result = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, env=environment
    )
    assert result.returncode == 0, result.stderr


class _Prepared:
    def __init__(self, output: object) -> None:
        self.output = output

    def forward(self) -> _Prepared:
        return self

    def to_host(self) -> object:
        return self.output


class _Component:
    def __init__(self, output: object) -> None:
        self.output = output
        self.calls: list[tuple[tuple[object, ...], dict[str, object]]] = []

    def prepare(self, *args: object, **kwargs: object) -> _Prepared:
        self.calls.append((args, kwargs))
        return _Prepared(self.output)


def test_component_adapters_use_the_engine_component_as_the_owner() -> None:
    ids = torch.tensor([1, 2], dtype=torch.int64)
    text_component = _Component(np.zeros((2, 4), dtype=np.uint16))
    text = _EngineModule(text_component, "text_encoder")
    encoded = text.encode_ids(ids)
    assert isinstance(encoded, torch.Tensor) and encoded.dtype == torch.bfloat16
    assert text_component.calls == [((ids,), {})]

    video_component = _Component(np.zeros((1, 3, 2, 2, 2), dtype=np.float32))
    video = _EngineModule(video_component, "video_vae")
    _ = video.decode_base(ids, frame_num=2, process_image=True)
    _ = video.decode_base(ids, on_frames=None)
    assert video_component.calls == [((ids, 2, True), {}), ((ids, None, False), {})]
    with pytest.raises(NotImplementedError, match="does not stream frames"):
        video.decode_base(ids, on_frames=lambda _: None)
    with pytest.raises(NotImplementedError, match="video decoder options"):
        video.decode_base(ids, unsupported=True)

    audio_component = _Component(np.zeros((1, 2, 4), dtype=np.float32))
    audio = _EngineModule(audio_component, "audio_vae", sample_rate=32_000)
    decoded = audio.decode(ids)
    assert isinstance(decoded, torch.Tensor) and decoded.shape == (1, 2, 4)
    assert audio.sample_rate == 32_000
    assert audio_component.calls == [((ids,), {})]
    with pytest.raises(NotImplementedError, match="audio decoder options"):
        audio.forward(ids, unsupported=True)


def test_transformer_adapter_maps_native_kwargs_and_rejects_sglang_attention(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import furiosa_opt_engine.minimax_h3_inputs as inputs

    observed: dict[str, object] = {}

    def prepare(component: object, *args: object, **kwargs: object) -> _Prepared:
        observed.update(kwargs)
        return _Prepared((np.zeros((1,), dtype=np.float32), np.zeros((1,), dtype=np.float32)))

    monkeypatch.setattr(inputs, "prepare_transformer", prepare)
    transformer = _EngineModule(_Component(None), "transformer")
    tags = torch.tensor([1], dtype=torch.int64)
    positions = torch.zeros((1, 1, 3), dtype=torch.float32)
    output = transformer(
        x=torch.zeros((1, 1, 96)),
        audio_x=torch.zeros((1, 1, 32)),
        img_position_ids=positions,
        block_token_tags=tags,
        block_combined_indices=torch.zeros((1,), dtype=torch.int64),
        local_embedding_layout={"unused": True},
    )
    assert isinstance(output, tuple)
    assert observed["token_tags"] is tags
    assert observed["img_position_ids"].dtype == torch.float64
    assert "block_combined_indices" not in observed
    assert "local_embedding_layout" not in observed

    with pytest.raises(NotImplementedError, match="subblock_sparse_query_block_mask"):
        transformer(subblock_sparse_query_block_mask=object())


def _engine_transformer_inputs() -> dict[str, object]:
    return {
        "x": torch.zeros((1, 4, 96), dtype=torch.float32),
        "audio_x": torch.zeros((1, 4, 32), dtype=torch.float32),
        "img_position_ids": torch.zeros((1, 4, 3), dtype=torch.float64),
        "unique_timesteps": torch.tensor([1.0, 2.0], dtype=torch.float32),
        "inverse_indices": torch.tensor([0, 0, 1, 1], dtype=torch.int64),
        "update_mask": torch.ones((1,), dtype=torch.bool),
        "token_tags": torch.tensor([1, 0, 2, 0], dtype=torch.int64),
        "prompt_embeds": torch.zeros((1, 5120), dtype=torch.bfloat16),
        "img_pos_info": {"position_ids": torch.tensor([1], dtype=torch.int64)},
        "audio_pos_info": {"position_ids": torch.tensor([2], dtype=torch.int64)},
        "text_pos_info": {"position_ids": torch.tensor([0], dtype=torch.int64)},
        "img_pos_for_infer_output_info": {"position_ids": torch.tensor([1], dtype=torch.int64)},
        "packed_seq_params": {
            "num_requests": 1,
            "cu_seqlens_q": torch.tensor([0, 3, 4], dtype=torch.int32),
            "max_seqlen_q": 3,
        },
        "refiner_packed_seq_params": {
            "cu_seqlens_q": torch.tensor([0, 1, 1], dtype=torch.int32),
            "max_seqlen_q": 1,
        },
        "video_token_layout": {
            "video_spans": [],
            "latent_grid": (37, 24, 42),
            "prefix_len": 1,
        },
    }


def test_engine_transformer_normalizer_owns_shared_h3_semantics() -> None:
    from furiosa_opt_engine.minimax_h3_inputs import transformer_inputs

    inputs = transformer_inputs(**_engine_transformer_inputs())
    assert inputs["times"] == (1.0, 2.0)
    assert inputs["text_rows"] == [0]
    assert inputs["audio_rows"] == [2]
    assert inputs["video_rows"] == [1]
    assert inputs["selected_video"] == [1]
    assert inputs["video_mask"] == [True]
    assert inputs["audio_mask"] == [True]

    without_request_count = _engine_transformer_inputs()
    packed = cast(dict[str, object], without_request_count["packed_seq_params"])
    packed.pop("num_requests")
    assert transformer_inputs(**without_request_count)["bounds"] == [0, 3, 4]

    invalid = _engine_transformer_inputs()
    invalid["token_tags"] = torch.tensor([1, 0, 0, 0], dtype=torch.int64)
    with pytest.raises(ValueError, match="video/audio tags 0/2"):
        _ = transformer_inputs(**invalid)


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda params: params.update(num_requests=2), "one request per call"),
        (
            lambda params: params.update(cu_seqlens_q=torch.tensor([0, 3], dtype=torch.int32)),
            "packed bounds",
        ),
        (
            lambda params: params.update(cu_seqlens_q=torch.tensor([0, 2, 4], dtype=torch.int32)),
            "packed bounds",
        ),
        (lambda params: params.update(max_seqlen_q=4), "max_seqlen_q"),
    ],
)
def test_engine_transformer_normalizer_checks_packed_request_metadata(
    mutate: Callable[[dict[str, object]], None], message: str
) -> None:
    from furiosa_opt_engine.minimax_h3_inputs import transformer_inputs

    invalid = _engine_transformer_inputs()
    packed = cast(dict[str, object], invalid["packed_seq_params"])
    invalid["packed_seq_params"] = packed
    mutate(packed)
    with pytest.raises(ValueError, match=message):
        transformer_inputs(**invalid)


def test_engine_transformer_normalizer_checks_mask_cardinality_before_override() -> None:
    from furiosa_opt_engine.minimax_h3_inputs import transformer_inputs

    invalid = _engine_transformer_inputs()
    invalid["update_mask"] = torch.ones((2,), dtype=torch.bool)
    invalid["skip_mask_out_condition"] = True
    with pytest.raises(ValueError, match="update mask must cover selected rows"):
        transformer_inputs(**invalid)

    invalid = _engine_transformer_inputs()
    invalid["update_audio_mask"] = torch.ones((2,), dtype=torch.bool)
    with pytest.raises(ValueError, match="update mask must cover selected rows"):
        transformer_inputs(**invalid)


def test_t2va_profile_rejects_other_h3_tasks() -> None:
    from furiosa_opt_sglang.minimax_h3 import _T2VAProfileStage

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
        "model_variant": "FL2VA",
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
    }
    options.update(updates)
    return SimpleNamespace(**options)


def test_profile_pins_revision_and_rejects_engine_weight_offload(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import furiosa_opt_sglang.minimax_h3 as minimax_h3

    monkeypatch.setattr(minimax_h3.current_platform, "is_cpu", lambda: True)
    options = _server_args()
    validate_options(options)
    assert options.revision == "42ed227ee7df40d41602854ae760620d6eb651fe"

    options = _server_args(model_subfolder="fl2va")
    validate_options(options)
    assert options.model_subfolder == "FL2VA"

    options = _server_args(component_weights_paths={"transformer": "/tmp/override.safetensors"})
    with pytest.raises(NotImplementedError, match="weight overrides"):
        validate_options(options)

    with pytest.raises(NotImplementedError, match="requires revision"):
        validate_options(_server_args(revision="main"))
    with pytest.raises(ValueError, match="one active request"):
        validate_options(_server_args(batching_max_size=2))

    options = _server_args(should_start_component_on_cpu=lambda name: name == "transformer")
    with pytest.raises(NotImplementedError, match="component offloading"):
        validate_options(options)

    with pytest.raises(NotImplementedError, match="compilation"):
        validate_options(_server_args(regional_compile=True))
    with pytest.raises(NotImplementedError, match="ComfyUI"):
        validate_options(_server_args(comfyui_mode=True))


def test_pipeline_reads_native_vae_config_without_loading_its_weights(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from sglang.multimodal_gen.runtime.utils import hf_diffusers_utils

    from furiosa_opt_sglang.minimax_h3 import update_vae_configs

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

    config = update_vae_configs(pipeline, server_args)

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
    assert config == expected_video


@pytest.mark.parametrize(
    "shape",
    [(1024, 768, 124, 24), (1344, 768, 121, 24), (1344, 768, 124, 30)],
)
def test_t2va_profile_rejects_unsupported_media_shape_before_encoding(
    shape: tuple[int, int, int, int], monkeypatch: pytest.MonkeyPatch
) -> None:
    import furiosa_opt_sglang.minimax_h3 as minimax_h3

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
    monkeypatch.setattr(minimax_h3.resolved_plan, "minimax_h3_plan_from_batch", lambda _: plan)
    stage = object.__new__(minimax_h3._T2VAProfileStage)
    with pytest.raises(ValueError, match="1344x768, 124 frames at 24 FPS"):
        stage.forward(SimpleNamespace(sampling_params=params), _server_args())
    plan.shape.update(width=1344, height=768, frame_count=124, fps=24)
    batch = SimpleNamespace(sampling_params=params)
    assert stage.forward(batch, _server_args()) is batch


def test_video_postprocessor_preserves_checkpoint_settings() -> None:
    from furiosa_opt_sglang.minimax_h3 import video_processor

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


def test_pipeline_rejects_unavailable_chip_placement_before_loading_checkpoint(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import furiosa_opt_engine as engine
    import furiosa_opt_sglang.minimax_h3 as minimax_h3

    monkeypatch.setattr(minimax_h3.current_platform, "is_cpu", lambda: True)

    def unavailable(*_args: object) -> object:
        raise IndexError("not enough visible chips")

    def checkpoint_must_not_load(*_args: object) -> None:
        pytest.fail("checkpoint loading started before chip placement was validated")

    monkeypatch.setattr(engine, "Placement", SimpleNamespace(visible=unavailable))
    monkeypatch.setattr(minimax_h3.MiniMaxH3Pipeline, "__init__", checkpoint_must_not_load)
    with pytest.raises(IndexError, match="not enough visible chips"):
        minimax_h3.FuriosaMiniMaxH3Pipeline("/unavailable/checkpoint", _server_args())
