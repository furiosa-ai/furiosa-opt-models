"""SGLang Diffusion routing and engine-adapter contracts."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from integrations.conftest import Inventory

from furiosa_opt_sglang.minimax_h3 import config as h3_config
from furiosa_opt_sglang.minimax_h3 import pipeline as h3_pipeline
from furiosa_opt_sglang.minimax_h3.config import normalize_and_validate_options


def test_h3_registration(tmp_path: Path) -> None:
    script = """
import json, os
from pathlib import Path
from types import SimpleNamespace
from sglang.multimodal_gen.registry import get_model_info
from furiosa_opt_sglang.minimax_h3 import FuriosaMiniMaxH3Pipeline, FuriosaMiniMaxH3PipelineConfig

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
    (checkpoint.parent / "model_index.json").write_text(json.dumps({
        "_class_name": "MiniMaxH3ModularPipeline", "_diffusers_version": "0.36.0.dev0",
    }))
    (checkpoint.parent / "transformer").mkdir()
    (checkpoint.parent / "vae").mkdir()
    paths.append(str(checkpoint))
for path in paths:
    info = get_model_info(path, backend="sglang")
    assert info is not None, path
    assert info.pipeline_cls is FuriosaMiniMaxH3Pipeline, path
    assert info.pipeline_config_cls is FuriosaMiniMaxH3PipelineConfig, path
    if Path(path).is_dir():
        for selected in (path, str(Path(path).parent)):
            pipeline = object.__new__(FuriosaMiniMaxH3Pipeline)
            pipeline.model_path = selected
            pipeline.server_args = SimpleNamespace(
                model_variant=None, model_subfolder=None, revision=None
            )
            pipeline._model_index = None
            assert pipeline._load_config()["_minimax_h3"]["partition"] == "fl2va"
            assert pipeline.model_path == path
"""
    environment = os.environ | {
        "SGLANG_EXTERNAL_MODEL_PACKAGE": "furiosa_opt_sglang.minimax_h3",
        "H3_TEST_ROOT": str(tmp_path),
    }
    result = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, env=environment
    )
    assert result.returncode == 0, result.stderr


def test_t2va_task_refusal() -> None:
    from furiosa_opt_sglang.minimax_h3.pipeline import _T2VAProfileStage

    batch = SimpleNamespace(
        sampling_params=SimpleNamespace(
            task="ref2va",
            num_outputs_per_prompt=1,
            quality="lossless",
            enable_teacache=False,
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

    from furiosa_opt_sglang.minimax_h3.config import configure_vaes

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
        enable_teacache=False,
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
    params.enable_teacache = True
    with pytest.raises(NotImplementedError, match="SGLang TeaCache"):
        stage.forward(batch, _server_args())


def test_video_postprocessor_config() -> None:
    from furiosa_opt_sglang.minimax_h3.config import video_processor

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
    import furiosa_opt_engine as engine

    monkeypatch.setattr(h3_config.current_platform, "is_cpu", lambda: True)

    def unavailable(*_args: object) -> object:
        raise IndexError("not enough visible chips")

    def checkpoint_must_not_load(*_args: object) -> None:
        pytest.fail("checkpoint loading started before chip placement was validated")

    monkeypatch.setattr(engine, "Placement", SimpleNamespace(visible=unavailable))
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
