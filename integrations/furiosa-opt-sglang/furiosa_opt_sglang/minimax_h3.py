"""SGLang native H3 stages over one engine-owned MiniMax H3 pipeline."""

from __future__ import annotations

import math
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import torch
from sglang.multimodal_gen.configs.pipeline_configs.minimax_h3 import (
    MiniMaxH3PipelineConfig,
)
from sglang.multimodal_gen.configs.sample.minimax_h3 import MiniMaxH3SamplingParams
from sglang.multimodal_gen.registry import register_pipeline
from sglang.multimodal_gen.runtime.pipelines.minimax_h3_pipeline import (
    MiniMaxH3Pipeline,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages import InputValidationStage, PipelineStage
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3 import (
    release_metadata,
    resolved_plan,
)
from sglang.multimodal_gen.runtime.platforms import current_platform
from sglang.multimodal_gen.runtime.server_args import ServerArgs
from torch import nn
from typing_extensions import override

if TYPE_CHECKING:
    import furiosa_opt_engine as engine

_H3_REVISION = "42ed227ee7df40d41602854ae760620d6eb651fe"


class FuriosaMiniMaxH3PipelineConfig(MiniMaxH3PipelineConfig):
    """Keep SGLang attention metadata off the transformer served by the engine."""

    def uses_subblock_attention(self, server_args: ServerArgs) -> bool:
        del server_args
        return False

    def resolve_transformer_attention_backend(self, server_args: ServerArgs) -> None:
        from sglang.multimodal_gen.runtime.layers.attention.selector import (
            get_global_forced_attn_backend,
        )

        selected = get_global_forced_attn_backend() or server_args.attention_backend
        component, component_roles = ServerArgs._split_component_attention_backends(
            server_args.component_attention_backends,
            server_args.component_attention_backend_roles,
        )
        selected_component = component.get("transformer")
        selected_roles = component_roles.get("transformer", {})

        def name(value: object) -> str | None:
            enum_name = getattr(value, "name", None)
            return str(enum_name or value).strip().lower() if value is not None else None

        if name(selected) not in (None, "fa", "fa2"):
            raise ValueError(
                "Furiosa MiniMax H3 runs transformer attention in opt-engine; "
                f"unsupported --attention-backend {selected!r}"
            )
        if name(selected_component) not in (None, "fa", "fa2"):
            raise ValueError(
                "Furiosa MiniMax H3 runs transformer attention in opt-engine; "
                "unsupported transformer component attention backend "
                f"{selected_component!r}"
            )
        incompatible_roles = {
            role: backend
            for role, backend in selected_roles.items()
            if name(backend) not in (None, "fa", "fa2")
        }
        if incompatible_roles:
            raise ValueError(
                "Furiosa MiniMax H3 runs transformer attention in opt-engine; "
                f"unsupported transformer role attention backends {incompatible_roles!r}"
            )
        return None


class _T2VAProfileStage(PipelineStage):
    """Admit only the FL2VA text-only request shape served by this profile."""

    def forward(self, batch: Any, server_args: ServerArgs) -> Any:
        del server_args
        params = batch.sampling_params
        if params.task != "t2va":
            raise NotImplementedError(
                f"Furiosa MiniMax H3 currently serves only task=t2va; got {params.task!r}"
            )
        if params.num_outputs_per_prompt != 1:
            raise ValueError("Furiosa MiniMax H3 supports one output per prompt")
        if params.quality == "high" or params.enable_cache_dit or params.enable_spectrum:
            raise NotImplementedError(
                "Furiosa MiniMax H3 does not support SGLang Cache-DiT or Spectrum"
            )
        if params.conditions:
            raise NotImplementedError(
                "Furiosa MiniMax H3 task=t2va does not accept conditioning media"
            )
        plan = resolved_plan.minimax_h3_plan_from_batch(batch)
        if plan is None:
            raise ValueError("Furiosa MiniMax H3 requires a resolved request plan")
        shape = plan.shape
        actual = tuple(shape.get(name) for name in ("width", "height", "frame_count", "fps"))
        if actual != (1344, 768, 124, 24):
            raise ValueError(
                "Furiosa MiniMax H3 requires 1344x768, 124 frames at 24 FPS; "
                f"got width, height, frames, FPS={actual}"
            )
        return batch


class _EngineModule(nn.Module):
    """Retain one native component and convert its owned results to framework tensors."""

    def __init__(self, component: object) -> None:
        super().__init__()
        self.component = component

    @staticmethod
    def _from_engine_host(host: object) -> object:
        """Convert engine output arrays; uint16 storage contains BF16 bit patterns."""

        def tensor(value: np.ndarray[Any, Any]) -> torch.Tensor:
            result = torch.from_numpy(value)
            return result.view(torch.bfloat16) if value.dtype == np.uint16 else result

        if isinstance(host, tuple):
            return tensor(host[0]), tensor(host[1])
        return tensor(cast(np.ndarray[Any, Any], host))


class _TextEncoderModule(_EngineModule):
    @override
    def forward(self, *args: object, **kwargs: object) -> object:
        if len(args) != 1:
            raise TypeError("text encoder requires one input_ids argument")
        if kwargs:
            raise NotImplementedError("Furiosa H3 text-to-video does not accept media inputs")
        return self._from_engine_host(self.component.prepare(args[0]).forward().to_host())

    def encode_ids(self, input_ids: object, **media: object) -> object:
        return self.forward(input_ids, **media)


class _VideoDecoderModule(_EngineModule):
    def __init__(self, component: object, *, processor: object) -> None:
        super().__init__(component)
        self.processor = processor

    def prepare_decoder_autocast_weights(self, dtype: torch.dtype) -> int:
        """Engine-owned decoder weights require no PyTorch autocast preparation."""
        if dtype not in (torch.float16, torch.bfloat16):
            raise ValueError(
                f"MiniMax H3 decoder autocast weights require fp16 or bf16, got {dtype}"
            )
        return 0

    @override
    def forward(self, *args: object, **kwargs: object) -> object:
        if len(args) != 1:
            raise TypeError("video decoder requires one latents argument")
        if kwargs.pop("on_frames", None) is not None:
            raise NotImplementedError("Furiosa H3 video decoding does not stream frames")
        unsupported = sorted(set(kwargs) - {"frame_num", "process_image"})
        if unsupported:
            raise NotImplementedError(f"Furiosa H3 video decoder options {unsupported}")
        prepared = self.component.prepare(
            args[0], kwargs.get("frame_num"), kwargs.get("process_image", False)
        )
        return self._from_engine_host(prepared.forward().to_host())

    def decode_base(
        self, z: object, frame_num: int | None = None, process_image: bool = False, **kwargs: object
    ) -> object:
        return self.forward(z, frame_num=frame_num, process_image=process_image, **kwargs)


class _AudioDecoderModule(_EngineModule):
    def __init__(self, component: object, *, sample_rate: int) -> None:
        super().__init__(component)
        self.sample_rate = sample_rate

    @override
    def forward(self, *args: object, **kwargs: object) -> object:
        if len(args) != 1:
            raise TypeError("audio decoder requires one latents argument")
        if kwargs:
            raise NotImplementedError(f"Furiosa H3 audio decoder options {sorted(kwargs)}")
        return self._from_engine_host(self.component.prepare(args[0]).forward().to_host())

    def decode(self, z: object) -> object:
        return self.forward(z)


class _TransformerModule(_EngineModule):
    def __init__(self, component: object) -> None:
        super().__init__(component)
        self._resolved_attention_backend = None

    @override
    def forward(self, *args: object, **kwargs: object) -> object:
        if args:
            raise TypeError("transformer requires keyword arguments")
        return self._transformer(**kwargs)

    def prepare_adaln_plans(self, step_timesteps: list[torch.Tensor]) -> None:
        """The engine computes AdaLN; this adapter supplies no SGLang cache slots."""
        del step_timesteps
        return None

    def _transformer(self, **kwargs: object) -> tuple[torch.Tensor, torch.Tensor]:
        from furiosa_opt_engine.minimax_h3_inputs import prepare_transformer

        for name in ("subblock_sparse_query_block_mask", "adaln_cache_slot"):
            if kwargs.get(name) is not None:
                raise NotImplementedError(f"Furiosa H3 does not accept SGLang {name}")
        # SGLang keeps this row-local attention hint instead of the full model token_tags.
        if "token_tags" not in kwargs and "block_token_tags" in kwargs:
            kwargs["token_tags"] = kwargs.pop("block_token_tags")
        else:
            kwargs.pop("block_token_tags", None)
        # Native SGLang supplies FP32 positions; widening supplies the engine's FP64 operand
        # without recovering precision lost by the upstream cast.
        positions = kwargs.get("img_position_ids")
        if isinstance(positions, torch.Tensor) and positions.dtype == torch.float32:
            kwargs["img_position_ids"] = positions.to(torch.float64)
        # These are SGLang-only attention/embedding schedules. On this single CPU control worker,
        # opt-engine rebuilds its own packed layout, tags, times, and positional inputs.
        kwargs.pop("block_combined_indices", None)
        kwargs.pop("local_embedding_layout", None)
        supported = {
            "x",
            "audio_x",
            "img_position_ids",
            "unique_timesteps",
            "inverse_indices",
            "update_mask",
            "token_tags",
            "prompt_embeds",
            "img_pos_info",
            "audio_pos_info",
            "text_pos_info",
            "img_pos_for_infer_output_info",
            "packed_seq_params",
            "refiner_packed_seq_params",
            "update_audio_mask",
            "skip_mask_out_condition",
            "video_token_layout",
            "rope_table",
        }
        unsupported = sorted(
            name for name, value in kwargs.items() if name not in supported and value is not None
        )
        if unsupported:
            raise NotImplementedError(
                f"Furiosa MiniMax H3 does not accept SGLang transformer options {unsupported}"
            )
        call = {name: value for name, value in kwargs.items() if name in supported}
        prepared = prepare_transformer(
            cast("engine.minimax_h3.Transformer", self.component), **call
        )
        return cast(
            tuple[torch.Tensor, torch.Tensor], self._from_engine_host(prepared.forward().to_host())
        )

    def _resolve_attention_backend_once(self) -> None:
        """Tell native H3 metadata builders the engine owns all attention work."""
        self._resolved_attention_backend = None


class FuriosaMiniMaxH3Pipeline(MiniMaxH3Pipeline):
    """Native SGLang request stages with compute and device lifetime in opt-engine."""

    pipeline_name = "MiniMaxH3Pipeline"
    pipeline_config_cls = FuriosaMiniMaxH3PipelineConfig
    _model_index: dict[str, Any] | None = None
    _engine_pipeline: engine.minimax_h3.Pipeline | None = None

    def __init__(self, model_path: str, server_args: ServerArgs) -> None:
        import furiosa_opt_engine as engine

        self._model_index = None
        self._engine_pipeline = None
        normalize_and_validate_options(server_args)
        self._placement = engine.Placement.visible(
            range(engine.minimax_h3.Pipeline.chips), range(8)
        )
        super().__init__(model_path, server_args)

    @override
    def _load_config(self) -> dict[str, Any]:
        if self._model_index is None:
            from sglang.multimodal_gen.runtime.utils.hf_diffusers_utils import (
                maybe_download_model,
                verify_model_config_and_directory,
            )

            subfolder = self.server_args.model_subfolder
            if self.server_args.model_variant is not None:
                subfolder = self.model_subfolder_for_variant(self.server_args.model_variant)
                self.server_args.model_subfolder = subfolder
            if subfolder is None and not (Path(self.model_path) / "model_index.json").is_file():
                subfolder = self.default_model_subfolder
            # H3's video VAE weights live under source_path. The engine validates that
            # weight tree; SGLang's flat component-weight glob is not this profile's layout.
            model_root = maybe_download_model(
                self.model_path,
                allow_patterns=[f"{subfolder}/**"] if subfolder else None,
                revision=self.server_args.revision,
                force_diffusers_model=False,
            )
            self.model_path = str(Path(model_root) / subfolder) if subfolder else model_root
            model_index = verify_model_config_and_directory(self.model_path)
            self.release_metadata = release_metadata.MiniMaxH3ReleaseMetadata.from_model_index(
                model_index
            )
            self._model_index = model_index.copy()
        return self._model_index.copy()

    @override
    def load_modules(
        self, server_args: ServerArgs, loaded_modules: dict[str, nn.Module] | None = None
    ) -> dict[str, Any]:
        import furiosa_opt_engine as engine

        self._load_config()
        metadata = self.release_metadata
        if metadata.partition != "fl2va":
            raise ValueError(
                "Furiosa MiniMax H3 loads only the FL2VA partition; "
                f"checkpoint declares {metadata.partition!r}"
            )
        processor = configure_vaes(self, server_args)
        if (
            server_args.pipeline_config.output_audio_sample_rate != 32_000
            or server_args.pipeline_config.output_audio_channels != 2
            or server_args.pipeline_config.audio_vae_config.arch_config.sample_rate != 32_000
        ):
            raise ValueError("Furiosa MiniMax H3 requires stereo audio at 32 kHz")
        profile = engine.minimax_h3.Pipeline
        owner = profile.load(engine.Checkpoint(self.model_path), engine.Device(self._placement))
        if not isinstance(owner, profile):
            raise TypeError(f"engine loaded {type(owner).__name__}, expected MiniMax H3 pipeline")
        self._engine_pipeline = owner

        modules = dict(loaded_modules or {})
        modules.update(
            {
                "text_encoder": _TextEncoderModule(owner.text_encoder),
                "transformer": _TransformerModule(owner.transformer),
                "video_vae": _VideoDecoderModule(
                    owner.video_vae,
                    processor=processor,
                ),
                "audio_vae": _AudioDecoderModule(
                    owner.audio_vae,
                    sample_rate=32_000,
                ),
            }
        )
        # The native loader still loads the small tokenizer and processor modules; the four
        # compute modules above are already owned by the engine and are never weight-loaded twice.
        return super().load_modules(server_args, modules)

    @override
    def add_stage(
        self, stage: PipelineStage, stage_name: str | None = None
    ) -> FuriosaMiniMaxH3Pipeline:
        super().add_stage(stage, stage_name)
        if isinstance(stage, InputValidationStage):
            super().add_stage(_T2VAProfileStage())
        return self


def normalize_and_validate_options(server_args: ServerArgs) -> None:
    """Normalize H3 startup options, pin their revision, and reject unsupported execution."""
    import furiosa_opt_engine as engine

    engine_components = frozenset(engine.minimax_h3.Pipeline.names)
    if not current_platform.is_cpu():
        raise ValueError("Furiosa MiniMax H3 requires one SGLang CPU control worker")
    if server_args.num_gpus != 1 or server_args.dp_size != 1 or server_args.nnodes != 1:
        raise ValueError("Furiosa MiniMax H3 requires one SGLang control worker")
    if server_args.batching_max_size != 1:
        raise ValueError("Furiosa MiniMax H3 supports one active request")
    if (
        server_args.enable_torch_compile
        or server_args.regional_compile
        or server_args.cache_dit_config is not None
    ):
        raise NotImplementedError(
            "Furiosa MiniMax H3 does not support SGLang compilation or Cache-DiT"
        )
    if server_args.comfyui_mode:
        raise NotImplementedError("Furiosa MiniMax H3 does not support ComfyUI execution")
    variant = (server_args.model_variant or "").strip().lower()
    if variant not in ("", "fl2va"):
        raise NotImplementedError("Furiosa MiniMax H3 supports only model_variant=fl2va")
    server_args.model_variant = variant or None
    subfolder = (server_args.model_subfolder or "").strip().lower()
    if subfolder not in ("", "fl2va"):
        raise NotImplementedError("Furiosa MiniMax H3 supports only the FL2VA model subfolder")
    server_args.model_subfolder = "FL2VA" if subfolder else None
    if server_args.revision not in (None, _H3_REVISION):
        raise NotImplementedError(f"Furiosa MiniMax H3 requires revision={_H3_REVISION}")
    server_args.revision = _H3_REVISION

    overridden = [
        f"{option}.{component}"
        for option in (
            "component_paths",
            "component_weights_paths",
            "component_quantizations",
            "component_precisions",
        )
        for component, value in getattr(server_args, option).items()
        if component in engine_components and value is not None and value != ""
    ]
    overridden.extend(
        f"component_direct_gpu_weight_loading.{component}"
        for component, enabled in server_args.component_direct_gpu_weight_loading.items()
        if component in engine_components and enabled
    )
    for option in ("transformer_weights_path", "quantization"):
        if getattr(server_args, option):
            overridden.append(option)
    if overridden:
        raise NotImplementedError(
            "Furiosa MiniMax H3 loads its pinned FL2VA weights through opt-engine; "
            f"unsupported SGLang weight overrides: {', '.join(sorted(overridden))}"
        )
    if server_args.lora_path:
        raise NotImplementedError("Furiosa MiniMax H3 does not support LoRA")
    if server_args.minimax_h3_adaln_cache_path or server_args.minimax_h3_adaln_online:
        raise NotImplementedError("Furiosa MiniMax H3 uses the engine's built-in AdaLN weights")
    if any(
        server_args.explicit_residency_mode(name) not in (None, "resident")
        or server_args.is_explicit_layerwise_offload_component(name)
        or server_args.should_cpu_offload_component(name)
        or server_args.should_start_component_on_cpu(name)
        for name in engine_components
    ):
        raise NotImplementedError("Furiosa MiniMax H3 does not support SGLang component offloading")
    if (
        server_args.use_fsdp_inference
        or server_args.enable_cfg_parallel
        or server_args.direct_gpu_weight_loading
        or server_args.enable_breakable_cuda_graph
    ):
        raise NotImplementedError("Furiosa MiniMax H3 supports one unsharded SGLang worker")
    for name in ("tp_size", "sp_degree", "ring_degree", "ulysses_degree"):
        degree = getattr(server_args, name)
        if degree not in (None, 1):
            raise NotImplementedError(f"Furiosa MiniMax H3 does not support SGLang {name}={degree}")
    _ = server_args.pipeline_config.resolve_transformer_attention_backend(server_args)


def video_processor(server_args: ServerArgs, model_config: Mapping[str, Any]) -> object:
    """Build SGLang's tensor postprocessor from H3 config without loading VAE weights."""
    from sglang.multimodal_gen.runtime.models.vaes.minimax_h3_video_vae.processor import (
        VAEProcessor,
    )

    arch = server_args.pipeline_config.vae_config.arch_config
    ratio_t = arch.temporal_compression_ratio
    clip_length = arch.vae_clip_length
    token_drop = arch.vae_token_drop
    tokens_chunk_size = math.ceil(clip_length / ratio_t)
    token_overlap = (-token_drop) % tokens_chunk_size
    frame_overlap = max(token_overlap * ratio_t - (-clip_length) % ratio_t, 0)
    return VAEProcessor(
        vae_ratio=arch.spatial_compression_ratio,
        vae_ratio_t=ratio_t,
        clip_length=clip_length,
        frame_overlap=frame_overlap,
        token_overlap=token_overlap,
        tokens_chunk_size=tokens_chunk_size,
        isolated_last_frame=model_config.get("isolated_last_frame", False),
        latent_patch_size=model_config.get("latent_patch_size", 1),
        crop_mode=model_config.get("crop_mode", "top_left"),
        pixel_norm_type=model_config.get("pixel_norm_type", "imagenet"),
        use_3d_conv=model_config.get("use_3d_conv", False),
    )


def configure_vaes(pipeline: FuriosaMiniMaxH3Pipeline, server_args: ServerArgs) -> object:
    """Configure native VAE metadata and return its video postprocessor without loading weights."""
    from sglang.multimodal_gen.runtime.utils.hf_diffusers_utils import (
        get_diffusers_component_config,
    )

    video_config: dict[str, Any] = {}
    for module_name, config_name in (
        ("video_vae", "vae_config"),
        ("audio_vae", "audio_vae_config"),
    ):
        component_path = pipeline._resolve_component_path(server_args, module_name, module_name)
        model_config = get_diffusers_component_config(component_path=component_path)
        if module_name == "video_vae" and model_config.get("source_path"):
            source_path = str(Path(component_path) / model_config["source_path"])
            source_config = get_diffusers_component_config(component_path=source_path)
            model_config = source_config | model_config
        component_config = getattr(server_args.pipeline_config, config_name)
        component_config.update_model_arch(model_config)
        component_config.post_init()
        if module_name == "video_vae":
            video_config = model_config
    return video_processor(server_args, video_config)


def _is_minimax_h3(model_path: str) -> bool:
    normalized = model_path.lower().replace("-", "").replace("_", "")
    return "minimaxh3" in normalized and "vdn" not in normalized


def register() -> None:
    """Register the model ID in the SGLang native Diffusion registry."""
    register_pipeline(
        FuriosaMiniMaxH3Pipeline,
        sampling_param_cls=MiniMaxH3SamplingParams,
        pipeline_config_cls=FuriosaMiniMaxH3PipelineConfig,
        hf_model_paths=["MiniMaxAI/MiniMax-H3", "MiniMax/MiniMax-H3"],
        model_detectors=[_is_minimax_h3],
        overwrite=True,
    )


# SGLang imports external pipeline packages for their registration side effect.
register()
