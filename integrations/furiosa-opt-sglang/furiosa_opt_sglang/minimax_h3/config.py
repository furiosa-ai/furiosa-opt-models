"""Configure the supported H3 framework profile and checkpoint postprocessing."""

from __future__ import annotations

import math
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

from sglang.multimodal_gen.configs.pipeline_configs.minimax_h3 import MiniMaxH3PipelineConfig
from sglang.multimodal_gen.runtime.pipelines_core.comfyui_mode import is_comfyui_mode
from sglang.multimodal_gen.runtime.platforms import current_platform
from sglang.multimodal_gen.runtime.server_args import ServerArgs

if TYPE_CHECKING:
    from .pipeline import FuriosaMiniMaxH3Pipeline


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
    if is_comfyui_mode(server_args):
        raise NotImplementedError("Furiosa MiniMax H3 does not support ComfyUI execution")
    variant = (server_args.model_variant or "").strip().lower()
    if variant not in ("", "fl2va"):
        raise NotImplementedError("Furiosa MiniMax H3 supports only model_variant=fl2va")
    server_args.model_variant = variant or None
    configured_subfolder = server_args.model_subfolder
    if configured_subfolder is not None and not configured_subfolder.strip():
        raise ValueError("Furiosa MiniMax H3 model_subfolder must be FL2VA when specified")
    subfolder = configured_subfolder.strip().lower() if configured_subfolder is not None else ""
    if subfolder not in ("", "fl2va"):
        raise NotImplementedError("Furiosa MiniMax H3 supports only the FL2VA model subfolder")
    server_args.model_subfolder = "FL2VA" if subfolder else None
    revision = engine.minimax_h3.Pipeline.revision
    if server_args.revision not in (None, revision):
        raise NotImplementedError(f"Furiosa MiniMax H3 requires revision={revision}")
    server_args.revision = revision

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
    # Complete a token chunk after dropping tokens, then subtract padded clip frames.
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
