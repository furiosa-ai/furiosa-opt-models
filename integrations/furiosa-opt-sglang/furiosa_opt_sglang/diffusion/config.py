"""The H3 options and requests the pipeline serves, and its checkpoint postprocessing."""

from __future__ import annotations

import math
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

from sglang.multimodal_gen.configs.pipeline_configs.minimax_h3 import MiniMaxH3PipelineConfig
from sglang.multimodal_gen.runtime.pipelines_core.comfyui_mode import is_comfyui_mode
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3 import (
    resolved_plan,
)
from sglang.multimodal_gen.runtime.platforms import current_platform
from sglang.multimodal_gen.runtime.server_args import ServerArgs
from typing_extensions import override

from .inputs import COMPONENTS, FPS, FRAMES, HEIGHT, REVISION, WIDTH

if TYPE_CHECKING:
    from sglang.multimodal_gen.configs.models.base import ModelConfig
    from sglang.multimodal_gen.runtime.pipelines_core.schedule_batch import Req

    from .runner import FuriosaMiniMaxH3Pipeline


class FuriosaMiniMaxH3PipelineConfig(MiniMaxH3PipelineConfig):
    """SGLang's profile without an attention backend, as the engine runs the transformer's."""

    @override
    def resolve_transformer_attention_backend(self, server_args: ServerArgs) -> None:
        from sglang.multimodal_gen.runtime.layers.attention.selector import (
            get_global_forced_attn_backend,
        )

        components, roles = ServerArgs._split_component_attention_backends(
            server_args.component_attention_backends,
            server_args.component_attention_backend_roles,
        )
        selected = {
            "--attention-backend": get_global_forced_attn_backend()
            or server_args.attention_backend,
            "transformer": components.get("transformer"),
        } | {
            f"transformer.{role}": backend for role, backend in roles.get("transformer", {}).items()
        }
        # SGLang's own default for the model resolves to one of these.
        unserved = {
            option: backend
            for option, backend in selected.items()
            if backend is not None
            and str(getattr(backend, "name", backend)).strip().lower() not in ("fa", "fa2")
        }
        if unserved:
            raise ValueError(
                "Furiosa MiniMax H3 runs transformer attention in the engine; "
                f"unsupported attention backends {unserved}"
            )


def normalize_and_validate_options(server_args: ServerArgs) -> None:
    """Pin the served revision, and refuse options the engine's pipeline would ignore."""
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
    selectors = [
        name
        for name in ("model_variant", "model_subfolder")
        if getattr(server_args, name) is not None
    ]
    if selectors:
        raise ValueError(
            "Furiosa MiniMax H3 selects its fixed FL2VA profile through model_path; "
            f"omit redundant selectors: {', '.join(selectors)}"
        )
    if server_args.revision not in (None, REVISION):
        raise NotImplementedError(f"Furiosa MiniMax H3 requires revision={REVISION}")
    server_args.revision = REVISION

    overridden = [
        f"{option}.{component}"
        for option in (
            "component_paths",
            "component_weights_paths",
            "component_quantizations",
            "component_precisions",
            "component_direct_gpu_weight_loading",
        )
        for component, value in getattr(server_args, option).items()
        if component in COMPONENTS and value
    ] + [
        option
        for option in ("transformer_weights_path", "quantization")
        if getattr(server_args, option)
    ]
    if overridden:
        raise NotImplementedError(
            "Furiosa MiniMax H3 loads its pinned FL2VA weights through the engine; "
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
        for name in COMPONENTS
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
        if (degree := getattr(server_args, name)) not in (None, 1):
            raise NotImplementedError(f"Furiosa MiniMax H3 does not support SGLang {name}={degree}")
    server_args.pipeline_config.resolve_transformer_attention_backend(server_args)


def admit(batch: Req) -> None:
    """Refuse a request other than text to video in the one shape the engine compiles."""
    params = batch.sampling_params
    if params.task != "t2va":
        raise NotImplementedError(
            f"Furiosa MiniMax H3 currently serves only task=t2va; got {params.task!r}"
        )
    if params.num_outputs_per_prompt != 1:
        raise ValueError("Furiosa MiniMax H3 supports one output per prompt")
    if params.quality == "high":
        raise NotImplementedError("Furiosa MiniMax H3 does not support quality='high'")
    if params.enable_cache_dit or params.enable_spectrum:
        raise NotImplementedError(
            "Furiosa MiniMax H3 does not support SGLang Cache-DiT or Spectrum"
        )
    if params.conditions:
        raise NotImplementedError("Furiosa MiniMax H3 task=t2va does not accept conditioning media")
    plan = resolved_plan.minimax_h3_plan_from_batch(batch)
    if plan is None:
        raise ValueError("Furiosa MiniMax H3 requires a resolved request plan")
    actual = tuple(plan.shape.get(name) for name in ("width", "height", "frame_count", "fps"))
    if actual != (WIDTH, HEIGHT, FRAMES, FPS):
        raise NotImplementedError(
            f"Furiosa MiniMax H3 requires {WIDTH}x{HEIGHT}, {FRAMES} frames at {FPS} FPS; "
            f"got width, height, frames, FPS={actual}"
        )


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

    def configured(component: str, config: ModelConfig) -> dict[str, Any]:
        path = pipeline._resolve_component_path(server_args, component, component)
        model = get_diffusers_component_config(component_path=path)
        if component == "video_vae" and (source := model.get("source_path")):
            # The component's own values override those of the checkpoint it wraps.
            model = get_diffusers_component_config(component_path=str(Path(path) / source)) | model
        config.update_model_arch(model)
        config.post_init()
        return model

    video = configured("video_vae", server_args.pipeline_config.vae_config)
    _ = configured("audio_vae", server_args.pipeline_config.audio_vae_config)
    return video_processor(server_args, video)
