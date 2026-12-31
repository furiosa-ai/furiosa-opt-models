"""The diffusion options and requests the plugin serves, and its checkpoint postprocessing."""

from __future__ import annotations

import math
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final

from sglang.multimodal_gen.runtime.platforms import current_platform
from sglang.multimodal_gen.runtime.server_args import ServerArgs
from typing_extensions import override

from furiosa_opt_sglang import Refused
from furiosa_opt_sglang.config import Contract, refuse

from . import bindings
from .inputs import COMPONENTS, FPS, FRAMES, HEIGHT, WIDTH

if TYPE_CHECKING:
    from sglang.multimodal_gen.configs.models.base import ModelConfig
    from sglang.multimodal_gen.runtime.pipelines_core.schedule_batch import Req

    from .runner import Pipeline

STORED: Final = "takes only the weights of its pinned checkpoint, which the engine loads"

SERVED: Final = (
    *(
        Contract(option, Contract.one_of(1), "requires one SGLang control worker")
        for option in ("num_gpus", "dp_size", "nnodes")
    ),
    Contract("batching_max_size", Contract.one_of(1), "serves one active request at a time"),
    *(
        Contract.off(option, "runs without SGLang's compilation and Cache-DiT")
        for option in ("enable_torch_compile", "regional_compile")
    ),
    Contract.absent("cache_dit_config", "runs without SGLang's compilation and Cache-DiT"),
    Contract.off("comfyui_mode", "serves no ComfyUI execution"),
    *(
        Contract.absent(option, f"selects its checkpoint through model_path alone; omit {option}")
        for option in ("model_variant", "model_subfolder")
    ),
    Contract(
        "revision",
        Contract.one_of(None, bindings.REVISION),
        f"requires revision={bindings.REVISION}",
    ),
)

# Weights and kernels of SGLang's own modules, which the engine's components replace.
REPLACED: Final = (
    Contract.off("transformer_weights_path", STORED),
    Contract.off("quantization", STORED),
    Contract.off("lora_path", "applies no LoRA to a pipeline"),
    *(Contract.off(option, "computes AdaLN from the checkpoint") for option in bindings.ADALN),
)

UNSHARDED: Final = (
    *(
        Contract.off(option, "runs one unsharded SGLang worker")
        for option in (
            "use_fsdp_inference",
            "enable_cfg_parallel",
            "direct_gpu_weight_loading",
            "enable_breakable_cuda_graph",
        )
    ),
    *(
        Contract(option, Contract.one_of(None, 1), f"requires {option}=1")
        for option in ("tp_size", "sp_degree", "ring_degree", "ulysses_degree")
    ),
)

# The options that name a value for each component.
COMPONENT_OPTIONS: Final = (
    "component_paths",
    "component_weights_paths",
    "component_quantizations",
    "component_precisions",
    "component_direct_gpu_weight_loading",
)

REQUEST: Final = (
    Contract("num_outputs_per_prompt", Contract.one_of(1), "serves one output per prompt"),
    Contract("quality", lambda value: value != "high", "serves no quality='high'"),
    *(
        Contract.off(option, "caches no step by SGLang's Cache-DiT or Spectrum")
        for option in ("enable_cache_dit", "enable_spectrum")
    ),
    Contract.off("conditions", "serves task=t2va, which takes no conditioning media"),
)


def verify(server_args: ServerArgs) -> None:
    """Pin the served revision, and refuse options the engine's pipeline would ignore."""
    if not current_platform.is_cpu():
        raise Refused(
            "SGLANG_DIFFUSION_PLATFORM_OVERRIDE",
            "keeps SGLang's control worker on the host, which requires "
            + "SGLANG_DIFFUSION_PLATFORM_OVERRIDE=cpu",
        )
    refuse(SERVED, server_args)
    server_args.revision = bindings.REVISION
    for option in COMPONENT_OPTIONS:
        for component, value in getattr(server_args, option).items():
            if component in COMPONENTS and value:
                raise Refused(f"{option}.{component}", STORED)
    refuse(REPLACED, server_args)
    for name in COMPONENTS:
        if (
            server_args.explicit_residency_mode(name) not in (None, "resident")
            or server_args.is_explicit_layerwise_offload_component(name)
            or server_args.should_cpu_offload_component(name)
            or server_args.should_start_component_on_cpu(name)
        ):
            raise Refused(f"component_residency.{name}", "keeps every component on the device")
    refuse(UNSHARDED, server_args)
    server_args.pipeline_config.resolve_transformer_attention_backend(server_args)


def admit(batch: Req) -> None:
    """Refuse a request other than text to video in the one shape the engine compiles."""
    params = batch.sampling_params
    if params.task != "t2va":
        raise Refused("task", f"serves only task=t2va; got {params.task!r}")
    refuse(REQUEST, params)
    plan = bindings.plan(batch)
    assert plan is not None, "SGLang plans a request before it runs the pipeline"
    actual = tuple(plan.shape.get(name) for name in ("width", "height", "frame_count", "fps"))
    if actual != (WIDTH, HEIGHT, FRAMES, FPS):
        raise Refused(
            "target",
            f"serves only {WIDTH}x{HEIGHT}, {FRAMES} frames at {FPS} FPS; "
            f"got width, height, frames, FPS={actual}",
        )


class PipelineConfig(bindings.PipelineConfig):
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
        for option, backend in selected.items():
            name = str(getattr(backend, "name", backend)).strip().lower()
            # SGLang's own default for the model resolves to `fa` or `fa2`.
            if backend is not None and name not in ("fa", "fa2"):
                raise Refused(option, f"runs transformer attention in the engine, not by {name!r}")


def configure_vaes(pipeline: Pipeline, server_args: ServerArgs) -> object:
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


def video_processor(server_args: ServerArgs, model_config: Mapping[str, Any]) -> object:
    """Build SGLang's tensor postprocessor from the config without loading VAE weights."""
    arch = server_args.pipeline_config.vae_config.arch_config
    ratio_t = arch.temporal_compression_ratio
    clip_length = arch.vae_clip_length
    token_drop = arch.vae_token_drop
    tokens_chunk_size = math.ceil(clip_length / ratio_t)
    # Complete a token chunk after dropping tokens, then subtract padded clip frames.
    token_overlap = (-token_drop) % tokens_chunk_size
    frame_overlap = max(token_overlap * ratio_t - (-clip_length) % ratio_t, 0)
    return bindings.VAEProcessor(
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
