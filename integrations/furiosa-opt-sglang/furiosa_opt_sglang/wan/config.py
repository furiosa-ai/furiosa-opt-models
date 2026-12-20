"""Keep SGLang's Wan controls within the engine's execution profile."""

from __future__ import annotations

from dataclasses import dataclass

from sglang.multimodal_gen.configs.pipeline_configs.model_deployment_config import (
    ModelDeploymentConfig,
)
from sglang.multimodal_gen.configs.pipeline_configs.wan import WanT2V480PConfig
from sglang.multimodal_gen.runtime.disaggregation.roles import RoleType
from sglang.multimodal_gen.runtime.pipelines_core.comfyui_mode import is_comfyui_mode
from sglang.multimodal_gen.runtime.platforms import current_platform
from sglang.multimodal_gen.runtime.server_args import ServerArgs


@dataclass
class FuriosaWanPipelineConfig(WanT2V480PConfig):
    """Native SGLang T2V metadata with the solver owned by opt-engine."""

    flow_shift: float | None = None

    def get_model_deployment_config(self) -> ModelDeploymentConfig:
        return ModelDeploymentConfig(auto_enable_cfg_parallel=False, supports_cfg_parallel=False)

    def resolve_transformer_attention_backend(self, server_args: ServerArgs) -> None:
        from sglang.multimodal_gen.runtime.layers.attention.selector import (
            get_global_forced_attn_backend,
        )

        component, roles = ServerArgs._split_component_attention_backends(
            server_args.component_attention_backends,
            server_args.component_attention_backend_roles,
        )
        backends = [
            get_global_forced_attn_backend() or server_args.attention_backend,
            component.get("transformer"),
            *roles.get("transformer", {}).values(),
        ]
        for backend in backends:
            name = str(getattr(backend, "name", backend)).lower() if backend is not None else None
            if name not in (None, "fa", "fa2"):
                raise NotImplementedError("Wan attention runs in opt-engine without overrides")
        return None


def validate_options(server_args: ServerArgs) -> None:
    """Refuse framework execution choices before the pipeline loads a checkpoint."""
    if not current_platform.is_cpu():
        raise ValueError("Furiosa Wan requires one SGLang CPU control worker")
    if server_args.num_gpus != 1 or server_args.dp_size != 1 or server_args.nnodes != 1:
        raise ValueError("Furiosa Wan requires one SGLang control worker")
    if server_args.batching_max_size != 1:
        raise ValueError("Furiosa Wan supports one active request")
    if server_args.disagg_role != RoleType.MONOLITHIC:
        raise NotImplementedError("Furiosa Wan requires a complete pipeline in one worker")
    if (
        server_args.enable_torch_compile
        or server_args.regional_compile
        or server_args.cache_dit_config is not None
        or is_comfyui_mode(server_args)
    ):
        raise NotImplementedError("Furiosa Wan does not support compilation, Cache-DiT or ComfyUI")
    if (
        server_args.use_fsdp_inference
        or server_args.enable_cfg_parallel
        or server_args.direct_gpu_weight_loading
        or server_args.enable_breakable_cuda_graph
    ):
        raise NotImplementedError("Furiosa Wan supports one unsharded SGLang worker")
    for name in ("tp_size", "sp_degree", "ring_degree", "ulysses_degree"):
        if getattr(server_args, name) not in (None, 1):
            raise NotImplementedError(f"Furiosa Wan does not support SGLang {name}")
    if server_args.model_variant:
        raise NotImplementedError(
            "Furiosa Wan loads the checkpoint precision without weight variants"
        )
    if any(
        not server_args.model_loaded.get(name, True)
        for name in ("text_encoder", "transformer", "vae")
    ):
        raise NotImplementedError("Furiosa Wan requires all compute components")
    if server_args.lora_path or server_args.quantization or server_args.transformer_weights_path:
        raise NotImplementedError("Furiosa Wan loads checkpoint weights without LoRA or overrides")
    components = ("text_encoder", "transformer", "transformer_2", "vae")
    if any(
        value is not None and value != ""
        for name in (
            "component_paths",
            "component_weights_paths",
            "component_quantizations",
            "component_precisions",
        )
        for component, value in getattr(server_args, name).items()
        if component in components
    ) or any(server_args.component_direct_gpu_weight_loading.get(name) for name in components):
        raise NotImplementedError("Furiosa Wan loads all compute components through opt-engine")
    if any(
        server_args.explicit_residency_mode(name) not in (None, "resident")
        or server_args.is_explicit_layerwise_offload_component(name)
        or server_args.should_cpu_offload_component(name)
        or server_args.should_start_component_on_cpu(name)
        for name in components
    ):
        raise NotImplementedError("Furiosa Wan weight placement is owned by opt-engine")
    if server_args.pipeline_config.precision != "bf16":
        raise NotImplementedError("Furiosa Wan requires bfloat16 execution")
    if server_args.pipeline_config.vae_tiling or server_args.pipeline_config.vae_sp:
        raise NotImplementedError("Furiosa Wan uses its compiled causal VAE decoder")
    _ = server_args.pipeline_config.resolve_transformer_attention_backend(server_args)
