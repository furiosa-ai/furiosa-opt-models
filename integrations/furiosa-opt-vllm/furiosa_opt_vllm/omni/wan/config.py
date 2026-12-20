"""Wan native startup options; the Engine owns checkpoint and numerical policy."""

from __future__ import annotations

from typing import cast

import torch
from vllm_omni.diffusion.data import OmniDiffusionConfig
from vllm_omni.diffusion.diffusion_kv.config import DiffusionKVCacheMode
from vllm_omni.diffusion.offloader.config import OffloadStrategy, resolve_offload

from furiosa_opt_engine.diffusion import Model, WanProfile


def validate_config(config: OmniDiffusionConfig, boundary_ratio: float | None) -> None:
    if resolve_offload(config).strategy is not OffloadStrategy.NONE:
        raise NotImplementedError("the Wan engine owns weight placement without offloading")
    if config.cache_backend not in (None, "none"):
        raise NotImplementedError(f"Wan cache backend {config.cache_backend!r} is not implemented")
    # The scheduler lives outside the worker. Changing only the worker's copy cannot
    # narrow the request batches admitted by the stock Wan deploy configuration.
    if config.max_num_seqs != 1:
        raise NotImplementedError("Wan requires --max-num-seqs 1 for serial requests")
    parallel = config.parallel_config
    if parallel.use_hsdp:
        raise NotImplementedError("Wan loads one complete pipeline without HSDP")
    # Omni's worker count excludes the component-specific parallel degrees.
    if parallel.text_encoder_tp_size != 1:
        raise NotImplementedError("Wan requires text_encoder_tp_size=1")
    if parallel.vae_patch_parallel_size != 1 or parallel.vae_parallel_mode != "tile":
        raise NotImplementedError("Wan requires vae_patch_parallel_size=1, vae_parallel_mode=tile")
    if config.step_execution or config.streaming_output:
        raise NotImplementedError("Wan serves complete requests without step execution")
    if config.task_type not in (None, "t2v"):
        raise NotImplementedError("Wan serves text-to-video only")
    if config.boundary_ratio not in (None, boundary_ratio):
        if boundary_ratio is None:
            raise NotImplementedError("Wan 2.1 serves single-transformer text-to-video only")
        raise NotImplementedError(f"Wan 2.2 requires boundary_ratio={boundary_ratio}")
    if any(
        not config.model_loaded.get(name, True) for name in ("text_encoder", "transformer", "vae")
    ):
        raise NotImplementedError("Wan requires its text encoder, transformer and VAE")
    if boundary_ratio is not None and not config.model_loaded.get("transformer_2", True):
        raise NotImplementedError("Wan 2.2 requires transformer_2")
    shift = cast(WanProfile, Model.wan(boundary_ratio).profile).flow_shift
    if config.flow_shift not in (None, shift):
        raise NotImplementedError(f"Wan requires UniPC flow_shift={shift}")
    if config.enable_prompt_embed_cache:
        raise NotImplementedError("Wan does not cache prompt embeddings")
    attention = config.diffusion_attention_config
    if attention.default is not None or attention.per_role:
        raise NotImplementedError("Wan does not support diffusion attention overrides")
    if (
        config.diffusion_kv_cache_dtype not in (None, "auto", "float")
        or config.diffusion_kv_cache_skip_step_indices
        or config.diffusion_kv_cache_skip_layer_indices
    ):
        raise NotImplementedError("Wan does not support diffusion KV cache quantization")
    if config.diffusion_kv_mode is not DiffusionKVCacheMode.DENSE_LEGACY or any(
        config.omni_kv_config.get(key) for key in ("need_recv_cache", "need_send_cache")
    ):
        raise NotImplementedError("Wan does not support paged or transferred KV caches")
    if config.dtype != torch.bfloat16:
        raise NotImplementedError("Wan requires bfloat16 model execution")
