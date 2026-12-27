from __future__ import annotations

from typing import TYPE_CHECKING, assert_never, cast

import torch
from vllm.v1.kv_cache_interface import FullAttentionSpec
from vllm.v1.sample.logits_processor import build_logitsprocs
from vllm.v1.worker.gpu_input_batch import InputBatch

import furiosa_opt_models as engine
from furiosa_opt_vllm.cache import assigned, block_bytes, budget, fit
from furiosa_opt_vllm.decoder import Decoder
from furiosa_opt_vllm.encoder import Encoder

if TYPE_CHECKING:
    from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheSpec

    from furiosa_opt_vllm.runner import Runner


def describe(runner: Runner) -> dict[str, KVCacheSpec]:
    match runner.model:
        case None:
            raise RuntimeError("load_model must precede cache configuration")
        case Encoder():
            return {}
        case Decoder(model=loaded):
            caches = loaded.spec.limits.cache
        case _:
            assert_never(runner.model)
    config = runner.vllm_config.model_config
    # PyTorch exposes its named dtypes through an untyped module lookup.
    dtype = cast("torch.dtype", getattr(torch, loaded.spec.kv_cache))
    specs: dict[str, KVCacheSpec] = {}
    for cache in caches:
        match cache:
            case engine.decoder.CacheSpec.Paged(
                layers, block_size, page, engine.decoder.Window.Full()
            ):
                spec = FullAttentionSpec(
                    block_size=block_size,
                    num_kv_heads=config.get_num_kv_heads(runner.vllm_config.parallel_config),
                    head_size=config.get_head_size(),
                    dtype=dtype,
                )
            case _:
                raise NotImplementedError("the plugin pages only full-history attention caches")
        if spec.page_size_bytes != page:
            raise ValueError(f"the engine pages {page} bytes a block, vLLM {spec.page_size_bytes}")
        specs |= {f"layers.{index}": spec for index in layers}
    return specs


def available(runner: Runner) -> int:
    match runner.model:
        case None:
            raise RuntimeError("load_model must precede cache configuration")
        case Encoder():
            return 0
        case Decoder(model=loaded, device=device):
            caches = loaded.spec.limits.cache
        case _:
            assert_never(runner.model)
    config = runner.vllm_config.cache_config
    if config.kv_cache_memory_bytes is not None:
        memory = device.available - runner.state.workspace
        if config.kv_cache_memory_bytes > memory:
            raise ValueError("requested KV memory exceeds available memory after workspace")
        memory = config.kv_cache_memory_bytes
    else:
        memory = budget(
            device.available,
            device.capacity,
            config.gpu_memory_utilization,
            runner.state.workspace,
        )
    size = block_bytes(caches)
    return runner.selection.capacity(fit(caches, memory), size) * size


def initialize(runner: Runner, config: KVCacheConfig) -> None:
    model = runner.model
    if model is None:
        raise RuntimeError("load_model must precede cache configuration")
    settings = runner.vllm_config.model_config
    scheduler = runner.vllm_config.scheduler_config
    capacity = settings.max_model_len
    blocks = [group.kv_cache_spec.block_size for group in config.kv_cache_groups]
    batch = InputBatch(
        max_num_reqs=scheduler.max_num_seqs,
        max_model_len=capacity,
        max_num_batched_tokens=scheduler.max_num_batched_tokens,
        device=torch.device("cpu"),
        vocab_size=settings.get_vocab_size(),
        block_sizes=blocks,
        kernel_block_sizes=blocks,
        max_num_blocks_per_req=[(capacity + block - 1) // block for block in blocks],
        logitsprocs=build_logitsprocs(
            runner.vllm_config,
            torch.device("cpu"),
            False,
            False,
            custom_logitsprocs=settings.logits_processors or (),
        ),
        logitsprocs_need_output_token_ids=True,
        is_pooling_model=runner.pooler is not None,
        reasoning_config=runner.vllm_config.reasoning_config,
        num_spec_tokens=runner.vllm_config.num_speculative_tokens,
    )
    match model:
        case Encoder():
            if config.kv_cache_groups:
                raise ValueError("the encoder has no persistent cache")
        case Decoder(model=loaded, device=device):
            expected = describe(runner)
            caches = loaded.spec.limits.cache
            # A request names its blocks cache by cache, as vLLM's block tables list its groups.
            if [set(group.layer_names) for group in config.kv_cache_groups] != [
                {f"layers.{index}" for index in cache.layers} for cache in caches
            ]:
                raise ValueError("vLLM's cache groups differ from the loaded model's")
            if config.num_blocks <= 0:
                raise ValueError("the scheduler must allocate at least one cache block")
            if any(
                assigned(group, name) != expected[name]
                for group in config.kv_cache_groups
                for name in group.layer_names
            ):
                raise ValueError("vLLM's cache spec differs from the loaded model's")
            runner.caches = [
                engine.decoder.Cache(cache, device, config.num_blocks) for cache in caches
            ]
        case _:
            assert_never(model)
    runner.input_batch = batch
    runner.selection.allocate(config.num_blocks, runner.requests)
