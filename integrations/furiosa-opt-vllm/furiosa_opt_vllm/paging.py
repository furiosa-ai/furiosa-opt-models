from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, assert_never, cast

import torch
from vllm.v1.core.kv_cache_utils import get_kv_cache_groups
from vllm.v1.kv_cache_interface import FullAttentionSpec, SlidingWindowSpec
from vllm.v1.sample.logits_processor import build_logitsprocs
from vllm.v1.worker.gpu_input_batch import InputBatch

import furiosa_opt_engine as engine
from furiosa_opt_vllm.cache import assigned
from furiosa_opt_vllm.decoder import Decoder
from furiosa_opt_vllm.encoder import Encoder

if TYPE_CHECKING:
    from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheSpec

    from furiosa_opt_vllm.runner import Runner


def physical_spec(spec: KVCacheSpec) -> KVCacheSpec:
    """Native storage keeps true page bytes; vLLM's extra page bytes are allocation padding."""
    if isinstance(spec, (FullAttentionSpec, SlidingWindowSpec)):
        return replace(spec, page_size_padded=None)
    return spec


def describe(runner: Runner) -> dict[str, KVCacheSpec]:
    match runner.model:
        case None:
            raise RuntimeError("load_model must precede cache configuration")
        case Encoder():
            return {}
        case Decoder(model=loaded):
            cache = loaded.cache
        case _:
            assert_never(runner.model)
    config = runner.vllm_config.model_config
    text = getattr(config.hf_config, "text_config", config.hf_config)
    # PyTorch exposes its named dtypes through an untyped module lookup.
    dtype = cast("torch.dtype", getattr(torch, loaded.kv_cache))
    allocation_page_bytes = max((pool.bytes for pool in cache.pools), default=0)
    specs: dict[str, KVCacheSpec] = {}
    for group in cache.groups:
        pool = cache.pools[group.pool]
        if not isinstance(group.kind, engine.decoder.Kind.Paged):
            raise NotImplementedError("the plugin pages attention cache groups")
        window = group.window
        full = window is None
        heads = getattr(text, "num_global_key_value_heads", None) if full else None
        # vLLM's model-wide head size is the largest heterogeneous layer's; sliding
        # Gemma layers keep the text config's smaller head dimension.
        head_size = (
            getattr(text, "global_head_dim", None) if full else getattr(text, "head_dim", None)
        )
        heads = heads or config.get_num_kv_heads(runner.vllm_config.parallel_config)
        head_size = head_size or config.get_head_size()
        arguments = dict(
            block_size=pool.block,
            num_kv_heads=heads,
            head_size=head_size,
            dtype=dtype,
            page_size_padded=allocation_page_bytes if pool.bytes < allocation_page_bytes else None,
        )
        spec = (
            FullAttentionSpec(**arguments)
            if window is None
            else SlidingWindowSpec(**arguments, sliding_window=window)
        )
        if physical_spec(spec).page_size_bytes != pool.bytes:
            raise ValueError(
                f"the engine pages {pool.bytes} bytes a block, vLLM {spec.page_size_bytes}"
            )
        specs |= {f"layers.{index}": spec for index in group.layers}
    # vLLM groups repeated layer patterns in model order, independent of storage-group order.
    return dict(sorted(specs.items(), key=lambda item: int(item[0].rsplit(".", 1)[1])))


def available(runner: Runner) -> int:
    model = runner.model
    if model is None:
        raise RuntimeError("load_model must precede cache configuration")
    spec = describe(runner)
    if not spec:
        return 0
    config = runner.vllm_config.cache_config
    block_bytes = sum(layer.page_size_bytes for layer in spec.values())
    device = model.device
    memory = device.available - runner.state.workspace
    if config.kv_cache_memory_bytes is not None:
        if config.kv_cache_memory_bytes > memory:
            raise ValueError("requested KV memory exceeds available memory after workspace")
        memory = config.kv_cache_memory_bytes
    else:
        memory -= int(device.capacity * (1 - config.gpu_memory_utilization))
    # A cache layer addresses its pages by I32 byte offsets.
    max_blocks = min((2**31) // layer.page_size_bytes for layer in spec.values())
    match model:
        case Decoder():
            blocks = min(max(0, memory) // block_bytes, max_blocks)
            groups = get_kv_cache_groups(runner.vllm_config, spec)
            # vLLM divides this budget by its shared pool's largest group, while
            # the native cache allocates every layer for each global block ID.
            scheduler_block_bytes = max(
                sum(assigned(group, name).page_size_bytes for name in group.layer_names)
                for group in groups
            )
            return runner.selection.capacity(blocks) * scheduler_block_bytes
        case Encoder():
            return max(0, min(memory, max_blocks * block_bytes))
        case _:
            assert_never(model)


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
            # A request names its blocks group by group, as vLLM's block tables list them.
            if [set(group.layer_names) for group in config.kv_cache_groups] != [
                {f"layers.{index}" for index in group.layers} for group in loaded.cache.groups
            ]:
                raise ValueError("vLLM's cache groups differ from the loaded model's")
            if config.num_blocks <= 0:
                raise ValueError("the scheduler must allocate at least one cache block")
            if any(
                physical_spec(assigned(group, name)) != physical_spec(expected[name])
                for group in config.kv_cache_groups
                for name in group.layer_names
            ):
                raise ValueError("vLLM's cache spec differs from the loaded model's")
            runner.cache = engine.decoder.Cache(loaded.cache, device, config.num_blocks)
        case _:
            assert_never(model)
    runner.input_batch = batch
    runner.selection.allocate(config.num_blocks, runner.requests)
