"""Model cache windows and group identities survive frontend paging translation."""

from types import SimpleNamespace

import pytest
import torch
from vllm.v1.kv_cache_interface import (
    ChunkedLocalAttentionSpec,
    FullAttentionSpec,
    KVCacheGroupSpec,
    SlidingWindowSpec,
)

import furiosa_opt_models as engine
from furiosa_opt_vllm.decoder.cache import describe, group_indices


@pytest.mark.parametrize(
    ("window", "kind", "field"),
    [
        (engine.decoder.cache.Window.Full(), FullAttentionSpec, None),
        (engine.decoder.cache.Window.Sliding(7), SlidingWindowSpec, "sliding_window"),
        (engine.decoder.cache.Window.Chunked(7), ChunkedLocalAttentionSpec, "attention_chunk_size"),
    ],
)
def test_describes_native_cache_window(window, kind, field) -> None:
    cache = engine.decoder.cache.Spec.Paged([3, 1], 2, 16, window)
    decoder = SimpleNamespace(
        model=SimpleNamespace(spec=SimpleNamespace(kv_cache="bfloat16", cache=[cache]))
    )
    config = SimpleNamespace(
        model_config=SimpleNamespace(get_num_kv_heads=lambda _parallel: 1, get_head_size=lambda: 2),
        parallel_config=object(),
    )
    described = describe(config, decoder)
    assert set(described) == {"layers.3", "layers.1"}
    assert all(isinstance(spec, kind) for spec in described.values())
    if field is not None:
        assert all(getattr(spec, field) == 7 for spec in described.values())
    assert all(spec.page_size_bytes == 16 for spec in described.values())


def test_group_order_maps_back_to_the_model() -> None:
    specs = [
        engine.decoder.cache.Spec.Paged([0, 2], 2, 16),
        engine.decoder.cache.Spec.Paged([1, 3], 2, 16, engine.decoder.cache.Window.Sliding(7)),
    ]
    full = FullAttentionSpec(block_size=2, num_kv_heads=1, head_size=2, dtype=torch.bfloat16)
    sliding = SlidingWindowSpec(
        block_size=2, num_kv_heads=1, head_size=2, dtype=torch.bfloat16, sliding_window=7
    )
    groups = [
        KVCacheGroupSpec(layer_names=["layers.3", "layers.1"], kv_cache_spec=sliding),
        KVCacheGroupSpec(layer_names=["layers.2", "layers.0"], kv_cache_spec=full),
    ]
    assert group_indices(specs, groups) == {0: 1, 1: 0}


def test_compatible_model_caches_can_share_a_native_group() -> None:
    specs = [
        engine.decoder.cache.Spec.Paged([0, 2], 2, 16),
        engine.decoder.cache.Spec.Paged([1, 3], 2, 16),
    ]
    native = FullAttentionSpec(block_size=2, num_kv_heads=1, head_size=2, dtype=torch.bfloat16)
    groups = [
        KVCacheGroupSpec(
            layer_names=["layers.0", "layers.1", "layers.2", "layers.3"], kv_cache_spec=native
        )
    ]
    assert group_indices(specs, groups) == {0: 0, 1: 0}


@pytest.mark.parametrize(
    ("groups", "block_ids", "expected"),
    [
        ((1, 0), ([2], [9]), [[9], [2]]),
        ((0, 0), ([2],), [[2], [2]]),
    ],
)
def test_model_call_uses_ready_cache_group_mapping(
    monkeypatch, groups, block_ids, expected
) -> None:
    from furiosa_opt_vllm.decoder.inputs import Rows, Step
    from furiosa_opt_vllm.decoder.runner import Ready

    caches = [object(), object()]
    observed = []
    metadata = object()

    def pack(sequences, native_caches):
        observed.append(([table.blocks for table in sequences[0].cache], native_caches))
        return SimpleNamespace(to_device=lambda _device: metadata)

    def forward(_device, _tokens, packed, native_caches):
        assert packed is metadata
        observed.append(native_caches)
        return "output"

    decoder = SimpleNamespace(
        active=SimpleNamespace(metadata=pack, forward=forward), device=object()
    )
    state = SimpleNamespace(
        requests={"r": SimpleNamespace(block_ids=block_ids, num_computed_tokens=0)}
    )
    ready = Ready(SimpleNamespace(decoder=decoder), state, 2, caches, object(), groups)
    monkeypatch.setattr(Step, "operand", lambda _self, _rows: object())
    monkeypatch.setattr(engine.decoder, "Input", SimpleNamespace(ids=lambda tokens: tokens))
    step = Step(decoder, ready.caches, {}, state, object(), ready.cache_groups)
    assert step.run(Rows(["r"], [0]), [True]) == "output"
    assert observed == [(expected, caches), caches]
