"""SGLang's one token pool retains the model's individual cache specs and windows."""

from types import SimpleNamespace

import pytest

import furiosa_opt_models as engine
from furiosa_opt_sglang.decoder.cache import Cache, Pages, paged_spec


def specs():
    return (
        engine.decoder.cache.Spec.Paged([0], 2, 16),
        engine.decoder.cache.Spec.Paged([1], 2, 16, engine.decoder.cache.Window.Sliding(7)),
        engine.decoder.cache.Spec.Paged([2], 2, 16, engine.decoder.cache.Window.Chunked(5)),
    )


def test_token_pool_keeps_all_native_cache_windows() -> None:
    native = specs()
    decoder = SimpleNamespace(
        model=SimpleNamespace(
            spec=SimpleNamespace(cache=list(native), kv_cache="bfloat16", chips=1)
        )
    )
    pages = Pages.parse(decoder, heads=1, width=2)
    assert pages.spec.layers == [0, 1, 2]
    assert pages.specs == native
    assert isinstance(pages.specs[1].window, engine.decoder.cache.Window.Sliding)
    assert isinstance(pages.specs[2].window, engine.decoder.cache.Window.Chunked)


def test_allocation_keeps_model_group_order(monkeypatch) -> None:
    native = specs()
    allocated = []

    def allocate(spec, device, count):
        allocated.append((spec, device, count))
        return SimpleNamespace(
            spec=spec, count=count, layers=[f"layer.{layer}" for layer in spec.layers]
        )

    monkeypatch.setattr(engine.decoder, "Cache", allocate)
    pool = Cache.__new__(Cache)
    pool.pages = SimpleNamespace(spec=paged_spec(native), specs=native)
    pool.accelerator = object()
    pool.size = 4
    pool.page_size = 2
    pool._transfer_manager = None
    pool.allocate()
    assert [spec for spec, _, _ in allocated] == list(native)
    assert all(count == 3 for _, _, count in allocated)
    assert [cache.spec for cache in pool.storages] == list(native)
    original = pool.storages
    pool.storage = pool.storage
    assert pool.storages == original
    assert pool.layer_storage == ("layer.0", "layer.1", "layer.2")
    pool.storage = None
    assert pool.storages == ()
    assert pool.layer_storage == ()
    with pytest.raises(ValueError, match="restore all model caches"):
        pool.storage = original[0]
    assert pool.storages == ()
    pool.allocate()
    assert [cache.spec for cache in pool.storages] == list(native)


def test_token_pool_names_the_framework_geometry_gap() -> None:
    different = [
        engine.decoder.cache.Spec.Paged([0], 2, 16),
        engine.decoder.cache.Spec.Paged([1], 4, 32),
    ]
    with pytest.raises(NotImplementedError, match="one page size and K/V head layout"):
        paged_spec(different)
    with pytest.raises(NotImplementedError, match="paged calls take only attention caches"):
        paged_spec([engine.decoder.cache.Spec.Recurrent([0], 16)])


def test_sparse_model_layer_selects_the_correct_snapshot(monkeypatch) -> None:
    import torch

    from furiosa_opt_sglang.decoder import cache as cache_module

    pool = Cache.__new__(Cache)
    pool._layer_indices = {0: 0, 2: 1}
    selected = []
    monkeypatch.setattr(cache_module, "copy", lambda _pool, layer, *args: selected.append(layer))
    pool.set_kv_buffer(
        SimpleNamespace(layer_id=2), torch.tensor([0]), torch.zeros(1, 1), torch.zeros(1, 1)
    )
    assert selected == [1]


def test_model_call_receives_every_cache_in_model_order(monkeypatch) -> None:
    import torch

    from furiosa_opt_sglang.decoder import inputs

    caches = (object(), object())
    observed = []
    metadata = object()

    def pack(sequences, native_caches):
        observed.append(([table.blocks for table in sequences[0].cache], native_caches))
        return SimpleNamespace(to_device=lambda _device: metadata)

    def call(_device, _tokens, packed, native_caches):
        assert packed is metadata
        observed.append(native_caches)
        return "output"

    decoder = SimpleNamespace(
        active=SimpleNamespace(metadata=pack, forward=call),
        device=object(),
        cache=SimpleNamespace(block_size=1),
        rows=1,
        vocabulary=8,
    )
    pool = SimpleNamespace(
        storage=caches[0], storages=caches, wait_for_hicache_load=lambda _index: None
    )
    runner = SimpleNamespace(
        model=SimpleNamespace(decoder=decoder, pool=pool),
        req_to_token_pool=SimpleNamespace(req_to_token=torch.tensor([[2]])),
    )
    batch = SimpleNamespace(reqs=[SimpleNamespace(kv=SimpleNamespace(req_pool_idx=0))])
    monkeypatch.setattr(inputs, "upload", lambda *_args: object())
    monkeypatch.setattr(engine.decoder, "Input", SimpleNamespace(ids=lambda tokens: tokens))
    result = list(inputs.forward(runner, batch, inputs.Inputs(((1,),), (0,)), every=False, feed={}))
    assert result == [([(0, 0)], "output")]
    assert observed == [([[2], [2]], caches), caches]
