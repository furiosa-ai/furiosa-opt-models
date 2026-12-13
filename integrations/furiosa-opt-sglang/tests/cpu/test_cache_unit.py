"""Pure-host hierarchical KV page parsing, coalescing, and Mamba pool slot contracts."""

from collections.abc import Sequence
from types import SimpleNamespace

import pytest


@pytest.mark.parametrize("resolved_head", [None, 256, 512])
def test_interleaved_gemma_groups_keep_their_declared_page_geometry(
    resolved_head: int | None,
) -> None:
    import torch

    from furiosa_opt_sglang.cache import Pages

    sliding = SimpleNamespace(block=16, bytes=16 * 2 * 8 * 256 * 2)
    full = SimpleNamespace(block=16, bytes=16 * 2 * 1 * 512 * 2)
    spec = SimpleNamespace(
        pools=(sliding, full),
        groups=(
            SimpleNamespace(pool=0, window=256, layers=[0, 2]),
            SimpleNamespace(pool=1, window=None, layers=[1]),
        ),
    )
    checkpoint = SimpleNamespace(
        config={
            "text_config": {
                "num_key_value_heads": 8,
                "head_dim": 256,
                "num_global_key_value_heads": 1,
                "global_head_dim": 512,
            }
        }
    )
    model = SimpleNamespace(kv_cache="bfloat16", chips=1)
    decoder = SimpleNamespace(cache_spec=spec, checkpoint=checkpoint, model=model, pool=sliding)

    pages = Pages.parse(decoder, 8, resolved_head)

    assert [(page.pool, page.storage, page.heads, page.width) for page in pages.layers] == [
        (sliding, 0, 8, 256),
        (full, 2, 1, 512),
        (sliding, 1, 8, 256),
    ]
    assert all(page.dtype == torch.bfloat16 for page in pages.layers)


def test_cache_storage_order_preserves_contiguous_models() -> None:
    import torch

    from furiosa_opt_sglang.cache import Pages

    pool = SimpleNamespace(block=16, bytes=16 * 2 * 8 * 128 * 2)
    spec = SimpleNamespace(
        pools=(pool,),
        groups=(SimpleNamespace(pool=0, window=None, layers=range(4)),),
    )
    decoder = SimpleNamespace(
        cache_spec=spec,
        checkpoint=SimpleNamespace(config={"num_key_value_heads": 8, "head_dim": 128}),
        model=SimpleNamespace(kv_cache="bfloat16", chips=1),
        pool=pool,
    )

    pages = Pages.parse(decoder, 8, 128)

    assert [(page.storage, page.pool) for page in pages.layers] == [(i, pool) for i in range(4)]
    assert all(page.dtype == torch.bfloat16 for page in pages.layers)


@pytest.mark.parametrize("chips", [1, 2])
def test_host_tier_sizes_replicated_storage_from_layer_pages(monkeypatch, chips: int) -> None:
    """Host allocation accounts for each chip using the real per-layer page contract."""
    import torch

    from furiosa_opt_sglang import offload
    from furiosa_opt_sglang.cache import LayerPage, Pages

    allocated = {}

    def allocate(_self, **arguments) -> None:
        allocated.update(arguments)

    monkeypatch.setattr(offload.HostKVCache, "__init__", allocate)
    pages = Pages(
        tuple(
            LayerPage(SimpleNamespace(block=16, bytes=size), stored, chips, torch.bfloat16, 1, 8)
            for stored, size in zip([0, 2, 1], [32, 64, 32], strict=True)
        )
    )
    cache = SimpleNamespace(
        pages=pages,
        storage=SimpleNamespace(layers=[bytearray(64), bytearray(64), bytearray(128)], blocks=2),
        layer_num=3,
        start_layer=0,
        end_layer=3,
        dtype=torch.bfloat16,
        size=32,
    )

    host = offload.Host(cache, ratio=2, size=0, page_size=16)

    assert host.chips == chips
    assert host.layers == [cache.storage.layers[stored] for stored in [0, 2, 1]]
    assert host.sizes == [32, 64, 32]
    assert allocated["size_per_token"] == 8 * chips
    assert allocated["layout"] == "page_first"


def test_interleaved_cache_copy_round_trip_uses_model_layer_storage() -> None:
    """CPU-backed HBM fakes verify each logical layer uses its interleaved storage slot."""
    import torch

    from furiosa_opt_sglang import cache as cache_module
    from furiosa_opt_sglang.cache import LayerPage, Pages, copy

    class Window:
        def __init__(self, storage: bytearray, start: int, size: int) -> None:
            self.bytes = memoryview(storage)[start : start + size]

        def __len__(self) -> int:
            return len(self.bytes)

        def to_host(self, host: bytearray) -> SimpleNamespace:
            host[:] = self.bytes
            return SimpleNamespace(wait=lambda: None)

    class Storage:
        def __init__(self, size: int) -> None:
            self.bytes = bytearray(size)

        def slice(self, start: int, size: int) -> Window:
            return Window(self.bytes, start, size)

    class HostBuffer(bytearray):
        def __new__(cls, source: int | memoryview) -> "HostBuffer":
            return super().__new__(cls)

        def __init__(self, source: int | memoryview) -> None:
            super().__init__(source if isinstance(source, int) else bytes(source))

        def to_hbm(self, window: Window) -> None:
            window.bytes[:] = self

    monkeypatch = pytest.MonkeyPatch()
    monkeypatch.setattr(cache_module.engine, "HostBuffer", HostBuffer)
    try:
        sliding = SimpleNamespace(block=2, bytes=64)
        full = SimpleNamespace(block=2, bytes=64)
        pages = Pages(
            (
                LayerPage(sliding, 0, 1, torch.bfloat16, 2, 4),
                LayerPage(full, 2, 1, torch.bfloat16, 1, 8),
                LayerPage(sliding, 1, 1, torch.bfloat16, 2, 4),
            )
        )
        cache = SimpleNamespace(
            page_size=2,
            dtype=torch.bfloat16,
            pages=pages,
            storage=SimpleNamespace(layers=[Storage(128), Storage(128), Storage(128)]),
        )
        for storage in cache.storage.layers:
            storage.bytes[:] = bytes([0xA5]) * len(storage.bytes)
        indices = torch.tensor([0, 3], dtype=torch.int64)
        storage_by_layer = (0, 2, 1)
        for layer, page in enumerate(pages.layers):
            expected = (
                torch.arange(2 * 2 * page.heads * page.width, dtype=torch.float32)
                .reshape(2, 2, page.heads, page.width)
                .add_(layer * 100)
                .to(torch.bfloat16)
            )
            copy(cache, layer, indices, expected)

            row_bytes = (
                2 * page.heads * page.width * torch.empty((), dtype=torch.bfloat16).element_size()
            )
            physical = bytearray([0xA5]) * 128
            for index, value in zip(indices.tolist(), expected, strict=True):
                offset = (index // cache.page_size) * page.pool.bytes + (
                    index % cache.page_size
                ) * row_bytes
                physical[offset : offset + row_bytes] = (
                    value.contiguous().view(torch.uint8).flatten().tolist()
                )
            assert cache.storage.layers[storage_by_layer[layer]].bytes == physical

            actual = copy(cache, layer, indices)
            assert torch.equal(actual, expected)
    finally:
        monkeypatch.undo()


@pytest.mark.parametrize(
    ("slots", "pages"),
    [(range(16, 32), [1]), ([*range(48, 64), *range(16, 32)], [3, 1]), ([], [])],
    ids=["one", "out-of-order", "none"],
)
def test_hierarchical_cache_moves_whole_pages(slots: Sequence[int], pages: list[int]) -> None:
    """SGLang's hierarchical cache names the pages it moves by their token slots, in its order."""
    import torch

    from furiosa_opt_sglang import offload

    assert offload.pages(torch.tensor(list(slots), dtype=torch.int64), 16) == pages


@pytest.mark.parametrize(
    ("slots", "reason"),
    [
        (range(16, 24), "hierarchical cache transfers move whole pages"),
        (range(8, 24), "a hierarchical cache page is a page's consecutive token slots"),
        ([*range(16, 31), 33], "a hierarchical cache page is a page's consecutive token slots"),
    ],
    ids=["partial", "unaligned", "gap"],
)
def test_hierarchical_cache_refuses_partial_pages(slots: Sequence[int], reason: str) -> None:
    """Token slots that are not whole pages of consecutive slots name no pages."""
    import torch

    from furiosa_opt_sglang import offload

    with pytest.raises(ValueError, match=reason):
        _ = offload.pages(torch.tensor(list(slots), dtype=torch.int64), 16)


@pytest.mark.parametrize(
    ("shape", "floating"), [((16,), True), ((2, 8), False)], ids=["float", "two-dimensional"]
)
def test_hierarchical_cache_refuses_other_slot_tensors(
    shape: tuple[int, ...], floating: bool
) -> None:
    """Token slots in a tensor other than a 1-D integer tensor name no pages."""
    import torch

    from furiosa_opt_sglang import offload

    dtype = torch.float32 if floating else torch.int64
    with pytest.raises(ValueError, match="by a 1-D integer tensor"):
        _ = offload.pages(torch.arange(16, 32, dtype=dtype).reshape(shape), 16)


@pytest.mark.parametrize(
    ("device", "host", "chips", "moved"),
    [
        ([4, 5, 6], [10, 11, 12], 1, [(4, 10, 3)]),
        ([4, 5, 7, 8], [0, 1, 2, 3], 1, [(4, 0, 2), (7, 2, 2)]),
        ([4, 5, 6], [0, 1, 3], 1, [(4, 0, 2), (6, 3, 1)]),
        ([6, 5, 4], [0, 1, 2], 1, [(6, 0, 1), (5, 1, 1), (4, 2, 1)]),
        ([4, 5], [0, 1], 2, [(4, 0, 1), (5, 1, 1)]),
    ],
    ids=["adjacent", "device-gap", "host-gap", "descending", "two-chips"],
)
def test_hierarchical_cache_moves_adjacent_pages_in_one_copy(
    device: list[int], host: list[int], chips: int, moved: list[tuple[int, int, int]]
) -> None:
    """Adjacent pages coalesce on one chip and stay single-page on multi-chip caches."""
    from furiosa_opt_sglang import offload

    assert offload.runs(device, host, chips) == moved


def test_mamba_pool_copies_and_restores_slots() -> None:
    """Hybrid Mamba pool allocates, snapshots, copies, clears, and restores slots on host."""
    from array import array
    from collections.abc import Callable
    from typing import cast

    import torch
    from sglang.srt.managers.schedule_batch import Req
    from sglang.srt.mem_cache.memory_pool import (
        HybridReqToTokenPool,
        NoOpMHATokenToKVPool,
    )
    from sglang.srt.sampling.sampling_params import SamplingParams

    from furiosa_opt_sglang.recurrent import Config

    config = Config(hidden_size=8, num_hidden_layers=2)
    pool = HybridReqToTokenPool(
        size=2,
        mamba_size=3,
        mamba_spec_state_size=2,
        max_context_len=32,
        device="cpu",
        enable_memory_saver=False,
        cache_params=config.mamba2_cache_params,
        mamba_layer_ids=[0, 1],
        enable_mamba_extra_buffer=False,
        enable_overlap_schedule=False,
    )
    requests = [Req(str(i), "", array("i", [1, 2]), SamplingParams()) for i in range(2)]
    rows = pool.alloc(requests)
    assert rows is not None
    slots = pool.get_mamba_indices(torch.tensor(rows))
    integers = cast("Callable[[torch.Tensor], list[int]]", torch.Tensor.tolist)
    for req, slot in zip(requests, integers(slots), strict=True):
        assert req.kv.mamba_pool_idx is not None
        assert slot == int(req.kv.mamba_pool_idx)
    cache = pool.mamba_pool.mamba_cache
    assert cache.conv[0].shape == (2, 4, 16, 4)
    assert cache.temporal.shape == (2, 4, 16, 16)
    for layer in range(2):
        cache.conv[0][layer, slots[0]] = layer + 1
        cache.temporal[layer, slots[0]] = layer + 3
    save = cast(
        "Callable[[torch.Tensor], tuple[list[torch.Tensor], torch.Tensor]]",
        pool.mamba_pool.get_cpu_copy,
    )
    restore = cast(
        "Callable[[tuple[list[torch.Tensor], torch.Tensor], torch.Tensor], None]",
        pool.mamba_pool.load_cpu_copy,
    )
    snapshot = save(slots[:1])
    pool.mamba_pool.copy_from(slots[:1], slots[1:])
    pool.mamba_pool.clear_slots(slots[:1])
    assert not cache.conv[0][:, slots[0]].any()
    assert not cache.temporal[:, slots[0]].any()
    for layer in range(2):
        assert torch.all(cache.conv[0][layer, slots[1]] == layer + 1)
        assert torch.all(cache.temporal[layer, slots[1]] == layer + 3)
    restore(snapshot, slots[:1])
    torch.testing.assert_close(cache.conv[0][:, slots[0]], cache.conv[0][:, slots[1]])
    torch.testing.assert_close(cache.temporal[:, slots[0]], cache.temporal[:, slots[1]])
    for req in requests:
        pool.free_mamba_cache(req)
        pool.free(req)
    assert pool.available_size() == 2
    assert pool.mamba_allocator.available_size() == 3
    pool.clear()
    assert not pool.req_index_to_mamba_index_mapping.any()
    tokens = NoOpMHATokenToKVPool(32, 1, torch.bfloat16, 1, 8, 0, "cpu", enable_memory_saver=False)
    copy = cast("Callable[..., list[torch.Tensor]]", tokens.get_cpu_copy)
    load = cast("Callable[..., None]", tokens.load_cpu_copy)
    assert copy(torch.tensor([1, 31]), mamba_indices=slots) == []
    load([], torch.tensor([1, 31]), mamba_indices=slots)
    assert tokens.get_kv_size_bytes() == (0, 0)


@pytest.mark.parametrize("dtype_name", ["bfloat16", "float8_e4m3fn"])
def test_token_pool_reads_dtype_from_layer_metadata(monkeypatch, dtype_name: str) -> None:
    """The real paging entry point consumes the grouped Pages contract before allocation."""
    import torch

    from furiosa_opt_sglang import paging
    from furiosa_opt_sglang.cache import LayerPage, Pages

    dtype = getattr(torch, dtype_name)
    pool = SimpleNamespace(block=16)
    page = LayerPage(pool, 0, 1, dtype, 8, 128)
    pages = Pages((page,))
    model = SimpleNamespace(cache=object())
    decoder = SimpleNamespace(
        model=model,
        device=SimpleNamespace(available=1024, capacity=1024),
        pool=pool,
        rows=64,
        blocks=lambda free: 5,
    )
    runner = SimpleNamespace(mem_fraction_static=1.0, speculative=None)
    sentinel = object()
    monkeypatch.setattr(paging, "Cache", lambda spec, actual, mapped, size: sentinel)
    limits = paging.Limits(None, None, 16, None, True, 1)

    assert paging.tokens(runner, limits, decoder, pages) is sentinel
    assert runner.kv_cache_dtype == dtype
    assert runner.kv_cache_dtype_str == ("fp8_e4m3" if dtype == torch.float8_e4m3fn else "auto")
    assert runner.max_total_num_tokens == 64
    assert runner.max_running_requests == 64
