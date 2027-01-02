"""The slots and states SGLang's pools name, as the plugin's caches read them."""

from __future__ import annotations

import math
from collections.abc import Sequence
from types import SimpleNamespace
from typing import Any

import pytest


@pytest.mark.parametrize(
    ("slots", "pages"),
    [(range(16, 32), [1]), ([*range(48, 64), *range(16, 32)], [3, 1]), ([], [])],
    ids=["one", "out-of-order", "none"],
)
def test_hierarchical_cache_moves_whole_pages(slots: Sequence[int], pages: list[int]) -> None:
    """SGLang's hierarchical cache names the pages it moves by their token slots, in its order."""
    import torch

    from furiosa_opt_sglang.decoder.cache import offload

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

    from furiosa_opt_sglang.decoder.cache import offload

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

    from furiosa_opt_sglang.decoder.cache import offload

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
    from furiosa_opt_sglang.decoder.cache import offload

    assert offload.runs(device, host, chips) == moved


def test_snapshots_replace_only_their_token_rows(monkeypatch: pytest.MonkeyPatch) -> None:
    """The token pool reads and writes single rows of the engine's blocks, in the order SGLang names
    their slots, and leaves the other rows of those blocks as they are."""
    import torch

    import furiosa_opt_models as engine
    from furiosa_opt_sglang.decoder.cache import Cache, Pages

    heads, width, layers, block = 2, 3, 2, 4
    entry = block * 2 * heads * width * 2

    class Accelerator:
        """A device whose memory is the host's."""

        def to_host(self, pairs: Sequence[tuple[Any, Any]]) -> Any:
            for source, target in pairs:
                torch.from_dlpack(target)[:] = torch.from_dlpack(source).reshape(target.shape)
            return SimpleNamespace(wait=lambda: None)

        to_device = to_host

    import furiosa_opt_sglang.decoder.cache as cache_module

    class PageableTensor:
        @staticmethod
        def empty(shape: list[int], dtype: str, *, device: Any = None, pinned: bool = False) -> Any:
            return engine.Tensor.empty(shape, dtype, device=device, pinned=pinned)

        from_dlpack = staticmethod(engine.Tensor.from_dlpack)

    monkeypatch.setattr(
        cache_module,
        "engine",
        SimpleNamespace(
            Tensor=PageableTensor,
            decoder=SimpleNamespace(
                Cache=lambda _spec, _device, blocks: SimpleNamespace(
                    layers=[PageableTensor.empty([blocks, entry], "uint8") for _ in range(layers)]
                )
            ),
        ),
    )
    spec: Any = SimpleNamespace(block_size=block, layers=range(layers))
    device: Any = Accelerator()
    cache = Cache(device, Pages(spec, 1, torch.bfloat16, heads, width), 4 * block)

    def rows(slots: Sequence[int], start: int) -> list[list[list[torch.Tensor]]]:
        """A snapshot whose every value differs from the others'."""
        shape = (layers, len(slots), 2, heads, width)
        values = torch.arange(start, start + math.prod(shape)).reshape(shape).to(torch.bfloat16)
        return [[list(layer.unbind(dim=1))] for layer in values]

    whole = list(range(2 * block))
    written = rows(whole, 0)
    cache.load_cpu_copy(written, torch.tensor(whole))
    # Two slots of the second block, and one of the first, out of order.
    few = [6, 1, 4]
    replaced = rows(few, 128)
    cache.load_cpu_copy(replaced, torch.tensor(few))
    read = cache.get_cpu_copy(torch.tensor(whole))
    for [got], [before], [after] in zip(read, written, replaced, strict=True):
        for part, old, new in zip(got, before, after, strict=True):
            expected = old.clone()
            expected[few] = new
            assert torch.equal(part, expected)
    empty = torch.empty(0, dtype=torch.int64)
    assert cache.get_cpu_copy(empty)[0][0][0].shape == (0, heads, width)
    cache.load_cpu_copy(rows([], 0), empty)
    with pytest.raises(ValueError, match="snapshot shape or dtype differs"):
        cache.load_cpu_copy(rows([0, 1], 0), torch.tensor([0]))


def test_mamba_state_fits_the_framework_pool() -> None:
    """SGLang's hybrid pool allocates the state layout the plugin's Mamba configuration declares."""
    import torch
    from sglang.srt.mem_cache.memory_pool import HybridReqToTokenPool

    from furiosa_opt_sglang.decoder.cache.recurrent import MambaConfig

    config = MambaConfig(hidden_size=8, num_hidden_layers=2)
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
    state = pool.mamba_pool.mamba_cache
    # Layers and slots, one of them SGLang's own, then the Transformers state of a sequence.
    assert state.conv[0].shape == (2, 4, config.intermediate_size, config.conv_kernel)
    assert state.temporal.shape == (2, 4, config.intermediate_size, config.state_size)
    assert state.conv[0].dtype == state.temporal.dtype == torch.float32


def test_extension_preserves_the_partial_prefix_page() -> None:
    """An extended request fills the page its prefix began before it takes another."""
    import torch
    from sglang.srt.mem_cache.memory_pool import NoOpMHATokenToKVPool

    from furiosa_opt_sglang.decoder.cache import Allocator

    pool = NoOpMHATokenToKVPool(16, 4, torch.bfloat16, 1, 8, 0, "cpu", enable_memory_saver=False)
    allocator = Allocator(
        size=16,
        page_size=4,
        dtype=torch.bfloat16,
        device="cpu",
        kvcache=pool,
        need_sort=False,
    )
    first = allocator.alloc_extend(
        torch.tensor([0]),
        torch.tensor([0]),
        torch.tensor([3]),
        torch.tensor([3]),
        torch.tensor([-1]),
        3,
    )
    assert first is not None

    extension = allocator.alloc_extend(
        torch.tensor([3]),
        torch.tensor([3]),
        torch.tensor([6]),
        torch.tensor([6]),
        first[-1:],
        3,
    )

    assert extension is not None
    assert extension[0] == first[-1] + 1
    assert extension[1] % 4 == 0
    ordered = torch.sort(torch.cat((first, extension))).values
    assert torch.all(ordered[1:] != ordered[:-1])
