"""Pure-host hierarchical KV page parsing, coalescing and copy failures, and Mamba pool slot
contracts."""

from __future__ import annotations

from collections import deque
from collections.abc import Sequence
from types import SimpleNamespace
from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
    from furiosa_opt_sglang.decoder import offload


@pytest.mark.parametrize(
    ("slots", "pages"),
    [(range(16, 32), [1]), ([*range(48, 64), *range(16, 32)], [3, 1]), ([], [])],
    ids=["one", "out-of-order", "none"],
)
def test_hierarchical_cache_moves_whole_pages(slots: Sequence[int], pages: list[int]) -> None:
    """SGLang's hierarchical cache names the pages it moves by their token slots, in its order."""
    import torch

    from furiosa_opt_sglang.decoder import offload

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

    from furiosa_opt_sglang.decoder import offload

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

    from furiosa_opt_sglang.decoder import offload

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
    from furiosa_opt_sglang.decoder import offload

    assert offload.runs(device, host, chips) == moved


class Copy:
    """A submitted copy that a test ends, or fails."""

    def __init__(self) -> None:
        self.ended = False
        self.failure: RuntimeError | None = None
        self.waited = False

    def done(self) -> bool:
        if self.failure is not None:
            raise self.failure
        return self.ended

    def wait(self) -> None:
        self.waited = True
        _ = self.done()


def host(copies: list[Copy]) -> offload.Host:
    """A host tier of one layer of four one-token pages, whose device hands out `copies`."""
    from furiosa_opt_sglang.decoder import offload

    submitted = iter(copies)
    tier = object.__new__(offload.Host)
    tier.layers = tier.kv_buffer = [range(4)]
    tier.chips = tier.page_size = 1
    tier.pin_memory = False
    tier.transfers = deque()
    tier.accelerator = SimpleNamespace(
        to_host=lambda _pairs: next(submitted), to_device=lambda _pairs: next(submitted)
    )
    return tier


def test_hierarchical_cache_raises_an_earlier_failed_copy() -> None:
    """A copy is kept while it runs and dropped once it ended; one that failed raises from every
    later backup and load, since SGLang never asks how a copy ended."""
    import torch

    copies = [Copy() for _ in range(3)]
    tier, slots = host(copies), torch.tensor([0])
    tier.backup_from_device_all_layer(None, slots, slots, "kernel")
    tier.backup_from_device_all_layer(None, slots, slots, "kernel")
    assert list(tier.transfers) == copies[:2]
    copies[0].ended = True
    tier.load_to_device_per_layer(None, slots, slots, 0, "kernel")
    assert list(tier.transfers) == copies[1:]

    copies[1].failure = RuntimeError("the copy failed")
    with pytest.raises(RuntimeError, match="the copy failed"):
        tier.backup_from_device_all_layer(None, slots, slots, "kernel")
    with pytest.raises(RuntimeError, match="the copy failed"):
        tier.load_to_device_per_layer(None, slots, slots, 0, "kernel")


def test_hierarchical_cache_shutdown_waits_for_every_copy() -> None:
    """A failed copy raises only once the copies after it ended too and the pages are dropped."""
    copies = [Copy() for _ in range(3)]
    copies[0].failure, copies[1].failure = RuntimeError("first"), RuntimeError("second")
    tier = host([])
    tier.transfers.extend(copies)

    with pytest.raises(RuntimeError, match="first"):
        tier.destroy()

    assert all(copy.waited for copy in copies)
    assert not tier.transfers and tier.kv_buffer is None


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

    from furiosa_opt_sglang.decoder.recurrent import MambaConfig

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
