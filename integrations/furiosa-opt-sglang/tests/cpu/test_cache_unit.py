"""The slots and states SGLang's pools name, as the plugin's caches read them."""

from __future__ import annotations

from collections.abc import Sequence

import pytest


@pytest.mark.parametrize(
    ("slots", "pages"),
    [(range(16, 32), [1]), ([*range(48, 64), *range(16, 32)], [3, 1]), ([], [])],
    ids=["one", "out-of-order", "none"],
)
def test_hierarchical_cache_moves_whole_pages(slots: Sequence[int], pages: list[int]) -> None:
    """SGLang's hierarchical cache names the pages it moves by their token slots, in its order."""
    import torch

    from furiosa_opt_sglang.decoder.cache.offload import adapter

    assert adapter.pages(torch.tensor(list(slots), dtype=torch.int64), 16) == pages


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

    from furiosa_opt_sglang.decoder.cache.offload import adapter

    with pytest.raises(ValueError, match=reason):
        _ = adapter.pages(torch.tensor(list(slots), dtype=torch.int64), 16)


@pytest.mark.parametrize(
    ("shape", "floating"), [((16,), True), ((2, 8), False)], ids=["float", "two-dimensional"]
)
def test_hierarchical_cache_refuses_other_slot_tensors(
    shape: tuple[int, ...], floating: bool
) -> None:
    """Token slots in a tensor other than a 1-D integer tensor name no pages."""
    import torch

    from furiosa_opt_sglang.decoder.cache.offload import adapter

    dtype = torch.float32 if floating else torch.int64
    with pytest.raises(ValueError, match="by a 1-D integer tensor"):
        _ = adapter.pages(torch.arange(16, 32, dtype=dtype).reshape(shape), 16)


def test_mamba_state_fits_the_framework_pool() -> None:
    """SGLang's hybrid pool allocates the state layout the plugin's Mamba configuration declares."""
    import torch
    from sglang.srt.mem_cache.memory_pool import HybridReqToTokenPool

    from furiosa_opt_sglang.decoder.cache import MambaConfig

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
