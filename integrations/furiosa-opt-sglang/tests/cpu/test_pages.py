from types import SimpleNamespace

import pytest


@pytest.mark.parametrize(
    ("slots", "pages"), [([17, 3, 18, 40], [0, 1, 2]), ([], [])], ids=["unordered", "none"]
)
def test_host_image_copies_the_pages_holding_slots(slots: list[int], pages: list[int]) -> None:
    """A page copy selects each page that holds one of the token slots once, in order."""
    import torch

    from furiosa_opt_sglang.cache.pages import holding

    assert holding(torch.tensor(slots, dtype=torch.int32), 16) == pages


@pytest.mark.parametrize(
    ("shape", "floating"), [((16,), True), ((2, 8), False)], ids=["float", "two-dimensional"]
)
def test_host_image_refuses_other_slot_tensors(shape: tuple[int, ...], floating: bool) -> None:
    """Token slots in other tensor shapes do not name cache pages."""
    import torch

    from furiosa_opt_sglang.cache.pages import holding

    dtype = torch.float32 if floating else torch.int64
    with pytest.raises(ValueError, match="by a 1-D integer tensor"):
        _ = holding(torch.arange(16, 32, dtype=dtype).reshape(shape), 16)


def test_pages_reject_a_directly_constructed_mismatched_layout() -> None:
    """Every Pages instance has the same byte-size invariant as one parsed from a decoder."""
    import torch

    from furiosa_opt_sglang.cache.pages import Pages

    fields = (range(2), 1, torch.bfloat16, 2, 4)
    valid_pool = SimpleNamespace(block=16, bytes=512)
    pages = Pages(valid_pool, *fields)
    assert pages.pool is valid_pool

    invalid_pool = SimpleNamespace(block=16, bytes=511)
    with pytest.raises(ValueError, match="511 bytes a block, SGLang 512"):
        Pages(invalid_pool, *fields)


def test_pages_parse_uses_engine_decoder_chip_count() -> None:
    """Parsed SGLang pages use the engine decoder's public chip-count property."""
    import torch

    from furiosa_opt_sglang.cache.pages import Pages

    decoder = SimpleNamespace(
        model=SimpleNamespace(kv_cache="bfloat16", chips=2),
        pool=SimpleNamespace(block=16, bytes=1024),
        layers=range(3),
    )

    pages = Pages.parse(decoder, heads=2, width=8)

    assert pages.chips == 2
    assert pages.dtype is torch.bfloat16


@pytest.mark.parametrize(
    ("pool", "layers", "message"),
    [
        (SimpleNamespace(block=0, bytes=0), range(2), "positive block and byte sizes"),
        (SimpleNamespace(block=16, bytes=512), range(0), "nonempty contiguous range"),
        (SimpleNamespace(block=16, bytes=512), range(-1, 1), "nonnegative layers"),
        (SimpleNamespace(block=16, bytes=512), range(0, 4, 2), "contiguous range"),
    ],
)
def test_pages_rejects_invalid_pool_and_layer_metadata(
    pool: SimpleNamespace, layers: range, message: str
) -> None:
    import torch

    from furiosa_opt_sglang.cache.pages import Pages

    with pytest.raises(ValueError, match=message):
        Pages(pool, layers, 1, torch.bfloat16, 2, 4)


@pytest.mark.parametrize(
    ("chips", "heads", "width"),
    [(True, 2, 4), (1, True, 4), (1, 2, 4.0)],
    ids=["boolean-chips", "boolean-heads", "fractional-width"],
)
def test_pages_require_integer_dimensions(chips: int, heads: int, width: int) -> None:
    import torch

    from furiosa_opt_sglang.cache.pages import Pages

    pool = SimpleNamespace(block=16, bytes=512)
    with pytest.raises(ValueError, match="positive integer"):
        Pages(pool, range(2), chips, torch.bfloat16, heads, width)
