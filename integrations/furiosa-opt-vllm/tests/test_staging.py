import pytest

from furiosa_opt_vllm._staging import (
    DEFAULT_STAGING_BUFFER_SIZE_MB,
    staging_budget_bytes,
    staging_page_addresses,
)


@pytest.mark.parametrize("size_mb", [None, 0, -1, True, 1.5, "1024"])
def test_staging_budget_requires_positive_integer_megabytes(size_mb: object) -> None:
    with pytest.raises(ValueError, match="staging_buffer_size_mb"):
        staging_budget_bytes(size_mb)


def test_staging_budget_converts_mebibytes_to_bytes() -> None:
    assert staging_budget_bytes(DEFAULT_STAGING_BUFFER_SIZE_MB) == 1024**3


def test_staging_page_addresses_preserve_order_across_allocations() -> None:
    regions = ((0x1000, 2 * 4096), (0x9000, 3 * 4096))

    assert staging_page_addresses(regions, 4096, 5) == (
        0x1000,
        0x2000,
        0x9000,
        0xA000,
        0xB000,
    )


def test_staging_page_addresses_reject_partial_or_missing_pages() -> None:
    with pytest.raises(ValueError, match="whole pages"):
        staging_page_addresses(((0x1000, 4097),), 4096, 1)
    with pytest.raises(ValueError, match="page capacity"):
        staging_page_addresses(((0x1000, 4096),), 4096, 2)
