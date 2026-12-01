"""Shared settings for bounded host-memory staging."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Final

STAGING_BUFFER_SIZE_MB: Final = "staging_buffer_size_mb"
DEFAULT_STAGING_BUFFER_SIZE_MB: Final = 1024


def staging_budget_bytes(size_mb: object) -> int:
    """Convert a positive integer staging budget from MiB to bytes."""
    if type(size_mb) is not int or size_mb <= 0:
        raise ValueError(f"{STAGING_BUFFER_SIZE_MB} must be a positive integer")
    return size_mb * 1024 * 1024


def staging_page_addresses(
    regions: Iterable[tuple[int, int]], page_bytes: int, page_count: int
) -> tuple[int, ...]:
    """Map page indices to addresses across ordered pinned allocation segments."""
    if type(page_bytes) is not int or page_bytes <= 0:
        raise ValueError("staging pages must have a positive byte size")
    if type(page_count) is not int or page_count <= 0:
        raise ValueError("staging must contain at least one page")
    addresses = []
    for address, size in regions:
        if (
            type(address) is not int
            or type(size) is not int
            or address <= 0
            or size <= 0
            or size % page_bytes
            or address + size > (1 << 64) - 1
        ):
            raise ValueError("staging allocation segments must contain whole pages")
        addresses.extend(address + offset for offset in range(0, size, page_bytes))
    if len(addresses) != page_count:
        raise ValueError("staging allocation segments differ from the page capacity")
    return tuple(addresses)
