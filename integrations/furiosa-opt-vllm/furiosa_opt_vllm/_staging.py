"""Shared settings for bounded host-memory staging."""

from __future__ import annotations

from typing import Final

STAGING_BUFFER_SIZE_MB: Final = "staging_buffer_size_mb"
DEFAULT_STAGING_BUFFER_SIZE_MB: Final = 1024


def staging_budget_bytes(size_mb: object) -> int:
    """Convert a positive integer staging budget from MiB to bytes."""
    if type(size_mb) is not int or size_mb <= 0:
        raise ValueError(f"{STAGING_BUFFER_SIZE_MB} must be a positive integer")
    return size_mb * 1024 * 1024
