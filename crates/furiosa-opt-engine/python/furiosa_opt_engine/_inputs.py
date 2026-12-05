"""Shared host-input conversions for model-specific engine adapters."""

from __future__ import annotations

from typing import Any, cast


def field(value: object, name: str) -> object:
    """Read a named field from a mapping or framework metadata object."""
    if isinstance(value, dict):
        if name not in value:
            raise TypeError(f"missing {name}")
        return value[name]
    return getattr(value, name)


def tensor(value: object, dtype: object, name: str) -> Any:
    """Convert a DLPack input to a host tensor of the required dtype."""
    import torch

    value = value if isinstance(value, torch.Tensor) else torch.from_dlpack(value)
    if value.device.type != "cpu" or value.dtype != dtype:
        raise ValueError(f"{name} must be a host {dtype} tensor")
    return value


def indices(value: object, dtype: object, name: str) -> list[int]:
    """Read a nonnegative integer index list from a host tensor."""
    data = cast(list[int], tensor(value, dtype, name).flatten().tolist())
    if any(index < 0 for index in data):
        raise ValueError(f"{name} row indices must be nonnegative")
    return data
