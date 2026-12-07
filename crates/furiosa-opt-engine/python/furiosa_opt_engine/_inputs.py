"""Shared host-input conversions for model-specific engine adapters."""

from __future__ import annotations

from typing import cast

import numpy as np
from numpy.typing import NDArray


def field(value: object, name: str) -> object:
    """Read a named field from a mapping or framework metadata object."""
    if isinstance(value, dict):
        if name not in value:
            raise TypeError(f"missing {name}")
        return cast("object", value[name])
    return cast("object", getattr(value, name))


def tensor(value: object, dtype: str, name: str) -> NDArray[np.generic]:
    """View a host DLPack input as a NumPy array of the required dtype."""
    try:
        array = cast(
            "NDArray[np.generic]",
            np.from_dlpack(value),  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]
        )
    except (BufferError, TypeError, ValueError) as error:
        raise ValueError(f"{name} must be a host {dtype} tensor") from error
    if array.dtype.name != dtype:
        raise ValueError(f"{name} must be a host {dtype} tensor")
    return array


def indices(value: object, dtype: str, name: str) -> list[int]:
    """Read a nonnegative integer index list from a host tensor."""
    data = cast(list[int], tensor(value, dtype, name).reshape(-1).tolist())
    if any(index < 0 for index in data):
        raise ValueError(f"{name} row indices must be nonnegative")
    return data
