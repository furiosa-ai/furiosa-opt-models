"""Convert owned engine arrays with framework-supplied tensor operations."""

from __future__ import annotations

from collections.abc import Callable
from typing import TypeVar

import numpy as np
from numpy.typing import NDArray

_Tensor = TypeVar("_Tensor")


def host_to_tensor(
    host: NDArray[np.generic] | tuple[NDArray[np.generic], NDArray[np.generic]],
    *,
    from_numpy: Callable[[NDArray[np.generic]], _Tensor],
    from_bf16_bits: Callable[[_Tensor], _Tensor],
) -> _Tensor | tuple[_Tensor, _Tensor]:
    """Convert engine outputs; uint16 arrays contain BF16 bit patterns, not integer values."""

    def tensor(value: NDArray[np.generic]) -> _Tensor:
        result = from_numpy(value)
        return from_bf16_bits(result) if value.dtype == np.uint16 else result

    if isinstance(host, tuple):
        return tensor(host[0]), tensor(host[1])
    return tensor(host)
