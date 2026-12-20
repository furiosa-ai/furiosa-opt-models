"""Convert owned engine outputs at the Python framework boundary."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

if TYPE_CHECKING:
    import torch


def host_to_torch(
    host: NDArray[np.generic] | tuple[NDArray[np.generic], NDArray[np.generic]],
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Convert engine outputs; uint16 arrays contain BF16 bit patterns, not integer values."""
    import torch

    def tensor(value: NDArray[np.generic]) -> torch.Tensor:
        result = torch.from_numpy(value)
        return result.view(torch.bfloat16) if value.dtype == np.uint16 else result

    if isinstance(host, tuple):
        return tensor(host[0]), tensor(host[1])
    return tensor(host)
