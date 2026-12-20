"""Named Wan metadata read from the native pipeline."""

from dataclasses import dataclass
from typing import final

from ..._native.diffusion.wan import Pipeline


@final
@dataclass(frozen=True)
class WanSampling:
    """Compiled Wan defaults needed before a serving adapter opens a device."""

    steps: int
    flow_shift: float
    guidance: float
    guidance_2: float | None
    boundary_ratio: float | None


def wan_sampling(boundary_ratio: float | None) -> WanSampling:
    """Read the compiled Wan sampling policy without opening a device."""
    return WanSampling(*Pipeline.sampling(boundary_ratio), boundary_ratio)
