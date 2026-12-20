"""Named Wan metadata read from the native pipeline."""

from dataclasses import dataclass
from typing import final

from . import Pipeline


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
    steps, flow_shift, guidance, guidance_2 = Pipeline.sampling(boundary_ratio)
    return WanSampling(
        steps=steps,
        flow_shift=flow_shift,
        guidance=guidance,
        guidance_2=guidance_2,
        boundary_ratio=boundary_ratio,
    )
