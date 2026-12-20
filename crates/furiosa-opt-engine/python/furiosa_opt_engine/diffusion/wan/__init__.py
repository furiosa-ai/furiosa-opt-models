"""Wan pipeline and model-specific sampling defaults."""

from __future__ import annotations

from dataclasses import dataclass
from typing import final

from .. import _native

Pipeline = _native.WanPipeline
GenerationOutput = _native.GenerationOutput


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


__all__ = ["Pipeline", "GenerationOutput", "WanSampling", "wan_sampling"]
