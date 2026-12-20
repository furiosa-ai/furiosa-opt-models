"""Sampling policy shared by Wan framework adapters."""

from __future__ import annotations

from dataclasses import dataclass

__all__ = ["Sampling", "sampling"]


@dataclass(frozen=True)
class Sampling:
    """Compiled UniPC and guidance settings for one checked Wan checkpoint."""

    steps: int
    flow_shift: float
    guidance: float
    guidance_2: float | None
    boundary_ratio: float | None


def sampling(boundary_ratio: float | None) -> Sampling:
    """Resolve the model's sampling policy without opening a device."""
    from furiosa_opt_engine.wan import Pipeline

    return Sampling(*Pipeline.sampling(boundary_ratio), boundary_ratio)
