"""Framework-neutral APIs grouped by diffusion model."""

from __future__ import annotations

from .._native import diffusion as _native

GenerationOutput = _native.GenerationOutput

from . import minimax_h3, wan  # noqa: E402
from .contracts import Pipeline  # noqa: E402

__all__ = ["GenerationOutput", "Pipeline", "minimax_h3", "wan"]
