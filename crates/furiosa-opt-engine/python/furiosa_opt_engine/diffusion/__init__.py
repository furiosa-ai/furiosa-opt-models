"""Framework-neutral APIs grouped by diffusion model."""

from __future__ import annotations

from . import _native, minimax_h3, wan

GenerationOutput = _native.GenerationOutput

__all__ = ["GenerationOutput", "minimax_h3", "wan"]
