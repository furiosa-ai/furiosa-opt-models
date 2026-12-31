"""E4M3 codes, as an engine cache that stores codes holds keys and values: a cached key is the
code of its value over the layer's key scale, read back as the code's value times the scale."""

from __future__ import annotations

import torch

LARGEST = 448.0
"""The largest magnitude a code holds; an encoder saturates at it."""


def values() -> torch.Tensor:
    """The value of each code, by code."""
    codes = torch.arange(256)
    sign = 1 - 2 * (codes >> 7).float()
    exponent, mantissa = (codes >> 3) & 0xF, (codes & 0x7).float()
    normal = (1 + mantissa / 8) * torch.exp2(exponent.float() - 7)
    decoded = sign * torch.where(exponent == 0, mantissa / 8 * 2.0**-6, normal)
    # The format's two NaN codes never leave a saturating encoder.
    decoded[(exponent == 15) & (mantissa == 7)] = 0
    return decoded


def encode(rows: torch.Tensor, magnitudes: torch.Tensor) -> torch.Tensor:
    """The code of each of `rows`, saturated at `LARGEST` and rounded to the nearest code, a tie
    to the even one; `magnitudes` is `values()[:127]` on the rows' device."""
    size = rows.abs().float().clamp(max=LARGEST).nan_to_num(0.0)
    above = torch.searchsorted(magnitudes, size.contiguous()).clamp(max=126)
    below = (above - 1).clamp(min=0)
    up, down = magnitudes[above] - size, size - magnitudes[below]
    nearest = torch.where((up < down) | ((up == down) & (above % 2 == 0)), above, below)
    return (nearest | ((rows < 0).long() << 7)).to(torch.uint8)
