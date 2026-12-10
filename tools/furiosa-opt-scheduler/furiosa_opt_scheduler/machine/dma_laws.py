"""Pure RNGD HBM DMA, switch broadcast, and transpose physics laws."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal, assert_never

from .link_laws import require_nonneg
from .spec import Machine

FANOUT_TIER_SLICES = 8


def gather(
    m: Machine,
    size: int,
    indices: int = 0,
    *,
    trusted: bool = True,
    slice_kib: int | None = None,
    random_512b: bool = False,
) -> float:
    require_nonneg(size, indices)
    if size == 0 and (trusted or indices == 0):
        return 0.0
    if random_512b:
        tbps = m.random_512b_gather_tbps
    elif slice_kib is None:
        tbps = m.gather_tbps
    elif slice_kib <= 0:
        raise ValueError("slice_kib must be positive")
    else:
        frac = min(1.0, max(0.0, (slice_kib - 64) / 64.0))
        tbps = m.gather_64k_tbps + frac * (m.gather_128k_tbps - m.gather_64k_tbps)
    return m.gather_start_us + size / (tbps * 1e6) + (0.0 if trusted else indices * m.pert_index_us)


def burst(
    m: Machine,
    size: int,
    *,
    pe_fraction: float = 1.0,
    fanout: int = 1,
    run_bytes: int | None = None,
) -> float:
    require_nonneg(size, fanout - 1)
    if not (0.0 < pe_fraction <= 1.0) or (run_bytes is not None and run_bytes <= 0):
        raise ValueError("invalid burst arguments")
    base = size * (1.0 + m.burst_fanout_slope * (fanout - 1)) / (1e6 * m.burst_tbps * pe_fraction)
    return base + m.burst_8b_read_us if (size > 0 and run_bytes and run_bytes <= 8) else base


def store(m: Machine, size: int, width: int, *, active_slices: int | None = None) -> float:
    if size < 0 or width <= 0 or (active_slices is not None and active_slices < 1):
        raise ValueError("invalid store arguments")
    if size == 0:
        return 0.0
    if width <= 8:
        base = m.burst_8b_write_us + size / 16384.0 * 3.83
    elif width == 128:
        base = size / 524288.0 * m.rmw128_us
    elif width == 256:
        base = max(size / 1_048_576.0 * 1.35, m.store_launch_us)
    else:
        base = size / 16384.0 * (3.83 if width <= 64 else 0.51)
    if active_slices is None or active_slices >= m.slices_per_chip:
        return base
    pe_frac = max(1, math.ceil(active_slices / 64)) / m.engines
    cliff = m.burst_8b_write_us * (64 - active_slices) / 64.0 if active_slices < 64 else 0.0
    narrow = (
        m.store_launch_us + (size / 1_048_576.0 * 1.35) * m.slices_per_chip / active_slices + cliff
    )
    return max(base, narrow) if width == 256 else max(base / pe_frac + cliff, narrow)


def broadcast(
    m: Machine,
    flits: int,
    slice1: int,
    slice0: int = 1,
    *,
    mode: Literal["flits", "tiles"] = "flits",
    sub: bool = False,
    fetch_bytes: int | None = None,
) -> float:
    fb = m.flit_bytes if fetch_bytes is None else fetch_bytes
    require_nonneg(flits, slice1 - 1, slice0 - 1, fb - 1)
    sf, mult = max(1, math.ceil(m.flit_bytes / fb)), (m.sub_strided_factor if sub else 1.0)
    if mode == "flits":
        return m.broadcast_start_us + flits * slice1 * slice0 * sf * m.broadcast_tick_us * mult
    if mode == "tiles":
        return m.broadcast1_start_us + flits * slice0 * sf * m.broadcast1_tile_us * mult
    assert_never(mode)


def transpose(
    m: Machine,
    flits: int,
    s1: int,
    s0: int,
    *,
    inner_stride_bytes: int = 0,
    fetch_bytes: int = 32,
    ppc: int = 1,
) -> float:
    require_nonneg(flits, s1 - 1, s0 - 1, inner_stride_bytes, fetch_bytes - 1, ppc - 1)
    hit = fetch_bytes <= 8 and inner_stride_bytes > 0 and inner_stride_bytes % 256 == 0 and ppc < 4
    fac = 1.0 + m.bank_conflict_512b_factor / ppc if hit else 1.0
    return m.tu_start_us + flits * s1 * s0 * m.transpose_tick_us * fac


def inter_transpose(m: Machine, blocks: int, slice1: int = 8, slice0: int = 8) -> float:
    require_nonneg(blocks, slice1 - 1, slice0 - 1)
    return m.tu_start_us + blocks * slice1 * slice0 * m.inter_transpose_tick_us


@dataclass(frozen=True, slots=True)
class SwitchFanout:
    """Broadcast1 ring-fanout pricing capturing 2x switch traffic above slice1 = 8."""

    flits: int
    slice1: int
    slice0: int = 1
    ops: int = 1
    base_us: float = 0.0
    trf_pad_us: float = 0.0

    def __post_init__(self) -> None:
        require_nonneg(
            self.flits,
            self.slice1 - 1,
            self.slice0 - 1,
            self.ops,
            self.base_us,
            self.trf_pad_us,
        )

    @property
    def fanout_mult(self) -> float:
        return max(1.0, self.slice1 / float(FANOUT_TIER_SLICES))

    def switch_us(self, m: Machine) -> float:
        """Price Broadcast1 switch latency including fanout doubling when slice1 > 8."""
        if self.ops == 0 or self.flits == 0:
            return 0.0
        per_op = (
            m.broadcast1_start_us
            + self.flits * self.slice1 * self.fanout_mult * m.broadcast_tick_us
        )
        return self.ops * per_op

    def cost(self, m: Machine) -> float:
        """Return total latency combining base span, Broadcast1 switch traffic, and TRF padding."""
        return self.base_us + self.switch_us(m) + self.trf_pad_us
