"""Active timeline dispatch floors: BatchedIndexSelect, SlotCombine, and OneSl PlanBuilder."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Final, assert_never

from ..machine.spec import Machine

INDEX_SETUP_US: Final[float] = 35.0
INDEX_BASE_WAVE_US: Final[float] = 27.0
INDEX_ITER_SLOPE_US: Final[float] = 10.6
SLOT_COMBINE_RW_TBPS: Final[float] = 0.67
SLOT_COMBINE_SYNC_US: Final[float] = 1.6
ONE_SLICE_DISPATCH_US: Final[float] = 0.95


class DispatchKind(StrEnum):
    INDEX_SELECT = "index_select"
    SLOT_COMBINE = "slot_combine"
    PLAN_ONESL = "plan_onesl"


@dataclass(frozen=True, slots=True)
class DispatchSpec:
    """Per-step hardware dispatch metadata for active timeline floor pricing."""

    kind: DispatchKind
    waves: int = 0
    iters: int = 0
    calls: int = 1
    blocks: int = 0
    dispatches: int = 0
    active_slices: int = 512
    base_work_us: float = 0.0


def index_select_us(m: Machine, waves: int, iters: int, *, calls: int = 1) -> float:
    """Price BatchedIndexSelect setup (~35 us/call) plus wave base and per-iter slope."""
    if waves <= 0 or calls <= 0:
        return 0.0
    clk = 2.0 / m.clock_ghz
    sync_sc = (m.sync_us / 0.75) * clk
    bw_sc = 1.40 / m.stream_tbps
    setup = calls * INDEX_SETUP_US * sync_sc
    wave_u = INDEX_BASE_WAVE_US * clk + max(0, iters) * INDEX_ITER_SLOPE_US * bw_sc
    return setup + waves * wave_u


def allow_index_split(m: Machine, shadow_saved_us: float, *, extra_calls: int = 1) -> bool:
    """Forbid splitting BatchedIndexSelect across windows unless shadow savings beat setup."""
    clk = 2.0 / m.clock_ghz
    setup_tax = max(1, extra_calls) * INDEX_SETUP_US * (m.sync_us / 0.75) * clk
    return shadow_saved_us > setup_tax


def slot_combine_us(m: Machine, hbm_bytes: int, blocks: int) -> float:
    """Price SlotCombine mixed-RW HBM3 floor (0.67 TB/s) and per-block sync (~1.6 us/blk)."""
    if hbm_bytes <= 0 and blocks <= 0:
        return 0.0
    bw_sc = m.stream_tbps / 1.40
    sync_sc = (m.sync_us / 0.75) * (2.0 / m.clock_ghz)
    rw_floor = hbm_bytes / (SLOT_COMBINE_RW_TBPS * 1_048_576.0 * bw_sc)
    blk_floor = hbm_bytes / (m.gather_tbps * 1e6) + max(0, blocks) * SLOT_COMBINE_SYNC_US * sync_sc
    return max(rw_floor, blk_floor)


def plan_onesl_us(
    m: Machine,
    base_work_us: float,
    dispatches: int,
    active_slices: int,
    *,
    hbm_bytes: int = 0,
) -> float:
    """Price partial-slice PlanBuilder work plus serial OneSl dispatch overhead (~0.95 us)."""
    clk = 2.0 / m.clock_ghz
    sync_sc = (m.sync_us / 0.75) * clk
    util = min(1.0, max(1, active_slices) / max(1, m.slices_per_chip))
    work_u = max(0.0, base_work_us) * (m.tu_start_us / 0.6) / util
    disp_u = max(0, dispatches) * ONE_SLICE_DISPATCH_US * sync_sc
    hbm_u = (m.gather_start_us + hbm_bytes / (m.stream_tbps * 1e6)) if hbm_bytes > 0 else 0.0
    return work_u + disp_u + hbm_u


def dispatch_floor_us(spec: DispatchSpec, hbm_bytes: int, m: Machine) -> float:
    """Evaluate active timeline duration floor for a typed hardware dispatch specification."""
    match spec.kind:
        case DispatchKind.INDEX_SELECT:
            return index_select_us(m, spec.waves, spec.iters, calls=spec.calls)
        case DispatchKind.SLOT_COMBINE:
            return slot_combine_us(m, hbm_bytes, spec.blocks)
        case DispatchKind.PLAN_ONESL:
            return plan_onesl_us(
                m,
                spec.base_work_us,
                spec.dispatches,
                spec.active_slices,
                hbm_bytes=hbm_bytes,
            )
        case unreachable:
            assert_never(unreachable)
