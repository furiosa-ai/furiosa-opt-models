"""VPU narrow-reduce floor, Sub Broadcast01 fill, StoTrf DM arbitration, and tail accounting."""

from __future__ import annotations

from dataclasses import dataclass

from .link_laws import require_nonneg
from .spec import Machine


@dataclass(frozen=True, slots=True)
class VpuNarrowReduceCost:
    """Physical VPU 4-lane narrow-reduce plus multi-op logic recirculation floor."""

    alu_floor_us: float
    overhead_us: float
    total_us: float


@dataclass(frozen=True, slots=True)
class StoTrfArbitrationCost:
    """Sub StoTrf latency including concurrent Main DM read-port arbitration."""

    base_us: float
    arbitration_us: float
    total_us: float


@dataclass(frozen=True, slots=True)
class TailHeadCost:
    """Complete tail-head accounting combining VPU floor, AllGather, aux ops, arb, and spills."""

    tail_us: float
    spill_us: float
    arbitration_us: float
    total_us: float


@dataclass(frozen=True, slots=True)
class SubFillCost:
    """Broadcast01 fill latency on Main vs Sub plus early-gather CP-hold overhead."""

    fill_us: float
    cp_hold_us: float
    total_us: float


@dataclass(frozen=True, slots=True)
class VpuNarrowReduce:
    """4-lane IntraSliceReduce plus multi-op vector_logic recirculation chain floor."""

    per_slice_vecs: int
    reduce_passes: int
    logic_chain_ops: int = 3
    narrow_lanes: int = 4
    setup_us_per_pass: float = 0.0

    def __post_init__(self) -> None:
        require_nonneg(
            self.per_slice_vecs,
            self.reduce_passes - 1,
            self.logic_chain_ops,
            self.narrow_lanes - 1,
            self.setup_us_per_pass,
        )

    def evaluate(self, m: Machine) -> VpuNarrowReduceCost:
        """Price VPU narrow-reduce ALU floor and per-pass startup/sync overhead."""
        if self.narrow_lanes > m.ve_i32_reduce_width:
            raise ValueError(f"narrow_lanes must be <= {m.ve_i32_reduce_width}")
        lane_scale = m.ve_i32_reduce_width / self.narrow_lanes
        cy_per_vec = (
            m.vpu_narrow_reduce_cy * lane_scale + self.logic_chain_ops * m.vpu_logic_chain_cy
        )
        eff_cy_us = m.clock_ghz * 1000.0 * (m.main_values_ns / 4.0)
        alu_us = (self.reduce_passes * self.per_slice_vecs * cy_per_vec) / eff_cy_us
        oh_us = self.reduce_passes * (m.tu_start_us + m.sync_us + self.setup_us_per_pass)
        return VpuNarrowReduceCost(alu_us, oh_us, alu_us + oh_us)

    def cost(self, m: Machine) -> float:
        return self.evaluate(m).total_us


@dataclass(frozen=True, slots=True)
class StoTrfArbitration:
    """Sub::StoTrf DM read-port arbitration against concurrent Main DM reads."""

    slabs: float
    concurrent_main_dm_read: bool = True
    stationary: bool = False

    def __post_init__(self) -> None:
        require_nonneg(self.slabs)

    def evaluate(self, m: Machine) -> StoTrfArbitrationCost:
        """Add +3.6 us/slab arbitration when Sub::StoTrf overlaps Main DM reads."""
        base = self.slabs * (m.stationary_us if self.stationary else m.slab_us)
        arb = self.slabs * m.sto_trf_dm_arb_us_per_slab if self.concurrent_main_dm_read else 0.0
        return StoTrfArbitrationCost(base, arb, base + arb)

    def cost(self, m: Machine) -> float:
        return self.evaluate(m).total_us


@dataclass(frozen=True, slots=True)
class TailHeadAccounting:
    """Full tail-stage accounting preventing over-claimed HBM-spill-only savings."""

    core_work_us: float
    vpu_candidates_us: float
    select_allgather_us: float
    aux_tail_ops_us: float
    sto_trf_slabs: float = 0.0
    hbm_spill_bytes: int = 0
    base_us: float = 0.0

    def __post_init__(self) -> None:
        require_nonneg(
            self.core_work_us,
            self.vpu_candidates_us,
            self.select_allgather_us,
            self.aux_tail_ops_us,
            self.sto_trf_slabs,
            self.hbm_spill_bytes,
            self.base_us,
        )

    def evaluate(self, m: Machine) -> TailHeadCost:
        """Price tail stage including VPU floor, collective, aux ops, StoTrf arb, and spills."""
        arb = self.sto_trf_slabs * m.sto_trf_dm_arb_us_per_slab
        spill = (
            self.hbm_spill_bytes / (m.gather_tbps * 1e6)
            + self.hbm_spill_bytes / (m.stream_tbps * 1e6)
            if self.hbm_spill_bytes > 0
            else 0.0
        )
        tail = (
            self.core_work_us
            + self.vpu_candidates_us
            + self.select_allgather_us
            + self.aux_tail_ops_us
            + arb
            + spill
        )
        return TailHeadCost(tail, spill, arb, self.base_us + tail)

    def cost(self, m: Machine) -> float:
        return self.evaluate(m).total_us


@dataclass(frozen=True, slots=True)
class SubBroadcast01Fill:
    """Broadcast01 fill 2.6x slowdown on Sub plus early-gather CP-hold penalty."""

    main_fill_us: float
    on_sub: bool = False
    tiles: int = 1
    early_gather_tiles: int = 0
    early_gather_cp_hold_us: float = 18.4
    base_us: float = 0.0

    def __post_init__(self) -> None:
        require_nonneg(
            self.main_fill_us,
            self.tiles - 1,
            self.early_gather_tiles,
            self.early_gather_cp_hold_us,
            self.base_us,
        )

    def evaluate(self, m: Machine) -> SubFillCost:
        """Price Main vs Sub Broadcast01 fill and early-gather CP-hold overhead."""
        mult = m.sub_broadcast01_slowdown if self.on_sub else 1.0
        fill = self.tiles * self.main_fill_us * mult
        hold = self.early_gather_tiles * self.early_gather_cp_hold_us
        return SubFillCost(fill, hold, self.base_us + fill + hold)

    def cost(self, m: Machine) -> float:
        return self.evaluate(m).total_us
