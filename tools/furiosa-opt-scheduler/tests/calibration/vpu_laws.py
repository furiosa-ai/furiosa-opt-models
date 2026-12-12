"""VPU narrow-reduce floor, Sub Broadcast01 fill, StoTrf DM arbitration, and tail accounting."""

from __future__ import annotations

from dataclasses import dataclass

from furiosa_opt_scheduler.machine.link_laws import require_nonneg
from furiosa_opt_scheduler.machine.spec import Machine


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


@dataclass(frozen=True, slots=True)
class SubDmBandwidthGuardCost:
    """Steady-trip exposure and TU utilization under the Sub DM-bandwidth starvation guard."""

    bandwidth_guarded: bool
    register_exposed_us: float
    score_exposed_us: float
    trip_us: float
    tu_utilization: float
    total_us: float


@dataclass(frozen=True, slots=True)
class SubDmBandwidthGuard:
    """Price Sub-context TRF fills under concurrent Main + DMA DM-bandwidth starvation guard."""

    compute_a_us: float
    compute_b_us: float
    main_fill_us: float = 0.70
    sub_fill_us: float = 2.33
    register_on_sub: bool = False
    score_on_sub: bool = True
    concurrent_dma_active: bool = True
    carried_trf_hole_reuse: bool = True
    carried_wait_us: float = 2.20
    trips: int = 1
    base_us: float = 0.0

    def __post_init__(self) -> None:
        require_nonneg(
            self.compute_a_us,
            self.compute_b_us,
            self.main_fill_us,
            self.sub_fill_us,
            self.carried_wait_us,
            self.trips - 1,
            self.base_us,
        )

    def evaluate(self, m: Machine) -> SubDmBandwidthGuardCost:
        """Serialize RegisterSub under concurrent DMA while hiding LoadScoreSub on carried hole."""
        scale = 4.0 / m.main_values_ns
        bw_guarded = self.register_on_sub and self.concurrent_dma_active
        reg_exp = (
            self.sub_fill_us if bw_guarded else (0.0 if self.register_on_sub else self.main_fill_us)
        ) * scale
        if self.score_on_sub:
            score_exp = (
                0.0 if self.carried_trf_hole_reuse else min(self.sub_fill_us, self.carried_wait_us)
            ) * scale
        else:
            score_exp = self.main_fill_us * scale
        tu_us = (self.compute_a_us + self.compute_b_us) * scale
        trip_us = tu_us + reg_exp + score_exp
        util = tu_us / trip_us if trip_us > 0.0 else 0.0
        return SubDmBandwidthGuardCost(
            bandwidth_guarded=bw_guarded,
            register_exposed_us=reg_exp,
            score_exposed_us=score_exp,
            trip_us=trip_us,
            tu_utilization=util,
            total_us=self.base_us + self.trips * trip_us,
        )

    def cost(self, m: Machine) -> float:
        return self.evaluate(m).total_us
