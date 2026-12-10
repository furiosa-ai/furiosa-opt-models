"""General RNGD group gather-threshold, scalar queue, DM scatter-overlap, and prefix-fusion laws."""

from __future__ import annotations

from typing import Literal, NamedTuple

from .link_laws import require_nonneg
from .spec import Machine

EarlyGatherPlacement = Literal[
    "no_gather",
    "early_overlaps_restore_and_contraction",
    "delayed_spills_past_contraction",
    "long_contraction_hides_delayed",
    "contraction_hides_delayed",
]

DmTradeoffReason = Literal[
    "fused_overlaps_scatter",
    "fused_forces_serial_scatter",
    "fused_exceeds_dm_capacity",
    "separate_exceeds_dm_capacity",
]


class EarlyGatherThreshold(NamedTuple):
    short_contraction: bool
    prefer_early_gather: bool
    early_total_us: float
    delayed_total_us: float
    spill_us: float
    wall_us: float
    static_artifact_overridden: bool
    placement: EarlyGatherPlacement


class ScalarToSpmQueueCost(NamedTuple):
    scalar_ready_us: float
    optimal_ready_us: float
    stall_us: float
    queued_behind_gather: bool
    read_before_gather_ok: bool


class DmWeightScatterTradeoff(NamedTuple):
    fused_free_bytes: int
    separate_free_bytes: int
    fused_allows_overlap: bool
    separate_allows_overlap: bool
    fused_fits_serialized: bool
    serialized_scatter_penalty_us: float
    net_fused_delta_us: float
    prefer_separate_buffers: bool
    reason: DmTradeoffReason


class OuterAxisPrefixFusion(NamedTuple):
    mode: Literal["outer_axis_prefix", "rolled_micro_tile_loop"]
    fusable: bool
    micro_tiles: int
    rolled_overhead_us: float
    prefix_overhead_us: float
    saved_us: float
    code_bytes_saved: int
    dominates: bool


def early_gather_short_contraction_us(
    m: Machine,
    gather_us: float,
    restore_us: float,
    contraction_us: float,
    *,
    groups: int = 1,
    delay_after_contraction: bool = False,
    static_predicts_delay_win: bool = False,
) -> EarlyGatherThreshold:
    """Keep next-group weight gather at group start whenever contraction_us < gather_us."""
    require_nonneg(gather_us, restore_us, contraction_us, groups - 1)
    if gather_us == 0.0:
        base = groups * (restore_us + contraction_us)
        return EarlyGatherThreshold(False, False, base, base, 0.0, base, False, "no_gather")
    early_tot = groups * max(gather_us, restore_us + contraction_us)
    delayed_tot = groups * (restore_us + max(contraction_us, gather_us))
    spill = delayed_tot - early_tot
    short_c = contraction_us < gather_us
    prefer_early = short_c and spill > 0.0
    wall = delayed_tot if delay_after_contraction else early_tot
    if not short_c:
        tag: EarlyGatherPlacement = (
            "long_contraction_hides_delayed"
            if contraction_us >= m.long_contraction_hide_min_us
            else "contraction_hides_delayed"
        )
    elif delay_after_contraction:
        tag = "delayed_spills_past_contraction"
    else:
        tag = "early_overlaps_restore_and_contraction"
    return EarlyGatherThreshold(
        short_c,
        prefer_early,
        early_tot,
        delayed_tot,
        spill,
        wall,
        static_predicts_delay_win and spill > 0.0,
        tag,
    )


def to_spm_behind_inflight_gather_us(
    m: Machine,
    inflight_gather_us: float,
    *,
    elapsed_before_issue_us: float = 0.0,
    issued_after_gather: bool = True,
    needed_before_gather_done: bool = True,
    sites: int = 1,
    scalar_read_us: float | None = None,
) -> ScalarToSpmQueueCost:
    """Price scalar to_spm extent reads queued behind an in-flight DmaCommandGather."""
    sc = m.scalar_to_spm_us if scalar_read_us is None else scalar_read_us
    require_nonneg(inflight_gather_us, elapsed_before_issue_us, sc, sites - 1)
    opt_ready = max(elapsed_before_issue_us, sc)
    if not issued_after_gather or not needed_before_gather_done or inflight_gather_us == 0.0:
        return ScalarToSpmQueueCost(opt_ready, opt_ready, 0.0, False, True)
    queued_ready = max(elapsed_before_issue_us, inflight_gather_us) + sc
    stall = sites * max(0.0, queued_ready - opt_ready)
    queued = inflight_gather_us > elapsed_before_issue_us
    return ScalarToSpmQueueCost(queued_ready, opt_ready, stall, queued, not queued)


def dm_weight_scatter_tradeoff(
    m: Machine,
    base_live_bytes: int,
    separate_weight_bytes: int,
    fused_weight_bytes: int,
    *,
    out_bytes: int,
    sums_bytes: int,
    scatter_us: float,
    fused_compute_saving_us: float = 0.0,
) -> DmWeightScatterTradeoff:
    """Compare fused vs separate DM weight buffers when DM headroom constrains scatter overlap."""
    require_nonneg(
        base_live_bytes,
        separate_weight_bytes,
        fused_weight_bytes,
        out_bytes,
        sums_bytes,
        scatter_us,
        fused_compute_saving_us,
    )
    dm_cap = m.dm_bytes
    fused_free = dm_cap - (base_live_bytes + fused_weight_bytes)
    sep_free = dm_cap - (base_live_bytes + separate_weight_bytes)
    overlap_need = out_bytes + sums_bytes
    serial_need = max(out_bytes, sums_bytes)
    fused_ov = fused_free >= overlap_need
    sep_ov = sep_free >= overlap_need
    fused_ser = fused_free >= serial_need
    sep_fits = sep_free >= serial_need
    if not sep_fits:
        return DmWeightScatterTradeoff(
            fused_free,
            sep_free,
            fused_ov,
            False,
            fused_ser,
            0.0 if fused_ov else scatter_us,
            -fused_compute_saving_us,
            False,
            "separate_exceeds_dm_capacity",
        )
    if not fused_ser:
        return DmWeightScatterTradeoff(
            fused_free,
            sep_free,
            False,
            sep_ov,
            False,
            scatter_us,
            scatter_us - fused_compute_saving_us,
            True,
            "fused_exceeds_dm_capacity",
        )
    if fused_ov:
        return DmWeightScatterTradeoff(
            fused_free,
            sep_free,
            True,
            sep_ov,
            True,
            0.0,
            -fused_compute_saving_us,
            False,
            "fused_overlaps_scatter",
        )
    net = (scatter_us if sep_ov else 0.0) - fused_compute_saving_us
    return DmWeightScatterTradeoff(
        fused_free,
        sep_free,
        False,
        sep_ov,
        True,
        scatter_us,
        net,
        sep_ov and net > 0.0,
        "fused_forces_serial_scatter",
    )


def outer_axis_prefix_fusion_us(
    m: Machine,
    micro_tiles: int,
    *,
    outer_axis_in_dm: bool = True,
    layers: int = 1,
    code_bytes_per_layer: int = 2_568,
    per_tile_overhead_us: float | None = None,
) -> OuterAxisPrefixFusion:
    """Compare single outer-axis prefix commit+store pass vs rolled micro-tile loop."""
    tile_oh = (
        m.micro_tile_loop_overhead_us if per_tile_overhead_us is None else per_tile_overhead_us
    )
    require_nonneg(micro_tiles, layers - 1, code_bytes_per_layer, tile_oh)
    rolled = layers * micro_tiles * tile_oh
    if not outer_axis_in_dm or micro_tiles <= 1:
        return OuterAxisPrefixFusion(
            "rolled_micro_tile_loop",
            outer_axis_in_dm,
            micro_tiles,
            rolled,
            rolled,
            0.0,
            0,
            False,
        )
    prefix = layers * tile_oh
    saved = rolled - prefix
    return OuterAxisPrefixFusion(
        "outer_axis_prefix",
        True,
        micro_tiles,
        rolled,
        prefix,
        saved,
        layers * code_bytes_per_layer,
        saved > 0.0,
    )
