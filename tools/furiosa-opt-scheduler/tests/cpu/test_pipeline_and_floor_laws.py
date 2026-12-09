"""Tests for 512-B paged gather, StoTrf hazard, cluster split, overlap, VE order, and DCE guard."""

from __future__ import annotations

import pytest

from furiosa_opt_scheduler import (
    CompFloorCheck,
    CompFloorStatus,
    DeltaInterval,
    DifferentialCheck,
    Interval,
    LawStatus,
    Machine,
    SpanCheck,
    VeStage,
)
from furiosa_opt_scheduler.ir.program import FrozenMapping, Op, OpRole, Program, Space, TensorSpec
from furiosa_opt_scheduler.ir.rlir import RlirCommand, RlirGraph
from furiosa_opt_scheduler.machine import laws
from furiosa_opt_scheduler.search.space.attend import attend_candidates


def test_random_512b_paged_gather_and_non_divisible_attend_indirect_floor() -> None:
    """512-B random paged gather (0.83 TB/s) matches silicon and attend prices non-divisible Q."""
    m = Machine()
    assert m.pe_slices == 64
    pair = m.interval_pair()
    p_lo = laws.indirect_dma_floor_overhead(pair.lo, 20_400_000, 0, random_512b_paged=True)
    p_nom = laws.indirect_dma_floor_overhead(m, 20_400_000, 0, random_512b_paged=True)
    p_hi = laws.indirect_dma_floor_overhead(pair.hi, 20_400_000, 0, random_512b_paged=True)
    assert p_lo.gather_us <= p_nom.gather_us <= p_hi.gather_us
    assert p_nom.overhead_ratio > 1.15
    p_sc = SpanCheck.evaluate(
        "paged_512b_gather", Interval(p_lo.gather_us, p_hi.gather_us), 25.3, wait_free=True
    )
    assert p_sc.status == LawStatus.CONSISTENT

    # Non-divisible attend rows (rows=48, tr=32) uses indirect DMA floor for Q instead of bulk.
    def attend_dma(rows: int) -> float:
        op = Op("a", "attend", OpRole.ATTEND, (0, 1), (2,))
        ts = {
            0: TensorSpec(
                0, "q", Space.DM, "bf16", FrozenMapping({"Rows": rows, "Q": 4096}), rows * 8192
            ),
            1: TensorSpec(1, "kv", Space.HBM, "bf16", FrozenMapping({"Rows": rows, "Ctx": 64}), 0),
            2: TensorSpec(
                2, "o", Space.DM, "bf16", FrozenMapping({"Rows": rows, "O": 4096}), rows * 8192
            ),
        }
        prog = Program(f"att_{rows}", (0, 1), (2,), (op,), FrozenMapping(ts))
        cand = next(c for c in attend_candidates(op, prog, m) if c.name == "attend_bf16_pv_t32_dm")
        return next(s.us for s in cand.steps if s.name == "kv_gather")

    assert attend_dma(48) > attend_dma(64)


def test_sotrf_concurrent_trf_hazard_and_cluster_split_prefix_serialization() -> None:
    """StoTrf flags live Main TRF corruption, adds 0.32 us/call, and cluster split adds +9.52 us."""
    m = Machine()
    pair = m.interval_pair()

    unsafe = laws.sotrf_trf_hazard(m, 5, main_trf_live=True, serialize_after_drop=False)
    assert unsafe.unsafe_corruption
    assert unsafe.lowering_overhead_us == pytest.approx(1.60, abs=1e-6)
    assert unsafe.reason == "concurrent_sotrf_corrupts_main_trf"

    safe_lo = laws.sotrf_trf_hazard(pair.lo, 5, main_trf_live=True, serialize_after_drop=True)
    safe_nom = laws.sotrf_trf_hazard(m, 5, main_trf_live=True, serialize_after_drop=True)
    safe_hi = laws.sotrf_trf_hazard(pair.hi, 5, main_trf_live=True, serialize_after_drop=True)
    assert not safe_nom.unsafe_corruption
    assert safe_nom.exposed_bcast_us == pytest.approx(4.87, abs=1e-6)
    assert safe_nom.total_penalty_us == pytest.approx(6.47, abs=1e-6)
    assert safe_lo.total_penalty_us <= safe_nom.total_penalty_us <= safe_hi.total_penalty_us

    net_delta = DeltaInterval(safe_lo.total_penalty_us - 2.5, safe_hi.total_penalty_us - 1.5)
    dc_sotrf = DifferentialCheck.from_abba(net_delta, (62.917, 67.324, 67.324, 62.917))
    assert dc_sotrf.status == LawStatus.CONSISTENT

    # Splitting a 40 MiB 2-cluster HBM<->DM transfer via cluster_tile prefix adds +9.52 us.
    sp_lo = laws.cluster_split_prefix_penalty_us(pair.lo, 41_943_040, active_clusters=2)
    sp_nom = laws.cluster_split_prefix_penalty_us(m, 41_943_040, active_clusters=2)
    sp_hi = laws.cluster_split_prefix_penalty_us(pair.hi, 41_943_040, active_clusters=2)
    assert sp_nom.serialized and sp_nom.prefer_unified
    assert sp_nom.penalty_us == pytest.approx(9.52, abs=1e-6)
    dc_split = DifferentialCheck.from_abba(
        DeltaInterval(sp_lo.penalty_us, sp_hi.penalty_us), (62.931, 72.452, 72.452, 62.931)
    )
    assert dc_split.status == LawStatus.CONSISTENT

    single_cl = laws.cluster_split_prefix_penalty_us(m, 41_943_040, active_clusters=1)
    assert not single_cl.serialized and single_cl.penalty_us == 0.0
    with pytest.raises(ValueError, match="byte_reduction_frac"):
        laws.cluster_split_prefix_penalty_us(m, 41_943_040, byte_reduction_frac=1.5)


def test_core_sync_gather_overlap_and_switch_broadcast_issuer_hold() -> None:
    """Gather under >=40 us Main hides 100%; Main+DMA before Broadcast1 overlaps all 3 engines."""
    m = Machine()
    stalled = laws.gather_overlap_placement(m, 12.0, queued_dma_us=21.2, active_contraction_us=0.0)
    hidden = laws.gather_overlap_placement(m, 12.0, queued_dma_us=0.0, active_contraction_us=49.9)
    assert stalled.exposed_stall_us == pytest.approx(33.2, abs=1e-6)
    assert not stalled.fully_hidden and stalled.placement == "stalled_behind_queued_dma"
    assert hidden.exposed_stall_us == 0.0
    assert hidden.hidden_us == pytest.approx(12.0, abs=1e-6)
    assert hidden.fully_hidden and hidden.placement == "hidden_under_long_contraction"

    saved = hidden.exposed_stall_us - stalled.exposed_stall_us
    dc_gather = DifferentialCheck.from_abba(
        DeltaInterval(saved - 3.0, saved + 3.0), (240.679, 207.744, 207.744, 240.679)
    )
    assert dc_gather.status == LawStatus.CONSISTENT

    # Switch Broadcast1 issuer hold: launching Main and next DMA before Broadcast1 overlaps all 3.
    ov_ok = laws.switch_broadcast_overlap_us(18.8, 10.4, 8.19)
    dma_after = laws.switch_broadcast_overlap_us(6.0, 10.4, 8.19, dma_before_bcast=False)
    main_after = laws.switch_broadcast_overlap_us(18.8, 10.4, 8.19, main_before_bcast=False)
    both_after = laws.switch_broadcast_overlap_us(
        18.8, 10.4, 8.19, dma_before_bcast=False, main_before_bcast=False
    )
    assert ov_ok.three_engine_overlapped and ov_ok.serialized_penalty_us == 0.0
    assert ov_ok.wall_us == pytest.approx(18.8)
    assert not dma_after.three_engine_overlapped
    assert dma_after.wall_us == pytest.approx(18.59)
    assert dma_after.serialized_penalty_us == pytest.approx(8.19)
    assert main_after.wall_us == pytest.approx(26.99)
    assert both_after.wall_us == pytest.approx(26.99)


def test_ve_stage_ordering_and_dce_guarded_compfloor_check() -> None:
    """VE enforces one-way Logic->Fxp->Clip; CompFloorCheck catches DCE on microbenchmarks."""
    m = Machine()
    assert laws.check_ve_stage_fusion(m, ()).required_passes == 0
    ok = laws.check_ve_stage_fusion(m, (VeStage.LOGIC, VeStage.FXP, VeStage.CLIP))
    assert ok.fusable_single_pass and ok.required_passes == 1 and ok.extra_pass_us == 0.0

    bad = laws.check_ve_stage_fusion(m, (VeStage.FXP, VeStage.CLIP, VeStage.LOGIC))
    assert not bad.fusable_single_pass
    assert bad.required_passes == 2
    assert bad.extra_pass_us == pytest.approx(m.tu_start_us, abs=1e-6)
    assert bad.reason == "clip_to_logic_loopback_forbidden"

    rev = laws.check_ve_stage_fusion(m, (VeStage.FXP, VeStage.LOGIC))
    assert not rev.fusable_single_pass and rev.reason == "backward_stage_order"

    # DCE guard catches dropped loop iterations (59.47 us vs 129.56 us baseline) and passes intact.
    dce = CompFloorCheck.evaluate("early_compfloor_dce", 129_560.0, 59_470.0)
    assert not dce.passed and dce.status == CompFloorStatus.DCE_DETECTED
    assert dce.preserved_ratio == pytest.approx(59_470.0 / 129_560.0, abs=1e-6)

    valid = CompFloorCheck.evaluate("early_compfloor_full", 129_560.0, 129_470.0)
    assert valid.passed and valid.status == CompFloorStatus.VALID

    def make_cmd(idx: int, ctx: str, end_cy: int) -> RlirCommand:
        return RlirCommand(
            idx,
            f"root/{idx}",
            "RenegadeCommand",
            ctx,
            "",
            0,
            end_cy,
            (),
            (),
            (),
            (),
            (),
            (),
            "TuExec",
        )

    g_base = RlirGraph(
        "v2", (make_cmd(0, "main", 64_000), make_cmd(1, "main", 65_560), make_cmd(2, "dma", 20_000))
    )
    g_dce = RlirGraph("v2", (make_cmd(0, "main", 59_470),))
    g_ok = RlirGraph("v2", (make_cmd(0, "main", 64_000), make_cmd(1, "main", 65_470)))
    assert (
        CompFloorCheck.from_rlir("rlir_dce", g_base, g_dce).status == CompFloorStatus.DCE_DETECTED
    )
    assert CompFloorCheck.from_rlir("rlir_ok", g_base, g_ok).status == CompFloorStatus.VALID


def test_pipeline_laws_preserve_machine_interval_monotonicity_and_json_roundtrip() -> None:
    """All net-new pipeline laws satisfy law(lo) <= law(nom) <= law(hi) and Machine JSON codec."""
    m = Machine(chips=4)
    assert Machine.from_json(m.to_dict()) == m
    pair = m.interval_pair()
    checks = (
        lambda x: (
            laws.indirect_dma_floor_overhead(x, 20_400_000, 0, random_512b_paged=True).gather_us
        ),
        lambda x: laws.sotrf_trf_hazard(x, 5, main_trf_live=True).total_penalty_us,
        lambda x: laws.cluster_split_prefix_penalty_us(x, 41_943_040, active_clusters=2).penalty_us,
        lambda x: (
            laws.gather_overlap_placement(
                x, laws.indirect_dma_floor_overhead(x, 11_025_000).gather_us, queued_dma_us=21.2
            ).exposed_stall_us
        ),
        lambda x: (
            laws.switch_broadcast_overlap_us(
                6.0,
                laws.indirect_dma_floor_overhead(x, 10_000_000).gather_us,
                x.sotrf_hazard_exposed_bcast_us,
                dma_before_bcast=False,
            ).wall_us
        ),
        lambda x: (
            laws.check_ve_stage_fusion(x, (VeStage.FXP, VeStage.CLIP, VeStage.LOGIC)).extra_pass_us
        ),
    )
    for fn in checks:
        lo_v, nom_v, hi_v = fn(pair.lo), fn(m), fn(pair.hi)
        assert lo_v <= nom_v + 1e-12
        assert nom_v <= hi_v + 1e-12
