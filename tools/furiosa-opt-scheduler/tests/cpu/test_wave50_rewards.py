"""Active-engine and RLIR tests for BatchedIndexSelect, SlotCombine, VE 2-VRF, and OneSl Plan."""

from __future__ import annotations

import pytest

import furiosa_opt_scheduler as fos
from furiosa_opt_scheduler.cost.dispatch import (
    INDEX_ITER_SLOPE_US,
    INDEX_SETUP_US,
    allow_index_split,
)
from furiosa_opt_scheduler.cost.timeline import (
    DispatchKind,
    DispatchSpec,
    TimelineStep,
    simulate_timeline,
)
from furiosa_opt_scheduler.ir.program import (
    Engine,
    FrozenMapping,
    Op,
    OpRole,
    Program,
    Space,
    TensorSpec,
)
from furiosa_opt_scheduler.ir.rlir import RlirCommand, RlirGraph
from furiosa_opt_scheduler.machine.spec import Machine
from furiosa_opt_scheduler.search.proof.rlir_defects import DefectKind
from furiosa_opt_scheduler.search.proof.rlir_verify import detect_defects
from furiosa_opt_scheduler.search.space.fusion import detect_fusable_ops


def test_index_select_setup_slope_and_split_guard() -> None:
    """BatchedIndexSelect charges 35 us/call setup + 10.6 us/wave/iter and guards splits."""
    m = Machine(chips=4)
    st_4p0_i1 = (
        TimelineStep(
            "idx_4p0",
            Engine.DMA,
            0.0,
            (),
            dispatch=DispatchSpec(DispatchKind.INDEX_SELECT, waves=4, iters=1, calls=1),
        ),
    )
    st_4p0_i2 = (
        TimelineStep(
            "idx_4p0_i2",
            Engine.DMA,
            0.0,
            (),
            dispatch=DispatchSpec(DispatchKind.INDEX_SELECT, waves=4, iters=2, calls=1),
        ),
    )
    st_3p1_i1 = (
        TimelineStep(
            "idx_w3",
            Engine.DMA,
            0.0,
            (),
            dispatch=DispatchSpec(DispatchKind.INDEX_SELECT, waves=3, iters=1, calls=1),
        ),
        TimelineStep(
            "idx_w1",
            Engine.DMA,
            0.0,
            (0,),
            dispatch=DispatchSpec(DispatchKind.INDEX_SELECT, waves=1, iters=1, calls=1),
        ),
    )
    u_4p0_i1 = simulate_timeline(st_4p0_i1, m).makespan_us
    u_4p0_i2 = simulate_timeline(st_4p0_i2, m).makespan_us
    u_3p1_i1 = simulate_timeline(st_3p1_i1, m).makespan_us

    assert u_4p0_i1 < u_3p1_i1
    assert u_3p1_i1 - u_4p0_i1 == pytest.approx(INDEX_SETUP_US)
    assert u_4p0_i2 - u_4p0_i1 == pytest.approx(4 * INDEX_ITER_SLOPE_US)
    assert not allow_index_split(m, 34.0)
    assert allow_index_split(m, 40.0)

    ts = {
        0: TensorSpec(0, "kv", Space.HBM, "fp8", FrozenMapping({"K": 256, "D": 8192}), 8_388_608),
        1: TensorSpec(1, "sel", Space.DM, "fp8", FrozenMapping({"K": 256, "D": 8192}), 8_388_608),
    }
    for saved, want in ((20.0, "index_select_single"), (50.0, "index_select_split")):
        op = Op(
            "idx_sel",
            "dmagather",
            OpRole.GATHER,
            (0,),
            (1,),
            attrs=FrozenMapping(
                {
                    "batched_index_select": True,
                    "index_select_waves": 4,
                    "index_select_iters": 1,
                    "index_split_calls": 2,
                    "index_shadow_saved_us": saved,
                    "transfer_nbytes": 8_388_608,
                }
            ),
        )
        prog = Program(f"idx_{int(saved)}", (0,), (1,), (op,), FrozenMapping(ts), chips_hint=4)
        sol = fos.solve(prog, fos.SearchSpec(machine=m, chips=4))
        assert sol.verdict.verified
        assert sol.chosen["idx_sel"] == want


def test_slot_combine_bw_sync_and_blk128_dominance() -> None:
    """SlotCombine charges 0.67 TB/s mixed-RW + 1.6 us/blk; CombBlk=128 beats 64 for rows>=256."""
    m = Machine(chips=4)
    st_128 = (
        TimelineStep(
            "comb128",
            Engine.DMA,
            0.0,
            (),
            0,
            56 * 1024 * 1024,
            dispatch=DispatchSpec(DispatchKind.SLOT_COMBINE, blocks=16),
        ),
    )
    st_64 = (
        TimelineStep(
            "comb64",
            Engine.DMA,
            0.0,
            (),
            0,
            49 * 1024 * 1024,
            dispatch=DispatchSpec(DispatchKind.SLOT_COMBINE, blocks=28),
        ),
    )
    u_128 = simulate_timeline(st_128, m).makespan_us
    u_64 = simulate_timeline(st_64, m).makespan_us
    assert 82.0 <= u_128 <= 86.0
    assert u_128 < u_64

    for local_rows, want in (
        (64, "combine_slot_blk64"),
        (256, "combine_slot_blk128"),
        (320, "combine_slot_blk128"),
        (448, "combine_slot_blk128"),
    ):
        nb = local_rows * 2048 * 2
        op = Op(
            "comb",
            "expert_combine",
            OpRole.OTHER,
            (0,),
            (1,),
            attrs=FrozenMapping(
                {
                    "moe_leaf": "combine",
                    "slot_combine_blk_search": True,
                    "live_rows": local_rows,
                    "combine_shards": 4,
                }
            ),
        )
        ts = {
            0: TensorSpec(0, "x", Space.HBM, "bf16", FrozenMapping({"Rows": local_rows}), nb),
            1: TensorSpec(1, "y", Space.HBM, "bf16", FrozenMapping({"Rows": local_rows}), nb),
        }
        prog = Program(f"sc_{local_rows}", (0,), (1,), (op,), FrozenMapping(ts), chips_hint=4)
        sol = fos.solve(prog, fos.SearchSpec(machine=m, chips=4))
        assert sol.verdict.verified
        assert sol.chosen["comb"] == want


def test_ve_two_vrf_operand_limit_in_fusion_and_rlir() -> None:
    """VE fusion rejects >2 distinct VRF operands and RLIR flags ve_vrf_slots_exceeded."""
    m = Machine(chips=1)

    def build_add_norm(vrf_count: int) -> Program:
        nb = 64 * 256 * 2
        ts: dict[int, TensorSpec] = {
            0: TensorSpec(0, "x", Space.DM, "bf16", FrozenMapping({"Rows": 64, "H": 256}), nb),
            1: TensorSpec(1, "y", Space.DM, "bf16", FrozenMapping({"Rows": 64, "H": 256}), nb),
            2: TensorSpec(2, "mid", Space.DM, "bf16", FrozenMapping({"Rows": 64, "H": 256}), nb),
            3: TensorSpec(3, "out", Space.DM, "bf16", FrozenMapping({"Rows": 64, "H": 256}), nb),
        }
        vrf_ids: list[int] = []
        for idx in range(vrf_count):
            vid = 10 + idx
            ts[vid] = TensorSpec(
                vid, f"vrf{idx}", Space.VRF, "bf16", FrozenMapping({"H": 256}), 512
            )
            vrf_ids.append(vid)
        add_op = Op("add0", "add", OpRole.ADD, (0, 1, *vrf_ids[:1]), (2,))
        norm_op = Op("norm0", "rms_norm", OpRole.NORM, (2, *vrf_ids[1:]), (3,))
        return Program(
            f"ve_vrf_{vrf_count}",
            (0, 1, *vrf_ids),
            (3,),
            (add_op, norm_op),
            FrozenMapping(ts),
        )

    p_ok = build_add_norm(2)
    p_bad = build_add_norm(3)
    assert "norm0" in detect_fusable_ops(p_ok).norms
    assert "norm0" not in detect_fusable_ops(p_bad).norms

    sol_ok = fos.solve(p_ok, fos.SearchSpec(machine=m))
    sol_bad = fos.solve(p_bad, fos.SearchSpec(machine=m))
    assert sol_ok.verdict.verified and sol_bad.verdict.verified
    assert "fused" in sol_ok.chosen["norm0"]
    assert "fused" not in sol_bad.chosen["norm0"]

    # Single VE op exceeding 2 distinct VRF operands pays 2x multi-pass VE cost.
    nb = 64 * 256 * 2
    ts_s = {
        0: TensorSpec(0, "a", Space.DM, "bf16", FrozenMapping({"Rows": 64, "H": 256}), nb),
        1: TensorSpec(1, "b", Space.DM, "bf16", FrozenMapping({"Rows": 64, "H": 256}), nb),
    }
    sol_2 = fos.solve(
        Program(
            "ve_single_2",
            (0,),
            (1,),
            (
                Op(
                    "ve0",
                    "ve",
                    OpRole.VE,
                    (0,),
                    (1,),
                    attrs=FrozenMapping({"distinct_vrf_operands": 2}),
                ),
            ),
            FrozenMapping(ts_s),
        ),
        fos.SearchSpec(machine=m),
    )
    sol_3 = fos.solve(
        Program(
            "ve_single_3",
            (0,),
            (1,),
            (
                Op(
                    "ve0",
                    "ve",
                    OpRole.VE,
                    (0,),
                    (1,),
                    attrs=FrozenMapping({"distinct_vrf_operands": 3}),
                ),
            ),
            FrozenMapping(ts_s),
        ),
        fos.SearchSpec(machine=m),
    )
    assert sol_2.verdict.verified and sol_3.verdict.verified
    assert sol_3.upper_bound_us > sol_2.upper_bound_us * 1.8

    # RLIR verifier flags distinct_vrf_operands > 2 and passes <= 2.
    bad_g = RlirGraph(
        schema="1.0",
        commands=(
            RlirCommand(
                0,
                "root/ve0",
                "Renegade::TuExec",
                "Main",
                "vec_pair",
                0,
                2_000,
                (),
                (),
                (),
                (),
                (),
                (),
                "distinct_vrf_operands=3",
            ),
        ),
    )
    ok_g = RlirGraph(
        schema="1.0",
        commands=(
            RlirCommand(
                0,
                "root/ve0",
                "Renegade::TuExec",
                "Main",
                "vec_pair",
                0,
                2_000,
                (),
                (),
                (),
                (),
                (),
                (),
                "distinct_vrf_operands=2",
            ),
        ),
    )
    assert any(d.kind == DefectKind.VE_VRF_SLOTS_EXCEEDED for d in detect_defects(bad_g, m))
    assert not any(d.kind == DefectKind.VE_VRF_SLOTS_EXCEEDED for d in detect_defects(ok_g, m))


def test_plan_builder_onesl_dispatch_and_partial_slice_floor() -> None:
    """PlanBuilder charges ~0.95 us/dispatch OneSl overhead + 64/512 active-slice utilization."""
    m = Machine(chips=4)
    st_copy = (
        TimelineStep(
            "plan64_copy",
            Engine.MAIN,
            0.0,
            (),
            0,
            768 * 1024,
            dispatch=DispatchSpec(
                DispatchKind.PLAN_ONESL, dispatches=42, active_slices=64, base_work_us=10.5
            ),
        ),
    )
    st_nocopy = (
        TimelineStep(
            "plan64_nocopy",
            Engine.MAIN,
            0.0,
            (),
            0,
            0,
            dispatch=DispatchSpec(
                DispatchKind.PLAN_ONESL, dispatches=42, active_slices=64, base_work_us=10.5
            ),
        ),
    )
    st_full = (
        TimelineStep(
            "plan512_full",
            Engine.MAIN,
            0.0,
            (),
            0,
            0,
            dispatch=DispatchSpec(
                DispatchKind.PLAN_ONESL, dispatches=0, active_slices=512, base_work_us=10.5
            ),
        ),
    )
    u_copy = simulate_timeline(st_copy, m).makespan_us
    u_nocopy = simulate_timeline(st_nocopy, m).makespan_us
    u_full = simulate_timeline(st_full, m).makespan_us

    assert 122.0 <= u_copy <= 128.0
    assert 1.0 <= (u_copy - u_nocopy) <= 2.0
    assert u_full < u_nocopy / 8.0

    nb = 448 * 256
    ts = {
        0: TensorSpec(0, "logits", Space.DM, "bf16", FrozenMapping({"Rows": 448}), nb),
        1: TensorSpec(1, "plan", Space.DM, "bf16", FrozenMapping({"Rows": 448}), nb),
    }
    op_part = Op(
        "rp",
        "route_plan",
        OpRole.OTHER,
        (0,),
        (1,),
        attrs=FrozenMapping(
            {
                "one_slice_dispatches": 42,
                "plan_active_slices": 64,
                "plan_base_work_us": 10.5,
                "plan_copy_bytes": 768 * 1024,
            }
        ),
    )
    sol_part = fos.solve(
        Program("rp_part", (0,), (1,), (op_part,), FrozenMapping(ts), chips_hint=4),
        fos.SearchSpec(machine=m, chips=4),
    )
    assert sol_part.verdict.verified
    assert sol_part.chosen["rp"] == "route_plan_onesl_partial"
    assert sol_part.lower_bound_us >= 120.0

    op_full = Op(
        "rp",
        "route_plan",
        OpRole.OTHER,
        (0,),
        (1,),
        attrs=FrozenMapping(
            {
                "one_slice_dispatches": 42,
                "plan_active_slices": 64,
                "plan_base_work_us": 10.5,
                "allow_full_slice_plan": True,
            }
        ),
    )
    sol_full = fos.solve(
        Program("rp_full", (0,), (1,), (op_full,), FrozenMapping(ts), chips_hint=4),
        fos.SearchSpec(machine=m, chips=4),
    )
    assert sol_full.verdict.verified
    assert sol_full.chosen["rp"] == "route_plan_full_slice"
    assert sol_full.lower_bound_us < sol_part.lower_bound_us / 5.0
