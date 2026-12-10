"""Tests for live global Loop-as-Mapping CP-SAT vars, contention guards, and TCB determinism."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

from furiosa_opt_scheduler.api import SearchSpec, prove_interval_bounds, solve
from furiosa_opt_scheduler.ir.program import (
    ContractionShape,
    Engine,
    FrozenMapping,
    Op,
    OpRole,
    Program,
    ShapeTemplate,
    Space,
    TensorSpec,
)
from furiosa_opt_scheduler.machine.spec import Machine
from furiosa_opt_scheduler.search.proof.replay import replay_program_primal
from furiosa_opt_scheduler.search.solver.cpsat import SolveBudget, solve_schedule
from furiosa_opt_scheduler.search.space.cuts import CutCandidate, Step
from furiosa_opt_scheduler.search.space.ops import populate_all


def make_ts(
    vid: int,
    name: str,
    space: Space,
    dtype: str,
    axes: dict[str, int],
    nbytes: int,
    *,
    sh: ContractionShape | None = None,
    wb: int = 0,
    fp8: bool = False,
    fp4: bool = False,
) -> TensorSpec:
    return TensorSpec(
        vid,
        name,
        space,
        dtype,
        FrozenMapping(axes),
        nbytes,
        weight_bytes=wb,
        contraction=sh,
        fp8=fp8,
        fp4=fp4,
    )


def test_global_solver_selects_loop_axis_wave_and_prefix_variants() -> None:
    """Global CP-SAT actively chooses single_wave_1w, kn_outer, outer_prefix, and pingpong2/eo."""
    m = Machine()
    r, k, n = 64, 4096, 1024
    sh = ContractionShape(r, k, n, fp8=True)
    ts = {
        0: make_ts(0, "x", Space.DM, "fp8", {"Rows": r, "K": k}, r * k, fp8=True),
        1: make_ts(1, "w", Space.HBM, "fp8", {"K": k, "N": n}, k * n, wb=k * n, fp8=True),
        2: make_ts(2, "y", Space.DM, "bf16", {"Rows": r, "N": n}, r * n * 2, sh=sh),
        3: make_ts(3, "z", Space.DM, "bf16", {"Rows": 384, "D": 2048}, 384 * 2048 * 2),
        4: make_ts(4, "z_out", Space.DM, "bf16", {"Rows": 384, "D": 2048}, 384 * 2048 * 2),
        5: make_ts(5, "q", Space.DM, "bf16", {"Rows": 384, "Q": 2048}, 384 * 2048 * 2),
        6: make_ts(6, "kv", Space.HBM, "bf16", {"Rows": 384, "Ctx": 1024, "KV": 512}, 8_388_608),
        7: make_ts(7, "ao", Space.DM, "bf16", {"Rows": 384, "O": 2048}, 384 * 2048 * 2),
    }
    ops = (
        Op(
            "kn_proj",
            "mm",
            OpRole.PROJ,
            (0, 1),
            (2,),
            shape=sh,
            attrs=FrozenMapping({"allow_kn_outer": True}),
        ),
        Op(
            "pref_ve",
            "ve",
            OpRole.VE,
            (3,),
            (4,),
            attrs=FrozenMapping({"micro_tiles": 6}),
        ),
        Op(
            "span_attn",
            "attend",
            OpRole.ATTEND,
            (5, 6),
            (7,),
            attrs=FrozenMapping({"span_rounds": 6}),
        ),
    )
    prog = Program("loop_axes", (0, 1, 3, 5, 6), (2, 4, 7), ops, FrozenMapping(ts))
    pack = populate_all(prog, m)
    assert any(c.loop_mode == "kn_outer" for c in pack.raw["kn_proj"])
    assert any(c.loop_mode == "outer_axis_prefix" for c in pack.raw["pref_ve"])
    assert any(c.loop_mode == "unified_even_odd" for c in pack.raw["span_attn"])
    assert any(c.loop_mode == "serial_fallback" for c in pack.raw["span_attn"])
    assert any(c.loop_mode == "two_ahead_pingpong" for c in pack.raw["span_attn"])

    sol = solve(prog, SearchSpec(machine=m))
    assert sol.verdict.verified
    iv = prove_interval_bounds(prog, sol, m)
    assert iv.verified
    ve_c = next(c for c in pack.pruned["pref_ve"] if c.name == sol.chosen["pref_ve"])
    assert ve_c.loop_mode in ("outer_axis_prefix", "single_wave_1w")
    att_c = next(c for c in pack.pruned["span_attn"] if c.name == sol.chosen["span_attn"])
    assert att_c.loop_mode in ("two_ahead_pingpong", "unified_even_odd", "rotated_pipe")


def test_global_solver_selects_cross_stage_fusion_hoist_and_wave0_preland() -> None:
    """Cross-stage boundary fusion, keys_r(0) hoist, and wave-0 pre-land are TCB-verified."""
    m = Machine()
    r = 320
    sh_q = ContractionShape(r, 1024, 1024, fp8=True)
    sh_o = ContractionShape(r, 1024, 1024, fp8=True)
    ts = {
        0: make_ts(0, "x", Space.DM, "fp8", {"Rows": r, "K": 1024}, r * 1024, fp8=True),
        1: make_ts(1, "wq", Space.HBM, "fp8", {"K": 1024, "N": 1024}, 1024 * 1024, wb=1024 * 1024),
        2: make_ts(2, "q", Space.DM, "bf16", {"Rows": r, "Q": 1024}, r * 1024 * 2, sh=sh_q),
        3: make_ts(3, "kv", Space.HBM, "bf16", {"Rows": r, "Ctx": 1024, "KV": 512}, 4_194_304),
        4: make_ts(4, "ao", Space.DM, "bf16", {"Rows": r, "O": 1024}, r * 1024 * 2),
        5: make_ts(5, "wo", Space.HBM, "fp8", {"K": 1024, "N": 1024}, 1024 * 1024, wb=1024 * 1024),
        6: make_ts(6, "out", Space.DM, "bf16", {"Rows": r, "N": 1024}, r * 1024 * 2, sh=sh_o),
        7: make_ts(7, "mix", Space.DM, "bf16", {"Rows": r, "N": 1024}, r * 1024 * 2),
    }

    def build(blocked: bool) -> Program:
        attrs = FrozenMapping({"cross_stage_blocked": True}) if blocked else FrozenMapping()
        ops = (
            Op("q_proj", "mm", OpRole.PROJ, (0, 1), (2,), shape=sh_q, attrs=attrs),
            Op("attn", "attend", OpRole.ATTEND, (2, 3), (4,), attrs=attrs),
            Op("o_proj", "mm", OpRole.PROJ, (4, 5), (6,), shape=sh_o, attrs=attrs),
            Op("post_mix", "ve", OpRole.VE, (6,), (7,), attrs=attrs),
        )
        return Program("xstage", (0, 1, 3, 5), (7,), ops, FrozenMapping(ts))

    p_open = build(blocked=False)
    pack = populate_all(p_open, m)
    assert any(c.loop_mode == "cross_stage_hoist" for c in pack.raw["attn"])
    assert any(c.loop_mode == "wave0_preland" for c in pack.raw["attn"])
    assert any(c.loop_mode == "cross_stage_fuse" for c in pack.raw["post_mix"])

    sol_open = solve(p_open, SearchSpec(machine=m))
    sol_blk = solve(build(blocked=True), SearchSpec(machine=m))
    assert sol_open.verdict.verified and sol_blk.verdict.verified
    assert sol_open.upper_bound_us <= sol_blk.upper_bound_us + 1e-6


def test_global_solver_enforces_pe_code_budget_knapsack_constraint() -> None:
    """Explicit PE-6 <= pe_code_budget_bytes knapsack trades unrolled_hot vs rolled_cold."""
    ts = {
        0: make_ts(0, "x0", Space.DM, "bf16", {"Rows": 128, "D": 1024}, 128 * 1024 * 2),
        1: make_ts(1, "x1", Space.DM, "bf16", {"Rows": 128, "D": 1024}, 128 * 1024 * 2),
        2: make_ts(2, "x2", Space.DM, "bf16", {"Rows": 128, "D": 1024}, 128 * 1024 * 2),
        3: make_ts(3, "x3", Space.DM, "bf16", {"Rows": 128, "D": 1024}, 128 * 1024 * 2),
    }
    ops = (
        Op(
            "hot_dense",
            "ve",
            OpRole.VE,
            (0,),
            (1,),
            attrs=FrozenMapping(
                {"unroll_trips": 8, "unroll_code_bytes": 100_000, "rolled_code_bytes": 10_000}
            ),
        ),
        Op(
            "cold_heavy",
            "ve",
            OpRole.VE,
            (1,),
            (2,),
            attrs=FrozenMapping(
                {"unroll_trips": 2, "unroll_code_bytes": 300_000, "rolled_code_bytes": 10_000}
            ),
        ),
        Op(
            "mid_loop",
            "ve",
            OpRole.VE,
            (2,),
            (3,),
            attrs=FrozenMapping(
                {"unroll_trips": 4, "unroll_code_bytes": 100_000, "rolled_code_bytes": 10_000}
            ),
        ),
    )
    prog = Program("code_knapsack", (0,), (3,), ops, FrozenMapping(ts))

    m_wide = Machine(pe_code_budget_bytes=2_460_000)
    sol_wide = solve(prog, SearchSpec(machine=m_wide))
    assert sol_wide.verdict.verified
    pack_w = populate_all(prog, m_wide)
    assert (
        next(
            c for c in pack_w.pruned["hot_dense"] if c.name == sol_wide.chosen["hot_dense"]
        ).loop_mode
        == "unrolled_hot"
    )

    m_tight = Machine(pe_code_budget_bytes=220_000)
    sol_tight = solve(prog, SearchSpec(machine=m_tight))
    assert sol_tight.verdict.verified
    pack_t = populate_all(prog, m_tight)
    used_code = sum(
        next(c for c in pack_t.pruned[o.name] if c.name == sol_tight.chosen[o.name]).code_bytes
        for o in ops
    )
    assert used_code <= m_tight.pe_code_budget_bytes
    assert (
        next(
            c for c in pack_t.pruned["cold_heavy"] if c.name == sol_tight.chosen["cold_heavy"]
        ).loop_mode
        != "unrolled_hot"
    )

    over = replay_program_primal(prog, sol_wide.chosen, pack_t.pruned, m_tight)
    assert any("PE code size" in e for e in over.errors)


def test_global_solver_enforces_switch_and_trf_half_contention_exclusion() -> None:
    """CP-SAT avoids overlapping Main/Sub switch and same-half StoTrf/Main TRF hazards."""
    m = Machine()
    dm = ShapeTemplate(Space.DM, "bf16", (("Rows", 64), ("D", 256)), (), 512, 256, False, 32_768)
    ts = {
        0: make_ts(0, "a", Space.DM, "bf16", {"Rows": 64, "D": 256}, 32_768),
        1: make_ts(1, "b", Space.DM, "bf16", {"Rows": 64, "D": 256}, 32_768),
        2: make_ts(2, "ya", Space.DM, "bf16", {"Rows": 64, "D": 256}, 32_768),
        3: make_ts(3, "yb", Space.DM, "bf16", {"Rows": 64, "D": 256}, 32_768),
    }
    op_a = Op("op_main", "ve", OpRole.VE, (0,), (2,))
    op_b = Op("op_sub", "ve", OpRole.VE, (1,), (3,))
    prog = Program("contention_pair", (0, 1), (2, 3), (op_a, op_b), FrozenMapping(ts))

    c_main = CutCandidate(
        "m_trf0",
        "op_main",
        (dm,),
        (dm,),
        (Step("mac", Engine.MAIN, 10.0, (), (0,), 0, 0, True, 0),),
        (0,),
        2,
        32.0,
        4.0,
    )
    c_sub_conflict = CutCandidate(
        "s_trf0_sw",
        "op_sub",
        (dm,),
        (dm,),
        (Step("sto", Engine.SUB, 8.0, (), (0,), 0, 0, True, 0),),
        (0,),
        2,
        32.0,
        4.0,
    )
    c_sub_clean = CutCandidate(
        "s_trf1_nosw",
        "op_sub",
        (dm,),
        (dm,),
        (Step("sto", Engine.SUB, 9.0, (), (0,), 0, 0, False, 1),),
        (0,),
        2,
        32.0,
        4.0,
    )
    from furiosa_opt_scheduler.ir.dag import DagPoset

    out = solve_schedule(
        prog,
        (op_a, op_b),
        ((c_main,), (c_sub_conflict, c_sub_clean)),
        DagPoset.from_ops((op_a, op_b)),
        m,
        "dag",
        SolveBudget(time_limit_s=0.5),
        m.sram_pages,
    )
    assert out is not None
    assert out.chosen["op_sub"] == "s_trf1_nosw"
    rep = replay_program_primal(
        prog,
        out.chosen,
        {"op_main": (c_main,), "op_sub": (c_sub_conflict, c_sub_clean)},
        m,
        op_order=out.op_order,
    )
    assert rep.timeline is not None and rep.timeline.contention_us == 0.0


def test_grouped_contraction_wires_early_gather_and_dm_scatter_tradeoff() -> None:
    """Grouped contractions wire early_gather vs delayed and separate vs fused DM weight."""
    m = Machine()
    sh = ContractionShape(m=64, k=4096, n=1024, groups=8, fp4=True)
    ts = {
        0: make_ts(0, "x", Space.DM, "bf16", {"Rows": 64, "K": 4096}, 64 * 4096 * 2),
        1: make_ts(
            1,
            "w",
            Space.HBM,
            "fp4",
            {"G": 8, "K": 4096, "N": 1024},
            16_777_216,
            wb=16_777_216,
            fp4=True,
        ),
        2: make_ts(2, "y", Space.DM, "bf16", {"Rows": 64, "N": 1024}, 64 * 1024 * 2, sh=sh),
    }
    op = Op(
        "grp_mm",
        "mm",
        OpRole.PROJ,
        (0, 1),
        (2,),
        shape=sh,
        attrs=FrozenMapping(
            {
                "emit_delayed_gather": True,
                "fused_weight_bytes": 96 * 1024 * 1024,
                "separate_weight_bytes": 48 * 1024 * 1024,
                "base_live_dm_bytes": 136 * 1024 * 1024,
                "scatter_out_bytes": 16 * 1024 * 1024,
                "scatter_sums_bytes": 16 * 1024 * 1024,
            }
        ),
    )
    prog = Program("grp_laws", (0, 1), (2,), (op,), FrozenMapping(ts))
    pack = populate_all(prog, m)
    by_mode = {c.loop_mode: c for c in pack.raw["grp_mm"]}
    assert "separate_weight_overlap" in by_mode
    assert "fused_weight_serial" in by_mode
    assert by_mode["separate_weight_overlap"].cp_us() < by_mode["fused_weight_serial"].cp_us()
    if "early_gather" in by_mode and "delayed_gather" in by_mode:
        assert by_mode["early_gather"].cp_us() < by_mode["delayed_gather"].cp_us()


def test_compute_timeline_lb_invariant_across_pythonhashseed() -> None:
    """TCB compute_timeline_lb returns bit-for-bit identical L across PYTHONHASHSEED=1..5."""
    pkg_dir = Path(__file__).resolve().parents[2]
    script = """
from furiosa_opt_scheduler.ir.program import (
    ContractionShape, Fold, FrozenMapping, Op, OpRole, Program, Space, TensorSpec
)
from furiosa_opt_scheduler.machine.spec import Machine
from furiosa_opt_scheduler.search.proof.bound import compute_timeline_lb
from furiosa_opt_scheduler.search.space.ops import populate_all

m = Machine(chips=4)
sh1 = ContractionShape(256, 2048, 2048, fp8=True, sharded=True)
sh2 = ContractionShape(256, 2048, 2048, fp8=True, sharded=True)
ts = {
    0: TensorSpec(0, "x", Space.DM, "fp8", FrozenMapping({"Rows": 256, "K": 2048}), 524288),
    1: TensorSpec(
        1, "w1", Space.HBM, "fp8", FrozenMapping({"K": 2048, "N": 2048}), 4194304,
        weight_bytes=4194304, fp8=True,
    ),
    2: TensorSpec(
        2, "h1", Space.DM, "fp8", FrozenMapping({"Rows": 256, "N": 2048}), 524288,
        contraction=sh1, fp8=True,
    ),
    3: TensorSpec(
        3, "w2", Space.HBM, "fp8", FrozenMapping({"K": 2048, "N": 2048}), 4194304,
        weight_bytes=4194304, fp8=True,
    ),
    4: TensorSpec(
        4, "h2", Space.DM, "fp8", FrozenMapping({"Rows": 256, "N": 2048}), 524288,
        contraction=sh2, fp8=True,
    ),
    5: TensorSpec(5, "y", Space.DM, "fp8", FrozenMapping({"Rows": 256, "N": 2048}), 524288),
}
body = (
    Op("p1", "mm", OpRole.PROJ, (0, 1), (2,), shape=sh1),
    Op("p2", "mm", OpRole.PROJ, (2, 3), (4,), shape=sh2),
    Op("n1", "norm", OpRole.NORM, (4,), (5,)),
)
fold = Fold("L", "layer", 4, (0,), (0,), (5,), (5,), body)
prog = Program("det_fold", (0, 1, 3), (5,), (fold,), FrozenMapping(ts))
pack = populate_all(prog, m, chips=4)
print(f"{compute_timeline_lb(prog, pack.pruned, m, order_mode='dag'):.12f}")
"""
    vals = []
    for seed in ("1", "2", "3", "4", "5"):
        env = {**os.environ, "PYTHONHASHSEED": seed, "PYTHONPATH": str(pkg_dir)}
        out = subprocess.check_output([sys.executable, "-c", script], env=env, text=True).strip()
        vals.append(out)
    assert len(set(vals)) == 1, f"PYTHONHASHSEED drift detected: {vals}"
