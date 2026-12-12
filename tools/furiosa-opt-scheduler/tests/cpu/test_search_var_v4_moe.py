"""RED->GREEN verification for search variable V4: 5-regime MoE, Shared||Routed, TDMA combine."""

from __future__ import annotations

from furiosa_opt_scheduler import api
from furiosa_opt_scheduler.ir.program import (
    ContractionShape,
    FrozenMapping,
    Op,
    OpRole,
    Program,
    Space,
    TensorSpec,
)
from furiosa_opt_scheduler.machine.spec import Machine
from furiosa_opt_scheduler.search.codegen.leaf_branch import build_multicell_schedule
from furiosa_opt_scheduler.search.codegen.mapping_expr import has_axis_expr
from furiosa_opt_scheduler.search.codegen.schedule_ir import (
    BeginStmt,
    BranchStmt,
    ConvertStmt,
    ForStmt,
    RunStmt,
    ScheduleStmt,
)
from furiosa_opt_scheduler.search.proof.replay import replay_program_primal
from furiosa_opt_scheduler.search.solver.multicell import (
    HardwareConstraint,
    prove_multicell_optimal,
)
from furiosa_opt_scheduler.search.space.moe_regimes import MoeRegime
from furiosa_opt_scheduler.search.space.ops import populate_all


def build_atomic_moe_prog(
    rows: int,
    *,
    chips: int = 2,
    experts: int = 256,
    hidden: int = 2048,
    inter: int = 512,
    top_k: int = 8,
    split_combine: bool = False,
    with_shared: bool = False,
    serial_shared: bool = False,
) -> Program:
    """Build a model-agnostic 4-leaf atomic MoE program (optionally with SharedExpert sibling)."""
    act_nb = rows * hidden * 2
    rt_nb = rows * top_k * 4
    w_moe_nb = experts * hidden * inter * 3 // max(1, chips)
    sh_moe = ContractionShape(rows, hidden, inter, groups=experts, fp8=True)
    ts: dict[int, TensorSpec] = {
        0: TensorSpec(
            0, "norm_dm", Space.DM, "bf16", FrozenMapping({"Rows": rows, "Hidden": hidden}), act_nb
        ),
        1: TensorSpec(
            1,
            "experts.weight",
            Space.HBM,
            "fp8",
            FrozenMapping({"Experts": experts, "Hidden": hidden, "Inter": inter}),
            w_moe_nb,
            weight_bytes=w_moe_nb,
            fp8=True,
        ),
        2: TensorSpec(
            2, "routes", Space.DM, "bf16", FrozenMapping({"Rows": rows, "TopK": top_k}), rt_nb
        ),
        3: TensorSpec(
            3, "plan", Space.DM, "bf16", FrozenMapping({"Rows": rows, "TopK": top_k}), rt_nb
        ),
        4: TensorSpec(
            4,
            "moe_out",
            Space.DM,
            "bf16",
            FrozenMapping({"Rows": rows, "Hidden": hidden}),
            act_nb,
            contraction=sh_moe,
        ),
        5: TensorSpec(
            5, "combined", Space.DM, "bf16", FrozenMapping({"Rows": rows, "Hidden": hidden}), act_nb
        ),
    }
    common = {
        "live_rows": rows,
        "experts": experts,
        "hidden": hidden,
        "inter": inter,
        "top_k": top_k,
    }
    inputs = [0, 1]
    ops: list[Op] = [
        Op(
            "router",
            "softmax_topk_router",
            OpRole.VE,
            (0,),
            (2,),
            attrs=FrozenMapping({**common, "moe_leaf": "router"}),
        ),
        Op(
            "route_plan",
            "route_plan",
            OpRole.VE,
            (2,),
            (3,),
            attrs=FrozenMapping({**common, "moe_leaf": "route_plan"}),
        ),
        Op(
            "experts",
            "grouped_expert_ffn",
            OpRole.PROJ,
            (0, 3, 1),
            (4,),
            shape=sh_moe,
            attrs=FrozenMapping({**common, "moe_leaf": "ffn"}),
        ),
    ]
    comb_ins: list[int] = [4, 2]
    if with_shared:
        sh_gu_shape = ContractionShape(rows, hidden, inter * 2, fp8=True)
        sh_dn_shape = ContractionShape(rows, inter, hidden, fp8=True)
        gu_wb = hidden * inter * 2 // max(1, chips)
        dn_wb = inter * hidden // max(1, chips)
        ts[10] = TensorSpec(
            10,
            "shared_gate_up.weight",
            Space.HBM,
            "fp8",
            FrozenMapping({"Hidden": hidden, "Inter2": inter * 2}),
            gu_wb,
            weight_bytes=gu_wb,
            fp8=True,
        )
        ts[11] = TensorSpec(
            11,
            "shared_down.weight",
            Space.HBM,
            "fp8",
            FrozenMapping({"Inter": inter, "Hidden": hidden}),
            dn_wb,
            weight_bytes=dn_wb,
            fp8=True,
        )
        ts[12] = TensorSpec(
            12,
            "sh_gu",
            Space.DM,
            "bf16",
            FrozenMapping({"Rows": rows, "Inter2": inter * 2}),
            rows * inter * 4,
            contraction=sh_gu_shape,
        )
        ts[13] = TensorSpec(
            13,
            "sh_act",
            Space.DM,
            "bf16",
            FrozenMapping({"Rows": rows, "Inter": inter}),
            rows * inter * 2,
        )
        ts[14] = TensorSpec(
            14,
            "sh_dn",
            Space.DM,
            "bf16",
            FrozenMapping({"Rows": rows, "Hidden": hidden}),
            act_nb,
            contraction=sh_dn_shape,
        )
        inputs.extend((10, 11))
        sh_in = 4 if serial_shared else 0
        ops.extend(
            (
                Op("shared_gate_up", "mm", OpRole.PROJ, (sh_in, 10), (12,), shape=sh_gu_shape),
                Op("shared_swiglu", "act", OpRole.ACT, (12,), (13,)),
                Op("shared_down", "mm", OpRole.PROJ, (13, 11), (14,), shape=sh_dn_shape),
            )
        )
        comb_ins.append(14)

    if split_combine:
        ts[6] = TensorSpec(
            6,
            "peer_half",
            Space.DM,
            "bf16",
            FrozenMapping({"Rows": rows, "Hidden": hidden}),
            act_nb,
        )
        ops.append(
            Op(
                "combine_begin",
                "expert_combine",
                OpRole.PCIE,
                tuple(comb_ins),
                (6,),
                attrs=FrozenMapping(
                    {**common, "moe_leaf": "combine", "phase": "begin", "pair_with": "combine"}
                ),
            )
        )
        ops.append(
            Op(
                "combine_finish",
                "add_peer",
                OpRole.ADD,
                (4, 6),
                (5,),
                attrs=FrozenMapping({"phase": "finish", "pair_with": "combine"}),
            )
        )
    else:
        ops.append(
            Op(
                "combine",
                "expert_combine",
                OpRole.OTHER,
                tuple(comb_ins),
                (5,),
                attrs=FrozenMapping({**common, "moe_leaf": "combine"}),
            )
        )
    return Program(
        f"moe_r{rows}", tuple(inputs), (5,), tuple(ops), FrozenMapping(ts), chips_hint=chips
    )


def collect_stmts(
    stmts: list[ScheduleStmt],
) -> tuple[list[RunStmt], list[BeginStmt], list[ConvertStmt], list[BranchStmt], list[ForStmt]]:
    runs: list[RunStmt] = []
    begins: list[BeginStmt] = []
    convs: list[ConvertStmt] = []
    branches: list[BranchStmt] = []
    loops: list[ForStmt] = []

    def walk(body: list[ScheduleStmt]) -> None:
        for st in body:
            if isinstance(st, RunStmt):
                runs.append(st)
            elif isinstance(st, BeginStmt):
                begins.append(st)
            elif isinstance(st, ConvertStmt):
                convs.append(st)
            elif isinstance(st, BranchStmt):
                branches.append(st)
                walk(st.then_body)
                walk(st.else_body)
            elif isinstance(st, ForStmt):
                loops.append(st)
                walk(st.body)

    walk(stmts)
    return runs, begins, convs, branches, loops


def test_v4_five_moe_regimes_distinct_mappings_elided_plan_and_tdma_combine() -> None:
    """fos.solve picks all 5 MoE regimes across R={1,8,64,128,512}, elides plan<=8, uses TDMA."""
    m = Machine(chips=2)
    expected = (
        (1, MoeRegime.SLICE_R1.value, True),
        (8, MoeRegime.DIRECT_R8.value, True),
        (64, MoeRegime.WAVE_R64.value, False),
        (128, MoeRegime.WAVE_R256.value, False),
        (512, MoeRegime.HYBRID_R512.value, False),
    )
    expert_maps: set[str] = set()
    for rows, exp_regime, expect_elided in expected:
        prog = build_atomic_moe_prog(rows, chips=2)
        sol = api.solve(prog, api.SearchSpec(machine=m, chips=2))
        assert sol.verdict.verified
        assert sol.lower_bound_us <= sol.upper_bound_us + 1e-6
        assert sol.chosen["experts"].startswith(exp_regime)
        assert sol.chosen["combine"] == "combine_tdma_chip_shuffle_dm"
        spec = api.parse_schedule_json(sol.schedule_json)
        runs, _, convs, _, _ = collect_stmts(spec.stmts)
        plan_runs = [r for r in runs if "route_plan" in r.path]
        if expect_elided:
            assert sol.chosen["route_plan"] == "route_plan_elided"
            assert not plan_runs
        else:
            assert sol.chosen["route_plan"] == "route_plan_compact_sub"
            assert len(plan_runs) == 1 and plan_runs[0].context == "Sub"
        exp_run = next(r for r in runs if r.path == "experts")
        assert exp_run.context == "Main" and exp_run.transfer == "Tdma"
        comb_run = next(r for r in runs if r.path == "combine")
        assert comb_run.transfer == "Tdma"
        exp_convs = [c for c in convs if c.bind.startswith("experts_in0")]
        assert exp_convs
        map_by_name = {mp.name: mp for mp in spec.mappings}
        dst_m = map_by_name[exp_convs[0].to_map]
        assert has_axis_expr(dst_m.in_slice)
        expert_maps.add(f"{dst_m.sequence}|{dst_m.cluster}|{dst_m.slice}|{dst_m.in_slice}")

    assert len(expert_maps) == 5

    # Split-phase BeginStmt TDMA chip_shuffle at R=512 emits Context::Tdma BeginStmt.
    p512_split = build_atomic_moe_prog(512, chips=2, split_combine=True)
    sol_s = api.solve(p512_split, api.SearchSpec(machine=m, chips=2))
    assert sol_s.verdict.verified
    spec_s = api.parse_schedule_json(sol_s.schedule_json)
    runs_s, begins_s, _, _, _ = collect_stmts(spec_s.stmts)
    assert len(begins_s) == 1
    assert begins_s[0].path == "combine" and begins_s[0].context == "Tdma"
    fin_s = next(r for r in runs_s if r.path == "combine")
    assert begins_s[0].state_bind in fin_s.args

    # 4-chip combine falls back cleanly to PDMA HBM shuffle.
    m4 = Machine(chips=4)
    p512_4c = build_atomic_moe_prog(512, chips=4)
    sol_4c = api.solve(p512_4c, api.SearchSpec(machine=m4, chips=4))
    assert sol_4c.verdict.verified
    assert sol_4c.chosen["combine"] == "combine_pdma_hbm_shuffle"


def test_v4_shared_parallel_routed_beats_serial_in_simulate_timeline() -> None:
    """Shared||Routed DAG concurrency beats serialized execution in simulate_timeline w/ LB<=UB."""
    m = Machine(chips=2)
    par_prog = build_atomic_moe_prog(64, chips=2, with_shared=True, serial_shared=False)
    ser_prog = build_atomic_moe_prog(64, chips=2, with_shared=True, serial_shared=True)

    par_sol = api.solve(par_prog, api.SearchSpec(machine=m, chips=2))
    ser_sol = api.solve(ser_prog, api.SearchSpec(machine=m, chips=2))
    assert par_sol.verdict.verified and ser_sol.verdict.verified
    assert par_sol.lower_bound_us <= par_sol.upper_bound_us + 1e-6
    assert ser_sol.lower_bound_us <= ser_sol.upper_bound_us + 1e-6

    par_pack = populate_all(par_prog, m, chips=2)
    ser_pack = populate_all(ser_prog, m, chips=2)
    par_rep = replay_program_primal(
        par_prog,
        par_sol.chosen,
        par_pack.pruned,
        m,
        op_order=par_sol.certificate.op_order,
        edge_bridges=par_sol.certificate.edge_bridges,
    )
    ser_rep = replay_program_primal(
        ser_prog,
        ser_sol.chosen,
        ser_pack.pruned,
        m,
        op_order=ser_sol.certificate.op_order,
        edge_bridges=ser_sol.certificate.edge_bridges,
    )
    assert par_rep.timeline is not None and ser_rep.timeline is not None
    assert not par_rep.errors and not ser_rep.errors
    assert par_rep.timeline.makespan_us < ser_rep.timeline.makespan_us - 5.0
    assert par_sol.upper_bound_us < ser_sol.upper_bound_us - 5.0


def test_v4_multicell_emits_five_regime_section2a_ladder_without_if_true() -> None:
    """prove_multicell_optimal(..., max_regimes=5) emits §2a ladder for R={1,8,64,256,512}."""
    m = Machine(chips=2)
    row_grid = (1, 8, 64, 256, 512)
    cells = [build_atomic_moe_prog(r, chips=2) for r in row_grid]
    packs = [populate_all(c, m, chips=2) for c in cells]
    doms = [p.pruned for p in packs]
    raws = [p.raw for p in packs]

    res = prove_multicell_optimal(
        cells,
        doms,
        m,
        max_regimes=5,
        branch_drain_us=2.0,
        raw_domains_per_cell=raws,
    )
    assert res.verified
    assert res.weighted_lb_us <= res.weighted_ub_us + 1e-6
    assert len(res.regimes) == 5
    assert len(res.regime_branches) == 4
    assert [br.threshold_rows for br in res.regime_branches] == [1, 8, 64, 256]
    assert res.regime_branches[0].evidence.constraint == HardwareConstraint.SLICE_UTIL
    for br in res.regime_branches[1:]:
        assert br.evidence.constraint in (HardwareConstraint.SRAM, HardwareConstraint.PCIE)
    for br in res.regime_branches:
        assert br.evidence.net_gain_us > 0.0
        assert br.cond == f"live_rows <= {br.threshold_rows}"

    spec = build_multicell_schedule(
        cells[-1],
        res,
        doms[-1],
        low_domains=doms[0],
        regime_domains=doms,
        chips=2,
    )
    runs, _, convs, branches, loops = collect_stmts(spec.stmts)
    conds = [b.cond for b in branches]
    assert conds == ["live_rows <= 1", "live_rows <= 8", "live_rows <= 64", "live_rows <= 256"]
    assert "true" not in conds
    assert any(lp.bound == "live_rows.div_ceil(256)" for lp in loops)
    # First two arms (R<=1 and R<=8) elide route_plan completely; R>8 arms include route_plan.
    r1_runs = [s for s in branches[0].then_body if isinstance(s, RunStmt)]
    assert not any("route_plan" in r.path for r in r1_runs)
    r8_br = next(s for s in branches[0].else_body if isinstance(s, BranchStmt))
    r8_runs = [s for s in r8_br.then_body if isinstance(s, RunStmt)]
    assert not any("route_plan" in r.path for r in r8_runs)
    r64_br = next(s for s in r8_br.else_body if isinstance(s, BranchStmt))
    r64_runs = [s for s in r64_br.then_body if isinstance(s, RunStmt)]
    assert any("route_plan" in r.path and r.context == "Sub" for r in r64_runs)
    assert any(r.path == "combine" and r.transfer == "Tdma" for r in runs)
    assert convs
