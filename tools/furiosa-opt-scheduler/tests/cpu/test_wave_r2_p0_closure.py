"""RED-to-GREEN TDD closure tests for all 6 Wave R2-A P0 counterexamples (`P0-1..P0-6`)."""

from __future__ import annotations

import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from types import MappingProxyType

from furiosa_opt_scheduler.cost.events import Shape
from furiosa_opt_scheduler.ir import mapping as mp
from furiosa_opt_scheduler.ir import work
from furiosa_opt_scheduler.ir.schedule import ir as sc
from furiosa_opt_scheduler.ir.schedule import method as mt
from furiosa_opt_scheduler.ir.schedule import rewrite as rw
from furiosa_opt_scheduler.ir.visa.ir import VisaIr
from furiosa_opt_scheduler.machine import Duration, Interval, Machine
from furiosa_opt_scheduler.optimization.csp import Optimal, ProvenInfeasible, solve_program
from furiosa_opt_scheduler.result import Err, Ok, Result
from furiosa_opt_scheduler.search.certificate import (
    Bounded as CertBounded,
)
from furiosa_opt_scheduler.search.certificate import (
    Certificate,
    LeafProof,
    RegionSolved,
    RegretBound,
    Violations,
)
from furiosa_opt_scheduler.search.certificate import (
    Optimal as CertOptimal,
)
from furiosa_opt_scheduler.search.certify import Certified, certify
from furiosa_opt_scheduler.search.check import check_solution
from furiosa_opt_scheduler.search.check_edges import ActiveEdge, edge_demand_spans
from furiosa_opt_scheduler.search.program import (
    EdgeDomain,
    EdgeId,
    MethodSol,
    MethodVars,
    Objective,
    ObjectiveMetric,
    Parameters,
    Precedence,
    Program,
    ResourceId,
    SegmentSpec,
    SequenceSol,
    SequenceVars,
    ShapeCost,
    ShapeTiming,
    ShiftScope,
    Solution,
    TensorSol,
    TensorVars,
    Variables,
    build_program,
)
from furiosa_opt_scheduler.search.solver.derivation import lower_derivation
from furiosa_opt_scheduler.search.solver.groups import collect_transfer_groups
from furiosa_opt_scheduler.search.solver.nest import solve_region
from furiosa_opt_scheduler.search.space.proof import AxisRange, Envelope
from furiosa_opt_scheduler.search.space.sequence import collect_folds
from furiosa_opt_scheduler.search.space.tensor import LayoutChoice, TransferKind, TransferPlan

ROOT = Path(__file__).resolve().parents[2]


def make_cost(dur: int, engines: frozenset[ResourceId] = frozenset()) -> ShapeCost:
    """Builds an exact-tick `ShapeCost` for unit oracle programs."""
    d = Duration.from_ticks(dur)
    return ShapeCost(Interval(d, d), work.Memory(), work.Memory(), engines)


def make_dm(rows: int = 16, cols: int = 64, *, reverse_axes: bool = False) -> sc.Dm:
    """Builds a 2-cluster 32-slice BF16 DM tensor with optional reversed element axes."""
    r_sym = mp.Symbol(symbol="R", size=rows)
    c_sym = mp.Symbol(symbol="C", size=cols)
    elem = mp.Pair(left=c_sym, right=r_sym) if reverse_axes else mp.Pair(left=r_sym, right=c_sym)
    return sc.Dm(
        scalar=mp.Scalar.BF16,
        chip=mp.Broadcast(size=1),
        cluster=mp.Broadcast(size=2),
        slice=mp.Broadcast(size=32),
        element=elem,
    )


def make_rf_pair_baseline() -> tuple[
    sc.ScheduleIr, VisaIr, Envelope, Machine, RegionSolved, sc.Dm, sc.Trf, sc.Op
]:
    """Constructs the two-output `rf_pair` control and its solved baseline."""
    mach = Machine()
    dm = make_dm(16, 64)
    trf = sc.Trf(
        scalar=mp.Scalar.BF16,
        chip=mp.Broadcast(size=1),
        cluster=mp.Broadcast(size=2),
        slice=mp.Broadcast(size=32),
        lane=mp.Broadcast(size=1),
        element=mp.Pair(left=mp.Symbol(symbol="R", size=16), right=mp.Symbol(symbol="C", size=64)),
    )
    op0 = sc.Op(
        id=sc.OpId(0),
        op=sc.OpName.TRANSFER,
        params=(sc.TensorParam(tensor=trf),),
        method=mt.DirectMethod(tu=work.ComputeUnit.SUB),
        args=(sc.Val(val=sc.ValId(0)),),
        outs=(sc.ValId(1),),
    )
    op1 = sc.Op(
        id=sc.OpId(1),
        op=sc.OpName.TRANSFER,
        params=(sc.TensorParam(tensor=trf),),
        method=mt.DirectMethod(tu=work.ComputeUnit.SUB),
        args=(sc.Val(val=sc.ValId(0)),),
        outs=(sc.ValId(2),),
    )
    sched = sc.ScheduleIr(
        family="rf_pair",
        chips=1,
        inputs=(sc.ValId(0),),
        outputs=(sc.ValId(1), sc.ValId(2)),
        values={sc.ValId(0): dm, sc.ValId(1): trf, sc.ValId(2): trf},
        body=(op0, op1),
    )
    visa = VisaIr(function="rf_pair", chips=1, ops={})
    env = Envelope((AxisRange("R", range(16, 17)),))
    res = solve_region(sched, visa, env, mach, Duration(2_000_000))
    assert isinstance(res, RegionSolved)
    return sched, visa, env, mach, res, dm, trf, op0


def run_leaf_cert(
    sched: sc.ScheduleIr,
    visa: VisaIr,
    env: Envelope,
    mach: Machine,
    leaf_ctx: tuple[RegionSolved, tuple[rw.Rewrite, ...], Solution, sc.ScheduleIr],
) -> Result[Certified, Violations]:
    """Certifies a single-leaf outcome built from `(res, deriv, sol, target_ir)`."""
    res, deriv, sol, target_ir = leaf_ctx
    leaf = LeafProof(env, deriv, sol, res.corner_targets)
    cert = Certificate(leaf, res.dual_lower, res.primal_upper, res.pruned)
    out = (
        CertOptimal(target_ir, res.primal_upper, cert)
        if res.optimal
        else CertBounded(target_ir, RegretBound(res.dual_lower, res.primal_upper), cert)
    )
    return certify(out, sched, visa, env, mach)


def test_p0_1_checker_imports_zero_catalog_dominance_or_solver() -> None:
    """P0-1: fresh process blocking solver, builder, catalog, and dominance imports checker."""
    blocked = (
        "ortools",
        "furiosa_opt_scheduler.optimization",
        "furiosa_opt_scheduler.search.solver",
        "furiosa_opt_scheduler.search.program.build",
        "furiosa_opt_scheduler.search.space.frontier",
        "furiosa_opt_scheduler.search.space.tensor",
        "furiosa_opt_scheduler.search.space.transfer",
        "furiosa_opt_scheduler.search.space.method",
    )
    probe = "\n".join(
        (
            "import sys",
            f"BLOCKED = {blocked!r}",
            "class BlockCatalogAndSolver:",
            "    def find_spec(self, fullname, path, target=None):",
            "        for pref in BLOCKED:",
            "            if fullname == pref or fullname.startswith(pref + '.'):",
            "                raise ModuleNotFoundError(f'blocked: {fullname}')",
            "        return None",
            "sys.meta_path.insert(0, BlockCatalogAndSolver())",
            "import furiosa_opt_scheduler",
            "import furiosa_opt_scheduler.search",
            "import furiosa_opt_scheduler.search.certify",
            "import furiosa_opt_scheduler.search.certify_bind",
            "import furiosa_opt_scheduler.search.check",
            "import furiosa_opt_scheduler.search.check_edges",
            "import furiosa_opt_scheduler.search.program",
            "for mod in list(sys.modules):",
            "    for pref in BLOCKED:",
            "        assert not (mod == pref or mod.startswith(pref + '.')), f'leaked {mod}'",
        )
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT)
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert proc.returncode == 0, f"checker leaked blocked modules:\n{proc.stderr}\n{proc.stdout}"


def test_p0_2_lowering_rejects_unselected_input_conversion_and_missing_ranks() -> None:
    """P0-2: lowering rejects unwitnessed input conversion and missing occurrence ranks."""
    sched, visa, env, mach, res, _, trf, _ = make_rf_pair_baseline()
    dm_rev = make_dm(16, 64, reverse_axes=True)
    prog = build_program(sched, visa, env, mach)
    bad_lc0 = LayoutChoice({sc.ValId(0): dm_rev}, trf)
    mut_layouts = {
        sc.OpId(0): (bad_lc0,),
        sc.OpId(1): (prog.variables.tensor.layouts[sc.OpId(1)][0],),
    }
    mut_prog = replace(
        prog,
        variables=replace(
            prog.variables,
            tensor=TensorVars(mut_layouts, ()),
        ),
    )
    mut_sol = replace(
        res.solution,
        tensor=TensorSol({0: 0, 1: 0}, {}, {0: trf, 1: trf}, {}),
    )
    fold_by_id = {f.fold_id: f for f in collect_folds(sched)}
    grp_res = collect_transfer_groups(sched, mut_prog, mut_sol, fold_by_id)
    assert isinstance(grp_res, Err), f"unwitnessed input conversion silently priced: {grp_res}"

    # Missing explicit rank for an original op must be rejected by lower_derivation (no fallback).
    missing_rank_sol = replace(
        res.solution,
        sequence=replace(res.solution.sequence, ranks={(): (0,)}),
    )
    low_res = lower_derivation(sched, res.program, missing_rank_sol, mach, {"R": 16})
    assert isinstance(low_res, Err), f"missing rank silently inferred: {low_res}"


def test_p0_3_certify_rejects_unwitnessed_graph_input_insert_transfer() -> None:
    """P0-3: extra physical `InsertTransfer` on graph input NEVER certifies with 0 cost/rank."""
    sched, visa, env, mach, res, _dm, _trf, op0 = make_rf_pair_baseline()
    no_reorder = tuple(st for st in res.derivation if not isinstance(st, rw.Reorder))

    variants = (
        ("reversed_both", (sc.OpId(0), sc.OpId(1)), make_dm(16, 64, reverse_axes=True)),
        ("reversed_one", (sc.OpId(0),), make_dm(16, 64, reverse_axes=True)),
        ("cols32_both", (sc.OpId(0), sc.OpId(1)), make_dm(16, 32)),
        ("cols128_both", (sc.OpId(0), sc.OpId(1)), make_dm(16, 128)),
    )
    for name, consumers, dst in variants:
        extra = rw.InsertTransfer(sc.ValId(0), consumers, sc.ValId(99), dst, op0.method)
        deriv = (extra, *no_reorder)
        rep = rw.replay(sched, deriv, mach, {"R": 16})
        assert isinstance(rep, Ok), f"{name}: replay unexpectedly failed: {rep}"
        out = run_leaf_cert(sched, visa, env, mach, (res, deriv, res.solution, rep.value.value))
        assert isinstance(out, Err), f"P0-3 {name}: extra graph-input InsertTransfer certified Ok!"


def test_p0_4_certify_rejects_missing_and_extra_witness_keys_and_bad_ordinals() -> None:
    """P0-4: clearing required maps, bad ordinals, and injecting extra keys all fail `certify`."""
    sched, visa, env, mach, res, _dm, _trf, op0 = make_rf_pair_baseline()
    sol = res.solution
    base_ok = run_leaf_cert(sched, visa, env, mach, (res, res.derivation, sol, res.schedule))
    assert isinstance(base_ok, Ok)

    mutations: tuple[tuple[str, Solution], ...] = (
        ("clear_ranks", replace(sol, sequence=replace(sol.sequence, ranks={}))),
        (
            "clear_tensor_layouts",
            replace(sol, tensor=replace(sol.tensor, layouts={})),
        ),
        (
            "clear_selected_layouts",
            replace(sol, tensor=replace(sol.tensor, selected_layouts={})),
        ),
        (
            "clear_selected_methods",
            replace(sol, method=replace(sol.method, selected_methods={})),
        ),
        (
            "bad_method_ordinal_999",
            replace(sol, method=replace(sol.method, methods={**sol.method.methods, 0: 999})),
        ),
        (
            "extra_tile_7",
            replace(sol, sequence=replace(sol.sequence, tiles={**sol.sequence.tiles, 7: 7})),
        ),
        (
            "extra_shift_77",
            replace(sol, sequence=replace(sol.sequence, shifts={**sol.sequence.shifts, 77: 1})),
        ),
        (
            "extra_hoist_77",
            replace(sol, sequence=replace(sol.sequence, hoists={**sol.sequence.hoists, 77: True})),
        ),
        (
            "extra_edge_rank_900",
            replace(sol, sequence=replace(sol.sequence, edge_ranks={900: 1})),
        ),
        (
            "extra_selected_edge_method_99",
            replace(sol, tensor=replace(sol.tensor, selected_edge_methods={99: op0.method})),
        ),
    )
    for label, bad_sol in mutations:
        c = run_leaf_cert(sched, visa, env, mach, (res, res.derivation, bad_sol, res.schedule))
        assert isinstance(c, Err), f"P0-4 mutation {label!r} unexpectedly certified Ok!"

    # Also verify check_solution directly refuses empty ranks when Program has segments/ops.
    no_ranks = replace(sol, sequence=replace(sol.sequence, ranks={}))
    assert isinstance(check_solution(res.program, no_ranks), Err)


def test_p0_5_certify_enforces_exact_ordered_corners_targets_and_objective_equality() -> None:
    """P0-5: bogus/duplicated corner targets, forged Duration(1e9), and loose bounds fail."""
    sched, visa, env, mach, res, _dm, _trf, _op0 = make_rf_pair_baseline()
    sol = res.solution
    sh0, dur0 = res.corner_targets[0]

    def cert_with(
        ct: tuple[tuple[Shape, Duration], ...], dual: float, primal: float, *, opt: bool
    ) -> Result[Certified, Violations]:
        leaf = LeafProof(env, res.derivation, sol, ct, dual, primal)
        cert = Certificate(leaf, dual, primal, res.pruned)
        out = (
            CertOptimal(res.schedule, primal, cert)
            if opt
            else CertBounded(res.schedule, RegretBound(dual, primal), cert)
        )
        return certify(out, sched, visa, env, mach)

    # 1) Bogus corner shape key.
    bogus_ct = ((Shape((("bogus", 0),)), dur0),)
    c_bogus = cert_with(bogus_ct, res.dual_lower, res.primal_upper, opt=res.optimal)
    assert isinstance(c_bogus, Err), "bogus corner shape certified Ok"

    # 2) Duplicated corner row.
    c_dup = cert_with(((sh0, dur0), (sh0, dur0)), res.dual_lower, res.primal_upper, opt=res.optimal)
    assert isinstance(c_dup, Err), "duplicated corner target certified Ok"

    # 3) Forged Duration(1e9) with fake Optimal [0.001, 0.001].
    c_forged = cert_with(((sh0, Duration(1e9)),), 0.001, 0.001, opt=True)
    assert isinstance(c_forged, Err), "forged Duration(1e9) target certified Ok"

    # 4) Loose primal_upper strictly above realized objective.
    c_loose = cert_with(res.corner_targets, res.dual_lower, res.primal_upper + 0.5, opt=False)
    assert isinstance(c_loose, Err), "inflated primal_upper certified Ok"


def test_p0_6_shared_1d_rank_over_active_transfer_edges_two_shape_oracle() -> None:
    """P0-6: 6-occurrence 2-shape exclusive-TDMA transfer oracle has minimax 9, infeasible at 7."""
    # Independent brute-force integer oracle over common (X, Y) orders.
    best_minimax = 10**9
    for order in ((0, 1), (1, 0)):
        shape_best: list[int] = []
        cons_durs = ((4, 1), (1, 4))
        for s in (0, 1):
            best_s = 10**9
            for sx in range(1, 14):
                for sy in range(1, 14):
                    if order == (0, 1) and not (sx + 2 <= sy):
                        continue
                    if order == (1, 0) and not (sy + 2 <= sx):
                        continue
                    per = max(sx + 2 + cons_durs[s][0], sy + 2 + cons_durs[s][1])
                    best_s = min(best_s, per)
            shape_best.append(best_s)
        best_minimax = min(best_minimax, max(shape_best))
    assert best_minimax == 9

    tdma_r = frozenset({ResourceId.TDMA})
    plan = TransferPlan(TransferKind.DMA_COPY, None, ())
    dm = make_dm(16, 64)
    lc = LayoutChoice({}, dm)
    meth = mt.TdmaMethod()

    def build_oracle_prog(horizon: int) -> Program:
        op_ids = tuple(sc.OpId(i) for i in range(4))
        seq_v = SequenceVars(
            folds=MappingProxyType({}),
            hoistable=frozenset(),
            shift_max=MappingProxyType({o: 0 for o in op_ids}),
            fold_of=MappingProxyType({o: None for o in op_ids}),
            segments=(SegmentSpec((), "", (0, 1, 2, 3), None),),
        )
        ed_x = EdgeDomain(
            EdgeId(0), sc.OpId(0), sc.OpId(2), sc.ValId(10), {(0, 0): (plan,)}, 0, ShiftScope.NONE
        )
        ed_y = EdgeDomain(
            EdgeId(1), sc.OpId(1), sc.OpId(3), sc.ValId(11), {(0, 0): (plan,)}, 0, ShiftScope.NONE
        )
        ten_v = TensorVars(MappingProxyType({o: (lc,) for o in op_ids}), (ed_x, ed_y))
        meth_v = MethodVars(MappingProxyType({o: (meth,) for o in op_ids}))
        op_costs = {
            sc.OpId(0): {(0, 0, 0, False): (make_cost(1), make_cost(1))},
            sc.OpId(1): {(0, 0, 0, False): (make_cost(1), make_cost(1))},
            sc.OpId(2): {(0, 0, 0, False): (make_cost(4), make_cost(1))},
            sc.OpId(3): {(0, 0, 0, False): (make_cost(1), make_cost(4))},
        }
        edge_costs = {
            EdgeId(0): {(0, 0, 0, 0): (make_cost(2, tdma_r), make_cost(2, tdma_r))},
            EdgeId(1): {(0, 0, 0, 0): (make_cost(2, tdma_r), make_cost(2, tdma_r))},
        }
        params = Parameters(
            shapes=(Shape((("S", 0),)), Shape((("S", 1),))),
            op_costs=op_costs,
            edge_costs=edge_costs,
            horizons=(horizon, horizon),
            resource_limits={int(ResourceId.TDMA): 1},
        )
        precs = (
            Precedence(0, 2, 0, 0, ShiftScope.NONE),
            Precedence(1, 3, 1, 0, ShiftScope.NONE),
        )
        obj = Objective(
            ObjectiveMetric.STEADY_STATE_PERIOD,
            (Duration.from_ticks(1), Duration.from_ticks(1)),
            scale=1,
        )
        return Program(Variables(op_ids, seq_v, ten_v, meth_v), params, precs, obj)

    # 1) Horizon 15 -> MUST be Optimal 9 (NOT 7!), with consistent edge_ranks.
    prog15 = build_oracle_prog(15)
    out15 = solve_program(prog15, budget=3.0)
    assert isinstance(out15, Optimal), f"expected Optimal at horizon 15, got {out15}"
    assert round(out15.primal) == 9, f"expected minimax 9, got {out15.primal}"
    assert set(out15.solution.sequence.edge_ranks) == {0, 1}, (
        f"expected non-empty edge_ranks for {{0, 1}}, got {out15.solution.sequence.edge_ranks}"
    )
    assert isinstance(check_solution(prog15, out15.solution), Ok)

    # 2) Horizon 7 -> MUST be ProvenInfeasible (NOT Optimal 7!).
    prog7 = build_oracle_prog(7)
    out7 = solve_program(prog7, budget=3.0)
    assert isinstance(out7, ProvenInfeasible), f"expected ProvenInfeasible at horizon 7, got {out7}"

    # 3) Opposite-order manual edge_starts (1,3)/(3,1) MUST be rejected by check_solution.
    t0 = ShapeTiming(0, 7, {0: 0, 1: 0, 2: 3, 3: 5}, {0: 1, 1: 1, 2: 7, 3: 6}, {0: 1, 1: 3})
    t1 = ShapeTiming(1, 7, {0: 0, 1: 0, 2: 5, 3: 3}, {0: 1, 1: 1, 2: 6, 3: 7}, {0: 3, 1: 1})
    for er in ({0: 2, 1: 3}, {}):
        bad_sol = Solution(
            SequenceSol(
                {},
                {0: False, 1: False, 2: False, 3: False},
                {0: 0, 1: 0, 2: 0, 3: 0},
                (t0, t1),
                ranks={(): (0, 1, 2, 3)},
                edge_ranks=er,
                edge_shifts={0: 0, 1: 0},
            ),
            TensorSol({0: 0, 1: 0, 2: 0, 3: 0}, {0: 0, 1: 0}),
            MethodSol({0: 0, 1: 0, 2: 0, 3: 0}),
        )
        chk_bad = check_solution(prog15, bad_sol)
        assert isinstance(chk_bad, Err), f"opposite-order edge_starts accepted with edge_ranks={er}"
        assert any(v.rule == "Rank" for v in chk_bad.error.items), (
            f"expected Rank violation, got {chk_bad.error.items}"
        )


def test_p0_3_multiconsumer_insert_transfer_enforces_precedence_and_liveness() -> None:
    """P0-3: shared InsertTransfer checks precedence and memory liveness across ALL consumers."""
    sched, visa, env, mach, res, _dm, _trf, _op0 = make_rf_pair_baseline()
    no_reorder = tuple(st for st in res.derivation if not isinstance(st, rw.Reorder))
    rev_dm = make_dm(16, 64, reverse_axes=True)
    extra = rw.InsertTransfer(
        sc.ValId(0), (sc.OpId(0), sc.OpId(1)), sc.ValId(99), rev_dm, mt.TdmaMethod()
    )
    deriv = (extra, *no_reorder)
    rep = rw.replay(sched, deriv, mach, {"R": 16})
    assert isinstance(rep, Ok), f"replay failed: {rep}"
    target_ir = rep.value.value

    base_sol = res.solution
    base_tm = base_sol.sequence.timings[0]
    op0_dur = base_tm.ends[0] - base_tm.starts[0]
    op1_dur = base_tm.ends[1] - base_tm.starts[1]
    edge_dur = 2363

    def build_shared_cert(op0_start: int, op1_start: int) -> Result[Certified, Violations]:
        period = max(edge_dur, op0_start + op0_dur, op1_start + op1_dur)
        tm = ShapeTiming(
            shape=0,
            period=period,
            starts={0: op0_start, 1: op1_start},
            ends={0: op0_start + op0_dur, 1: op1_start + op1_dur},
            edge_starts={0: 0},
        )
        sol = Solution(
            sequence=SequenceSol(
                tiles=dict(base_sol.sequence.tiles),
                hoists=dict(base_sol.sequence.hoists),
                shifts=dict(base_sol.sequence.shifts),
                timings=(tm,),
                ranks={(): (0, 1)},
                edge_ranks={0: 0},
                edge_shifts={0: 0},
            ),
            tensor=TensorSol(
                layouts=dict(base_sol.tensor.layouts),
                edges={0: 0},
                selected_layouts=dict(base_sol.tensor.selected_layouts),
                selected_edge_methods={0: mt.TdmaMethod()},
                selected_out_layouts=dict(base_sol.tensor.selected_out_layouts),
            ),
            method=base_sol.method,
        )
        sh0, tgt0 = res.corner_targets[0]
        obj_val = period / max(1, round(tgt0.nanoseconds))
        leaf = LeafProof(env, deriv, sol, ((sh0, tgt0),), 0.0, obj_val)
        cert = Certificate(leaf, 0.0, obj_val, res.pruned)
        out = CertBounded(target_ir, RegretBound(0.0, obj_val), cert)
        return certify(out, sched, visa, env, mach)

    early = build_shared_cert(op0_start=0, op1_start=edge_dur)
    assert isinstance(early, Err), "shared InsertTransfer certified while consumer 0 preceded edge!"
    assert any(v.rule == "EdgePrecedence" for v in early.error.items), (
        f"expected EdgePrecedence violation, got {early.error.items}"
    )

    delayed = build_shared_cert(op0_start=edge_dur, op1_start=edge_dur)
    assert isinstance(delayed, Ok), f"valid delayed multi-consumer InsertTransfer failed: {delayed}"

    tm_lat = ShapeTiming(0, 4000, {0: 3000, 1: 2363}, {0: 3500, 1: 2768}, {0: 0})
    ae = ActiveEdge(0, None, 1, 0, edge_dur, 0, ((int(ResourceId.DM), 1024),), ((0, 0), (1, 0)))
    spans, _ = edge_demand_spans((ae,), int(ResourceId.DM), tm_lat, True)
    assert len(spans) == 1 and spans[0].end == 3500, f"expected liveness through 3500, got {spans}"


def test_p0_2_lowering_rejects_missing_method_or_layout_ordinals() -> None:
    """P0-2: lower_derivation and collect_transfer_groups refuse missing op ordinals (no .get 0)."""
    sched, visa, env, mach, res, _dm, _trf, op0 = make_rf_pair_baseline()
    prog = build_program(sched, visa, env, mach)

    bad_method_sol = replace(
        res.solution,
        method=MethodSol({1: 0}, {1: op0.method}),
    )
    low_m = lower_derivation(sched, prog, bad_method_sol, mach, {"R": 16})
    assert isinstance(low_m, Err), f"missing method ordinal silently lowered: {low_m}"

    bad_layout_sol = replace(
        res.solution,
        tensor=replace(res.solution.tensor, layouts={1: 0}),
    )
    low_l = lower_derivation(sched, prog, bad_layout_sol, mach, {"R": 16})
    assert isinstance(low_l, Err), f"missing layout ordinal silently lowered: {low_l}"
    fold_by_id = {f.fold_id: f for f in collect_folds(sched)}
    grp_l = collect_transfer_groups(sched, prog, bad_layout_sol, fold_by_id)
    assert isinstance(grp_l, Err), f"missing layout ordinal silently accepted in groups: {grp_l}"
