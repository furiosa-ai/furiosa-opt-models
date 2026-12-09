"""OR-Tools CP-SAT exactness: fork-join order, translayout offload, SRAM cap, and brute-force."""

from __future__ import annotations

import itertools

from furiosa_opt_scheduler.ir.dag import DagPoset
from furiosa_opt_scheduler.ir.program import (
    AxisCut,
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
from furiosa_opt_scheduler.search.proof.bound import compute_timeline_lb
from furiosa_opt_scheduler.search.proof.cert import VerdictStatus
from furiosa_opt_scheduler.search.proof.replay import replay_program_primal
from furiosa_opt_scheduler.search.proof.verify import verify_certificate
from furiosa_opt_scheduler.search.solver.solve import solve_flat_exact
from furiosa_opt_scheduler.search.space import translayout
from furiosa_opt_scheduler.search.space.cuts import CutCandidate, Step


def dm_tpl(nbytes: int = 16384, cuts: tuple[AxisCut, ...] = ()) -> ShapeTemplate:
    return ShapeTemplate(
        Space.DM, "bf16", (("Rows", 64), ("N", 128)), cuts, 512, 256, False, nbytes
    )


def test_cpsat_asymmetric_fork_join_discovers_b_before_a_optimal() -> None:
    """CP-SAT finds B -> A (62 us) over IR order A -> B (102 us) and certifies PROVEN_OPTIMAL."""
    m = Machine()
    ts = {
        i: TensorSpec(i, f"t{i}", Space.DM, "bf16", FrozenMapping({"Rows": 64, "N": 128}), 16384)
        for i in range(5)
    }
    ops = (
        Op("root", "ve", OpRole.VE, (0,), (1,)),
        Op("branch_a", "ve", OpRole.VE, (1,), (2,)),
        Op("branch_b", "ve", OpRole.VE, (1,), (3,)),
        Op("join", "add", OpRole.ADD, (2, 3), (4,)),
    )
    prog = Program("fork_join_cpsat", (0,), (4,), ops, FrozenMapping(ts))
    t = dm_tpl()
    doms = {
        "root": (
            CutCandidate(
                "r0",
                "root",
                (t,),
                (t,),
                (Step("m", Engine.MAIN, 1.0, (), (0,)),),
                (0,),
                1,
                0.0,
                0.0,
            ),
        ),
        "branch_a": (
            CutCandidate(
                "a0",
                "branch_a",
                (t,),
                (t,),
                (Step("d", Engine.DMA, 40.0, (), (0,)), Step("m", Engine.MAIN, 10.0, (0,), ())),
                (1,),
                1,
                0.0,
                0.0,
            ),
        ),
        "branch_b": (
            CutCandidate(
                "b0",
                "branch_b",
                (t,),
                (t,),
                (Step("m", Engine.MAIN, 50.0, (), (0,)),),
                (0,),
                1,
                0.0,
                0.0,
            ),
        ),
        "join": (
            CutCandidate(
                "j0",
                "join",
                (t, t),
                (t,),
                (Step("m", Engine.MAIN, 1.0, (), (0, 1)),),
                (0,),
                1,
                0.0,
                0.0,
            ),
        ),
    }
    cert = solve_flat_exact(prog, doms, m, order_mode="dag")
    v = verify_certificate(prog, cert, doms, m)
    assert v.verified and v.status == VerdictStatus.PROVEN_OPTIMAL
    assert cert.op_order is not None
    assert cert.op_order.index("branch_b") < cert.op_order.index("branch_a")
    assert abs(cert.upper_bound_us - 62.0) < 1e-4
    fixed = solve_flat_exact(prog, doms, m, order_mode="fixed")
    assert abs(fixed.upper_bound_us - 102.0) < 1e-4


def test_cpsat_sram_cumulative_cap_and_bruteforce_soundness_with_translayout() -> None:
    """CP-SAT respects SRAM <= 16 and matches brute-force min over (order, choices, translayout)."""
    m = Machine()
    ts = {
        i: TensorSpec(i, f"t{i}", Space.DM, "bf16", FrozenMapping({"Rows": 64, "N": 128}), 16384)
        for i in range(4)
    }
    ops = (
        Op("a", "ve", OpRole.VE, (0,), (1,)),
        Op("b", "ve", OpRole.VE, (0,), (2,)),
        Op("j", "add", OpRole.ADD, (1, 2), (3,)),
    )
    prog = Program("sram_and_bf", (0,), (3,), ops, FrozenMapping(ts))
    t0 = dm_tpl()
    tk = dm_tpl(cuts=(AxisCut("K", 8, "slice"),))
    tn = dm_tpl(cuts=(AxisCut("N", 8, "slice"),))
    doms = {
        "a": (
            CutCandidate(
                "a_hi",
                "a",
                (t0,),
                (tk,),
                (Step("m", Engine.MAIN, 8.0, (), (0,)),),
                (0,),
                10,
                0.0,
                0.0,
            ),
            CutCandidate(
                "a_lo",
                "a",
                (t0,),
                (t0,),
                (Step("m", Engine.MAIN, 14.0, (), (0,)),),
                (0,),
                4,
                0.0,
                0.0,
            ),
        ),
        "b": (
            CutCandidate(
                "b_hi",
                "b",
                (t0,),
                (t0,),
                (Step("d", Engine.DMA, 12.0, (), (0,)), Step("m", Engine.MAIN, 6.0, (0,), ())),
                (1,),
                10,
                0.0,
                0.0,
            ),
            CutCandidate(
                "b_lo",
                "b",
                (t0,),
                (t0,),
                (Step("d", Engine.DMA, 9.0, (), (0,)), Step("m", Engine.MAIN, 9.0, (0,), ())),
                (1,),
                4,
                0.0,
                0.0,
            ),
        ),
        "j": (
            CutCandidate(
                "j_n",
                "j",
                (tn, t0),
                (t0,),
                (Step("m", Engine.MAIN, 3.0, (), (0, 1)),),
                (0,),
                2,
                0.0,
                0.0,
            ),
            CutCandidate(
                "j_0",
                "j",
                (t0, t0),
                (t0,),
                (Step("m", Engine.MAIN, 6.0, (), (0, 1)),),
                (0,),
                2,
                0.0,
                0.0,
            ),
        ),
    }
    cert = solve_flat_exact(prog, doms, m, order_mode="dag")
    v = verify_certificate(prog, cert, doms, m)
    assert v.verified
    # Exhaustive brute-force over all legal topological orders x choices x translayout modes.
    dag = DagPoset.from_ops(ops)
    names = [o.name for o in ops]
    legal_orders = [
        tuple(names[i] for i in perm)
        for perm in itertools.permutations(range(len(ops)))
        if dag.is_topological(perm)
    ]
    bf_min = float("inf")
    for order in legal_orders:
        for ca, cb, cj in itertools.product(doms["a"], doms["b"], doms["j"]):
            ch = {"a": ca.name, "b": cb.name, "j": cj.name}
            b_opts = translayout.options(ca.out_cuts[0], cj.in_cuts[0], m)
            for opt in b_opts:
                eb = {"j:0": opt.mode} if opt.mode != "noop" else None
                out = replay_program_primal(prog, ch, doms, m, op_order=order, edge_bridges=eb)
                if out.timeline is not None and not out.errors:
                    assert out.peak_sram <= m.sram_pages
                    bf_min = min(bf_min, out.timeline.makespan_us)
    lb_dag = compute_timeline_lb(prog, doms, m, order_mode="dag")
    assert lb_dag <= bf_min + 1e-4
    assert abs(cert.upper_bound_us - bf_min) < 1e-4
