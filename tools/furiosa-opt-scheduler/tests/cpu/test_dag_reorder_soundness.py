"""Exhaustive brute-force topological-reorder soundness and TCB validation tests."""

from __future__ import annotations

import itertools
import random
from dataclasses import replace

from furiosa_opt_scheduler.ir.program import (
    Engine,
    Fold,
    FrozenMapping,
    Op,
    OpRole,
    Program,
    ShapeTemplate,
    Space,
    TensorSpec,
)
from furiosa_opt_scheduler.machine.spec import Machine
from furiosa_opt_scheduler.search.proof.cert import (
    DualProof,
    VerdictStatus,
    certificate_from_json,
    certificate_to_json,
)
from furiosa_opt_scheduler.search.proof.replay import replay_program_primal
from furiosa_opt_scheduler.search.proof.timeline_lb import compute_timeline_lb
from furiosa_opt_scheduler.search.proof.verify import verify_certificate
from furiosa_opt_scheduler.search.solver.bnb import solve_flat_exact
from furiosa_opt_scheduler.search.solver.hier import solve_hierarchical_exact
from furiosa_opt_scheduler.search.space.cuts import CutCandidate, Step


def _tpl(sp: Space = Space.DM, nb: int = 8192) -> ShapeTemplate:
    return ShapeTemplate(sp, "bf16", (("Rows", 64), ("N", 64)), (), 512, 256, nbytes_override=nb)


def _cc(
    name: str,
    op: str,
    ins: tuple[ShapeTemplate, ...],
    outs: tuple[ShapeTemplate, ...],
    steps: tuple[Step, ...],
    ost: tuple[int, ...] = (1,),
) -> CutCandidate:
    return CutCandidate(name, op, ins, outs, steps, ost, 1, 0.0, 1.0)


def _pair(
    name: str,
    op: str,
    dm: ShapeTemplate,
    s0: tuple[Engine, float],
    s1: tuple[Engine, float],
    *,
    chain: bool = False,
) -> CutCandidate:
    d1 = (0,) if chain else ()
    return _cc(
        name,
        op,
        (dm,),
        (dm,),
        (Step("s0", s0[0], s0[1], (), (0,)), Step("s1", s1[0], s1[1], d1, (0,))),
    )


def _all_topo_orders(ops: tuple[Op, ...]) -> list[tuple[str, ...]]:
    names = [o.name for o in ops]
    prod = {v: o.name for o in ops for v in o.outputs}
    deps = {o.name: {prod[v] for v in o.inputs if v in prod} for o in ops}
    out: list[tuple[str, ...]] = []

    def _dfs(cur: list[str], done: set[str]) -> None:
        if len(cur) == len(ops):
            out.append(tuple(cur))
            return
        for n in names:
            if n not in done and deps[n] <= done:
                _dfs([*cur, n], done | {n})

    _dfs([], set())
    return out


def _oracle_all_orders(
    prog: Program,
    ops: tuple[Op, ...],
    doms: dict[str, tuple[CutCandidate, ...]],
    orders: list[tuple[str, ...]],
    m: Machine,
) -> float:
    best = float("inf")
    for combo in itertools.product(*(doms[o.name] for o in ops)):
        ch = {o.name: c.name for o, c in zip(ops, combo, strict=True)}
        for order in orders:
            tl, _, errs = replay_program_primal(prog, ch, doms, m, op_order=order)
            if tl is not None and not errs and tl.makespan_us < best:
                best = tl.makespan_us
    return best


def _ts(n: int, hbm: set[int], nb: int = 8192) -> FrozenMapping[int, TensorSpec]:
    return FrozenMapping(
        {
            i: TensorSpec(
                i,
                f"t{i}",
                Space.HBM if i in hbm else Space.DM,
                "bf16",
                FrozenMapping({"Rows": 64, "N": 64}),
                nb,
            )
            for i in range(n)
        }
    )


def test_asymmetric_fork_join_discovers_b_before_a_and_proves_dag_soundness() -> None:
    """Solver discovers B->A (70 us) over A->B (110 us), and L_dag <= 70 while L_fixed > 70."""
    m = Machine()
    ops = (
        Op("A", "mm", OpRole.VE, (0,), (1,)),
        Op("B", "mm", OpRole.VE, (0,), (2,)),
        Op("J", "add", OpRole.ADD, (1, 2), (3,)),
    )
    prog = Program("asym_fj", (0,), (3,), ops, _ts(4, set()))
    dm = _tpl()
    doms = {
        "A": (_pair("A0", "A", dm, (Engine.MAIN, 10.0), (Engine.DMA, 50.0)),),
        "B": (_pair("B0", "B", dm, (Engine.DMA, 10.0), (Engine.MAIN, 50.0), chain=True),),
        "J": (_cc("J0", "J", (dm, dm), (dm,), (Step("m", Engine.MAIN, 0.0, (), (0, 1)),), (0,)),),
    }
    ab = replay_program_primal(
        prog, {"A": "A0", "B": "B0", "J": "J0"}, doms, m, op_order=("A", "B", "J")
    )[0]
    ba = replay_program_primal(
        prog, {"A": "A0", "B": "B0", "J": "J0"}, doms, m, op_order=("B", "A", "J")
    )[0]
    assert ab is not None and ba is not None
    assert abs(ab.makespan_us - 110.0) < 1e-6 and abs(ba.makespan_us - 70.0) < 1e-6
    assert compute_timeline_lb(prog, doms, m, order_mode="fixed") > ba.makespan_us
    assert compute_timeline_lb(prog, doms, m, order_mode="dag") <= ba.makespan_us + 1e-6

    cert = solve_flat_exact(prog, doms, m, order_mode="dag")
    assert cert.op_order == ("B", "A", "J")
    assert abs(cert.upper_bound_us - 70.0) < 1e-4 and cert.lower_bound_us <= 70.0 + 1e-4
    assert verify_certificate(prog, cert, doms, m).verified
    reloaded = certificate_from_json(certificate_to_json(cert))
    assert reloaded == cert and verify_certificate(prog, reloaded, doms, m).verified

    for bad in (
        replace(cert, op_order=("J", "B", "A")),
        replace(cert, op_order=("B", "B", "J")),
        replace(cert, order_mode="fixed"),
        replace(cert, dual_proofs=(*cert.dual_proofs, DualProof("timeline_fixed", 110.0))),
    ):
        assert verify_certificate(prog, bad, doms, m).status == VerdictStatus.INVALID


def test_exhaustive_three_branch_all_orders_x_all_choices_soundness() -> None:
    """Exhaustively check all 6 topological orders x all 8 choices on A || B || C fork-join."""
    m = Machine()
    ops = (
        Op("A", "ve", OpRole.VE, (0,), (1,)),
        Op("B", "ve", OpRole.VE, (0,), (2,)),
        Op("C", "ve", OpRole.VE, (0,), (3,)),
        Op("J", "add", OpRole.ADD, (1, 2, 3), (4,)),
    )
    prog = Program("tri_fj", (0,), (4,), ops, _ts(5, set()))
    dm = _tpl()
    doms = {
        "A": (
            _pair("A_m", "A", dm, (Engine.MAIN, 8.0), (Engine.DMA, 30.0)),
            _pair("A_s", "A", dm, (Engine.SUB, 12.0), (Engine.DMA, 25.0)),
        ),
        "B": (
            _pair("B_dm", "B", dm, (Engine.DMA, 6.0), (Engine.MAIN, 28.0), chain=True),
            _pair("B_co", "B", dm, (Engine.COLLECTIVE, 14.0), (Engine.MAIN, 18.0), chain=True),
        ),
        "C": (
            _pair("C_dm", "C", dm, (Engine.DMA, 12.0), (Engine.MAIN, 14.0), chain=True),
            _cc("C_s", "C", (dm,), (dm,), (Step("s", Engine.SUB, 20.0, (), (0,)),), (0,)),
        ),
        "J": (
            _cc(
                "J0", "J", (dm, dm, dm), (dm,), (Step("m", Engine.MAIN, 2.0, (), (0, 1, 2)),), (0,)
            ),
        ),
    }
    orders = _all_topo_orders(ops)
    assert len(orders) == 6
    oracle = _oracle_all_orders(prog, ops, doms, orders, m)
    for cap in (1, 2, 4, 16):
        assert compute_timeline_lb(prog, doms, m, state_cap=cap, order_mode="dag") <= oracle + 1e-5
    cert = solve_flat_exact(prog, doms, m, order_mode="dag")
    assert verify_certificate(prog, cert, doms, m).verified
    assert cert.lower_bound_us <= oracle + 1e-4 and abs(cert.upper_bound_us - oracle) < 1e-4


def test_randomized_fork_join_and_fold_dag_order_soundness() -> None:
    """25 randomized fork-join and Fold DAGs satisfy L_dag <= min_{order, choice} replay."""
    m = Machine()
    rng = random.Random(2026)
    engs = (Engine.MAIN, Engine.DMA, Engine.SUB, Engine.COLLECTIVE)
    for trial in range(25):
        n = 5
        ts = _ts(n + 3, {0, 1, n + 1}, 16384)
        r_ops: list[Op] = [Op("r0", "ve", OpRole.VE, (0,), (2,))]
        for i in range(1, n - 1):
            preds = [j + 2 for j in range(i) if rng.random() < 0.45] or [2]
            if rng.random() < 0.35:
                preds = [1, *preds]
            r_ops.append(Op(f"r{i}", "ve", OpRole.VE, tuple(preds), (i + 2,)))
        used = {v for o in r_ops for v in o.inputs}
        sinks = [o.outputs[0] for o in r_ops if o.outputs[0] not in used] or [n]
        r_ops.append(Op(f"r{n - 1}", "add", OpRole.ADD, tuple(sinks), (n + 1,)))
        ops_t = tuple(r_ops)
        orders = _all_topo_orders(ops_t)[:24]
        is_fold = trial % 5 == 0
        if is_fold:
            fold = Fold("f2", "L", 2, (0,), (0,), (n + 1,), (n + 2,), ops_t, 16)
            prog = Program(f"rf_{trial}", (0, 1), (n + 2,), (fold,), ts)
        else:
            prog = Program(f"rg_{trial}", (0, 1), (n + 1,), ops_t, ts)
        doms = {
            op.name: tuple(
                _cc(
                    f"{op.name}_{k}",
                    op.name,
                    tuple(
                        _tpl(Space.DM if rng.random() < 0.5 else Space.HBM, 16384)
                        for _ in op.inputs
                    ),
                    (_tpl(Space.DM if rng.random() < 0.5 else Space.HBM, 16384),),
                    (
                        Step(
                            "s0",
                            rng.choice(engs),
                            round(rng.uniform(0.0, 10.0), 2),
                            (),
                            () if rng.random() < 0.4 else (0,),
                        ),
                        Step(
                            "s1",
                            rng.choice(engs),
                            round(rng.uniform(0.5, 10.0), 2),
                            (0,) if rng.random() < 0.6 else (),
                            tuple(range(len(op.inputs))),
                        ),
                    ),
                    (0 if rng.random() < 0.2 else 1,),
                )
                for k in range(2)
            )
            for op in ops_t
        }
        oracle = _oracle_all_orders(prog, ops_t, doms, orders, m)
        if oracle < float("inf"):
            for cap in (1, 4, 16):
                assert (
                    compute_timeline_lb(prog, doms, m, state_cap=cap, order_mode="dag")
                    <= oracle + 1e-5
                )
            cert = (
                solve_hierarchical_exact(prog, doms, m)
                if is_fold
                else solve_flat_exact(prog, doms, m)
            )
            assert verify_certificate(prog, cert, doms, m).verified
            assert cert.lower_bound_us <= oracle + 1e-4
