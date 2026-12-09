"""Z3 exact max-plus cross-check and randomized Fold/Branch/Window soundness tests."""

from __future__ import annotations

import itertools
import random
from typing import cast

import z3

from furiosa_opt_scheduler.ir.program import (
    Branch,
    BranchArm,
    Engine,
    Fold,
    FrozenMapping,
    Op,
    OpRole,
    Program,
    ShapeTemplate,
    Space,
    TensorSpec,
    Window,
)
from furiosa_opt_scheduler.machine.spec import Machine
from furiosa_opt_scheduler.search.proof.replay import replay_program_primal
from furiosa_opt_scheduler.search.proof.timeline_lb import compute_timeline_lb
from furiosa_opt_scheduler.search.space.cuts import CutCandidate, Step


def _tpl(space: Space, nbytes: int) -> ShapeTemplate:
    return ShapeTemplate(
        space, "bf16", (("Rows", 64), ("N", 64)), (), 512, 256, nbytes_override=nbytes
    )


def _oracle_min(prog: Program, doms: dict[str, tuple[CutCandidate, ...]], m: Machine) -> float:
    ops = prog.all_ops()
    best = float("inf")
    for combo in itertools.product(*(doms[o.name] for o in ops)):
        ch = {o.name: c.name for o, c in zip(ops, combo, strict=True)}
        tl, _, errs = replay_program_primal(prog, ch, doms, m)
        if tl is not None and not errs:
            best = min(best, tl.makespan_us)
    return best


def test_z3_exact_max_plus_matches_timeline_lb() -> None:
    """Z3 exact max-plus min-makespan equals TCB timeline_lb on multi-engine diamond DAG."""
    m = Machine()
    ts = {
        i: TensorSpec(i, f"t{i}", Space.DM, "bf16", FrozenMapping({"Rows": 64, "N": 64}), 8192)
        for i in range(4)
    }
    ops = (
        Op("o0", "mm", OpRole.VE, (0,), (1,)),
        Op("o1", "mm", OpRole.VE, (1,), (2,)),
        Op("o2", "mm", OpRole.VE, (1, 2), (3,)),
    )
    prog = Program("z3_dag", (0,), (3,), ops, FrozenMapping(ts))
    pairs = {
        "o0": ((3.0, 5.0), (6.0, 2.0)),
        "o1": ((4.0, 3.0), (1.0, 7.0)),
        "o2": ((5.0, 2.0), (2.0, 6.0)),
    }
    dm = _tpl(Space.DM, 8192)
    doms = {
        o.name: tuple(
            CutCandidate(
                f"{o.name}_{k}",
                o.name,
                (dm,) * len(o.inputs),
                (dm,),
                (
                    Step("d", Engine.DMA, d, (), ()),
                    Step("m", Engine.MAIN, mu, (0,), tuple(range(len(o.inputs)))),
                ),
                (1,),
                1,
                0.0,
                1.0,
            )
            for k, (d, mu) in enumerate(pairs[o.name])
        )
        for o in ops
    }
    opt = z3.Optimize()
    sel = [z3.Bool(f"s_{i}") for i in range(3)]
    td = [z3.Real(f"td_{i}") for i in range(3)]
    tm = [z3.Real(f"tm_{i}") for i in range(3)]
    for i, on in enumerate(("o0", "o1", "o2")):
        (d0, m0), (d1, m1) = pairs[on]
        du = cast(z3.ArithRef, z3.If(sel[i], z3.RealVal(d1), z3.RealVal(d0)))
        mu = cast(z3.ArithRef, z3.If(sel[i], z3.RealVal(m1), z3.RealVal(m0)))
        prev_d = z3.RealVal(0) if i == 0 else td[i - 1]
        prev_m = z3.RealVal(0) if i == 0 else tm[i - 1]
        opt.add(td[i] >= prev_d + du, tm[i] >= prev_m + mu, tm[i] >= td[i] + mu)
        if i >= 1:
            opt.add(td[i] >= tm[0] + du, tm[i] >= tm[0] + mu)
        if i == 2:
            opt.add(tm[2] >= tm[1] + mu)
    mk = z3.Real("mk")
    opt.add(mk >= td[2], mk >= tm[2])
    opt.minimize(mk)
    assert opt.check() == z3.sat
    val = opt.model().eval(mk, model_completion=True)
    assert isinstance(val, z3.RatNumRef)
    z3_min = float(val.as_fraction())
    assert abs(z3_min - _oracle_min(prog, doms, m)) < 1e-4
    lb = compute_timeline_lb(prog, doms, m, state_cap=8)
    assert 16.0 <= lb <= z3_min + 1e-5


def test_randomized_fold_branch_window_soundness() -> None:
    """25 randomized Fold/Branch/Window multi-engine DAGs never violate LB <= oracle min."""
    m = Machine()
    rng = random.Random(42)
    engs = (Engine.MAIN, Engine.DMA, Engine.SUB, Engine.COLLECTIVE)
    for trial in range(25):
        n = 4
        r_ts = {
            i: TensorSpec(
                i,
                f"t{i}",
                Space.HBM if i in (0, n) else Space.DM,
                "bf16",
                FrozenMapping({"Rows": 64, "N": 64}),
                16384,
            )
            for i in range(n + 2)
        }
        r_ops = [
            Op(
                f"r{i}",
                "ve",
                OpRole.VE,
                (i,) if i == 0 else ((0, i) if rng.random() < 0.4 else (i,)),
                (i + 1,),
            )
            for i in range(n)
        ]
        r_doms: dict[str, tuple[CutCandidate, ...]] = {}
        for op in r_ops:
            r_doms[op.name] = tuple(
                CutCandidate(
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
                            round(rng.uniform(0.5, 8.0), 2),
                            (),
                            () if rng.random() < 0.4 else (0,),
                        ),
                        Step(
                            "s1",
                            rng.choice(engs),
                            round(rng.uniform(0.5, 8.0), 2),
                            (0,),
                            tuple(range(len(op.inputs))),
                        ),
                    ),
                    (0 if rng.random() < 0.25 else 1,),
                    1,
                    0.0,
                    1.0,
                )
                for k in range(3)
            )
        if trial % 3 == 0:
            node = Fold("f", "L", 2, (0,), (0,), (n,), (n + 1,), tuple(r_ops), 16)
            r_prog = Program(f"rf_{trial}", (0,), (n + 1,), (node,), FrozenMapping(r_ts))
        elif trial % 3 == 1:
            node = Branch("b", (BranchArm("a", tuple(r_ops), (n,), True),), (n + 1,), 0)
            r_prog = Program(f"rb_{trial}", (0,), (n + 1,), (node,), FrozenMapping(r_ts))
        else:
            node = Window("w", 2, (r_ops[0],), (r_ops[1], r_ops[2]), (r_ops[3],), (n,))
            r_prog = Program(f"rw_{trial}", (0,), (n,), (node,), FrozenMapping(r_ts))
        r_oracle = _oracle_min(r_prog, r_doms, m)
        if r_oracle < float("inf"):
            for cap in (1, 3, 8):
                assert compute_timeline_lb(r_prog, r_doms, m, state_cap=cap) <= r_oracle + 1e-5
