"""Oracle soundness tests for CP/engine duals (104.9/101, 15/11, 10.1/10.0) and B&B."""

from __future__ import annotations

import itertools

from furiosa_opt_scheduler.ir.program import (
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
from furiosa_opt_scheduler.search.proof.verify import verify_certificate
from furiosa_opt_scheduler.search.solver.solve import solve_flat_exact
from furiosa_opt_scheduler.search.space.cuts import CutCandidate, Step


def _t(space: Space, nbytes: int = 8192) -> ShapeTemplate:
    return ShapeTemplate(
        space, "bf16", (("Rows", 64), ("N", 64)), (), 512, 256, nbytes_override=nbytes
    )


def test_104_9_vs_101_external_bridge_runs_parallel_with_predecessor() -> None:
    """104.9/101 counterexample: external input bridge on op1 overlaps op0, so L <= U must hold."""
    m = Machine()
    ts = {
        0: TensorSpec(0, "x", Space.DM, "bf16", FrozenMapping({"Rows": 64, "N": 64}), 8192),
        1: TensorSpec(
            1, "w_ext", Space.HBM, "bf16", FrozenMapping({"Rows": 64, "N": 64}), 4_000_000
        ),
        2: TensorSpec(2, "mid", Space.DM, "bf16", FrozenMapping({"Rows": 64, "N": 64}), 8192),
        3: TensorSpec(3, "y", Space.DM, "bf16", FrozenMapping({"Rows": 64, "N": 64}), 8192),
    }
    op0 = Op("op0", "ve", OpRole.VE, (0,), (2,))
    op1 = Op("op1", "add", OpRole.ADD, (2, 1), (3,))
    prog = Program("ext_par", (0, 1), (3,), (op0, op1), FrozenMapping(ts))
    c0 = CutCandidate(
        "c0",
        "op0",
        (_t(Space.DM),),
        (_t(Space.DM),),
        (Step("m0", Engine.MAIN, 100.0, (), (0,)),),
        (0,),
        1,
        0.0,
        1.0,
    )
    c1 = CutCandidate(
        "c1",
        "op1",
        (_t(Space.DM), _t(Space.DM, 4_000_000)),
        (_t(Space.DM),),
        (Step("m1", Engine.MAIN, 1.0, (), (0, 1)),),
        (0,),
        2,
        0.0,
        1.0,
    )
    doms = {"op0": (c0,), "op1": (c1,)}
    cert = solve_flat_exact(prog, doms, m)
    v = verify_certificate(prog, cert, doms, m)
    assert v.verified and cert.lower_bound_us <= cert.upper_bound_us + 1e-4
    # True makespan is 101.0 (w_ext DMA ~4.88 us overlaps op0's 100.0 us), NEVER 104.9!
    assert abs(cert.upper_bound_us - 101.0) < 1e-4


def test_15_vs_11_early_output_single_and_multi_output_cp() -> None:
    """15/11 counterexample: early output at step 0 overlaps consumer with trailing step 1."""
    m = Machine()
    ts = {
        i: TensorSpec(i, f"t{i}", Space.DM, "bf16", FrozenMapping({"Rows": 64, "N": 64}), 8192)
        for i in range(4)
    }
    op0 = Op("op0", "split", OpRole.VE, (0,), (1, 2))
    op1 = Op("op1", "cons", OpRole.VE, (1,), (3,))
    prog = Program("early_out", (0,), (2, 3), (op0, op1), FrozenMapping(ts))
    # op0 outputs vid 1 at t=5 (step 0) and vid 2 at t=11; op1 runs 4 us on Main -> makespan 11.
    c0 = CutCandidate(
        "c0",
        "op0",
        (_t(Space.DM),),
        (_t(Space.DM), _t(Space.DM)),
        (Step("s0", Engine.DMA, 5.0, (), (0,)), Step("s1", Engine.DMA, 6.0, (0,), ())),
        (0, 1),
        2,
        0.0,
        1.0,
    )
    c1 = CutCandidate(
        "c1",
        "op1",
        (_t(Space.DM),),
        (_t(Space.DM),),
        (Step("s2", Engine.MAIN, 4.0, (), (0,)),),
        (0,),
        1,
        0.0,
        1.0,
    )
    doms = {"op0": (c0,), "op1": (c1,)}
    cert = solve_flat_exact(prog, doms, m)
    v = verify_certificate(prog, cert, doms, m)
    assert v.verified and cert.lower_bound_us <= cert.upper_bound_us + 1e-4
    assert abs(cert.upper_bound_us - 11.0) < 1e-4


def test_10_1_vs_10_0_sink_external_output_overlap() -> None:
    """10.1/10.0 counterexample: external output DMA overlaps trailing Main step on same op."""
    m = Machine()
    ts = {
        0: TensorSpec(0, "x", Space.DM, "bf16", FrozenMapping({"Rows": 64, "N": 64}), 8192),
        1: TensorSpec(1, "y", Space.HBM, "bf16", FrozenMapping({"Rows": 64, "N": 64}), 8192),
    }
    op0 = Op("op0", "sink", OpRole.VE, (0,), (1,))
    prog = Program("sink_ov", (0,), (1,), (op0,), FrozenMapping(ts))
    # Step 0 outputs y at t=1.0; trailing Main ends at t=10.0; external DMA finishes at t=1.5.
    c0 = CutCandidate(
        "c0",
        "op0",
        (_t(Space.DM),),
        (_t(Space.DM),),
        (Step("produce", Engine.MAIN, 1.0, (), (0,)), Step("trail", Engine.MAIN, 9.0, (0,), ())),
        (0,),
        2,
        0.0,
        1.0,
    )
    doms = {"op0": (c0,)}
    cert = solve_flat_exact(prog, doms, m)
    v = verify_certificate(prog, cert, doms, m)
    assert v.verified and cert.lower_bound_us <= cert.upper_bound_us + 1e-4
    assert abs(cert.upper_bound_us - 10.0) < 1e-4


def test_exhaustive_small_oracle_matches_certified_bnb() -> None:
    """Cross-check B&B against unpruned exhaustive enumeration on a 3-op multi-cut DAG."""
    m = Machine()
    ts = {
        i: TensorSpec(
            i,
            f"t{i}",
            Space.HBM if i in (0, 3) else Space.DM,
            "bf16",
            FrozenMapping({"Rows": 64, "N": 64}),
            65536,
        )
        for i in range(4)
    }
    ops = (
        Op("a", "ve", OpRole.VE, (0,), (1,)),
        Op("b", "ve", OpRole.VE, (1,), (2,)),
        Op("c", "ve", OpRole.VE, (2,), (3,)),
    )
    prog = Program("chain3", (0,), (3,), ops, FrozenMapping(ts))
    doms = {}
    for o in ops:
        doms[o.name] = (
            CutCandidate(
                f"{o.name}_dm",
                o.name,
                (_t(Space.DM, 65536),),
                (_t(Space.DM, 65536),),
                (Step("m", Engine.MAIN, 2.0, (), (0,)),),
                (0,),
                2,
                0.0,
                1.0,
            ),
            CutCandidate(
                f"{o.name}_hbm",
                o.name,
                (_t(Space.HBM, 65536),),
                (_t(Space.HBM, 65536),),
                (
                    Step("d", Engine.DMA, 1.2, (), (0,), hbm_bytes=65536),
                    Step("m", Engine.MAIN, 1.5, (0,), (0,)),
                ),
                (1,),
                1,
                0.0,
                1.0,
            ),
        )
    cert = solve_flat_exact(prog, doms, m, max_plans=200, max_expansions=500)
    v = verify_certificate(prog, cert, doms, m)
    assert v.verified
    # Exhaustive ground truth over all 2^3 = 8 schedules.
    oracle_best = float("inf")
    for combo in itertools.product(*(doms[o.name] for o in ops)):
        chosen = {o.name: c.name for o, c in zip(ops, combo, strict=True)}
        tl, _, errs = replay_program_primal(prog, chosen, doms, m)
        if tl is not None and not errs:
            oracle_best = min(oracle_best, tl.makespan_us)
    assert cert.lower_bound_us <= oracle_best + 1e-4
    assert abs(cert.upper_bound_us - oracle_best) < 1e-4
