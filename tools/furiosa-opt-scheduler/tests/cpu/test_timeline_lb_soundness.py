"""Exhaustive diamond, multi-chip Fold topology, and tamper tests for TCB timeline_lb."""

from __future__ import annotations

import itertools
from dataclasses import replace

from furiosa_opt_scheduler.ir.program import (
    AxisCut,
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


def _tpl(space: Space, nbytes: int = 65536, topo: str = "") -> ShapeTemplate:
    cuts = (AxisCut(topo, 4, "chip"),) if topo else ()
    return ShapeTemplate(
        space, "bf16", (("Rows", 64), ("N", 64)), cuts, 512, 256, nbytes_override=nbytes
    )


def _cand(
    name: str,
    op: str,
    ins: tuple[ShapeTemplate, ...],
    outs: tuple[ShapeTemplate, ...],
    steps: tuple[Step, ...],
    ost: tuple[int, ...] = (0,),
    pages: int = 1,
    topo: str = "",
) -> CutCandidate:
    return CutCandidate(name, op, ins, outs, steps, ost, pages, 0.0, 1.0, topology=topo)


def _oracle_min(prog: Program, doms: dict[str, tuple[CutCandidate, ...]], m: Machine) -> float:
    ops = prog.all_ops()
    best = float("inf")
    for combo in itertools.product(*(doms[o.name] for o in ops)):
        ch = {o.name: c.name for o, c in zip(ops, combo, strict=True)}
        tl, _, errs = replay_program_primal(prog, ch, doms, m)
        if tl is not None and not errs:
            best = min(best, tl.makespan_us)
    return best


def test_exhaustive_diamond_residual_and_shared_ext_dedup_soundness() -> None:
    """Diamond residual DAG with shared external input dedup satisfies LB <= oracle min."""
    m = Machine()
    ts = {
        i: TensorSpec(
            i,
            f"t{i}",
            Space.HBM if i in (0, 1, 5) else Space.DM,
            "bf16",
            FrozenMapping({"Rows": 64, "N": 64}),
            262144 if i == 1 else 65536,
        )
        for i in range(6)
    }
    ops = (
        Op("a", "mm", OpRole.PROJ, (0, 1), (2,)),
        Op("b", "ve", OpRole.VE, (2,), (3,)),
        Op("c", "mm", OpRole.PROJ, (0, 1, 2, 3), (4,)),
        Op("d", "ve", OpRole.VE, (4,), (5,)),
    )
    prog = Program("diamond_ext", (0, 1), (5,), ops, FrozenMapping(ts))
    dm, hb = _tpl(Space.DM), _tpl(Space.HBM)
    wdm, whb = _tpl(Space.DM, 262144), _tpl(Space.HBM, 262144)
    doms = {
        "a": (
            _cand(
                "a_dm",
                "a",
                (dm, wdm),
                (dm,),
                (
                    Step("wd", Engine.DMA, 4.0, (), (1,)),
                    Step("s", Engine.SUB, 2.0, (0,), (1,)),
                    Step("m", Engine.MAIN, 5.0, (1,), (0, 1)),
                ),
                (2,),
                2,
            ),
            _cand(
                "a_hbm_early",
                "a",
                (hb, whb),
                (dm,),
                (
                    Step("ad", Engine.DMA, 3.0, (), (0,)),
                    Step("m", Engine.MAIN, 6.0, (0,), (0, 1)),
                    Step("trail", Engine.MAIN, 4.0, (1,), ()),
                ),
                (1,),
                2,
            ),
        ),
        "b": (
            _cand("b_dm", "b", (dm,), (dm,), (Step("m", Engine.MAIN, 3.5, (), (0,)),)),
            _cand(
                "b_hbm",
                "b",
                (hb,),
                (hb,),
                (Step("d", Engine.DMA, 1.5, (), (0,)), Step("m", Engine.MAIN, 2.0, (0,), (0,))),
                (1,),
            ),
        ),
        "c": (
            _cand(
                "c_dm",
                "c",
                (dm, wdm, dm, dm),
                (dm,),
                (Step("m", Engine.MAIN, 4.5, (), (0, 1, 2, 3)),),
                (0,),
                2,
            ),
            _cand(
                "c_mix",
                "c",
                (hb, whb, dm, hb),
                (hb,),
                (Step("d", Engine.DMA, 2.5, (), (0, 3)), Step("m", Engine.MAIN, 3.0, (0,), (1, 2))),
                (1,),
            ),
        ),
        "d": (
            _cand("d_dm", "d", (dm,), (dm,), (Step("m", Engine.MAIN, 2.0, (), (0,)),)),
            _cand("d_hbm", "d", (hb,), (hb,), (Step("m", Engine.MAIN, 2.5, (), (0,)),)),
        ),
    }
    oracle = _oracle_min(prog, doms, m)
    for cap in (1, 2, 4, 16):
        assert compute_timeline_lb(prog, doms, m, state_cap=cap) <= oracle + 1e-6
    cert = solve_flat_exact(prog, doms, m)
    v = verify_certificate(prog, cert, doms, m)
    assert v.verified and v.status == VerdictStatus.PROVEN_OPTIMAL
    assert abs(cert.upper_bound_us - oracle) < 1e-4
    assert verify_certificate(
        prog, certificate_from_json(certificate_to_json(cert)), doms, m
    ).verified


def test_exhaustive_multichip_fold_topology_and_tamper_soundness() -> None:
    """4-chip Fold with TP4/2xTP2/EP4 topologies proves tight LB <= oracle and rejects tamper."""
    m = Machine(chips=4)
    ts = {
        i: TensorSpec(i, f"t{i}", Space.HBM, "bf16", FrozenMapping({"Rows": 64, "N": 64}), 65536)
        for i in range(6)
    }
    body = (
        Op("pin", "pcie", OpRole.PCIE, (1,), (2,)),
        Op("gu", "mm", OpRole.PROJ, (2,), (3,)),
        Op("pout", "pcie", OpRole.PCIE, (3,), (4,)),
    )
    fold = Fold("layers", "L", 4, (0,), (1,), (4,), (5,), body, max_back_edge_pages=0)
    prog = Program("moe4l", (0,), (5,), (fold,), FrozenMapping(ts), chips_hint=4)
    specs = (
        ("TP4", "TP4", 12.0, 20.0, 15.0),
        ("2xTP2", "TP2Pair", 6.0, 32.0, 8.0),
        ("EP4", "EP4", 25.0, 18.0, 28.0),
    )
    hb = _tpl(Space.HBM)
    doms = {
        "pin": tuple(
            _cand(
                f"pin_{tn}",
                "pin",
                (hb,),
                (_tpl(Space.HBM, topo=ax),),
                (Step("c", Engine.COLLECTIVE, c1, (), (0,)),),
                topo=tn,
            )
            for tn, ax, c1, _, _ in specs
        ),
        "gu": tuple(
            _cand(
                f"gu_{tn}",
                "gu",
                (_tpl(Space.HBM, topo=ax),),
                (_tpl(Space.HBM, topo=ax),),
                (Step("d", Engine.DMA, d1, (), (0,)), Step("m", Engine.MAIN, 10.0, (0,), (0,))),
                (1,),
                2,
                tn,
            )
            for tn, ax, _, d1, _ in specs
        ),
        "pout": tuple(
            _cand(
                f"pout_{tn}",
                "pout",
                (_tpl(Space.HBM, topo=ax),),
                (hb,),
                (Step("c", Engine.COLLECTIVE, c2, (), (0,)),),
                topo=tn,
            )
            for tn, ax, _, _, c2 in specs
        ),
    }
    oracle = _oracle_min(prog, doms, m)
    for cap in (1, 2, 4, 16):
        assert compute_timeline_lb(prog, doms, m, state_cap=cap) <= oracle + 1e-6
    cert = solve_hierarchical_exact(prog, doms, m, chips=4)
    v = verify_certificate(prog, cert, doms, m)
    assert v.verified and v.status == VerdictStatus.PROVEN_OPTIMAL
    assert cert.lower_bound_us > max(cert.outer_engine_lbs.values()) + 50.0
    assert abs(cert.upper_bound_us - oracle) < 1e-4

    bad_h = replace(cert, lower_bound_us=cert.lower_bound_us + 5.0)
    assert not verify_certificate(prog, bad_h, doms, m).verified
    sub = Program("r", (1,), (4,), body, FrozenMapping(ts), chips_hint=4)
    rc = cert.regions[0].cert
    bad_f = replace(
        rc,
        lower_bound_us=rc.lower_bound_us + 5.0,
        dual_proofs=(DualProof("timeline", rc.lower_bound_us + 5.0),),
    )
    assert not verify_certificate(sub, bad_f, doms, m).verified
