"""Fail-fast parallel region execution, >64-op flat chunking, and cross-boundary seam polish."""

from __future__ import annotations

import threading
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from typing import NamedTuple, TypeVar

from ...ir import program as pr
from ...machine.spec import Machine
from ..proof import cert as ct
from ..proof.replay import ReplayOutcome, replay_program_primal
from ..space.cuts import CutCandidate
from .cpsat import SolveBudget
from .polish import solve_region_cpsat
from .repair import fallback_feasible, repair_sram_liveness

T = TypeVar("T")
R = TypeVar("R")

FLAT_CHUNK_LIMIT = 64
SEAM_MAX_PROBES = 64


def wrap_hier_cert(
    hc: ct.HierarchicalCertificate, chips: int, order_mode: str
) -> ct.ProofCertificate:
    """Wrap a nested hierarchical certificate as a region ProofCertificate."""
    duals = tuple(ct.DualProof(k, v) for k, v in hc.outer_engine_lbs.items())
    head = (hc.program_name, hc.chosen, hc.lower_bound_us, hc.upper_bound_us)
    tail = (
        hc.outer_engine_lbs,
        duals,
        (),
        (),
        False,
        chips,
        hc.op_order,
        order_mode,
        hc.edge_bridges,
    )
    return ct.ProofCertificate(*head, *tail, active_lower_bound_us=hc.active_lower_bound_us)


class SeamPolishResult(NamedTuple):
    chosen: dict[str, str]
    bridges: pr.FrozenMapping[str, str] | None
    outcome: ReplayOutcome


def run_failfast(
    worker: Callable[[T, threading.Event], R],
    items: Sequence[T],
    *,
    max_workers: int = 8,
) -> list[R]:
    """Run items in parallel and cancel remaining futures immediately on the first exception."""
    n = len(items)
    if n == 0:
        return []
    cancel = threading.Event()
    if n == 1:
        return [worker(items[0], cancel)]
    ex = ThreadPoolExecutor(max_workers=min(n, max_workers))
    results: list[R | None] = [None] * n
    futs: dict[Future[R], int] = {
        ex.submit(worker, item, cancel): i for i, item in enumerate(items)
    }
    try:
        for fut in as_completed(futs):
            results[futs[fut]] = fut.result()
    except BaseException:
        cancel.set()
        for f in futs:
            f.cancel()
        ex.shutdown(wait=False, cancel_futures=True)
        raise
    else:
        ex.shutdown(wait=True)
    return [r for r in results if r is not None]


def solve_chunked(
    program: pr.Program,
    ops: Sequence[pr.Op],
    domains: Mapping[str, Sequence[CutCandidate]],
    machine: Machine,
    *,
    carry_limits: Mapping[int, int] | None,
    time_limit_s: float,
) -> dict[str, str]:
    """Decompose >64-op flat regions into bounded windows and verify on the full region."""
    chosen: dict[str, str] = {}
    meta = (program.tensors, program.counts, program.source_kind, program.chips_hint)
    win_tl = max(
        0.15, min(0.4, time_limit_s / max(1, (len(ops) + FLAT_CHUNK_LIMIT - 1) // FLAT_CHUNK_LIMIT))
    )
    budget = SolveBudget(time_limit_s=win_tl, pool_cap=8)
    for start in range(0, len(ops), FLAT_CHUNK_LIMIT):
        chunk = ops[start : start + FLAT_CHUNK_LIMIT]
        sub = pr.Program(
            f"{program.name}_w{start}",
            chunk[0].inputs,
            chunk[-1].outputs,
            tuple(chunk),
            *meta,
        )
        sub_d = {o.name: domains[o.name] for o in chunk}
        out = solve_region_cpsat(
            sub,
            chunk,
            sub_d,
            machine,
            order_mode="fixed",
            carry_limits=carry_limits,
            budget=budget,
            sram_cap=machine.sram_pages,
        )
        if out is not None:
            chosen.update(out.chosen)
        else:
            fb, _ = fallback_feasible(sub, chunk, sub_d, machine, carry_limits)
            chosen.update(fb)
    res = replay_program_primal(program, chosen, domains, machine)
    if res.timeline is not None and not res.errors:
        return chosen
    if any("peak SRAM liveness" in e for e in res.errors):
        if rep := repair_sram_liveness(
            program, ops, chosen, tuple(o.name for o in ops), domains, machine, carry_limits
        ):
            return rep[0]
    fb_all, _ = fallback_feasible(program, ops, domains, machine, carry_limits)
    return fb_all


class VidPort(NamedTuple):
    op_name: str
    port: int


class SeamEdge(NamedTuple):
    src_op: str
    src_port: int
    dst_op: str
    dst_port: int


def mismatched_seam_ops(
    program: pr.Program,
    region_ops: Sequence[Sequence[pr.Op]],
    chosen: Mapping[str, str],
    by_op: Mapping[str, Mapping[str, CutCandidate]],
) -> list[str]:
    """Return deterministic seam ops whose cross-region handoff cut currently mismatches."""
    if len(region_ops) < 2:
        return []
    op_reg: dict[str, int] = {}
    vid_src: dict[int, VidPort] = {}
    for ridx, ops in enumerate(region_ops):
        for o in ops:
            op_reg[o.name] = ridx
            for po, v in enumerate(o.outputs):
                vid_src[v] = VidPort(o.name, po)
    edges: list[SeamEdge] = []
    for nd in program.nodes:
        if isinstance(nd, pr.Fold):
            b_ops = pr.collect_ops(nd.body)
            cmap = dict(zip(nd.carry_in, nd.init, strict=True))
            for o in b_ops:
                for pi, v in enumerate(o.inputs):
                    if v in cmap and (vp := vid_src.get(cmap[v])) is not None:
                        edges.append(SeamEdge(vp.op_name, vp.port, o.name, pi))
            omap = dict(zip(nd.outputs, nd.carry_out, strict=True))
            for o in program.all_ops():
                for pi, v in enumerate(o.inputs):
                    if v in omap and (vp := vid_src.get(omap[v])) is not None:
                        edges.append(SeamEdge(vp.op_name, vp.port, o.name, pi))
    for ridx, ops in enumerate(region_ops):
        for o in ops:
            for pi, v in enumerate(o.inputs):
                if (vp := vid_src.get(v)) is not None and op_reg.get(vp.op_name, ridx) != ridx:
                    edges.append(SeamEdge(vp.op_name, vp.port, o.name, pi))
    out: list[str] = []
    seen: set[str] = set()
    for e in edges:
        sc = by_op.get(e.src_op, {}).get(chosen.get(e.src_op, ""))
        dc = by_op.get(e.dst_op, {}).get(chosen.get(e.dst_op, ""))
        if (
            sc is None
            or dc is None
            or e.src_port >= len(sc.out_cuts)
            or e.dst_port >= len(dc.in_cuts)
        ):
            continue
        if sc.out_cuts[e.src_port].canonical_key() != dc.in_cuts[e.dst_port].canonical_key():
            for nm in (e.src_op, e.dst_op):
                if nm not in seen:
                    seen.add(nm)
                    out.append(nm)
    return out


def boundary_alts(
    cur: CutCandidate, pool: Sequence[CutCandidate], machine: Machine
) -> list[CutCandidate]:
    """Select compact distinct-boundary candidates for deterministic cross-region seam polish."""
    by_key: dict[object, CutCandidate] = {}
    for c in pool:
        if c.name == cur.name or c.topology != cur.topology or c.sram_pages > machine.sram_pages:
            continue
        bk = c.boundary_key()
        prev = by_key.get(bk)
        if prev is None or (c.cp_us(), c.sram_pages, c.name) < (
            prev.cp_us(),
            prev.sram_pages,
            prev.name,
        ):
            by_key[bk] = c
    ordered = sorted(by_key.values(), key=lambda c: (c.cp_us(), c.sram_pages, c.name))
    return ordered[:6]


def polish_seams(
    program: pr.Program,
    region_ops: Sequence[Sequence[pr.Op]],
    chosen: Mapping[str, str],
    op_order: Sequence[str] | None,
    edge_bridges: pr.FrozenMapping[str, str] | None,
    domains: Mapping[str, Sequence[CutCandidate]],
    machine: Machine,
    outcome: ReplayOutcome,
) -> SeamPolishResult:
    """Align boundary residency and overlap handoffs across prologue, Fold, and epilogue seams."""
    cur_c = dict(chosen)
    cur_b = edge_bridges
    best_out = outcome
    if best_out.timeline is None or best_out.errors or len(program.all_ops()) > 256:
        return SeamPolishResult(cur_c, cur_b, best_out)
    by_op = {nm: {c.name: c for c in cs} for nm, cs in domains.items()}
    targets = mismatched_seam_ops(program, region_ops, cur_c, by_op)
    if not targets:
        return SeamPolishResult(cur_c, cur_b, best_out)
    best_ub = best_out.timeline.makespan_us
    probes = 0
    for nm in targets:
        if probes >= SEAM_MAX_PROBES:
            break
        cur_cand = by_op.get(nm, {}).get(cur_c.get(nm, ""))
        if cur_cand is None:
            continue
        for alt in boundary_alts(cur_cand, domains[nm], machine):
            if probes >= SEAM_MAX_PROBES:
                break
            probes += 1
            trial_c = {**cur_c, nm: alt.name}
            trial_b = (
                pr.FrozenMapping({k: v for k, v in cur_b.items() if not k.startswith(f"{nm}:")})
                if cur_b is not None
                else None
            )
            res = replay_program_primal(
                program, trial_c, domains, machine, op_order=op_order, edge_bridges=trial_b
            )
            if (
                res.timeline is not None
                and not res.errors
                and res.timeline.makespan_us < best_ub - 1e-6
            ):
                cur_c, cur_b, best_out, best_ub = trial_c, trial_b, res, res.timeline.makespan_us
    return SeamPolishResult(cur_c, cur_b, best_out)
