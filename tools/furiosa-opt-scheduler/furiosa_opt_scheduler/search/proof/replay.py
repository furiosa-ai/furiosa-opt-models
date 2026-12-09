"""Exact original-IR unrolling, primal legality checks, and multi-engine replay (TCB)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from ...cost.timeline import TimelineResult, TimelineStep, peak_sram_liveness, simulate_timeline
from ...ir.program import Branch, Fold, Node, Op, Program, ShapeTemplate, Space, Window
from ...machine.spec import Machine
from ..space.bridge import (
    dedup_external_input_bridges,
    dedup_external_output_bridges,
    price_bridge,
    tensor_sram_pages,
)
from ..space.cuts import CutCandidate


def check_duplicate_names(domains: Mapping[str, Sequence[CutCandidate]]) -> list[str]:
    errs: list[str] = []
    for op_name, cands in domains.items():
        seen: set[str] = set()
        for c in cands:
            if c.name in seen:
                errs.append(f"duplicate candidate name {c.name!r} in op {op_name!r}")
            seen.add(c.name)
    return errs


def unroll_nodes(
    nodes: Sequence[Node],
    vmap: dict[int, int],
    nvid: list[int],
    orig_of: dict[int, int],
    out_ops: list[tuple[Op, str]],
    cross: list[tuple[int, int]],
    carries: list[tuple[int, int, str]],
) -> None:
    for node in nodes:
        if isinstance(node, Op):
            ins = tuple(vmap.get(v, v) for v in node.inputs)
            outs = []
            for v in node.outputs:
                nv = nvid[0]
                nvid[0] += 1
                vmap[v] = nv
                orig_of[nv] = v
                outs.append(nv)
            cloned = Op(
                node.name,
                node.op_type,
                node.role,
                ins,
                tuple(outs),
                node.effectful,
                node.shape,
                node.attrs,
            )
            out_ops.append((cloned, node.name))
        elif isinstance(node, Fold):
            cur = [vmap.get(v, v) for v in node.init]
            for it in range(node.count):
                inner = dict(vmap)
                for ci, val in zip(node.carry_in, cur, strict=True):
                    inner[ci] = val
                unroll_nodes(node.body, inner, nvid, orig_of, out_ops, cross, carries)
                nxt = [inner.get(co, co) for co in node.carry_out]
                if node.count >= 2 and it + 1 < node.count:
                    for co_v in nxt:
                        carries.append((co_v, node.max_back_edge_pages, node.name))
                cur = nxt
            for ov, val in zip(node.outputs, cur, strict=True):
                vmap[ov] = val
                orig_of[val] = ov
        elif isinstance(node, Branch):
            arm = node.arms[node.active_arm if node.active_arm is not None else 0]
            inner = dict(vmap)
            unroll_nodes(arm.body, inner, nvid, orig_of, out_ops, cross, carries)
            for ov, av in zip(node.outputs, arm.outputs, strict=True):
                val = inner.get(av, av)
                vmap[ov] = val
                orig_of[val] = ov
        elif isinstance(node, Window):
            p0 = len(out_ops)
            unroll_nodes(node.prologue, vmap, nvid, orig_of, out_ops, cross, carries)
            b0 = len(out_ops)
            unroll_nodes(node.body, vmap, nvid, orig_of, out_ops, cross, carries)
            e0 = len(out_ops)
            unroll_nodes(node.epilogue, vmap, nvid, orig_of, out_ops, cross, carries)
            if node.depth >= 2:
                cross.extend((pi, bi) for pi in range(p0, b0) for bi in range(b0, e0))


def _check_nested_carry(
    nodes: Sequence[Node],
    chosen: Mapping[str, str],
    by_name: Mapping[str, Mapping[str, CutCandidate]],
    machine: Machine,
    limit: int | None,
    errs: list[str],
) -> None:
    for n in nodes:
        if isinstance(n, Fold):
            lim = n.max_back_edge_pages if n.count >= 2 else None
            _check_nested_carry(n.body, chosen, by_name, machine, lim, errs)
        elif isinstance(n, Branch) and limit is not None:
            arm_keys: list[tuple[tuple[object, ...], ...]] = []
            for arm in n.arms:
                if not arm.active:
                    continue
                keys: list[tuple[object, ...]] = []
                for op_n in arm.body:
                    if not isinstance(op_n, Op):
                        continue
                    cand = by_name.get(op_n.name, {}).get(chosen.get(op_n.name, ""))
                    if not cand:
                        continue
                    for oi, ov in enumerate(op_n.outputs):
                        if ov in arm.outputs and oi < len(cand.out_cuts):
                            oc = cand.out_cuts[oi]
                            if tensor_sram_pages(oc, machine) > limit:
                                errs.append(f"Fold->Branch {arm.name!r} carry > {limit} pages")
                            keys.append(oc.canonical_key())
                if keys:
                    arm_keys.append(tuple(keys))
            if len(arm_keys) >= 2 and any(k != arm_keys[0] for k in arm_keys[1:]):
                errs.append(f"Fold->Branch {n.name!r} active arms disagree on carry cut")


def _append_bridge(
    steps: list[TimelineStep], bsteps: tuple[TimelineStep, ...], dep: int, idx: int
) -> int:
    cur = dep
    for bs in bsteps:
        d = (cur,) if cur >= 0 else ()
        steps.append(
            TimelineStep(
                bs.name, bs.engine, bs.us, d, bs.pcie_bytes, bs.hbm_bytes, bs.sram_pages, idx
            )
        )
        cur = len(steps) - 1
    return cur


def replay_program_primal(
    program: Program,
    chosen: Mapping[str, str],
    domains: Mapping[str, Sequence[CutCandidate]],
    machine: Machine,
) -> tuple[TimelineResult | None, int, list[str]]:
    """Independently verify primal legality and replay exact original-IR multi-engine makespan."""
    errs = check_duplicate_names(domains)
    if errs:
        return None, 0, errs
    by_name = {op: {c.name: c for c in cs} for op, cs in domains.items()}
    _check_nested_carry(program.nodes, chosen, by_name, machine, None, errs)

    nvid = [max(program.tensors, default=0) + 1000]
    vmap = {v: v for v in program.inputs}
    orig_of: dict[int, int] = {}
    unrolled: list[tuple[Op, str]] = []
    cross: list[tuple[int, int]] = []
    carries: list[tuple[int, int, str]] = []
    unroll_nodes(program.nodes, vmap, nvid, orig_of, unrolled, cross, carries)
    ext_outs = tuple(vmap.get(v, v) for v in program.outputs)
    u_tensors = {
        **program.tensors,
        **{nv: program.tensors[ov] for nv, ov in orig_of.items() if ov in program.tensors},
    }

    op_cands: list[CutCandidate] = []
    for _, oname in unrolled:
        cn = chosen.get(oname)
        cand = by_name.get(oname, {}).get(cn or "")
        if cand is None:
            errs.append(f"missing or unknown chosen candidate for op {oname!r}")
            return None, 0, errs
        if cand.trf_kib > machine.trf_total_kib + 1e-6:
            errs.append(f"{oname}:{cn} exceeds TRF {cand.trf_kib} > {machine.trf_total_kib}")
        if cand.vrf_kib > machine.vrf_kib + 1e-6:
            errs.append(f"{oname}:{cn} exceeds VRF {cand.vrf_kib} > {machine.vrf_kib}")
        if cand.sram_pages > machine.sram_pages:
            errs.append(f"{oname}:{cn} exceeds SRAM {cand.sram_pages} > {machine.sram_pages}")
        op_cands.append(cand)

    steps: list[TimelineStep] = []
    prod_step: dict[int, tuple[int, ShapeTemplate]] = {}
    t_pages: dict[int, int] = {}
    internal = {v for op, _ in unrolled for v in op.outputs}
    ext_loaded: dict[tuple[int, tuple[object, ...]], int] = {}

    for idx, ((op, _), cand) in enumerate(zip(unrolled, op_cands, strict=True)):
        p_ready: dict[int, int] = {}
        ext_in = dedup_external_input_bridges(op, cand.in_cuts, internal, u_tensors, machine)
        if ext_in is None:
            errs.append(f"{op.name}:{cand.name} has FetchTopology.INVALID external input")
            return None, 0, errs
        ext_in_m = {(vid, cand.in_cuts[p].canonical_key()): bc for p, vid, bc in ext_in}
        for p, vid in enumerate(op.inputs):
            if p >= len(cand.in_cuts):
                continue
            dst = cand.in_cuts[p]
            if vid in prod_step:
                s_idx, s_cut = prod_step[vid]
                bc = price_bridge(s_cut, dst, machine, name=f"edge:{vid}:{op.name}")
                if bc is None:
                    errs.append(f"{op.name}:{cand.name} has FetchTopology.INVALID edge")
                    return None, 0, errs
                p_ready[p] = _append_bridge(steps, bc.steps, s_idx, idx)
            else:
                key = (vid, dst.canonical_key())
                if key in ext_loaded:
                    p_ready[p] = ext_loaded[key]
                elif key in ext_in_m:
                    cur = _append_bridge(steps, ext_in_m[key].steps, -1, idx)
                    ext_loaded[key] = cur
                    p_ready[p] = cur
            if dst.space == Space.DM:
                t_pages[vid] = max(t_pages.get(vid, 0), tensor_sram_pages(dst, machine))

        base = len(steps)
        for si, st in enumerate(cand.steps):
            deps = [base + d for d in st.deps if 0 <= d < si]
            ports = st.input_ports if st.input_ports else (() if st.deps else (0,))
            deps.extend(p_ready[p] for p in ports if p in p_ready)
            steps.append(
                TimelineStep(
                    f"{op.name}.{st.name}",
                    st.engine,
                    st.us,
                    tuple(deps),
                    st.pcie_bytes,
                    st.hbm_bytes,
                    cand.sram_pages,
                    idx,
                )
            )
        for oi, ov in enumerate(op.outputs):
            if oi < len(cand.out_cuts):
                oc = cand.out_cuts[oi]
                os_i = base + cand.output_steps[oi] if cand.steps else max(0, len(steps) - 1)
                prod_step[ov] = (os_i, oc)
                if oc.space == Space.DM:
                    t_pages[ov] = max(t_pages.get(ov, 0), tensor_sram_pages(oc, machine))

        ext_out = dedup_external_output_bridges(op, cand.out_cuts, ext_outs, u_tensors, machine)
        if ext_out is None:
            errs.append(f"{op.name}:{cand.name} has FetchTopology.INVALID external output")
            return None, 0, errs
        for _, vid, bc in ext_out:
            _append_bridge(steps, bc.steps, prod_step[vid][0], idx)

    for co_v, max_p, fname in carries:
        if co_v in prod_step and tensor_sram_pages(prod_step[co_v][1], machine) > max_p:
            errs.append(f"Fold {fname!r} carry back-edge exceeds {max_p} DM pages")

    peak = peak_sram_liveness(
        [c.sram_pages for c in op_cands],
        [op.inputs for op, _ in unrolled],
        [op.outputs for op, _ in unrolled],
        t_pages,
        external_outputs=ext_outs,
        cross_stage_pairs=cross,
    )
    if peak > machine.sram_pages:
        errs.append(f"peak SRAM liveness {peak} exceeds {machine.sram_pages} pages")
    return simulate_timeline(steps, machine), peak, errs
