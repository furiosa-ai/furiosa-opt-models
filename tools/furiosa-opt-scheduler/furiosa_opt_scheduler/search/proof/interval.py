"""TCB end-to-end physical interval bound proof (ZERO solver/ortools imports)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace

from ...cost.interval import Interval, IntervalBound
from ...ir.program import Engine, Program, ShapeKey, ShapeTemplate, Space, SsaError
from ...ir.unroll import reorder_nodes, unroll_program
from ...machine.spec import Machine
from ..space import bridge as br, translayout
from ..space.cuts import CutCandidate
from ..space.ops import populate_all, populate_raw
from .bound import compute_timeline_lb
from .cert import HierarchicalCertificate, ProofCertificate
from .dual import LB_TOL
from .replay import replay_program_primal


def engine_rel_uncertainty(engine: Engine, machine: Machine) -> float:
    if engine in (Engine.MAIN, Engine.SUB):
        return max(machine.mac_rel_uncertainty, machine.switch_rel_uncertainty)
    if engine == Engine.DMA:
        return machine.dma_rel_uncertainty
    if engine == Engine.COLLECTIVE:
        return machine.collective_rel_uncertainty
    return machine.switch_rel_uncertainty


def scale_candidate(cand: CutCandidate, machine: Machine, *, upper: bool) -> CutCandidate:
    scaled = tuple(
        replace(
            st,
            us=st.us
            * (
                1.0 + engine_rel_uncertainty(st.engine, machine)
                if upper
                else 1.0 - engine_rel_uncertainty(st.engine, machine)
            ),
        )
        for st in cand.steps
    )
    return replace(cand, steps=scaled)


def resolve_concrete_bridges(
    program: Program,
    cert: ProofCertificate | HierarchicalCertificate,
    nom_by_op: Mapping[str, Mapping[str, CutCandidate]],
    machine: Machine,
) -> dict[str, str]:
    nodes = (
        reorder_nodes(program.nodes, cert.op_order) if cert.op_order is not None else program.nodes
    )
    tr = unroll_program(program, nodes)
    existing = cert.edge_bridges.to_dict() if cert.edge_bridges else {}
    seen_modes: dict[str, set[str]] = {}
    prod: dict[int, ShapeTemplate] = {}
    ext_ld: set[tuple[int, ShapeKey]] = set()
    ext_dm: dict[int, tuple[int, ShapeTemplate]] = {}
    for uo in tr.ops:
        op = uo.op
        cand = nom_by_op.get(uo.op_name, {}).get(cert.chosen.get(uo.op_name, ""))
        if cand is None:
            continue
        for p, vid in enumerate(op.inputs):
            if p >= len(cand.in_cuts):
                continue
            dst, ek = cand.in_cuts[p], f"{uo.op_name}:{p}"
            if vid in prod:
                if ek not in existing:
                    opt = translayout.resolve(prod[vid], dst, machine)
                    if opt is not None:
                        seen_modes.setdefault(ek, set()).add(opt.mode)
                continue
            key = (vid, dst.canonical_key())
            if key in ext_ld:
                continue
            stpl = br.external_input_template(tr.tensors.get(vid), dst)
            es = br.resolve_external_bridge(
                stpl, dst, ext_dm.get(vid), machine, mode=existing.get(ek)
            )
            if es is not None:
                if ek not in existing:
                    seen_modes.setdefault(ek, set()).add(es.option.mode)
                if es.option.steps:
                    ext_ld.add(key)
                    if dst.space == Space.DM and vid not in ext_dm:
                        ext_dm[vid] = (0, dst)
                elif es.dep_step >= 0:
                    ext_ld.add(key)
        for oi, ov in enumerate(op.outputs):
            if oi < len(cand.out_cuts):
                prod[ov] = cand.out_cuts[oi]
    resolved = dict(existing)
    for ek, modes in seen_modes.items():
        if len(modes) == 1:
            mode = next(iter(modes))
            if mode != "noop":
                resolved[ek] = mode
    return resolved


def select_endpoint_candidate(
    nom_cand: CutCandidate,
    end_by_name: Mapping[str, CutCandidate],
    machine: Machine,
    *,
    upper: bool,
) -> CutCandidate:
    hit = end_by_name.get(nom_cand.name)
    if (
        hit is None
        or hit.step_skeleton() != nom_cand.step_skeleton()
        or hit.boundary_key() != nom_cand.boundary_key()
    ):
        return scale_candidate(nom_cand, machine, upper=upper)
    bounded = tuple(
        replace(st, us=max(st.us, ns.us) if upper else min(st.us, ns.us))
        for st, ns in zip(hit.steps, nom_cand.steps, strict=True)
    )
    return replace(hit, steps=bounded)


SP_COLL_SUFFIXES = ("_ag_ov", "_rs_ov", "_ar_ov", "_a2a_ov", "_sp")
CROSS_OP_MODES = frozenset(
    ("rotated_pipe", "tile_fused", "cross_stage_fuse", "cross_stage_hoist", "wave0_preland")
)


def chosen_filter_by_op(chosen: Mapping[str, str]) -> dict[str, frozenset[str]]:
    out: dict[str, frozenset[str]] = {}
    for op_name, cname in chosen.items():
        names = {cname}
        for suf in SP_COLL_SUFFIXES:
            if suf in cname:
                names.add(cname.split(suf, 1)[0])
        out[op_name] = frozenset(names)
    return out


def prove_certificate_interval(
    program: Program,
    cert: ProofCertificate | HierarchicalCertificate,
    machine: Machine,
) -> IntervalBound:
    """Prove l_phys <= min_x T_silicon(x) <= T_silicon(x*) <= u_phys via Machine.interval_pair."""
    chips = cert.chips
    m_nom = machine.with_chips(chips) if machine.chips != chips else machine
    pair = m_nom.interval_pair()
    pack_nom = populate_all(program, m_nom, chips=chips)
    pack_lo = populate_all(program, pair.lo, chips=chips)
    nom_by_op = {op: {c.name: c for c in cs} for op, cs in pack_nom.raw.items()}
    lo_by_op = {op: {c.name: c for c in cs} for op, cs in pack_lo.raw.items()}
    hi_raw = populate_raw(
        program, pair.hi, chips=chips, target_by_op=chosen_filter_by_op(cert.chosen)
    )
    hi_by_op = {op: {c.name: c for c in cs} for op, cs in hi_raw.items()}
    missing = [
        op_name
        for op_name, cname in cert.chosen.items()
        if cname in nom_by_op.get(op_name, {}) and cname not in hi_by_op.get(op_name, {})
    ]
    if missing:
        if any(nom_by_op[o][cert.chosen[o]].loop_mode in CROSS_OP_MODES for o in missing):
            full_hi = populate_raw(program, pair.hi, chips=chips)
            hi_by_op = {op: {c.name: c for c in cs} for op, cs in full_hi.items()}
        else:
            extra_hi = populate_raw(program, pair.hi, chips=chips, only_ops=frozenset(missing))
            for op_name, cs in extra_hi.items():
                hi_by_op[op_name] = {c.name: c for c in cs}
    bridges = resolve_concrete_bridges(program, cert, nom_by_op, m_nom)

    lo_replay_doms: dict[str, Sequence[CutCandidate]] = {}
    hi_replay_doms: dict[str, Sequence[CutCandidate]] = {}
    lb_lo_doms: dict[str, Sequence[CutCandidate]] = {}
    for op_name, cname in cert.chosen.items():
        nom_cand = nom_by_op.get(op_name, {}).get(cname)
        if nom_cand is None:
            raise SsaError(f"chosen candidate {cname!r} missing from nominal domain of {op_name!r}")
        c_lo = select_endpoint_candidate(nom_cand, lo_by_op.get(op_name, {}), m_nom, upper=False)
        c_hi = select_endpoint_candidate(nom_cand, hi_by_op.get(op_name, {}), m_nom, upper=True)
        lo_replay_doms[op_name] = (c_lo,)
        hi_replay_doms[op_name] = (c_hi,)
        pruned_lo = pack_lo.pruned.get(op_name, ())
        if any(c.name == c_lo.name for c in pruned_lo):
            lb_lo_doms[op_name] = tuple(c_lo if c.name == c_lo.name else c for c in pruned_lo)
        else:
            lb_lo_doms[op_name] = (*pruned_lo, c_lo)
    for op_name, cs in pack_lo.pruned.items():
        lb_lo_doms.setdefault(op_name, cs)

    l_phys = compute_timeline_lb(program, lb_lo_doms, pair.lo, order_mode=cert.order_mode)
    res_lo = replay_program_primal(
        program,
        cert.chosen,
        lo_replay_doms,
        pair.lo,
        op_order=cert.op_order,
        edge_bridges=bridges or None,
    )
    res_hi = replay_program_primal(
        program,
        cert.chosen,
        hi_replay_doms,
        pair.hi,
        op_order=cert.op_order,
        edge_bridges=bridges or None,
    )
    if res_lo.timeline is None or res_lo.errors or res_hi.timeline is None or res_hi.errors:
        errs = (*res_lo.errors, *res_hi.errors)
        raise SsaError(f"interval replay failed for {program.name!r}: {'; '.join(errs)}")

    u_lo = res_lo.timeline.makespan_us
    u_hi = res_hi.timeline.makespan_us
    nom_ub = cert.upper_bound_us
    tol = max(LB_TOL, 1e-4 * max(1.0, u_hi))
    ok = l_phys <= u_lo + tol and u_lo <= nom_ub + tol and nom_ub <= u_hi + tol
    clamped_lo = min(l_phys, u_lo, u_hi)
    x_iv = Interval(min(u_lo, u_hi), max(u_lo, u_hi))
    env_iv = Interval(clamped_lo, max(clamped_lo, u_hi))
    return IntervalBound(
        program.name,
        clamped_lo,
        u_hi,
        cert.lower_bound_us,
        nom_ub,
        x_iv,
        env_iv,
        ok,
    )
