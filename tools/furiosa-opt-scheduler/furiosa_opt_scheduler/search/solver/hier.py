"""Hierarchical Fold / Branch / Window exact solver with exact original-IR primal replay."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from ...ir.program import Branch, Engine, Fold, FrozenMapping, Node, Op, Program, SsaError, Window
from ...machine.spec import Machine
from ..proof.cert import HierarchicalCertificate, RegionCertificate
from ..proof.replay import check_duplicate_names, replay_program_primal
from ..proof.timeline_lb import compute_timeline_lb
from ..space.bridge import tensor_sram_pages
from ..space.cuts import CutCandidate, DominanceWitness
from .beam import beam_seeds
from .bnb import solve_flat_exact
from .reorder import apply_carry_preference


def _sub_program(
    name: str,
    nodes: tuple[Node, ...],
    program: Program,
    ins: tuple[int, ...],
    outs: tuple[int, ...],
) -> Program:
    return Program(
        name,
        ins,
        outs,
        nodes,
        program.tensors,
        program.counts,
        program.source_kind,
        program.chips_hint,
    )


def _ops_of(nodes: Sequence[Node]) -> list[Op]:
    out: list[Op] = []
    for n in nodes:
        if isinstance(n, Op):
            out.append(n)
        elif isinstance(n, Fold):
            out.extend(_ops_of(n.body))
        elif isinstance(n, Branch):
            for a in n.arms:
                out.extend(_ops_of(a.body))
        elif isinstance(n, Window):
            for part in (n.prologue, n.body, n.epilogue):
                out.extend(_ops_of(part))
    return out


def solve_hierarchical_exact(
    program: Program,
    domains: Mapping[str, Sequence[CutCandidate]],
    machine: Machine,
    *,
    max_plans: int = 2000,
    max_expansions: int = 5000,
    witnesses: Sequence[DominanceWitness] = (),
    chips: int = 1,
    order_mode: str = "dag",
) -> HierarchicalCertificate:
    """Certify Fold/Branch/Window hierarchy with full-domain outer LB and exact replay."""
    dup_errs = check_duplicate_names(domains)
    if dup_errs:
        raise SsaError("; ".join(dup_errs))

    regions: list[RegionCertificate] = []
    combined_chosen: dict[str, str] = {}
    region_order_parts: list[str] = []
    any_reordered = False
    outer_eng: dict[str, float] = {
        Engine.MAIN.value: 0.0,
        Engine.DMA.value: 0.0,
        Engine.COLLECTIVE.value: 0.0,
    }
    top_ops: list[Op] = []

    def _flush_top_ops(idx: int) -> None:
        nonlocal any_reordered
        if not top_ops:
            return
        sub = _sub_program(
            f"{program.name}.seq_{idx}",
            tuple(top_ops),
            program,
            top_ops[0].inputs,
            top_ops[-1].outputs,
        )
        sub_dom = {o.name: domains[o.name] for o in top_ops}
        cert = solve_flat_exact(
            sub,
            sub_dom,
            machine,
            max_plans=max_plans,
            max_expansions=max_expansions,
            chips=chips,
            order_mode=order_mode,
        )
        regions.append(RegionCertificate(sub.name, "seq", 1, None, cert))
        combined_chosen.update(cert.chosen.to_dict())
        any_reordered = any_reordered or (cert.op_order is not None)
        region_order_parts.extend(
            cert.op_order if cert.op_order is not None else [o.name for o in top_ops]
        )
        for k in outer_eng:
            outer_eng[k] += cert.engine_lbs.get(k, 0.0)
        top_ops.clear()

    def _solve_region_nodes(
        reg_name: str,
        kind: str,
        count: int,
        active_arm: int | None,
        nodes: tuple[Node, ...],
        ins: tuple[int, ...],
        outs: tuple[int, ...],
        fold_ctx: Fold | None = None,
    ) -> None:
        nonlocal any_reordered
        flat_ops = _ops_of(nodes)
        if not flat_ops:
            return
        sub = _sub_program(reg_name, tuple(flat_ops), program, ins, outs)
        sub_dom = {o.name: domains[o.name] for o in flat_ops}
        cert = solve_flat_exact(
            sub,
            sub_dom,
            machine,
            max_plans=max_plans,
            max_expansions=max_expansions,
            chips=chips,
            order_mode=order_mode,
        )
        regions.append(RegionCertificate(reg_name, kind, count, active_arm, cert))
        any_reordered = any_reordered or (cert.op_order is not None)
        region_order_parts.extend(
            cert.op_order if cert.op_order is not None else [o.name for o in flat_ops]
        )
        reg_chosen = cert.chosen.to_dict()
        if fold_ctx is not None and fold_ctx.count >= 2:
            clim = dict.fromkeys(fold_ctx.carry_out, fold_ctx.max_back_edge_pages)
            by_op = {o.name: {c.name: c for c in sub_dom[o.name]} for o in flat_ops}
            carry_ok = all(
                tensor_sram_pages(by_op[o.name][reg_chosen[o.name]].out_cuts[oi], machine)
                <= clim[ov]
                for o in flat_ops
                for oi, ov in enumerate(o.outputs)
                if ov in clim and oi < len(by_op[o.name][reg_chosen[o.name]].out_cuts)
            )
            best_c, best_u = (reg_chosen, cert.upper_bound_us) if carry_ok else (None, float("inf"))
            for ch in beam_seeds(
                sub, flat_ops, sub_dom, machine, carry_limits=clim, op_order=cert.op_order
            ):
                ctl, _, cerrs = replay_program_primal(
                    sub, ch, sub_dom, machine, op_order=cert.op_order
                )
                if ctl is not None and not cerrs and ctl.makespan_us < best_u:
                    best_c, best_u = ch, ctl.makespan_us
            if best_c is not None:
                reg_chosen = best_c
        combined_chosen.update(reg_chosen)
        if fold_ctx is not None:
            apply_carry_preference(fold_ctx, flat_ops, combined_chosen, domains, machine)
        for k in outer_eng:
            outer_eng[k] += cert.engine_lbs.get(k, 0.0) * count

    for idx, node in enumerate(program.nodes):
        if isinstance(node, Op):
            top_ops.append(node)
        else:
            _flush_top_ops(idx)
            if isinstance(node, Fold):
                _solve_region_nodes(
                    node.name,
                    "fold",
                    node.count,
                    None,
                    node.body,
                    node.carry_in,
                    node.carry_out,
                    fold_ctx=node,
                )
            elif isinstance(node, Branch):
                a_idx = node.active_arm if node.active_arm is not None else 0
                arm = node.arms[a_idx]
                _solve_region_nodes(
                    f"{node.name}.{arm.name}", "branch", 1, a_idx, arm.body, (), arm.outputs
                )
                for other_i, other in enumerate(node.arms):
                    if other_i != a_idx:
                        for op in _ops_of(other.body):
                            combined_chosen.setdefault(op.name, domains[op.name][0].name)
            elif isinstance(node, Window):
                _solve_region_nodes(
                    node.name,
                    "window",
                    1,
                    None,
                    (*node.prologue, *node.body, *node.epilogue),
                    (),
                    node.outputs,
                )
    _flush_top_ops(len(program.nodes))

    comb_order = tuple(dict.fromkeys(region_order_parts)) if any_reordered else None
    tl, _, errs = replay_program_primal(
        program, combined_chosen, domains, machine, op_order=comb_order
    )
    if tl is None or errs:
        comb_order = None
        for topo in ("", "TP4", "2xTP2", "EP4"):
            fb = {
                op.name: min(
                    [c for c in domains[op.name] if topo and c.topology == topo]
                    or list(domains[op.name]),
                    key=lambda c: (c.sram_pages, c.cp_us(), c.name),
                ).name
                for op in program.all_ops()
            }
            for node in program.nodes:
                if isinstance(node, Fold):
                    apply_carry_preference(node, _ops_of(node.body), fb, domains, machine)
            tl, _, errs = replay_program_primal(program, fb, domains, machine)
            if tl is not None and not errs:
                combined_chosen = fb
                break
        if tl is None or errs:
            raise SsaError(f"hierarchical primal illegal for {program.name!r}: {'; '.join(errs)}")

    tl_lb = compute_timeline_lb(program, domains, machine, order_mode=order_mode)
    outer_lb = max(max(outer_eng.values(), default=0.0), tl_lb)
    if len(regions) == 1 and regions[0].count == 1 and regions[0].kind != "window":
        outer_lb = max(outer_lb, regions[0].cert.lower_bound_us)
    if outer_lb > tl.makespan_us and outer_lb <= tl.makespan_us + 1e-4:
        outer_lb = tl.makespan_us

    return HierarchicalCertificate(
        program.name,
        FrozenMapping(combined_chosen),
        outer_lb,
        tl.makespan_us,
        FrozenMapping(outer_eng),
        tuple(regions),
        tuple(witnesses),
        False,
        chips,
        comb_order,
        order_mode,
    )
