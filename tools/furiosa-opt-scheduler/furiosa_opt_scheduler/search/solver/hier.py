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
            out.extend(_ops_of(n.prologue))
            out.extend(_ops_of(n.body))
            out.extend(_ops_of(n.epilogue))
    return out


def _apply_carry_preference(
    fold: Fold,
    chosen: dict[str, str],
    domains: Mapping[str, Sequence[CutCandidate]],
    machine: Machine,
) -> None:
    """When fold.count >= 2, ensure carry_out producing ops respect max_back_edge_pages."""
    if fold.count < 2:
        return
    carry_set = set(fold.carry_out)
    for op in _ops_of(fold.body):
        carry_ports = [oi for oi, ov in enumerate(op.outputs) if ov in carry_set]
        if not carry_ports:
            continue
        cur = next((c for c in domains[op.name] if c.name == chosen.get(op.name)), None)
        if cur is not None and all(
            tensor_sram_pages(cur.out_cuts[p], machine) <= fold.max_back_edge_pages
            for p in carry_ports
            if p < len(cur.out_cuts)
        ):
            continue
        legal = [
            c
            for c in domains[op.name]
            if all(
                tensor_sram_pages(c.out_cuts[p], machine) <= fold.max_back_edge_pages
                for p in carry_ports
                if p < len(c.out_cuts)
            )
        ]
        if legal:
            chosen[op.name] = min(legal, key=lambda c: (c.cp_us(), c.sram_pages, c.name)).name


def solve_hierarchical_exact(
    program: Program,
    domains: Mapping[str, Sequence[CutCandidate]],
    machine: Machine,
    *,
    max_plans: int = 2000,
    max_expansions: int = 5000,
    witnesses: Sequence[DominanceWitness] = (),
    chips: int = 1,
) -> HierarchicalCertificate:
    """Certify Fold/Branch/Window hierarchy with full-domain outer LB and exact replay."""
    dup_errs = check_duplicate_names(domains)
    if dup_errs:
        raise SsaError("; ".join(dup_errs))

    regions: list[RegionCertificate] = []
    combined_chosen: dict[str, str] = {}
    outer_eng: dict[str, float] = {
        Engine.MAIN.value: 0.0,
        Engine.DMA.value: 0.0,
        Engine.COLLECTIVE.value: 0.0,
    }
    top_ops: list[Op] = []

    def _flush_top_ops(idx: int) -> None:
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
            sub, sub_dom, machine, max_plans=max_plans, max_expansions=max_expansions, chips=chips
        )
        regions.append(RegionCertificate(sub.name, "seq", 1, None, cert))
        combined_chosen.update(cert.chosen.to_dict())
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
        flat_ops = _ops_of(nodes)
        if not flat_ops:
            return
        sub = _sub_program(reg_name, tuple(flat_ops), program, ins, outs)
        sub_dom = {o.name: domains[o.name] for o in flat_ops}
        cert = solve_flat_exact(
            sub, sub_dom, machine, max_plans=max_plans, max_expansions=max_expansions, chips=chips
        )
        regions.append(RegionCertificate(reg_name, kind, count, active_arm, cert))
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
            best_c = reg_chosen if carry_ok else None
            best_u = cert.upper_bound_us if carry_ok else float("inf")
            for cand_ch in beam_seeds(sub, flat_ops, sub_dom, machine, carry_limits=clim):
                ctl, _, cerrs = replay_program_primal(sub, cand_ch, sub_dom, machine)
                if ctl is not None and not cerrs and ctl.makespan_us < best_u:
                    best_c, best_u = cand_ch, ctl.makespan_us
            if best_c is not None:
                reg_chosen = best_c
        combined_chosen.update(reg_chosen)
        if fold_ctx is not None:
            _apply_carry_preference(fold_ctx, combined_chosen, domains, machine)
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
                # Ensure inactive arms also have chosen entries if needed for codegen inspection.
                for other_i, other in enumerate(node.arms):
                    if other_i != a_idx:
                        for op in _ops_of(other.body):
                            combined_chosen.setdefault(op.name, domains[op.name][0].name)
            elif isinstance(node, Window):
                all_w = (*node.prologue, *node.body, *node.epilogue)
                _solve_region_nodes(node.name, "window", 1, None, all_w, (), node.outputs)
    _flush_top_ops(len(program.nodes))

    # Exact expanded original-IR primal replay (16/11 & Window L=2 pro|body invariant!).
    tl, _, errs = replay_program_primal(program, combined_chosen, domains, machine)
    if tl is None or errs:
        # Low-SRAM legal fallback across all ops (honoring Fold carry_out & 4-chip topology).
        for topo in ("", "TP4", "2xTP2", "EP4"):
            fallback = {}
            for op in program.all_ops():
                scoped = [c for c in domains[op.name] if topo and c.topology == topo] or list(
                    domains[op.name]
                )
                fallback[op.name] = min(
                    scoped, key=lambda c: (c.sram_pages, c.cp_us(), c.name)
                ).name
            for node in program.nodes:
                if isinstance(node, Fold):
                    _apply_carry_preference(node, fallback, domains, machine)
            tl, _, errs = replay_program_primal(program, fallback, domains, machine)
            if tl is not None and not errs:
                combined_chosen = fallback
                break
        if tl is None or errs:
            raise SsaError(f"hierarchical primal illegal for {program.name!r}: {'; '.join(errs)}")

    tl_lb = compute_timeline_lb(program, domains, machine)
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
    )
