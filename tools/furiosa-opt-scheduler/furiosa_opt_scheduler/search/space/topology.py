"""4-chip grouped-MoE topology discovery and weight/restore conservation specs."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Literal

from ...ir.program import AxisCut, Op, OpRole, Program

TopoName = Literal["TP4", "2xTP2", "EP4"]

_CHAIN_ROLES = frozenset({OpRole.PROJ, OpRole.ACT, OpRole.QUANT, OpRole.ADD})


@dataclass(frozen=True, slots=True)
class TopoMode:
    name: TopoName
    tag: str
    cut: AxisCut
    weight_scale: float
    restore_scale: float
    compute_skew: float = 1.0


@dataclass(frozen=True, slots=True)
class TopoMap:
    op_modes: dict[str, tuple[TopoMode, ...]]
    tagged_vids: frozenset[int]
    pcie_ops: frozenset[str]


def _make_modes(base_shards: int) -> tuple[TopoMode, ...]:
    s4 = base_shards / 4.0
    s2 = base_shards / 2.0
    return (
        TopoMode("TP4", "tp4", AxisCut("TP4", 4, "chip"), s4, s4, 1.0),
        TopoMode("2xTP2", "2xtp2", AxisCut("TP2Pair", 2, "chip"), s2, s2, 1.0),
        TopoMode("EP4", "ep4", AxisCut("EP4", 4, "chip"), s4, s4, 1.20),
    )


def _is_grouped_proj(op: Op) -> bool:
    return op.role == OpRole.PROJ and op.shape is not None and op.shape.groups > 1


def _is_chain_op(op: Op) -> bool:
    return op.role in _CHAIN_ROLES and (op.role != OpRole.PROJ or _is_grouped_proj(op))


def _region_base_shards(pcies: set[Op], program: Program) -> int:
    for p in pcies:
        for vid in p.outputs:
            ts = program.tensors.get(vid)
            if ts is not None and ts.comm_chips == 2:
                return 2
    return 4


def detect_moe_topologies(program: Program, eff_c: int) -> TopoMap:
    """Detect 4-chip grouped-MoE regions coupled to PCIE collectives by graph structure."""
    if eff_c < 4:
        return TopoMap({}, frozenset(), frozenset())
    ops = program.all_ops()
    grouped = [o for o in ops if _is_grouped_proj(o)]
    if not grouped:
        return TopoMap({}, frozenset(), frozenset())

    prod: dict[int, Op] = {v: o for o in ops for v in o.outputs}
    cons: dict[int, list[Op]] = {}
    for o in ops:
        for v in o.inputs:
            cons.setdefault(v, []).append(o)

    visited_g: set[str] = set()
    op_modes: dict[str, tuple[TopoMode, ...]] = {}
    tagged_vids: set[int] = set()
    pcie_ops: set[str] = set()

    for seed in grouped:
        if seed.name in visited_g:
            continue
        # Collect connected component of grouped PROJ ops via chain ops (stopping at PCIE).
        comp_ops: dict[str, Op] = {seed.name: seed}
        q_c: deque[Op] = deque([seed])
        while q_c:
            cur = q_c.popleft()
            for v in cur.outputs:
                for nxt in cons.get(v, ()):
                    if _is_chain_op(nxt) and nxt.name not in comp_ops:
                        comp_ops[nxt.name] = nxt
                        q_c.append(nxt)
            for v in cur.inputs:
                p = prod.get(v)
                if p is not None and _is_chain_op(p) and p.name not in comp_ops:
                    comp_ops[p.name] = p
                    q_c.append(p)
        comp_g = [o for o in comp_ops.values() if _is_grouped_proj(o)]
        visited_g.update(o.name for o in comp_g)

        # Forward reach from grouped PROJs to exit PCIEs.
        fwd_ops: dict[str, Op] = {o.name: o for o in comp_g}
        fwd_v: set[int] = set()
        exit_p: set[Op] = set()
        qf: deque[int] = deque(v for o in comp_g for v in o.outputs)
        while qf:
            v = qf.popleft()
            if v in fwd_v:
                continue
            fwd_v.add(v)
            for nxt in cons.get(v, ()):
                if nxt.role == OpRole.PCIE:
                    exit_p.add(nxt)
                elif _is_chain_op(nxt) and nxt.name not in fwd_ops:
                    fwd_ops[nxt.name] = nxt
                    qf.extend(nxt.outputs)

        # Backward reach from grouped PROJs to entry PCIEs.
        bwd_ops: dict[str, Op] = {o.name: o for o in comp_g}
        bwd_v: set[int] = set()
        entry_p: set[Op] = set()
        qb: deque[int] = deque(v for o in comp_g for v in o.inputs if v in prod)
        while qb:
            v = qb.popleft()
            if v in bwd_v:
                continue
            bwd_v.add(v)
            p = prod.get(v)
            if p is None:
                continue
            if p.role == OpRole.PCIE:
                entry_p.add(p)
            elif _is_chain_op(p) and p.name not in bwd_ops:
                bwd_ops[p.name] = p
                qb.extend(iv for iv in p.inputs if iv in prod)

        if not entry_p and not exit_p:
            continue

        # Exact vids on paths from entry_p -> comp_g and comp_g -> exit_p (plus internal comp_g).
        from_entry: set[int] = set()
        qe: deque[int] = deque(v for p in entry_p for v in p.outputs)
        while qe:
            v = qe.popleft()
            if v in from_entry or v not in bwd_v:
                continue
            from_entry.add(v)
            for nxt in cons.get(v, ()):
                if nxt.name in bwd_ops and nxt.name not in {o.name for o in comp_g}:
                    qe.extend(nxt.outputs)

        to_exit: set[int] = set()
        qx: deque[int] = deque(v for p in exit_p for v in p.inputs if v in fwd_v)
        for o in comp_g:
            qx.extend(v for v in o.inputs if v in fwd_v)
        while qx:
            v = qx.popleft()
            if v in to_exit or v not in fwd_v:
                continue
            to_exit.add(v)
            p = prod.get(v)
            if p is not None and p.name in fwd_ops:
                qx.extend(iv for iv in p.inputs if iv in fwd_v)

        reg_vids = from_entry | to_exit
        modes = _make_modes(_region_base_shards(entry_p | exit_p, program))
        reg_ops: set[str] = {o.name for o in (*comp_g, *entry_p, *exit_p)}
        for o in (*fwd_ops.values(), *bwd_ops.values()):
            if any(v in reg_vids for v in (*o.inputs, *o.outputs)):
                reg_ops.add(o.name)
        # Only tag vids whose producer and every consumer live inside the coupled region.
        safe_vids = {
            v
            for v in reg_vids
            if v in prod
            and prod[v].name in reg_ops
            and all(c.name in reg_ops for c in cons.get(v, ()))
        }
        for name in reg_ops:
            op_modes[name] = modes
        tagged_vids.update(safe_vids)
        pcie_ops.update(p.name for p in (entry_p | exit_p))

    return TopoMap(op_modes, frozenset(tagged_vids), frozenset(pcie_ops))
