"""4-chip grouped-MoE topology discovery backed by networkx graph reachability."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import networkx as nx

from ...ir.program import AxisCut, Op, OpRole, Program

TopoName = Literal["TP4", "2xTP2", "EP4", "TEP4"]
CHAIN_ROLES = frozenset({OpRole.PROJ, OpRole.ACT, OpRole.QUANT, OpRole.ADD})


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


def is_grouped(op: Op) -> bool:
    return op.role == OpRole.PROJ and op.shape is not None and op.shape.groups > 1


def is_chain(op: Op) -> bool:
    return op.role in CHAIN_ROLES and (op.role != OpRole.PROJ or is_grouped(op))


def sp_local(op: Op) -> bool:
    """Return True when op declares chip-local sequence-parallel placement."""
    raw = op.attrs.get("parallel") or op.attrs.get("sharding")
    return isinstance(raw, str) and raw.lower() in ("sp", "sequence_parallel")


def detect_moe_topologies(program: Program, eff_c: int) -> TopoMap:
    ops = program.all_ops()
    if eff_c < 4 or not any(is_grouped(o) for o in ops):
        return TopoMap({}, frozenset(), frozenset())
    by_n = {o.name: o for o in ops}
    prod = {v: o for o in ops for v in o.outputs}
    cons: dict[int, list[Op]] = {}
    for o in ops:
        for v in o.inputs:
            cons.setdefault(v, []).append(o)

    chain_ug: nx.Graph = nx.Graph()
    flow_dg: nx.DiGraph = nx.DiGraph()
    for o in ops:
        if is_chain(o):
            chain_ug.add_node(o.name)
        if is_chain(o) or o.role == OpRole.PCIE:
            flow_dg.add_node(o.name)
    for o in ops:
        for v in o.outputs:
            for nxt in cons.get(v, ()):
                if is_chain(o) and is_chain(nxt):
                    chain_ug.add_edge(o.name, nxt.name)
                if o.name in flow_dg and nxt.name in flow_dg:
                    if not (o.role == OpRole.PCIE and nxt.role == OpRole.PCIE):
                        flow_dg.add_edge(o.name, nxt.name)

    chain_dg = flow_dg.subgraph([n for n in flow_dg if is_chain(by_n[n])])
    ext_out = set(program.outputs)
    op_modes: dict[str, tuple[TopoMode, ...]] = {}
    tagged, pcies = set(), set()

    for comp in nx.connected_components(chain_ug):
        cg = [n for n in comp if is_grouped(by_n[n])]
        if not cg:
            continue
        fwd = set(cg).union(*(nx.descendants(chain_dg, g) for g in cg))
        bwd = set(cg).union(*(nx.ancestors(chain_dg, g) for g in cg))
        xp = {by_n[x] for n in fwd for x in flow_dg.successors(n) if by_n[x].role == OpRole.PCIE}
        ep = {
            by_n[x]
            for n in bwd
            for x in flow_dg.predecessors(n)
            if by_n[x].role == OpRole.PCIE and by_n[x].attrs.get("collective") != "all_gather"
        }
        if not ep and not xp:
            continue
        fe = set(cg)
        for p in ep:
            for mid in flow_dg.successors(p.name):
                if mid in bwd:
                    fe.add(mid)
                    fe |= set(nx.descendants(chain_dg, mid)) & bwd
        tx = set(cg)
        for p in xp:
            for mid in flow_dg.predecessors(p.name):
                if mid in fwd:
                    tx.add(mid)
                    tx |= set(nx.ancestors(chain_dg, mid)) & fwd
        reg = fe | tx | {p.name for p in (ep | xp)}
        has_c2 = any(
            (t := program.tensors.get(v)) is not None and t.comm_chips == 2
            for p in (ep | xp)
            for v in p.outputs
        )
        base = 2 if has_c2 else 4
        s4, s2 = base / 4.0, base / 2.0
        modes_l = [
            TopoMode("TP4", "tp4", AxisCut("TP4", 4, "chip"), s4, s4, 1.0),
            TopoMode("2xTP2", "2xtp2", AxisCut("TP2Pair", 2, "chip"), s2, s2, 1.0),
            TopoMode("EP4", "ep4", AxisCut("EP4", 4, "chip"), s4, s4, 1.20),
        ]
        if not ep:
            modes_l.append(TopoMode("TEP4", "tep4", AxisCut("TEP4", 4, "chip"), s4, s4, 1.0))
        modes = tuple(modes_l)
        for nm in reg:
            op_modes[nm] = modes
        tagged.update(
            v
            for nm in reg
            for v in (*by_n[nm].inputs, *by_n[nm].outputs)
            if v in prod
            and v not in ext_out
            and prod[v].name in reg
            and bool(cons.get(v))
            and all(c.name in reg for c in cons[v])
        )
        pcies.update(p.name for p in (ep | xp))
    return TopoMap(op_modes, frozenset(tagged), frozenset(pcies))
