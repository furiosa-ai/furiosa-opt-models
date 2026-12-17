"""`OpId`-keyed physical conservation diffs across `ScheduleIr`, `VisaIr`, and `RlIr` stages."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

from ..cost.clean_events import parse_op_id
from ..ir import work
from ..ir.rl import RlIr
from ..ir.schedule import ir as sc
from ..ir.schedule import method as sm
from ..ir.visa.ir import VisaIr
from ..machine import Machine
from ..result import Err, Ok, Result
from ..structures.graph import reachable

__all__ = [
    "BarrierExcess", "CodeOverflow", "DiffError", "HbmExcess",
    "StructuralDiff", "TransferChange", "diff_stages",
]  # fmt: skip


@dataclass(frozen=True, slots=True)
class DiffError:
    """Conservation diff precondition failure (for example an incomplete RLIR dump)."""

    reason: str
    site: str


@dataclass(frozen=True, slots=True)
class HbmExcess:
    """Extra HBM transfer volume attributed to one `OpId` in the lower IR."""

    op_id: sc.OpId
    bytes: int


@dataclass(frozen=True, slots=True)
class BarrierExcess:
    """Synchronization edge in the lower IR not implied by upper-IR dependencies."""

    op_id: sc.OpId
    kind: str


@dataclass(frozen=True, slots=True)
class TransferChange:
    """Transfer engine mismatch for one `OpId` between upper and lower IRs."""

    op_id: sc.OpId
    upper: str
    lower: str


@dataclass(frozen=True, slots=True)
class CodeOverflow:
    """PE code-size budget overrun detected in lowered RLIR text sections."""

    pe: int
    actual: int
    limit: int


@dataclass(frozen=True, slots=True)
class StructuralDiff:
    """Conservation violations attributed by `OpId` across adjacent IR stages."""

    extra_hbm: tuple[HbmExcess, ...] = ()
    extra_barriers: tuple[BarrierExcess, ...] = ()
    transfer_changes: tuple[TransferChange, ...] = ()
    overflow_pes: tuple[CodeOverflow, ...] = ()

    @property
    def has_drift(self) -> bool:
        """Returns `True` when any conservation check found drift."""
        return any((self.extra_hbm, self.extra_barriers, self.transfer_changes, self.overflow_pes))

    def combine(self, other: StructuralDiff) -> StructuralDiff:
        """Monoid combination accumulating structural drift across multiple stages."""
        return StructuralDiff(
            self.extra_hbm + other.extra_hbm,
            self.extra_barriers + other.extra_barriers,
            self.transfer_changes + other.transfer_changes,
            self.overflow_pes + other.overflow_pes,
        )


def diff_stages(
    upper: sc.ScheduleIr | VisaIr,
    lower: VisaIr | RlIr,
    machine: Machine,
) -> Result[StructuralDiff, DiffError]:
    """Finds extra HBM spills, non-dependent barriers, transfer downgrades, and PE code overflow."""
    if isinstance(lower, RlIr) and isinstance(checked := lower.require_complete(), Err):
        sample = "; ".join(checked.error[:3])
        msg = f"incomplete RLIR ({len(lower.unsupported)} unsupported command(s)): {sample}"
        return Err(DiffError(msg, "rlir"))

    def summarize_items(
        pairs: list[tuple[sc.OpId, work.Item]],
    ) -> tuple[dict[sc.OpId, int], dict[sc.OpId, frozenset[str]]]:
        hbm_v, engs = defaultdict[sc.OpId, int](int), defaultdict[sc.OpId, set[str]](set)
        for oid, it in pairs:
            if isinstance(it, work.Hbm):
                hbm_v[oid] += it.bytes_count
                engs[oid].add(it.channel)
            elif isinstance(it, work.Link):
                engs[oid].add(it.kind)
        return dict(hbm_v), {oid: frozenset(e) for oid, e in engs.items()}

    def summarize_visa(visa: VisaIr) -> tuple[dict[sc.OpId, int], dict[sc.OpId, frozenset[str]]]:
        return summarize_items([(oid, it) for oid, ow in visa.ops.items() for it in ow.items])

    def summarize_rl(
        rl: RlIr,
    ) -> tuple[
        dict[sc.OpId, int], dict[sc.OpId, frozenset[str]], tuple[tuple[sc.OpId, sc.OpId, str], ...]
    ]:
        hbm_v, engs = summarize_items(
            [(oid, it) for it in rl.graph.items if (oid := parse_op_id(it.origin)) is not None]
        )
        edges = tuple(
            (src, dst, edge.reason)
            for edge in rl.graph.edges
            if (src := parse_op_id(edge.source)) is not None
            and (dst := parse_op_id(edge.target)) is not None
            and src != dst
        )
        return hbm_v, engs, edges

    def has_hbm_or_opaque(vt: sc.ValueType) -> bool:
        match vt:
            case sc.Hbm() | sc.Opaque():
                return True
            case sc.Scaled(data=d, scale=s):
                return isinstance(d, sc.Hbm) or isinstance(s, sc.Hbm)
            case _:
                return False

    def summarize_schedule(
        sched: sc.ScheduleIr,
    ) -> tuple[dict[sc.OpId, frozenset[str]], set[sc.OpId], dict[sc.OpId, frozenset[sc.OpId]]]:
        engs: dict[sc.OpId, set[str]] = defaultdict(set)
        on_chip: set[sc.OpId] = set()
        prods: dict[sc.ValId, set[sc.OpId]] = defaultdict(set)
        readers: dict[sc.ValId, set[sc.OpId]] = defaultdict(set)
        roots: dict[sc.ValId, sc.ValId] = {vid: vid for vid in sched.values}
        edges: list[tuple[sc.OpId, sc.OpId]] = []

        def walk(stmts: tuple[sc.Stmt, ...]) -> None:
            for st in stmts:
                match st:
                    case sc.Empty():
                        pass
                    case sc.Op(id=oid, method=method, args=args, outs=outs, aliases=aliases):
                        if isinstance(method, sm.PdmaMethod):
                            engs[oid].add(work.Engine.PDMA)
                        elif isinstance(
                            method, sm.TdmaMethod | sm.HbmMulticastMethod | sm.ClusterSwapMethod
                        ):
                            engs[oid].add(work.Engine.TDMA)
                        arg_vals = tuple(a.val for a in args if isinstance(a, sc.Val))
                        if not any(has_hbm_or_opaque(sched.values[v]) for v in (*arg_vals, *outs)):
                            on_chip.add(oid)
                        edges.extend(
                            (p, oid) for v in arg_vals for p in prods.get(v, ()) if p != oid
                        )
                        aliased = {ai for ai, _ in aliases}
                        for ai, oi in aliases:
                            if isinstance(a := args[ai], sc.Val):
                                buf = roots[a.val]
                                edges.extend((r, oid) for r in readers.get(buf, ()) if r != oid)
                                readers[buf].clear()
                                roots[outs[oi]] = buf
                        for idx, a in enumerate(args):
                            if isinstance(a, sc.Val) and idx not in aliased:
                                readers[roots[a.val]].add(oid)
                        for o in outs:
                            prods[o] = {oid}
                    case sc.Fold(carries=carries, body=body):
                        for c in carries:
                            prods[c.param] = set(prods.get(c.init, ()))
                            roots[c.param] = roots[c.init]
                        walk(body)
                        for c in carries:
                            prods[c.out] = set(prods.get(c.result, ())) | prods.get(c.init, set())
                            roots[c.out] = roots[c.result]
                    case sc.Branch(merges=merges, then_body=tb, else_body=eb):
                        walk(tb)
                        walk(eb)
                        for m in merges:
                            prods[m.out] = set(prods.get(m.then_val, ())) | prods.get(
                                m.else_val, set()
                            )

        walk(sched.body)
        edge_t = tuple(dict.fromkeys(edges))
        reach = {src: reachable((src,), edge_t) for src in {s for s, _ in edge_t}}
        return {oid: frozenset(e) for oid, e in engs.items()}, on_chip, reach

    if isinstance(lower, VisaIr):
        lower_hbm, lower_engs = summarize_visa(lower)
        lower_edges: tuple[tuple[sc.OpId, sc.OpId, str], ...] = ()
    else:
        lower_hbm, lower_engs, lower_edges = summarize_rl(lower)

    if isinstance(upper, VisaIr):
        upper_hbm, upper_engs = summarize_visa(upper)
        extra_hbm = tuple(
            HbmExcess(oid, d)
            for oid in sorted(lower_hbm) if (d := lower_hbm[oid] - upper_hbm.get(oid, 0)) > 0
        )  # fmt: skip
        extra_barriers = tuple(
            BarrierExcess(dst, reason)
            for src, dst, reason in lower_edges
            if reason != "data" or src not in upper.ops or dst not in upper.ops or src > dst
        )
    else:
        upper_engs, on_chip_ops, upper_reach = summarize_schedule(upper)
        extra_hbm = tuple(
            HbmExcess(oid, lower_hbm[oid])
            for oid in sorted(lower_hbm) if oid in on_chip_ops and lower_hbm[oid] > 0
        )  # fmt: skip
        extra_barriers = tuple(
            BarrierExcess(dst, reason)
            for src, dst, reason in lower_edges if dst not in upper_reach.get(src, frozenset())
        )  # fmt: skip

    transfer_changes = tuple(
        TransferChange(oid, ",".join(sorted(upper_engs[oid])), ",".join(sorted(lower_engs[oid])))
        for oid in sorted(upper_engs.keys() & lower_engs.keys())
        if upper_engs[oid] and lower_engs[oid] and upper_engs[oid] != lower_engs[oid]
    )
    pe = machine.chip.cluster.pe
    limit = pe.slices * pe.sram.dm
    overflow_pes = (
        tuple(CodeOverflow(i, sz, limit) for i, sz in enumerate(lower.pe_text) if sz > limit)
        if isinstance(lower, RlIr) else ()
    )  # fmt: skip
    return Ok(StructuralDiff(extra_hbm, extra_barriers, transfer_changes, overflow_pes))
