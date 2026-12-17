"""SSA/alias-respecting Kahn op ordering and grouped transfer extraction for `derivation`."""

from __future__ import annotations

import heapq
from collections.abc import Mapping as PyMapping
from dataclasses import dataclass

from ...ir.schedule import ir as sc
from ...ir.schedule.method import ExecMethod
from ...machine import Machine
from ..program.model import Program, Solution
from ..space.sequence import FoldInfo
from ..space.transfer import transfer_alternatives

__all__ = ["TransferGroup", "collect_transfer_groups", "order_block_ops", "rescale_for_fold"]


@dataclass(frozen=True, slots=True)
class TransferGroup:
    """Grouped multi-consumer `InsertTransfer` sharing `(producer, layout, method)`."""

    producer: sc.ValId
    layout: sc.ValueType
    method: ExecMethod
    consumers: tuple[sc.OpId, ...]


def rescale_for_fold(
    vt: sc.ValueType, info: FoldInfo | None, chosen_tile: int | None
) -> sc.ValueType:
    """Rescales `vt` along `info.tile_sym` when `Tile` changed `info.tile -> chosen_tile`."""
    if (
        info is None
        or info.tile is None
        or chosen_tile is None
        or chosen_tile == info.tile
        or isinstance(vt, sc.Hbm | sc.Opaque)
    ):
        return vt
    return vt.rescale(info.tile_sym, info.tile, chosen_tile)


def collect_transfer_groups(
    current: sc.ScheduleIr,
    program: Program,
    solution: Solution,
    fold_by_id: PyMapping[int, FoldInfo],
    machine: Machine,
) -> tuple[TransferGroup, ...]:
    """Groups active edge and input boundary mismatches sharing `(producer, layout, method)`."""
    vars_p = program.variables
    seq_v, ten_v = vars_p.sequence, vars_p.tensor
    groups: dict[
        tuple[sc.ValId, str, str], tuple[sc.ValId, sc.ValueType, ExecMethod, list[sc.OpId]]
    ] = {}
    handled: set[tuple[sc.ValId, sc.OpId]] = set()

    def add_group(prod_v: sc.ValId, dst_vt: sc.ValueType, meth: ExecMethod, cons: sc.OpId) -> None:
        gkey = (prod_v, dst_vt.format_rust(), meth.model_dump_json())
        if gkey not in groups:
            groups[gkey] = (prod_v, dst_vt, meth, [])
        if cons not in groups[gkey][3]:
            groups[gkey][3].append(cons)

    for edge in ten_v.edges:
        u, w = edge.producer, edge.consumer
        lu = solution.tensor.layouts.get(int(u), 0)
        lw = solution.tensor.layouts.get(int(w), 0)
        if ten_v.layouts[w][lw].elided:
            continue
        plans = edge.plans.get((lu, lw))
        if not plans:
            continue
        raw_dst = ten_v.layouts[w][lw].in_layouts.get(edge.val)
        cur_src = current.values.get(edge.val)
        if raw_dst is None or cur_src is None:
            continue
        fid = seq_v.fold_of.get(w)
        if fid is None:
            fid = seq_v.fold_of.get(u)
        dst_vt = rescale_for_fold(
            raw_dst,
            fold_by_id.get(fid) if fid is not None else None,
            solution.sequence.tiles.get(fid) if fid is not None else None,
        )
        if dst_vt == cur_src:
            continue
        pidx = solution.tensor.edges.get(int(edge.id), 0)
        add_group(edge.val, dst_vt, plans[pidx].to_method(), w)
        handled.add((edge.val, w))

    shape0 = program.parameters.shapes[0]
    for oid in vars_p.op_ids:
        lu = solution.tensor.layouts.get(int(oid), 0)
        lc = ten_v.layouts[oid][lu]
        if lc.elided:
            continue
        fid = seq_v.fold_of.get(oid)
        f_info = fold_by_id.get(fid) if fid is not None else None
        chosen_t = solution.sequence.tiles.get(fid) if fid is not None else None
        for vid, raw_dst in lc.in_layouts.items():
            if (vid, oid) in handled or vid not in current.values:
                continue
            dst_vt = rescale_for_fold(raw_dst, f_info, chosen_t)
            cur_src = current.values[vid]
            if dst_vt == cur_src:
                continue
            alts = transfer_alternatives(cur_src, dst_vt, shape0, machine).items
            if alts:
                add_group(vid, dst_vt, alts[0].to_method(), oid)

    return tuple(
        TransferGroup(prod_v, dst_vt, meth, tuple(cids))
        for prod_v, dst_vt, meth, cids in groups.values()
    )


def order_block_ops(
    stmts: tuple[sc.Stmt, ...], priorities: PyMapping[sc.OpId, int]
) -> tuple[sc.OpId, ...]:
    """Kahn topo-sort per contiguous `Op` segment preserving SSA, alias WAR, and barriers."""
    segments: list[list[sc.Op]] = []
    cur: list[sc.Op] = []
    for st in stmts:
        if isinstance(st, sc.Empty):
            continue
        if isinstance(st, sc.Op):
            cur.append(st)
        elif cur:
            segments.append(cur)
            cur = []
    if cur:
        segments.append(cur)

    def sort_segment(seg: list[sc.Op]) -> list[sc.OpId]:
        if len(seg) <= 1:
            return [op.id for op in seg]
        pos = {op.id: idx for idx, op in enumerate(seg)}
        ids = tuple(op.id for op in seg)
        adj: dict[sc.OpId, list[sc.OpId]] = {oid: [] for oid in ids}
        indeg: dict[sc.OpId, int] = {oid: 0 for oid in ids}
        seen_e: set[tuple[sc.OpId, sc.OpId]] = set()

        def link(src: sc.OpId, dst: sc.OpId) -> None:
            if src != dst and src in pos and dst in pos and (src, dst) not in seen_e:
                seen_e.add((src, dst))
                adj[src].append(dst)
                indeg[dst] += 1

        prod_of: dict[sc.ValId, sc.OpId] = {}
        root_of: dict[sc.ValId, sc.ValId] = {}
        last_w: dict[sc.ValId, sc.OpId] = {}
        readers: dict[sc.ValId, list[sc.OpId]] = {}
        for op in seg:
            oid = op.id
            aliased_args = frozenset(ai for ai, _ in op.aliases)
            for idx, a in enumerate(op.args):
                if not isinstance(a, sc.Val):
                    continue
                if (p := prod_of.get(a.val)) is not None:
                    link(p, oid)
                buf = root_of.get(a.val, a.val)
                if (w := last_w.get(buf)) is not None:
                    link(w, oid)
                if idx not in aliased_args:
                    readers.setdefault(buf, []).append(oid)
            for ai, oi in op.aliases:
                if ai < len(op.args) and isinstance(arg := op.args[ai], sc.Val):
                    buf = root_of.get(arg.val, arg.val)
                    for r in readers.get(buf, ()):
                        link(r, oid)
                    if (w := last_w.get(buf)) is not None:
                        link(w, oid)
                    readers[buf] = []
                    last_w[buf] = oid
                    if oi < len(op.outs):
                        root_of[op.outs[oi]] = buf
            for o in op.outs:
                prod_of[o] = oid
                root_of.setdefault(o, o)
                last_w.setdefault(root_of[o], oid)

        heap: list[tuple[int, int, sc.OpId]] = [
            (priorities.get(oid, pos[oid]), pos[oid], oid) for oid in ids if indeg[oid] == 0
        ]
        heapq.heapify(heap)
        seg_out: list[sc.OpId] = []
        while heap:
            _, _, u = heapq.heappop(heap)
            seg_out.append(u)
            for v in adj[u]:
                indeg[v] -= 1
                if indeg[v] == 0:
                    heapq.heappush(heap, (priorities.get(v, pos[v]), pos[v], v))
        if len(seg_out) < len(seg):
            done = set(seg_out)
            seg_out.extend(oid for oid in ids if oid not in done)
        return seg_out

    ordered: list[sc.OpId] = []
    for seg in segments:
        ordered.extend(sort_segment(seg))
    return tuple(ordered)
