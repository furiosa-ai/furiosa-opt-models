"""Fold tile rescaling and witnessed 1:1 edge transfer extraction for `derivation`."""

from __future__ import annotations

from collections.abc import Mapping as PyMapping
from dataclasses import dataclass

from ...ir.schedule import ir as sc
from ...ir.schedule.method import ExecMethod
from ...result import Err, Ok, Result
from ..program.model import EdgeId, Program, Solution
from ..space.sequence import FoldInfo

__all__ = ["TransferGroup", "collect_transfer_groups", "rescale_for_fold", "rescale_for_op"]


@dataclass(frozen=True, slots=True)
class TransferGroup:
    """Explicit 1:1 witnessed `InsertTransfer` bound to one active `EdgeId`."""

    edge_id: EdgeId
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
        or isinstance(vt, sc.Opaque)
        or (isinstance(vt, sc.Hbm) and info.tile_sym not in vt.axes())
    ):
        return vt
    return vt.rescale(info.tile_sym, info.tile, chosen_tile)


def rescale_for_op(
    vt: sc.ValueType, oid: sc.OpId, fold_by_id: PyMapping[int, FoldInfo], tiles: PyMapping[int, int]
) -> sc.ValueType:
    """Rescales `vt` across every enclosing tiled `Fold` containing `oid`."""
    cur = vt
    for fid, info in fold_by_id.items():
        if oid in info.op_ids:
            cur = rescale_for_fold(cur, info, tiles.get(fid))
    return cur


def collect_transfer_groups(
    current: sc.ScheduleIr,
    program: Program,
    solution: Solution,
    fold_by_id: PyMapping[int, FoldInfo],
) -> Result[tuple[TransferGroup, ...], sc.Violation]:
    """Extracts 1:1 witnessed `TransferGroup`s from active `EdgeDomain`s; rejects gaps."""
    ten_v = program.variables.tensor
    handled: set[tuple[sc.ValId, sc.OpId]] = set()
    groups: list[TransferGroup] = []

    for edge in ten_v.edges:
        u, w = edge.producer, edge.consumer
        if u is None:
            lu = 0
        else:
            if int(u) not in solution.tensor.layouts:
                return Err(
                    sc.Violation("InsertTransfer", f"missing explicit layout for {sc.op_tag(u)}")
                )
            lu = solution.tensor.layouts[int(u)]
            if lu < 0 or lu >= len(ten_v.layouts[u]):
                return Err(
                    sc.Violation("InsertTransfer", f"{sc.op_tag(u)} layout {lu} out of domain")
                )
        if int(w) not in solution.tensor.layouts:
            return Err(
                sc.Violation("InsertTransfer", f"missing explicit layout for {sc.op_tag(w)}")
            )
        lw = solution.tensor.layouts[int(w)]
        if lw < 0 or lw >= len(ten_v.layouts[w]):
            return Err(sc.Violation("InsertTransfer", f"{sc.op_tag(w)} layout {lw} out of domain"))
        if ten_v.layouts[w][lw].elided:
            continue
        w_in, cur_src = ten_v.layouts[w][lw].in_layouts, current.values.get(edge.val)
        if (raw_dst := w_in.get(edge.val)) is None or cur_src is None:
            continue
        dst_vt = rescale_for_op(raw_dst, w, fold_by_id, solution.sequence.tiles)
        if dst_vt != cur_src:
            if (lu, lw) not in edge.plans:
                return Err(
                    sc.Violation(
                        "InsertTransfer",
                        f"{sc.op_tag(w)} missing edge plan pair {(lu, lw)} on v{edge.val}",
                    )
                )
            plans = edge.plans[(lu, lw)]
            eid = int(edge.id)
            if eid not in solution.tensor.edges:
                return Err(
                    sc.Violation("InsertTransfer", f"edge:{eid} missing selected plan index")
                )
            pidx = solution.tensor.edges[eid]
            if not plans or pidx < 0 or pidx >= len(plans):
                return Err(
                    sc.Violation(
                        "InsertTransfer",
                        f"{sc.op_tag(w)} unsupported edge conversion v{edge.val}: "
                        f"{cur_src.kind} -> {dst_vt.kind}",
                    )
                )
            groups.append(TransferGroup(edge.id, edge.val, dst_vt, plans[pidx].to_method(), (w,)))
            handled.add((edge.val, w))

    for oid in program.variables.op_ids:
        oi = int(oid)
        if oi not in solution.tensor.layouts:
            return Err(
                sc.Violation("InsertTransfer", f"missing explicit layout for {sc.op_tag(oid)}")
            )
        lu_o = solution.tensor.layouts[oi]
        if lu_o < 0 or lu_o >= len(ten_v.layouts[oid]):
            return Err(
                sc.Violation("InsertTransfer", f"{sc.op_tag(oid)} layout {lu_o} out of domain")
            )
        lc = ten_v.layouts[oid][lu_o]
        if lc.elided:
            continue
        for vid, raw_dst in lc.in_layouts.items():
            if (vid, oid) in handled or vid not in current.values:
                continue
            dst_vt = rescale_for_op(raw_dst, oid, fold_by_id, solution.sequence.tiles)
            if dst_vt != current.values[vid]:
                return Err(
                    sc.Violation(
                        "InsertTransfer",
                        f"{sc.op_tag(oid)} unwitnessed conversion on v{vid}: "
                        f"{current.values[vid].kind} -> {dst_vt.kind}",
                    )
                )
    return Ok(tuple(groups))
