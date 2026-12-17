"""Per-`Fold` SSA analysis and hardware-invariant tile domain enumeration."""

from __future__ import annotations

from collections.abc import Mapping as PyMapping
from dataclasses import dataclass

from ....ir import mapping as mp
from ....ir.schedule import ir as sc
from ....ir.schedule.rewrites.common import collect_defs, collect_ops, collect_uses
from ....ir.visa.ir import VisaIr
from ....machine import Chip, Machine
from ....space import Space
from .proof import Envelope, Proof, dedup_space, filter_space, of_space, pure_space

__all__ = ["FoldInfo", "collect_folds", "fold_tiles", "value_tile_error"]


@dataclass(frozen=True, slots=True)
class FoldInfo:
    """Structural SSA summary of one `Fold` loop inside a `ScheduleIr`."""

    fold_id: int
    axis: str
    tile: int | None
    tile_sym: str
    var: str
    op_ids: tuple[sc.OpId, ...]
    direct_op_ids: tuple[sc.OpId, ...]
    val_ids: frozenset[sc.ValId]
    def_ids: frozenset[sc.ValId]
    carry_params: frozenset[sc.ValId]
    carry_results: frozenset[sc.ValId]
    depth: int
    parent: int | None
    has_inner_tiled: bool


def collect_folds(schedule: sc.ScheduleIr) -> tuple[FoldInfo, ...]:
    """Collects pre-order `FoldInfo` summaries for every `Fold` in `schedule`."""
    folds: list[FoldInfo] = []

    def resolve_sym(fold: sc.Fold, vids: frozenset[sc.ValId]) -> str:
        if fold.tile is None:
            return fold.axis
        sizes: dict[str, int] = {}
        for vid in vids:
            vt = schedule.values[vid]
            if not isinstance(vt, sc.Hbm | sc.Opaque):
                for sym, sz in vt.axis_sizes().items():
                    sizes[sym] = max(sizes.get(sym, 0), sz)
        if fold.axis in sizes:
            return fold.axis
        cands = sorted(sym for sym, sz in sizes.items() if sz == fold.tile)
        if not cands:
            return fold.axis
        low = fold.axis.lower()
        return next((c for c in cands if low in c.lower()), cands[0])

    def walk(stmts: tuple[sc.Stmt, ...], depth: int, parent: int | None) -> None:
        for st in stmts:
            match st:
                case sc.Fold(axis=ax, tile=t, var=var, carries=carries, body=body):
                    fid = len(folds)
                    all_ops = tuple(op.id for op in collect_ops(body))
                    direct = tuple(op.id for op in body if isinstance(op, sc.Op))
                    defs = frozenset(collect_defs(body)) | frozenset(c.param for c in carries)
                    vids = (
                        defs
                        | frozenset(collect_uses(body))
                        | frozenset(v for c in carries for v in (c.init, c.result, c.out))
                    )
                    has_in = any(isinstance(sub, sc.Fold) and sub.tile is not None for sub in body)
                    folds.append(
                        FoldInfo(
                            fid,
                            ax,
                            t,
                            resolve_sym(st, vids),
                            var,
                            all_ops,
                            direct,
                            vids,
                            defs,
                            frozenset(c.param for c in carries),
                            frozenset(c.result for c in carries),
                            depth,
                            parent,
                            has_in,
                        )  # fmt: skip
                    )
                    walk(body, depth + 1, fid)
                case sc.Branch(then_body=tb, else_body=eb):
                    walk(tb, depth, parent)
                    walk(eb, depth, parent)
                case sc.Empty() | sc.Op():
                    pass

    walk(schedule.body, 0, None)
    return tuple(folds)


def value_tile_error(
    val: sc.ValueType,
    tile_ax: str,
    chip: Chip,
    bounds: PyMapping[str, int],
    *,
    trf_half: bool = False,
) -> str | None:
    """Checks mapping divisibility, padding, 64B flit, slice/cluster, and SRAM caps."""
    if isinstance(val, sc.Opaque):
        return None
    if isinstance(val, sc.Scaled):
        if err := value_tile_error(val.data, tile_ax, chip, bounds, trf_half=trf_half):
            return err
        if err := value_tile_error(val.scale, tile_ax, chip, bounds, trf_half=False):
            return err
        flit, sc_sz = chip.cluster.pe.instruction_size, val.scale.slice_size(bounds)
        if not isinstance(val.scale, sc.Hbm) and (sc_sz <= 0 or sc_sz % flit != 0):
            return f"scaled scale {sc_sz}B not {flit}B flit-aligned"
        sram = chip.cluster.pe.sram
        if (
            isinstance(val.data, sc.Dm)
            and isinstance(val.scale, sc.Dm)
            and (val.slice_size(bounds) > sram.dm or val.per_chip_size(bounds) > chip.dm)
        ):
            return "scaled DM exceeds chip capacity"
        return None

    def valid_map(node: mp.Mapping) -> bool:
        match node:
            case mp.Pair(left=lf, right=rt):
                return valid_map(lf) and valid_map(rt)
            case mp.Stride(inner=inn, stride=k) | mp.Modulo(inner=inn, modulo=k) if (
                tile_ax in inn.axes()
            ):
                sz = inn.allocated(bounds)
                return valid_map(inn) and sz >= k and sz % k == 0
            case mp.Padding(inner=inn, padding=p) if tile_ax in inn.axes():
                return valid_map(inn) and inn.allocated(bounds) <= p
            case mp.UnaryMapping(inner=inn):
                return valid_map(inn)
            case _:
                return True

    if any(not valid_map(m) for _, m in val.fields()):
        return f"Stride/Modulo/Padding violation on {tile_ax}"
    sram, flit = chip.cluster.pe.sram, chip.cluster.pe.instruction_size
    cl_slices = chip.cluster.pes * chip.cluster.pe.slices
    if isinstance(val, sc.Dm | sc.Trf | sc.Vrf):
        if val.cluster.allocated(bounds) > chip.clusters:
            return f"clusters > {chip.clusters}"
        if val.slice.allocated(bounds) > cl_slices:
            return f"slices > {cl_slices}"
    if isinstance(val, sc.Trf):
        cap = sram.trf // 2 if trf_half else sram.trf
        if val.slice_size(bounds) > cap:
            return f"TRF {val.slice_size(bounds)} > {cap}"
        if val.scalar.byte_size(val.element.allocated(bounds)) % flit != 0:
            return f"TRF element not {flit}B flit-aligned"
    elif isinstance(val, sc.Vrf):
        sz = val.slice_size(bounds)
        if sz <= 0 or sz > sram.vrf_usable or sz % flit != 0:
            return f"VRF {sz} invalid"
    elif isinstance(val, sc.Dm) and (
        val.slice_size(bounds) > sram.dm or val.per_chip_size(bounds) > chip.dm
    ):
        return "DM exceeds chip capacity"
    return None


def fold_tiles(
    schedule: sc.ScheduleIr,
    fold_id: int,
    envelope: Envelope,
    machine: Machine,
    visa: VisaIr | None = None,
) -> Space[int, Proof]:
    """Enumerates legal power-of-2 tile factors for `fold_id` enforcing all hardware invariants."""
    folds = collect_folds(schedule)
    if fold_id < 0 or fold_id >= len(folds):
        return Space.of((), Proof(reasons=(f"unknown fold_id {fold_id}",)))
    info = folds[fold_id]
    if info.tile is None or info.has_inner_tiled:
        return pure_space(info.tile or 1)
    base, sym, chip = info.tile, info.tile_sym, machine.chip
    ops_by_id = {op.id: op for op in collect_ops(schedule.body)}
    fold_ops = tuple(ops_by_id[oid] for oid in info.op_ids if oid in ops_by_id)
    trf_in = frozenset(
        a.val for op in fold_ops if op.op == "Contract" for a in op.args if isinstance(a, sc.Val)
    )
    touched = tuple(
        (vid, schedule.values[vid])
        for vid in sorted(info.val_ids)
        if not isinstance(schedule.values[vid], sc.Hbm | sc.Opaque)
        and sym in schedule.values[vid].axes()
    )
    hbm_caps = {
        ht.element.left.size
        for op in fold_ops
        for a in op.args
        if isinstance(a, sc.Val)
        and isinstance(ht := schedule.values[a.val], sc.Hbm)
        and isinstance(ht.element, mp.Pair)
        and isinstance(ht.element.left, mp.Symbol)
        and ht.element.left.size > 0
    }
    hi = max(base, min(4096, envelope.max_extent(info.axis, base) * 2))
    raw = sorted(
        {base}
        | {
            1 << b
            for b in range(hi.bit_length())
            if (1 << b) <= hi and ((1 << b) >= base or base % (1 << b) == 0)
        }
    )

    def check_tile(cand: int) -> str | None:
        if cand == base:
            return None
        if any(cap % cand != 0 for cap in hbm_caps):
            return f"tile={cand}: Hbm Cap % Tile != 0"
        ext = {info.axis: cand, sym: cand}
        vrf_lim = chip.cluster.pe.sram.vrf_usable
        if visa is not None and cand > base:
            for op in fold_ops:
                ow = visa.ops.get(op.id)
                if ow is not None and ow.scratch.vrf * cand > vrf_lim * base:
                    return f"tile={cand} op:{op.id}: scaled VRF exceeds {vrf_lim}"
        for vid, vt in touched:
            err = value_tile_error(
                vt.rescale(sym, base, cand), sym, chip, ext, trf_half=vid in trf_in
            )
            if err is not None:
                return f"tile={cand} v{vid}: {err}"
        return None

    errs: dict[int, str] = {}

    def pred(cand: int) -> bool:
        if (err := check_tile(cand)) is not None:
            errs[cand] = err
            return False
        return True

    return dedup_space(filter_space(of_space(raw), pred, lambda c: errs[c]), lambda c: c)
