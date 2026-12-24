"""Per-`Fold` SSA analysis and hardware-invariant tile domain enumeration."""

from __future__ import annotations

from collections.abc import Mapping as PyMapping
from dataclasses import dataclass

from ...ir import mapping as mp
from ...ir.schedule import ir as sc
from ...ir.schedule.algebra import visit_stmts_ctx
from ...ir.schedule.rewrite.common import collect_defs, collect_ops, collect_uses
from ...ir.schedule.rewrite.fission_spill import resolve_tile_sym
from ...ir.visa.ir import VisaIr
from ...machine import Chip, Machine
from ...space import Space
from . import legality as leg
from .proof import Envelope, Proof, dedup_space, filter_space, of_space, pure_space

__all__ = ["SELF_TILED_VRF_OPS", "FoldInfo", "collect_folds", "fold_tiles", "value_tile_error"]
SELF_TILED_VRF_OPS = frozenset(
    {"Add", "Encode", "Magnitude", "Max", "Normalize", "RmsNorm", "Rotary", "Scale", "SwiGlu"}
)


@dataclass(frozen=True, slots=True)
class FoldInfo:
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
    has_count: bool = False


def collect_folds(ir: sc.ScheduleIr) -> tuple[FoldInfo, ...]:
    folds: list[FoldInfo] = []

    def enter(st: sc.Stmt, ctx: tuple[int, int | None]) -> tuple[int, int | None]:
        if not isinstance(st, sc.Fold):
            return ctx
        fid, defs = len(folds), frozenset(collect_defs(st.body)) | {c.param for c in st.carries}
        vids = (
            defs
            | frozenset(collect_uses(st.body))
            | {v for c in st.carries for v in (c.init, c.result, c.out)}
        )
        folds.append(
            FoldInfo(
                fid,
                st.axis,
                st.tile,
                resolve_tile_sym(ir, st),
                st.var,
                tuple(op.id for op in collect_ops(st.body)),
                tuple(op.id for op in st.body if isinstance(op, sc.Op)),
                vids,
                defs,
                frozenset(c.param for c in st.carries),
                frozenset(c.result for c in st.carries),
                ctx[0],
                ctx[1],
                any(isinstance(sub, sc.Fold) and sub.tile is not None for sub in st.body),
                isinstance(st.start, sc.Count) or isinstance(st.end, sc.Count),
            )
        )
        return (ctx[0] + 1, fid)

    visit_stmts_ctx(ir.body, (0, None), enter)
    return tuple(folds)


def value_tile_error(
    val: sc.ValueType,
    tile_ax: str,
    chip: Chip,
    bounds: PyMapping[str, int],
    *,
    trf_half: bool = False,
) -> str | None:
    if isinstance(val, sc.Opaque):
        return None
    sram, flit = chip.cluster.pe.sram, chip.cluster.pe.instruction_size
    if isinstance(val, sc.Scaled):
        if err := (
            value_tile_error(val.data, tile_ax, chip, bounds, trf_half=trf_half)
            or value_tile_error(val.scale, tile_ax, chip, bounds, trf_half=False)
        ):
            return err
        if not isinstance(val.scale, sc.Hbm) and (
            (sc_sz := val.scale.slice_size(bounds)) <= 0 or sc_sz % flit != 0
        ):
            return f"scaled scale {sc_sz}B not {flit}B flit-aligned"
        if (
            isinstance(val.data, sc.Dm)
            and isinstance(val.scale, sc.Dm)
            and (val.slice_size(bounds) > sram.dm or val.per_chip_size(bounds) > chip.dm)
        ):
            return "scaled DM exceeds chip capacity"
        return None

    def valid_map(n: mp.Mapping) -> bool:
        if isinstance(n, mp.Pair):
            return valid_map(n.left) and valid_map(n.right)
        if isinstance(n, mp.Stride | mp.Modulo) and tile_ax in n.inner.axes():
            k = n.stride if isinstance(n, mp.Stride) else n.modulo
            return valid_map(n.inner) and (sz := n.inner.allocated(bounds)) >= k and sz % k == 0
        if isinstance(n, mp.Padding) and tile_ax in n.inner.axes():
            return valid_map(n.inner) and n.inner.allocated(bounds) <= n.padding
        return valid_map(n.inner) if isinstance(n, mp.UnaryMapping) else True

    if any(not valid_map(m) for _, m in val.fields()):
        return f"Stride/Modulo/Padding violation on {tile_ax}"
    cl_sl = chip.cluster.pes * chip.cluster.pe.slices
    if isinstance(val, sc.Dm | sc.Trf | sc.Vrf):
        if val.cluster.allocated(bounds) > chip.clusters:
            return f"clusters > {chip.clusters}"
        if val.slice.allocated(bounds) > cl_sl:
            return f"slices > {cl_sl}"
    if isinstance(val, sc.Trf):
        if val.slice_size(bounds) > (cap := sram.trf // 2 if trf_half else sram.trf):
            return f"TRF {val.slice_size(bounds)} > {cap}"
        if val.scalar.byte_size(val.element.allocated(bounds)) % flit != 0:
            return f"TRF element not {flit}B flit-aligned"
    elif isinstance(val, sc.Vrf):
        vrf_flit = chip.cluster.switch.packet_bytes
        if (sz := val.slice_size(bounds)) <= 0 or sz > sram.vrf_usable or sz % vrf_flit != 0:
            return f"VRF {sz} invalid"
    elif isinstance(val, sc.Dm) and (
        val.slice_size(bounds) > sram.dm or val.per_chip_size(bounds) > chip.dm
    ):
        return "DM exceeds chip capacity"
    return None


def fold_tiles(
    ir: sc.ScheduleIr, fold_id: int, envelope: Envelope, mach: Machine, visa: VisaIr | None = None
) -> Space[int, Proof]:
    folds = collect_folds(ir)
    if not (0 <= fold_id < len(folds)):
        return Space.of((), Proof(reasons=(f"unknown fold_id {fold_id}",)))
    if (info := folds[fold_id]).tile is None:
        return pure_space(1)
    base, sym, chip = info.tile, info.tile_sym, mach.chip
    ops_by = {op.id: op for op in collect_ops(ir.body)}
    fold_ops = tuple(ops_by[oid] for oid in info.op_ids if oid in ops_by)
    trf_in = frozenset(
        a.val for op in fold_ops if op.is_contract for a in op.args if isinstance(a, sc.Val)
    )
    touched = tuple(
        (vid, vt)
        for vid in sorted(info.val_ids)
        if not isinstance(vt := ir.values[vid], sc.Hbm | sc.Opaque) and sym in vt.axes()
    )
    if not touched:
        return pure_space(base)
    hbm_caps = {
        ht.element.left.size
        for op in fold_ops
        for a in op.args
        if isinstance(a, sc.Val)
        and isinstance(
            ht := (r.data if isinstance(r := ir.values[a.val], sc.Scaled) else r), sc.Hbm
        )
        and isinstance(ht.element, mp.Pair)
        and isinstance(ht.element.left, mp.Symbol)
        and ht.element.left.size > 0
    }
    max_ext = envelope.max_extent(info.axis, base)
    hi = max(base, min(min(hbm_caps) if hbm_caps else max_ext * 2, max_ext * 2))
    raw = sorted(
        {base}
        | {
            1 << b
            for b in range(hi.bit_length())
            if (1 << b) <= hi and ((1 << b) >= base or base % (1 << b) == 0)
        }
    )
    t_ids = {v for v, _ in touched}
    vrf_lim, errs = chip.cluster.pe.sram.vrf_usable, dict[int, str]()

    def ok_tile(cand: int) -> bool:
        if cand == base:
            return True
        if any(cap % cand != 0 for cap in hbm_caps):
            errs[cand] = f"tile={cand}: Hbm Cap % Tile != 0"
            return False
        ext = {info.axis: cand, sym: cand}
        if visa is not None and cand > base:
            for op in fold_ops:
                if op.op in SELF_TILED_VRF_OPS or (ow := visa.ops.get(op.id)) is None:
                    continue
                vals = (*op.outs, *(a.val for a in op.args if isinstance(a, sc.Val)))
                if any(v in t_ids for v in vals) and ow.scratch.vrf * cand > vrf_lim * base:
                    errs[cand] = f"tile={cand} {op.tag}: scaled VRF exceeds {vrf_lim}"
                    return False
        for vid, vt in touched:
            if err := value_tile_error(
                vt.rescale(sym, base, cand), sym, chip, ext, trf_half=vid in trf_in
            ):
                errs[cand] = f"tile={cand} v{vid}: {err}"
                return False
        for op in fold_ops:
            if (
                op.is_contract
                and len(op.args) >= 2
                and op.outs
                and isinstance(op.args[0], sc.Val)
                and isinstance(op.args[1], sc.Val)
            ):
                a_t = ir.values[op.args[0].val].rescale(sym, base, cand)
                a_s = ir.values[op.args[1].val].rescale(sym, base, cand)
                d_m = ir.values[op.outs[0]].rescale(sym, base, cand)
                w_pair: tuple[sc.Dm, sc.Vrf] | None = None
                if (
                    len(op.args) >= 4
                    and isinstance(op.args[2], sc.Val)
                    and isinstance(op.args[3], sc.Val)
                ):
                    wv = ir.values[op.args[2].val].rescale(sym, base, cand)
                    wsv = ir.values[op.args[3].val].rescale(sym, base, cand)
                    wd_raw = wv.data if isinstance(wv, sc.Scaled) else wv
                    if isinstance(wd_raw, sc.Dm) and isinstance(wsv, sc.Vrf):
                        w_pair = (wd_raw, wsv)
                if (
                    isinstance(a_t, sc.Trf)
                    and isinstance(a_s, sc.Vrf)
                    and isinstance(d_m, sc.Dm)
                    and not leg.contract_row_coverage_legal((a_t, a_s), d_m, sym, ext, w_pair)
                ):
                    errs[cand] = f"tile={cand} {op.tag}: Fp8Channel row/out coverage mismatch"
                    return False
            if not (op.is_transfer and op.outs and op.args and isinstance(op.args[0], sc.Val)):
                continue
            sv = ir.values[op.args[0].val].rescale(sym, base, cand)
            dv = ir.values[op.outs[0]].rescale(sym, base, cand)
            sd = (
                (sv.scale if isinstance(dv, sc.Vrf) else sv.data)
                if isinstance(sv, sc.Scaled)
                else sv
            )
            dd = dv.data if isinstance(dv, sc.Scaled) else dv
            if op.method.kind == "Switch":
                if (
                    isinstance(sd, sc.Dm | sc.Trf | sc.Vrf)
                    and isinstance(dd, sc.Dm | sc.Trf | sc.Vrf)
                    and sd.slice.allocated({**sd.axis_sizes(), **ext})
                    != dd.slice.allocated({**dd.axis_sizes(), **ext})
                ):
                    errs[cand] = f"tile={cand} {op.tag}: Switch slice mismatch"
                    return False
                if (
                    isinstance(sd, sc.Dm)
                    and isinstance(dd, sc.Trf)
                    and not leg.trf_switch_legal(sv, dv, mach, ext)
                    and leg.route_dm_for_trf(sd, dd, mach, ext) is None
                ):
                    errs[cand] = f"tile={cand} {op.tag}: Dm->Trf Switch route illegal"
                    return False
                if (
                    isinstance(sd, sc.Dm)
                    and isinstance(dd, sc.Dm)
                    and not leg.dma_transfer_legal(sd, dd)
                ):
                    errs[cand] = f"tile={cand} {op.tag}: Switch/DMA sub-8B element mismatch"
                    return False
            elif (
                op.method.kind == "Direct"
                and isinstance(sd, sc.Dm)
                and isinstance(dd, sc.Vrf)
                and not leg.direct_dm_vrf_legal(sd, dd, ext)
            ):
                errs[cand] = f"tile={cand} {op.tag}: Direct Dm->Vrf size mismatch"
                return False
            elif (
                op.method.kind == "Tdma"
                and isinstance(sd, sc.Hbm)
                and isinstance(dd, sc.Dm)
                and not leg.hbm_load_elem_preserved(sd, dd, sym, ext)
            ):
                errs[cand] = f"tile={cand} {op.tag}: Hbm->Dm element mismatch"
                return False
        return True

    return dedup_space(filter_space(of_space(raw), ok_tile, lambda c: errs[c]), lambda c: c)
