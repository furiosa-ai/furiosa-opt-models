"""Generic reduce-axis `Tile` span auto-discovery and heterogeneous-tile fission cuts."""

from __future__ import annotations

from dataclasses import dataclass

from ...ir import work
from ...ir.mapping import contiguous_run
from ...ir.schedule import ir as sc
from ...ir.schedule import rewrite as rw
from ...ir.schedule.ir import Dm, Fold, Hbm, Opaque, OpId, Scaled, ScheduleIr, Stmt, ValId
from ...ir.schedule.rewrite import fission_spill as fs
from ...ir.schedule.rewrite.axis_sem import candidate_fold_axes, chunk_vt, find_tilable_spans
from ...ir.schedule.rewrite.common import collect_defs, collect_ops, collect_uses
from ...ir.visa.ir import VisaIr
from ...machine import Machine
from ...result import Ok
from .coordinates import divisors
from .operand import dm_parts, op_vals
from .tiles import value_tile_error

__all__ = [
    "ReduceTileProposal",
    "discover_reduce_tiles",
    "reduce_tile_rewrites",
    "spill_fission_cuts",
]


@dataclass(frozen=True, slots=True)
class ReduceTileProposal:
    axis: str
    factor: int
    span: tuple[OpId, ...]
    oversized_vals: tuple[ValId, ...]
    max_chunk_bytes: int


def discover_reduce_tiles(
    ir: ScheduleIr, visa: VisaIr, mach: Machine
) -> tuple[ReduceTileProposal, ...]:
    sram, ops_by = mach.chip.cluster.pe.sram, {op.id: op for op in collect_ops(ir.body)}
    trf_h, vrf_c = sram.trf // 2, sram.vrf_usable

    def chunk_bytes(orig: sc.ValueType, ch: sc.ValueType, ch_n: int) -> int | None:
        eo, ec = orig.axis_sizes(), ch.axis_sizes()
        if isinstance(orig, Scaled) and isinstance(ch, Scaled):
            d_sl, s_sl = ch.data.slice_size(ec), ch.scale.slice_size(ec)
            return (
                d_sl
                if d_sl <= trf_h
                and s_sl <= vrf_c
                and orig.data.per_chip_size(eo) == ch_n * ch.data.per_chip_size(ec)
                and orig.scale.per_chip_size(eo) == ch_n * ch.scale.per_chip_size(ec)
                else None
            )
        if isinstance(orig, Dm) and isinstance(ch, Dm):
            d_sl = ch.slice_size(ec)
            return (
                d_sl
                if d_sl <= trf_h and orig.per_chip_size(eo) == ch_n * ch.per_chip_size(ec)
                else None
            )
        return 0

    props: list[ReduceTileProposal] = []
    for ax in candidate_fold_axes(ir):
        for sp in find_tilable_spans(ir, ax):
            if not any(
                (op := ops_by.get(oid))
                and (
                    op.is_contract
                    or (
                        (ow := visa.ops.get(oid)) is not None
                        and any(isinstance(i, work.Dpe) for i in ow.items)
                    )
                )
                for oid in sp.op_ids
            ):
                continue
            dm_in = tuple(v for v in sp.sliced_inputs if dm_parts(ir.values[v]) is not None)
            if not (
                over := tuple(
                    v
                    for v in dm_in
                    if (vt.data if isinstance(vt := ir.values[v], Scaled) else vt).slice_size(
                        vt.axis_sizes()
                    )
                    > trf_h
                )
            ):
                continue
            found = 0
            for ch_n in (d for d in divisors(sp.full_size) if d >= 2):
                if (fac := sp.full_size // ch_n) <= 0:
                    continue
                cbs = [
                    chunk_bytes(o, ch, ch_n)
                    if value_tile_error(
                        ch := chunk_vt(o := ir.values[v], ax, sp.full_size, fac),
                        ax,
                        mach.chip,
                        ch.axis_sizes(),
                    )
                    is None
                    else None
                    for v in dm_in
                ]
                if all(c is not None for c in cbs) and isinstance(
                    rw.apply(ir, rw.Tile(ax, fac, span=sp.op_ids), mach), Ok
                ):
                    props.append(
                        ReduceTileProposal(ax, fac, sp.op_ids, over, max((c or 0) for c in cbs))
                    )
                    found += 1
                    if found >= 2:
                        break
    return tuple(props)


def reduce_tile_rewrites(ir: ScheduleIr, visa: VisaIr, mach: Machine) -> tuple[rw.Tile, ...]:
    return tuple(
        rw.Tile(p.axis, p.factor, span=p.span) for p in discover_reduce_tiles(ir, visa, mach)
    )


def spill_fission_cuts(ir: ScheduleIr, st: Fold, idx: int, mach: Machine) -> tuple[rw.Fission, ...]:
    if len(body := st.body) < 2:
        return ()
    zeros, cap = list[rw.Fission](), fs.infer_cap_axis(ir, st) if st.tile is not None else None
    t_sym = fs.resolve_tile_sym(ir, st) if st.tile is not None else ""
    trf_in = frozenset(v for op in collect_ops(body) if op.is_contract for v in op_vals(op))
    c_tiles = (
        tuple(
            sorted(
                {st.tile}
                | {
                    1 << b
                    for b in range(1, cap[1].bit_length() + 1)
                    if (1 << b) <= cap[1] and cap[1] % (1 << b) == 0
                }
            )
        )
        if (st.tile is not None and cap is not None)
        else ()
    )

    def max_legal(stmts: tuple[Stmt, ...]) -> int:
        assert st.tile is not None
        vids = sorted(
            v
            for v in (collect_defs(stmts) | collect_uses(stmts))
            if not isinstance(ir.values[v], Hbm | Opaque) and t_sym in ir.values[v].axes()
        )
        return max(
            (
                t
                for t in c_tiles
                if all(
                    value_tile_error(
                        rv := (
                            ir.values[v].rescale(t_sym, st.tile, t)
                            if t != st.tile
                            else ir.values[v]
                        ),
                        t_sym,
                        mach.chip,
                        {**rv.axis_sizes(), t_sym: t},
                        trf_half=v in trf_in,
                    )
                    is None
                    for v in vids
                )
            ),
            default=st.tile,
        )

    sec, bus = mach.chip.hbm.write_sector, max(1, mach.chip.hbm.bus_width // 8)

    def eff_b(s_vt: sc.ValueType, h_vt: sc.ValueType) -> int:
        if isinstance(s_vt, Scaled) and isinstance(h_vt, Scaled):
            return eff_b(s_vt.data, h_vt.data) + eff_b(s_vt.scale, h_vt.scale)
        if isinstance(s_vt, Dm) and isinstance(h_vt, Hbm):
            burst = max(1, s_vt.scalar.byte_size(contiguous_run(s_vt.element, h_vt.element)))
            return int(
                h_vt.per_chip_size()
                * (((burst + sec - 1) // sec) * sec / burst)
                * (8.0 if burst < bus else 1.0)
            )
        return h_vt.per_chip_size() if isinstance(h_vt, Hbm) else 0

    ranked: list[tuple[int, int, rw.Fission]] = []
    for cut in range(1, len(body)):
        p1, p2 = body[:cut], body[cut:]
        if not (cross := sorted(collect_defs(p1) & collect_uses(p2))):
            zeros.append(rw.Fission(axis=st.axis, cut=cut, index=idx))
            continue
        spills = [v for v in cross if fs.remat_hbm_load(ir, p1, st, v) is None]
        if (
            st.tile is None
            or cap is None
            or len(spills) > 2
            or not (
                any(o.is_contract for o in collect_ops(p1))
                and any(o.is_contract for o in collect_ops(p2))
            )
        ):
            continue
        tys = [fs.spill_hbm_type(ir.values[v], t_sym, cap[0], cap[1]) for v in spills]
        cross_cl_spill = any(
            (s_p := dm_parts(ir.values[sv])) is not None
            and any(
                o.is_transfer
                and sv in op_vals(o)
                and (d_p := dm_parts(ir.values[o.outs[0]])) is not None
                and s_p[0].cluster != d_p[0].cluster
                for o in collect_ops(p2)
                if o.outs
            )
            for sv in spills
        )
        if any(not isinstance(t, Hbm | Scaled) for t in tys) or (
            max_legal(p1) == max_legal(p2) and not cross_cl_spill
        ):
            continue
        sz = sum(
            eff_b(ir.values[v], t)
            for v, t in zip(spills, tys, strict=True)
            if isinstance(t, Hbm | Scaled)
        )
        ranked.append((sz, cut, rw.Fission(axis=st.axis, cut=cut, index=idx)))
    ranked.sort(key=lambda item: (item[0], item[1]))
    lim = ranked[0][0] * 2 if ranked else 0
    return (*zeros, *(r for sz, _, r in ranked[:2] if sz <= lim))
