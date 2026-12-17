"""Pre-store and post-load DM coalescing search choices and `InsertTransfer` derivation."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from collections.abc import Mapping as PyMapping

from ...ir import schedule as sc
from ...ir import work
from ...ir.mapping import Broadcast, Modulo, Pair, Stride, Symbol, contiguous_run
from ...ir.schedule import layout as ly
from ...ir.schedule.format import strip_pipeline_suffix
from ...ir.schedule.rewrite import Residency, Rewrite
from ...ir.work import ComputeUnit, Engine, HbmDirection, MemorySpace
from ...machine import Machine
from ..space import switch
from ..space.transfer import Transfer, TransferKind, TransferPlan
from .assignment import Choice
from .spacetime.tensor_space import ClusterSharding, TensorRealization, TrfOperand

__all__ = [
    "coalesced_store_layout",
    "emit_input_transfers",
    "tile_load_realizations",
    "tile_store_realizations",
]


def coalesced_store_layout(
    src: ly.DmTensor, dst: ly.HbmTensor, sizes: PyMapping[str, int], machine: Machine
) -> tuple[ly.DmTensor, ly.InterTranspose, int] | None:
    """Builds a `256 B`-burst coalesced `DmTensor` reachable from `src` via `InterTranspose`."""
    eff, sector = {**src.axis_sizes(), **sizes}, machine.chip.hbm.write_sector
    burst_b = src.scalar.byte_size(contiguous_run(src.element, dst.element))
    elem_b = max(1, src.scalar.byte_size(1))
    if burst_b <= 0 or burst_b >= sector or sector % elem_b != 0:
        return None
    target_elems = sector // elem_b
    el = src.element
    if (
        not isinstance(el, Pair) or not isinstance(el.left, Symbol)
        or not isinstance(el.right, Modulo) or not isinstance(el.right.inner, Symbol)
    ):  # fmt: skip
        return None
    row_sym, col_sym, inner_e = el.left, el.right.inner, el.right.modulo
    if inner_e <= 0 or target_elems % inner_e != 0:
        return None
    factor = target_elems // inner_e
    col_sz = eff.get(col_sym.symbol, col_sym.size) or col_sym.size
    row_sz = eff.get(row_sym.symbol, row_sym.size) or row_sym.size
    if (
        factor <= 1 or (factor & (factor - 1)) != 0
        or col_sz % target_elems != 0 or row_sz < factor or row_sz % factor != 0
    ):  # fmt: skip
        return None
    inner_sl = Pair(
        left=Stride(inner=col_sym, stride=target_elems),
        right=Modulo(inner=row_sym, modulo=factor),
    )
    if isinstance(src.slice, Stride) and src.slice.inner == col_sym and src.slice.stride == inner_e:
        new_sl: ly.Mapping = inner_sl
    elif (
        isinstance(src.slice, Pair) and isinstance(src.slice.right, Stride)
        and src.slice.right.inner == col_sym and src.slice.right.stride == inner_e
    ):  # fmt: skip
        new_sl = Pair(left=src.slice.left, right=inner_sl)
    else:
        return None
    new_el = Pair(
        left=Stride(inner=row_sym, stride=factor),
        right=Modulo(inner=col_sym, modulo=target_elems),
    )
    coal = src.model_copy(update={"name": f"{src.name}_coal", "slice": new_sl, "element": new_el})
    cluster_slices = machine.chip.cluster.pes * machine.chip.cluster.pe.slices
    if (
        coal.slice.allocated(eff) != src.slice.allocated(eff)
        or coal.slice.allocated(eff) > cluster_slices
        or coal.element.allocated(eff) != src.element.allocated(eff)
    ):
        return None
    cfgs = switch.configs(
        switch.SliceDelta(src.slice, src.element, coal.slice, coal.element), eff, machine
    )
    hit = next(((c, r) for c, r in cfgs if isinstance(c, ly.InterTranspose)), None)
    return (coal, hit[0], hit[1]) if hit is not None else None


def tile_coalesce(
    run: sc.Run, dm_t: ly.DmTensor, hbm_t: ly.HbmTensor,
    ext_list: Sequence[PyMapping[str, int]], machine: Machine,
) -> tuple[tuple[TensorRealization, ...], ...]:  # fmt: skip
    """Builds coalesced `256 B`-burst `TileStore` or `TileLoad` realizations with `Switch<Sub>`."""
    is_load = run.op_kind is sc.OpKind.TILE_LOAD
    pe_slices, sector = machine.chip.cluster.pe.slices, machine.chip.hbm.write_sector
    direction = HbmDirection.READ if is_load else HbmDirection.WRITE
    per_shape: list[TensorRealization] = []
    for ext in ext_list:
        if (res := coalesced_store_layout(dm_t, hbm_t, ext, machine)) is None:
            return ()
        coal, cfg, ring = res
        eff = {**coal.axis_sizes(), **ext}
        if is_load:
            cfgs = switch.configs(
                switch.SliceDelta(coal.slice, coal.element, dm_t.slice, dm_t.element), eff, machine
            )
            if (
                hit := next(((c, r) for c, r in cfgs if isinstance(c, ly.InterTranspose)), None)
            ) is None:
                return ()
            cfg, ring = hit
        src_b, slice_b = max(1, coal.per_chip_size(eff)), max(1, coal.slice_size(eff))
        act_cl = max(1, coal.cluster.allocated(eff))
        act_sl = act_cl * max(1, coal.slice.allocated(eff))
        act_pe = max(1, (act_sl + pe_slices - 1) // pe_slices)
        reps = act_cl if isinstance(coal.cluster, Broadcast) else 1
        sw_it = work.Switch(
            f"{run.named}_coal", src_b, ring, cfg.kind, cfg.slice0, slice_b, ComputeUnit.SUB
        )
        sr_it = work.Sram(
            f"{run.named}_coal", src_b, act_pe, False, act_sl,
            slice_bytes=slice_b, unit=ComputeUnit.SUB,
        )  # fmt: skip
        hbm_it = work.Hbm(
            run.named, src_b, sector, direction, Engine.TDMA, act_cl, act_pe, act_sl, reps
        )
        sw_p = TransferPlan(TransferKind.SWITCH, cfg, (sw_it, sr_it))
        dma_p = TransferPlan(TransferKind.DMA_COPY, None, (hbm_it,))
        plans = (dma_p, sw_p) if is_load else (sw_p, dma_p)
        per_shape.append(TensorRealization(
            ClusterSharding.OUT_CLUSTER, TrfOperand.ACTIVATION, dm_t if is_load else hbm_t, 0,
            plans, replaces_base=True, input_layouts=((dm_t.name, coal),),
        ))  # fmt: skip
    return (tuple(per_shape),)


def tile_store_realizations(
    run: sc.Run, layouts: PyMapping[str, ly.Tensor],
    ext_list: Sequence[PyMapping[str, int]], machine: Machine,
) -> tuple[tuple[TensorRealization, ...], ...]:  # fmt: skip
    """Enumerates coalesced `256 B`-burst `TileStore` realizations with `input_layouts`."""
    if run.op_kind is not sc.OpKind.TILE_STORE or not ext_list:
        return ()
    dst_t = layouts.get(run.output)
    ops = (layouts.get(o.name) for o in run.operands)
    dm_t = next((t for t in ops if isinstance(t, ly.DmTensor)), None)
    return tile_coalesce(run, dm_t, dst_t, ext_list, machine) if (
        isinstance(dst_t, ly.HbmTensor) and dm_t is not None
    ) else ()  # fmt: skip


def tile_load_realizations(
    run: sc.Run, layouts: PyMapping[str, ly.Tensor],
    ext_list: Sequence[PyMapping[str, int]], machine: Machine,
) -> tuple[tuple[TensorRealization, ...], ...]:  # fmt: skip
    """Enumerates coalesced `256 B`-burst `TileLoad` realizations with post-load `Switch<Sub>`."""
    if run.op_kind is not sc.OpKind.TILE_LOAD or not ext_list:
        return ()
    dst_t = layouts.get(run.output)
    ops = (layouts.get(o.name) for o in run.operands)
    h_t = next((t for t in ops if isinstance(t, ly.HbmTensor)), None)
    return tile_coalesce(run, dst_t, h_t, ext_list, machine) if (
        isinstance(dst_t, ly.DmTensor) and h_t is not None
    ) else ()  # fmt: skip


def emit_input_transfers(
    schedule: sc.ScheduleIr, choices: PyMapping[tuple[str, str], Choice],
    machine: Machine, emit: Callable[[Rewrite], None],
) -> None:  # fmt: skip
    """Emits `Residency` and `InsertTransfer` rewrites for coalesced `TileLoad`/`TileStore`."""
    tmap = {t.name: t for t in schedule.tensors}
    prod_by_name, cons_by_name = dict[str, str](), dict[str, list[str]]()

    def index_graph(steps: tuple[sc.Step, ...]) -> None:
        for s in steps:
            if isinstance(s, sc.Run):
                for nm in (s.bind, *s.all_outputs()):
                    prod_by_name[nm] = s.bind
                for o in s.operands:
                    cons_by_name.setdefault(o.name, []).append(s.bind)
            elif isinstance(s, sc.Each):
                index_graph(s.body)
            else:
                index_graph((*s.then_body, *s.else_body))

    index_graph(schedule.body)
    seen: set[tuple[str, str, str]] = set()

    def rescale_like(template: ly.Tensor, ref: ly.Tensor) -> ly.Tensor:
        out, ref_sz = template, ref.axis_sizes()
        for ax, old_sz in template.axis_sizes().items():
            if (new_sz := ref_sz.get(ax)) is not None and new_sz != old_sz:
                out = out.rescale(ax, old_sz, new_sz)
        return out

    def sw_method(src_t: ly.Tensor, dst_t: ly.Tensor, name: str) -> sc.SwitchMethod | sc.TdmaMethod:
        eff = {**src_t.axis_sizes(), **dst_t.axis_sizes()}
        tp = Transfer(src_t, dst_t, name).primary(eff, machine)
        if tp.kind is TransferKind.SWITCH and tp.switch is not None:
            return sc.SwitchMethod(tu=ComputeUnit.SUB, switch=tp.switch)
        return sc.TdmaMethod()

    def walk(steps: tuple[sc.Step, ...]) -> None:
        for s in steps:
            if isinstance(s, sc.Run):
                ch = choices.get((s.named, strip_pipeline_suffix(s.output))) or choices.get(
                    (s.named, "")
                )
                for orig_in, target_t in (
                    ch.mapping.input_layouts if ch is not None and ch.mapping is not None else ()
                ):
                    if orig_in == strip_pipeline_suffix(s.output):
                        cur_dst = tmap.get(s.output)
                        cons = tuple(dict.fromkeys(
                            b for nm in (s.bind, s.output) for b in cons_by_name.get(nm, ())
                        ))  # fmt: skip
                        dm_nm = f"{s.output}_dm"
                        if cur_dst is None or not cons or (key := (s.bind, cons[0], dm_nm)) in seen:
                            continue
                        seen.add(key)
                        coal = rescale_like(target_t, cur_dst).model_copy(update={"name": s.output})
                        emit(Residency(s.output, MemorySpace.DM, coal))
                        emit(sc.InsertTransfer(
                            s.bind, cons[0], dm_nm, cur_dst.model_copy(update={"name": dm_nm}),
                            sw_method(coal, cur_dst, dm_nm), cons,
                        ))  # fmt: skip
                        continue
                    src_nm = next(
                        (o.name for o in s.operands if strip_pipeline_suffix(o.name) == orig_in),
                        None,
                    )
                    prod_b = prod_by_name.get(src_nm) if src_nm is not None else None
                    cur_src = tmap.get(src_nm) if src_nm is not None else None
                    if src_nm is None or prod_b is None or cur_src is None:
                        continue
                    dst_t = rescale_like(target_t, cur_src)
                    if (key := (prod_b, s.bind, dst_t.name)) in seen:
                        continue
                    seen.add(key)
                    emit(sc.InsertTransfer(
                        prod_b, s.bind, dst_t.name, dst_t, sw_method(cur_src, dst_t, dst_t.name)
                    ))  # fmt: skip
            elif isinstance(s, sc.Each):
                walk(s.body)
            else:
                walk(s.then_body)
                walk(s.else_body)

    walk(schedule.body)
