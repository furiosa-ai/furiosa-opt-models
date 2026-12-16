"""Pre-store DM coalescing search choices and `InsertTransfer` derivation emission."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from collections.abc import Mapping as PyMapping

from ...ir import work
from ...ir.mapping import Broadcast, Modulo, Pair, Stride, Symbol, contiguous_run
from ...ir.schedule import (
    Each,
    InsertTransfer,
    OpKind,
    Run,
    ScheduleIr,
    Step,
    SwitchMethod,
    TdmaMethod,
)
from ...ir.schedule import layout as ly
from ...ir.schedule.format import strip_pipeline_suffix
from ...ir.work import ComputeUnit, Engine, HbmDirection
from ...machine import Machine
from ..space import switch
from ..space.transfer import Transfer, TransferKind, TransferPlan
from .assignment import Choice
from .spacetime.tensor_space import ClusterSharding, TensorRealization, TrfOperand

__all__ = ["coalesced_store_layout", "emit_input_transfers", "tile_store_realizations"]


def coalesced_store_layout(
    src: ly.DmTensor, dst: ly.HbmTensor, sizes: PyMapping[str, int], machine: Machine
) -> tuple[ly.DmTensor, ly.InterTranspose, int] | None:
    """Builds a `256 B`-burst coalesced `DmTensor` reachable from `src` via `InterTranspose`."""
    eff = {**src.axis_sizes(), **sizes}
    inner_run = contiguous_run(src.element, dst.element)
    sector = machine.chip.hbm.write_sector
    burst_b = src.scalar.byte_size(inner_run)
    elem_b = max(1, src.scalar.byte_size(1))
    if burst_b <= 0 or burst_b >= sector or sector % elem_b != 0:
        return None
    target_elems = sector // elem_b
    if (
        not isinstance(src.element, Pair)
        or not isinstance(src.element.left, Symbol)
        or not isinstance(src.element.right, Modulo)
        or not isinstance(src.element.right.inner, Symbol)
    ):
        return None
    row_sym, col_sym = src.element.left, src.element.right.inner
    inner_e = src.element.right.modulo
    if inner_e <= 0 or target_elems % inner_e != 0:
        return None
    factor = target_elems // inner_e
    col_sz = eff.get(col_sym.symbol, col_sym.size) or col_sym.size
    row_sz = eff.get(row_sym.symbol, row_sym.size) or row_sym.size
    if (
        factor <= 1
        or (factor & (factor - 1)) != 0
        or col_sz % target_elems != 0
        or row_sz < factor
        or row_sz % factor != 0
    ):
        return None
    if isinstance(src.slice, Stride) and src.slice.inner == col_sym and src.slice.stride == inner_e:
        new_sl: ly.Mapping = Pair(
            left=Stride(inner=col_sym, stride=target_elems),
            right=Modulo(inner=row_sym, modulo=factor),
        )
    elif (
        isinstance(src.slice, Pair)
        and isinstance(src.slice.right, Stride)
        and src.slice.right.inner == col_sym
        and src.slice.right.stride == inner_e
    ):
        new_sl = Pair(
            left=src.slice.left,
            right=Pair(
                left=Stride(inner=col_sym, stride=target_elems),
                right=Modulo(inner=row_sym, modulo=factor),
            ),
        )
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


def tile_store_realizations(
    run: Run,
    layouts: PyMapping[str, ly.Tensor],
    ext_list: Sequence[PyMapping[str, int]],
    machine: Machine,
) -> tuple[tuple[TensorRealization, ...], ...]:
    """Enumerates coalesced `256 B`-burst `TileStore` realizations with `input_layouts`."""
    if run.op_kind is not OpKind.TILE_STORE or not ext_list:
        return ()
    dst_t = layouts.get(run.output)
    if not isinstance(dst_t, ly.HbmTensor):
        return ()
    src_t = next(
        (t for o in run.operands if isinstance(t := layouts.get(o.name), ly.DmTensor)), None
    )
    if src_t is None:
        return ()
    pe_slices = machine.chip.cluster.pe.slices
    sector = machine.chip.hbm.write_sector
    per_shape: list[TensorRealization] = []
    for ext in ext_list:
        res = coalesced_store_layout(src_t, dst_t, ext, machine)
        if res is None:
            return ()
        coal, cfg, ring = res
        eff = {**coal.axis_sizes(), **ext}
        src_b = max(1, coal.per_chip_size(eff))
        slice_b = max(1, coal.slice_size(eff))
        act_cl = max(1, coal.cluster.allocated(eff))
        act_sl = act_cl * max(1, coal.slice.allocated(eff))
        act_pe = max(1, (act_sl + pe_slices - 1) // pe_slices)
        reps = act_cl if isinstance(coal.cluster, Broadcast) else 1
        sw_it = work.Switch(
            f"{run.named}_coal", src_b, ring, cfg.kind, cfg.slice0, slice_b, ComputeUnit.SUB
        )
        sr_it = work.Sram(
            f"{run.named}_coal",
            src_b,
            act_pe,
            False,
            act_sl,
            slice_bytes=slice_b,
            unit=ComputeUnit.SUB,
        )
        sw_plan = TransferPlan(TransferKind.SWITCH, cfg, (sw_it, sr_it))
        hbm_it = work.Hbm(
            run.named, src_b, sector, HbmDirection.WRITE, Engine.TDMA, act_cl, act_pe, act_sl, reps
        )
        store_plan = TransferPlan(TransferKind.DMA_COPY, None, (hbm_it,))
        per_shape.append(
            TensorRealization(
                ClusterSharding.OUT_CLUSTER,
                TrfOperand.ACTIVATION,
                dst_t,
                0,
                (sw_plan, store_plan),
                replaces_base=True,
                input_layouts=((src_t.name, coal),),
            )
        )
    return (tuple(per_shape),)


def emit_input_transfers(
    schedule: ScheduleIr,
    choices: PyMapping[tuple[str, str], Choice],
    machine: Machine,
    emit: Callable[[InsertTransfer], None],
) -> None:
    """Emits `InsertTransfer` rewrites for solved `Choice.mapping.input_layouts` requests."""
    tmap = {t.name: t for t in schedule.tensors}
    prod_by_name: dict[str, str] = {}

    def index_prods(steps: tuple[Step, ...]) -> None:
        for s in steps:
            if isinstance(s, Run):
                for nm in (s.bind, *s.all_outputs()):
                    prod_by_name[nm] = s.bind
            elif isinstance(s, Each):
                index_prods(s.body)
            else:
                index_prods((*s.then_body, *s.else_body))

    index_prods(schedule.body)
    seen: set[tuple[str, str, str]] = set()

    def walk(steps: tuple[Step, ...]) -> None:
        for s in steps:
            if isinstance(s, Run):
                ch = choices.get((s.named, strip_pipeline_suffix(s.output))) or choices.get(
                    (s.named, "")
                )
                if ch is None or ch.mapping is None:
                    continue
                for orig_in, target_t in ch.mapping.input_layouts:
                    src_nm = next(
                        (o.name for o in s.operands if strip_pipeline_suffix(o.name) == orig_in),
                        None,
                    )
                    prod_b = prod_by_name.get(src_nm) if src_nm is not None else None
                    cur_src = tmap.get(src_nm) if src_nm is not None else None
                    if src_nm is None or prod_b is None or cur_src is None:
                        continue
                    dst_t = target_t
                    src_sz = cur_src.axis_sizes()
                    for ax, old_sz in target_t.axis_sizes().items():
                        if (new_sz := src_sz.get(ax)) is not None and new_sz != old_sz:
                            dst_t = dst_t.rescale(ax, old_sz, new_sz)
                    key = (prod_b, s.bind, dst_t.name)
                    if key in seen:
                        continue
                    seen.add(key)
                    eff = {**cur_src.axis_sizes(), **dst_t.axis_sizes()}
                    tp = Transfer(cur_src, dst_t, dst_t.name).primary(eff, machine)
                    method = (
                        SwitchMethod(tu=ComputeUnit.SUB, switch=tp.switch)
                        if tp.kind is TransferKind.SWITCH and tp.switch is not None
                        else TdmaMethod()
                    )
                    emit(InsertTransfer(prod_b, s.bind, dst_t.name, dst_t, method))
            elif isinstance(s, Each):
                walk(s.body)
            else:
                walk(s.then_body)
                walk(s.else_body)

    walk(schedule.body)
