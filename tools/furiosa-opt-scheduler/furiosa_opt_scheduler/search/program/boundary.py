"""SSA-edge boundary transfer derivation, pricing, and assignment verification."""

from __future__ import annotations

import math
from collections.abc import Mapping as PyMapping

from ...cost import duration
from ...ir import work
from ...ir.mapping import Broadcast, Mapping, Pair
from ...ir.schedule import layout as ly
from ...ir.work import MemorySpace
from ...machine import Interval, MemoryContention
from ..space.transfer import Transfer, TransferKind, TransferPlan
from . import law
from .assignment import Assignment, Choice, ShapeCost
from .law import ResourceId, ShiftScope, ppn_subunits
from .model import BoundaryTransfer, OperationId, Parameters, Program, Target

__all__ = [
    "build_edge_transfers",
    "check_edge_transfers",
    "consumer_tensor",
    "edge_fixed_resources",
    "price_plan",
    "producer_tensor",
]


def producer_tensor(base: ly.Tensor, choice: Choice, op_name: str) -> ly.Tensor:
    """Resolves the concrete `(TensorMapping, MemorySpace)` emitted by `(producer, choice)`."""
    if choice.mapping is not None:
        out_tag = f"{op_name}_out"
        has_fixup = any(it.origin == out_tag for tp in choice.mapping.transfers for it in tp.items)
        out = base if has_fixup else choice.mapping.output
    else:
        out = base
    if isinstance(out, ly.DmTensor) and choice.memory is MemorySpace.HBM:
        factors = [
            m
            for m in (out.cluster, out.slice, out.element)
            if not (isinstance(m, Broadcast) and m.size == 1)
        ]
        el: Mapping = out.element
        if factors:
            el = factors[-1]
            for f in reversed(factors[:-1]):
                el = Pair(left=f, right=el)
        return ly.HbmTensor(name=out.name, scalar=out.scalar, chip=out.chip, element=el)
    if isinstance(out, ly.HbmTensor) and choice.memory is MemorySpace.DM:
        one = Broadcast(size=1)
        return ly.DmTensor(
            name=out.name, scalar=out.scalar, chip=out.chip,
            cluster=one, slice=one, element=out.element,
        )  # fmt: skip
    return out


def consumer_tensor(base: ly.Tensor, choice: Choice) -> ly.Tensor:
    """Resolves the `(TensorMapping, MemorySpace)` expected by `(consumer, choice)`."""
    if choice.mapping is not None:
        if any(tp.kind is TransferKind.SWITCH for tp in choice.mapping.transfers):
            return base
        for nm, layout in choice.mapping.input_layouts:
            if nm == base.name:
                return layout
        if (
            isinstance(base, ly.DmTensor)
            and isinstance(choice.mapping.output, ly.DmTensor)
            and choice.mapping.output.cluster != base.cluster
            and choice.mapping.output.cluster.axes() <= base.axes()
        ):
            return base.model_copy(update={"cluster": choice.mapping.output.cluster})
    return base


def price_plan(
    plan: TransferPlan, dst: ly.Tensor, ext: PyMapping[str, int],
    bus: MemoryContention, target: Target,
) -> ShapeCost:  # fmt: skip
    """Prices one `TransferPlan` into duration and engine/memory resource demands."""
    m, comp = target.machine, target.compiler
    total = sum((duration(it, bus, m, comp) for it in plan.items), Interval.ZERO)
    uses_hbm = any(isinstance(it, work.Hbm) for it in plan.items)
    uses_sw = any(isinstance(it, work.Switch) for it in plan.items)
    uses_link = any(isinstance(it, work.Link) for it in plan.items)
    uses_dma = (
        uses_hbm
        or uses_link
        or any(isinstance(it, work.Sram) and it.slice_bytes is None for it in plan.items)
    )
    out_dm = dst.per_chip_size(ext) if isinstance(dst, ly.DmTensor) else 0
    out_sl = dst.slice_size(ext) if isinstance(dst, ly.DmTensor) else 0
    trf_b = dst.slice_size(ext) if isinstance(dst, ly.TrfTensor) else 0
    vrf_b = dst.slice_size(ext) if isinstance(dst, ly.VrfTensor) else 0
    ppn = ppn_subunits(out_dm, comp.ppn_bytes(m), comp.dm_ppn_subunits) if out_dm > 0 else 0
    uncont = bus == MemoryContention.UNCONTENDED
    return ShapeCost(
        duration=total, out_dm=out_dm, trf=trf_b, vrf=vrf_b,
        hbm_bus=(2 if uncont else 1) if uses_hbm else 0,
        dma_fifo=int(uses_dma), dm_port=int(uses_hbm), switch=int(uses_sw),
        out_ppn=ppn, out_slice_dm=out_sl,
    )  # fmt: skip


def build_edge_transfers(
    params: Parameters, layouts: PyMapping[str, ly.Tensor]
) -> tuple[BoundaryTransfer, ...]:
    """Derives and prices legal `BoundaryTransfer`s for SSA edges with differing layouts/spaces."""
    ops, chs, target = params.operations, params.choices, Target(params.machine, params.compiler)
    ext_list = tuple(dict(sh.axes) for sh, _ in params.shapes)
    n_sh = len(ext_list)
    if n_sh == 0:
        return ()

    out: list[BoundaryTransfer] = []
    for tensor in params.tensors:
        u = int(tensor.producer)
        if u < 0 or u >= len(ops) or (base_t := layouts.get(tensor.name)) is None:
            continue
        op_u = ops[u]
        for v_id in tensor.consumers:
            v = int(v_id)
            if v == u or v < 0 or v >= len(ops):
                continue
            op_v = ops[v]
            same_tile = op_u.tiled_id is not None and op_u.tiled_id == op_v.tiled_id
            for cu in chs[u]:
                src_t = producer_tensor(base_t, cu, op_u.named)
                for cv in chs[v]:
                    if cu.mapping is None and (
                        cv.mapping is None
                        or any(tp.kind is TransferKind.SWITCH for tp in cv.mapping.transfers)
                    ):
                        continue
                    if same_tile and (cu.tile != cv.tile or cu.group_rows != cv.group_rows):
                        continue
                    dst_t = consumer_tensor(base_t, cv)
                    if (
                        type(src_t) is type(dst_t)
                        and src_t.model_copy(update={"name": dst_t.name}) == dst_t
                    ):
                        continue
                    origin = f"edge_{u}_{v}"
                    per_s = tuple(
                        Transfer(src_t, dst_t, origin).alternatives(ext, params.machine).items
                        for ext in ext_list
                    )
                    n_alt = min((len(a) for a in per_s), default=0)
                    cont = MemoryContention.CONTENDED
                    bus = (
                        cont if (cu.bus == cont or cv.bus == cont) else MemoryContention.UNCONTENDED
                    )
                    for k in range(n_alt):
                        if not any(per_s[s][k].items for s in range(n_sh)):
                            continue
                        costs = tuple(
                            price_plan(per_s[s][k], dst_t, ext_list[s], bus, target)
                            for s in range(n_sh)
                        )
                        out.append(
                            BoundaryTransfer(
                                OperationId(u), OperationId(v), cu.id, cv.id, per_s[0][k], costs
                            )
                        )
    return tuple(out)


def edge_fixed_resources(params: Parameters) -> frozenset[ResourceId]:
    """Returns fixed DMA/link `ResourceId`s used by any `BoundaryTransfer` in `params`."""
    rids: set[ResourceId] = set()
    for bt in params.edge_transfers:
        if bt.plan.kind in (TransferKind.DMA_COPY, TransferKind.HBM_MULTICAST) or any(
            isinstance(it, work.Hbm) for it in bt.plan.items
        ):
            rids.add(ResourceId.TDMA)
        if bt.plan.kind is TransferKind.INTER_CHIP or any(
            isinstance(it, work.Link) for it in bt.plan.items
        ):
            rids.add(ResourceId.PCIE)
    return frozenset(rids)


def check_edge_transfers(prog: Program, assign: Assignment) -> tuple[str, str] | None:
    """Checks active `BoundaryTransfer` precedence and period bounds on `assign`."""
    if not prog.parameters.edge_transfers:
        return None
    op_ch = {d.operation: int(d.choice) for d in assign.operations}
    op_sh = {d.operation: d.shift for d in assign.operations}
    prec_map = {
        (lw.producer, lw.consumer): (lw.distance, lw.shift_scope)
        for lw in prog.laws if isinstance(lw, law.Precedence)
    }  # fmt: skip
    active: dict[tuple[int, int], list[BoundaryTransfer]] = {}
    for bt in prog.parameters.edge_transfers:
        u, v = int(bt.producer), int(bt.consumer)
        if op_ch.get(u) == int(bt.producer_choice) and op_ch.get(v) == int(bt.consumer_choice):
            active.setdefault((u, v), []).append(bt)
    for (u, v), bts in active.items():
        dist, scope = prec_map.get((u, v), (0, ShiftScope.BOTH))
        sh_d = (
            op_sh[u] - op_sh[v] + dist if scope is ShiftScope.BOTH
            else op_sh[u] + dist if scope is ShiftScope.PRODUCER
            else -op_sh[v] + dist if scope is ShiftScope.CONSUMER
            else dist
        )  # fmt: skip
        for s, st in enumerate(assign.shapes):
            period = st.period.to_ticks()
            lo = min(math.floor(bt.costs[s].duration.lower.nanoseconds) for bt in bts)
            if lo > period:
                return f"boundary transfer {lo}ns > period {period}ns", f"edge.{u}.{v}.s{s}"
            lhs = st.ends[u].to_ticks() + lo - st.starts[v].to_ticks()
            if lhs > sh_d * period:
                msg = f"boundary transfer precedence violated: {lhs} > {sh_d * period}"
                return msg, f"edge.{u}.{v}.s{s}"
    return None
