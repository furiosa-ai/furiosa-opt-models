"""SSA-edge boundary transfer derivation, pricing, and assignment verification."""

from __future__ import annotations

import math
from collections.abc import Mapping as PyMapping

from ...cost import duration
from ...ir import schedule as sc
from ...ir import work
from ...ir.schedule import layout as ly
from ...ir.schedule import method as sm
from ...ir.schedule.lower import dm_to_hbm, hbm_to_dm
from ...ir.schedule.transfer_rules import find_scale, same_layout, scale_for_dst
from ...ir.work import ComputeUnit, MemorySpace
from ...machine import Interval, Machine, MemoryContention
from ..space.transfer import Transfer, TransferKind, TransferPlan
from . import law
from . import model as md
from .assignment import Assignment, Choice, ShapeCost
from .spacetime.tensor_space import ClusterSharding, TensorRealization, TrfOperand

__all__ = [
    "active_edge_transfers", "build_edge_transfers", "check_edge_transfers", "consumer_tensor",
    "edge_fixed_resources", "elide_realization", "is_identity_choice", "plan_method", "price_plan",
    "producer_tensor",
]  # fmt: skip

ELIDABLE = frozenset({sc.OpKind.TRANSFER, sc.OpKind.TILE_LOAD, sc.OpKind.TILE_STORE})
FIXED_M: dict[TransferKind, sm.ExecMethod] = {
    TransferKind.CLUSTER_SWAP: sm.ClusterSwapMethod(), TransferKind.DMA_COPY: sm.TdmaMethod(),
    TransferKind.HBM_MULTICAST: sm.HbmMulticastMethod(), TransferKind.INTER_CHIP: sm.PdmaMethod(),
}  # fmt: skip


def is_identity_choice(choice: Choice) -> bool:
    """Returns `True` iff `choice` selects zero-cost matching-layout transfer elision."""
    m = choice.mapping
    return (
        m is not None and m.replaces_base and len(m.transfers) == 1
        and m.transfers[0].kind is TransferKind.DIRECT and not m.transfers[0].items
    )  # fmt: skip


def plan_method(plan: TransferPlan, unit: ComputeUnit = ComputeUnit.MAIN) -> sm.ExecMethod:
    """Maps an algebraic `TransferPlan` onto its typed `ExecMethod`."""
    if plan.kind is TransferKind.SWITCH and plan.switch is not None:
        tu = ComputeUnit.SUB if isinstance(plan.switch, ly.InterTranspose) else unit
        return sm.SwitchMethod(tu=tu, switch=plan.switch)
    return FIXED_M.get(plan.kind, sm.DirectMethod(tu=unit))


def elide_realization(
    run: sc.Run, layouts: PyMapping[str, ly.Tensor], ext: PyMapping[str, int],
    machine: Machine, has_use: bool,
) -> TensorRealization | None:  # fmt: skip
    """Returns an identity realization when `run` is an elidable matching-layout transfer."""
    if not has_use or run.op_kind not in ELIDABLE or len(run.operands) != 1:
        return None
    st, dt = layouts.get(src := run.operands[0].name), layouts.get(run.output)
    ss, ds = find_scale(layouts, src), find_scale(layouts, run.output)
    if st is None or dt is None or (ss is None) != (ds is None):
        return None
    if ss is not None and ds is not None and not same_layout(ss, ds):
        return None
    tp = Transfer(st, dt, run.named).primary(ext, machine)
    if tp.kind is not TransferKind.DIRECT or tp.items:
        return None
    return TensorRealization(ClusterSharding.OUT_CLUSTER, TrfOperand.ACTIVATION, dt, 0, (tp,), True)


def producer_tensor(base: ly.Tensor, choice: Choice, op_name: str) -> ly.Tensor:
    """Resolves the concrete `(TensorMapping, MemorySpace)` emitted by `(producer, choice)`."""
    tag, out = f"{op_name}_out", base
    if (m := choice.mapping) is not None:
        out = base if any(i.origin == tag for tp in m.transfers for i in tp.items) else m.output
    if isinstance(out, ly.DmTensor) and choice.memory is MemorySpace.HBM:
        return dm_to_hbm(out)
    if isinstance(out, ly.HbmTensor) and choice.memory is MemorySpace.DM:
        return hbm_to_dm(out)
    return out


def consumer_tensor(base: ly.Tensor, choice: Choice) -> ly.Tensor:
    """Resolves the `(TensorMapping, MemorySpace)` expected by `(consumer, choice)`."""
    if (m := choice.mapping) is None or any(tp.kind is TransferKind.SWITCH for tp in m.transfers):
        return base
    if (hit := next((ly_t for nm, ly_t in m.input_layouts if nm == base.name), None)) is not None:
        return hit
    if (
        isinstance(base, ly.DmTensor) and isinstance(m.output, ly.DmTensor)
        and m.output.cluster != base.cluster and m.output.cluster.axes() <= base.axes()
    ):  # fmt: skip
        return base.model_copy(update={"cluster": m.output.cluster})
    return base


def price_plan(
    plan: TransferPlan, dst: ly.Tensor, ext: PyMapping[str, int],
    bus: MemoryContention, target: md.Target,
) -> ShapeCost:  # fmt: skip
    """Prices one `TransferPlan` into duration and engine/memory resource demands."""
    m, comp, sz, its = target.machine, target.compiler, dst.slice_size(ext), plan.items
    total = sum((duration(it, bus, m, comp) for it in its), Interval.ZERO)
    hbm = any(isinstance(i, work.Hbm) for i in its)
    sw = any(isinstance(i, work.Switch) for i in its)
    sram_dma = any(isinstance(i, work.Sram) and i.slice_bytes is None for i in its)
    dma = hbm or sram_dma or any(isinstance(i, work.Link) for i in its)
    dm, sl = (dst.per_chip_size(ext), sz) if isinstance(dst, ly.DmTensor) else (0, 0)
    ppn = law.ppn_subunits(dm, comp.ppn_bytes(m), comp.dm_ppn_subunits) if dm > 0 else 0
    return ShapeCost(
        duration=total, out_dm=dm, trf=sz if isinstance(dst, ly.TrfTensor) else 0,
        vrf=sz if isinstance(dst, ly.VrfTensor) else 0,
        hbm_bus=(2 if bus == MemoryContention.UNCONTENDED else 1) if hbm else 0,
        dma_fifo=int(dma), dm_port=int(hbm), switch=int(sw), out_ppn=ppn, out_slice_dm=sl,
    )  # fmt: skip


def build_edge_transfers(
    params: md.Parameters, layouts: PyMapping[str, ly.Tensor]
) -> tuple[md.BoundaryTransfer, ...]:
    """Derives and prices legal `BoundaryTransfer`s for SSA edges with differing layouts/spaces."""
    ops, chs, tgt = params.operations, params.choices, md.Target(params.machine, params.compiler)
    exts, pp = tuple(dict(sh.axes) for sh, _ in params.shapes), price_plan
    if not (n_sh := len(exts)):
        return ()
    out, cont, m = list[md.BoundaryTransfer](), MemoryContention.CONTENDED, params.machine
    for tensor in params.tensors:
        u = int(tensor.producer)
        if u < 0 or u >= len(ops) or (base_t := layouts.get(tensor.name)) is None:
            continue
        op_u, sc_t = ops[u], find_scale(layouts, base_t.name)
        for v_id in tensor.consumers:
            if (v := int(v_id)) == u or v < 0 or v >= len(ops):
                continue
            op_v, r = ops[v], ops[v].role
            same_t = op_u.tiled_id is not None and op_u.tiled_id == op_v.tiled_id
            mv_v = r in (sc.OpRole.LOAD, sc.OpRole.STORE) or sc.OpKind.parse(op_v.op) in ELIDABLE
            for cu in chs[u]:
                src_t = producer_tensor(base_t, cu, op_u.named)
                for cv in chs[v]:
                    no_map = cu.mapping is None and cv.mapping is None
                    bad_t = same_t and (cu.tile != cv.tile or cu.group_rows != cv.group_rows)
                    if (
                        ((mv_v or cv.fixed_engine is not None) and no_map) or bad_t
                        or same_layout(src_t, dst_t := consumer_tensor(base_t, cv))
                    ):  # fmt: skip
                        continue
                    orig, xf = f"edge_{u}_{v}", Transfer(src_t, dst_t, f"edge_{u}_{v}")
                    per_s = tuple(xf.alternatives(e, m).items for e in exts)
                    bus = cont if cont in (cu.bus, cv.bus) else MemoryContention.UNCONTENDED
                    sc_cs: tuple[ShapeCost, ...] = ()
                    if sc_t is not None and not same_layout(
                        ss := scale_for_dst(sc_t, src_t, sc_t.name),
                        ds := scale_for_dst(sc_t, dst_t, sc_t.name),
                    ):
                        sx = Transfer(ss, ds, f"{orig}_sc")
                        sc_cs = tuple(price_plan(sx.primary(e, m), ds, e, bus, tgt) for e in exts)
                    for k in range(min((len(a) for a in per_s), default=0)):
                        if not any(per_s[s][k].items for s in range(n_sh)):
                            continue
                        raw = tuple(pp(per_s[s][k], dst_t, exts[s], bus, tgt) for s in range(n_sh))
                        if sc_cs:
                            raw = tuple(
                                ShapeCost(
                                    c.duration + s.duration, c.out_dm + s.out_dm, 0, c.trf + s.trf,
                                    c.vrf + s.vrf, max(c.hbm_bus, s.hbm_bus),
                                    max(c.dma_fifo, s.dma_fifo), max(c.dm_port, s.dm_port),
                                    max(c.switch, s.switch), c.out_ppn + s.out_ppn, 0, 0, 0,
                                    c.out_slice_dm + s.out_slice_dm, 0,
                                ) for c, s in zip(raw, sc_cs, strict=True)
                            )  # fmt: skip
                        out.append(md.BoundaryTransfer(
                            md.OperationId(u), md.OperationId(v), cu.id, cv.id, per_s[0][k], raw
                        ))  # fmt: skip
    return tuple(out)


def active_edge_groups(
    prog: md.Program, assign: Assignment
) -> list[tuple[int, int, int, list[md.BoundaryTransfer]]]:
    """Groups active `BoundaryTransfer`s by `(u, v)` with effective modulo shift distance."""
    op_ch = {d.operation: int(d.choice) for d in assign.operations}
    op_sh = {d.operation: d.shift for d in assign.operations}
    prec = {
        (lw.producer, lw.consumer): (lw.distance, lw.shift_scope)
        for lw in prog.laws if isinstance(lw, law.Precedence)
    }  # fmt: skip
    grouped: dict[tuple[int, int], list[md.BoundaryTransfer]] = {}
    for bt in prog.parameters.edge_transfers:
        u, v = int(bt.producer), int(bt.consumer)
        if op_ch.get(u) == int(bt.producer_choice) and op_ch.get(v) == int(bt.consumer_choice):
            grouped.setdefault((u, v), []).append(bt)
    ss = law.ShiftScope
    return [
        (
            u, v,
            op_sh[u] - op_sh[v] + d if s is ss.BOTH else op_sh[u] + d
            if s is ss.PRODUCER else -op_sh[v] + d if s is ss.CONSUMER else d,
            bts,
        ) for (u, v), bts in grouped.items() for d, s in (prec.get((u, v), (0, ss.BOTH)),)
    ]  # fmt: skip


def active_edge_transfers(
    prog: md.Program, assign: Assignment, layouts: PyMapping[str, ly.Tensor]
) -> tuple[tuple[md.Operation, md.Operation, str, ly.Tensor, md.BoundaryTransfer], ...]:
    """Selects the realized `(op_u, op_v, tensor_name, dst_layout, bt)` for every active edge."""
    ops, chs = prog.parameters.operations, prog.parameters.choices
    op_ch = {d.operation: int(d.choice) for d in assign.operations}
    res: list[tuple[md.Operation, md.Operation, str, ly.Tensor, md.BoundaryTransfer]] = []
    for u, v, sh_d, bts in active_edge_groups(prog, assign):
        picked = next((
            bt for bt in bts if all(
                math.floor(bt.costs[s].duration.lower.nanoseconds)
                <= st.starts[v].to_ticks() - st.ends[u].to_ticks() + sh_d * st.period.to_ticks()
                for s, st in enumerate(assign.shapes)
            )
        ), bts[0])  # fmt: skip
        for t in prog.parameters.tensors:
            if int(t.producer) == u and md.OperationId(v) in t.consumers and t.name in layouts:
                dt = consumer_tensor(lt := layouts[t.name], chs[v][op_ch[v]])
                if not same_layout(producer_tensor(lt, chs[u][op_ch[u]], ops[u].named), dt):
                    res.append((ops[u], ops[v], t.name, dt, picked))
                    break
    return tuple(res)


def edge_fixed_resources(params: md.Parameters) -> frozenset[law.ResourceId]:
    """Returns fixed DMA/link `ResourceId`s used by any `BoundaryTransfer` in `params`."""
    rids, tdma = set[law.ResourceId](), (TransferKind.DMA_COPY, TransferKind.HBM_MULTICAST)
    for bt in params.edge_transfers:
        k, its = bt.plan.kind, bt.plan.items
        if k in tdma or any(isinstance(i, work.Hbm) for i in its):
            rids.add(law.ResourceId.TDMA)
        if k is TransferKind.INTER_CHIP or any(isinstance(i, work.Link) for i in its):
            rids.add(law.ResourceId.PCIE)
    return frozenset(rids)


def check_edge_transfers(prog: md.Program, assign: Assignment) -> tuple[str, str] | None:
    """Checks active `BoundaryTransfer` precedence and period bounds on `assign`."""
    for u, v, sh_d, bts in active_edge_groups(prog, assign):
        for s, st in enumerate(assign.shapes):
            per = st.period.to_ticks()
            if (lo := min(math.floor(bt.costs[s].duration.lower.nanoseconds) for bt in bts)) > per:
                return f"boundary transfer {lo}ns > period {per}ns", f"edge.{u}.{v}.s{s}"
            if (lhs := st.ends[u].to_ticks() + lo - st.starts[v].to_ticks()) > sh_d * per:
                return f"boundary precedence: {lhs} > {sh_d * per}", f"edge.{u}.{v}.s{s}"
    return None
