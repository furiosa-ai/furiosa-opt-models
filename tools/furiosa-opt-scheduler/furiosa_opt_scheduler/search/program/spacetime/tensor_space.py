"""Contraction `TensorMapping` search space priced via `Transfer.alternatives`."""

from __future__ import annotations

from collections.abc import Mapping as PyMapping
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum

from ....cost import duration
from ....ir import work
from ....ir.mapping import Broadcast, Mapping, Modulo, Pair, Symbol
from ....ir.schedule import IteratorKind, Run
from ....ir.schedule.layout import DmTensor, Tensor, TrfTensor
from ....machine import Interval, Machine, MemoryContention
from ...space.transfer import Transfer, TransferKind, TransferPlan

__all__ = [
    "ClusterSharding", "RealizationCost", "TensorRealization", "TrfOperand",
    "contraction_realizations", "realization_delta",
]  # fmt: skip


class ClusterSharding(StrEnum):
    OUT_CLUSTER, REDUCE_CLUSTER = "out_cluster", "reduce_cluster"


class TrfOperand(StrEnum):
    ACTIVATION, WEIGHT = "activation", "weight"


@dataclass(frozen=True, slots=True)
class RealizationCost:
    """Priced transfer realization duration and resource usage flags."""

    duration: Interval = Interval.ZERO
    uses_hbm: bool = False
    uses_dma: bool = False
    uses_switch: bool = False
    trf_bytes: int = 0


@dataclass(frozen=True, slots=True)
class TensorRealization:
    """One legal `(ClusterSharding, TrfOperand)` realization with its derived `TransferPlan`s."""

    cluster: ClusterSharding
    trf_operand: TrfOperand
    output: Tensor
    trf_slice_bytes: int
    transfers: tuple[TransferPlan, ...]
    replaces_base: bool = False
    input_layouts: tuple[tuple[str, Tensor], ...] = ()

    def __post_init__(self) -> None:
        if self.trf_slice_bytes < 0:
            raise ValueError(f"invalid trf_slice_bytes={self.trf_slice_bytes}")

    def key(self) -> tuple[str, str]:
        return (self.cluster, f"{self.trf_operand}:{','.join(tp.kind for tp in self.transfers)}")

    def count_kind(self, kind: TransferKind) -> int:
        return sum(1 for tp in self.transfers if tp.kind == kind)


def contraction_realizations(
    run: Run, layouts: PyMapping[str, Tensor], ext_list: Sequence[PyMapping[str, int]],
    machine: Machine, has_dpe: bool,
) -> tuple[tuple[TensorRealization, ...], ...]:  # fmt: skip
    """Enumerates Pareto-undominated `(ClusterSharding, TrfOperand, Transfer)` realizations."""
    out_t = layouts.get(run.output) if has_dpe and ext_list else None
    if not isinstance(out_t, DmTensor):
        return ()
    op_ts = [layouts[o.name] for o in run.operands if o.name in layouts]
    has_trf = any(isinstance(t, TrfTensor) for t in op_ts)
    dm_views = [
        t if isinstance(t, DmTensor)
        else DmTensor(
            name=t.name, scalar=t.scalar, chip=t.chip, cluster=t.cluster, slice=t.slice,
            element=t.element if isinstance(t.lane, Broadcast) and t.lane.size == 1
            else Pair(left=t.lane, right=t.element),
        )
        for t in op_ts if isinstance(t, DmTensor | TrfTensor)
    ]  # fmt: skip
    orig_map = {t.name: t for t in op_ts}
    red_axes = [ax for ax, k in run.axes if k == IteratorKind.REDUCTION]
    par_axes = [ax for ax, k in run.axes if k == IteratorKind.PARALLEL]
    if not red_axes and len(dm_views) >= 2:
        out_ax, ax_cnt = out_t.axes(), dict[str, int]()
        for t in dm_views:
            for ax in t.axes() - out_ax:
                ax_cnt[ax] = ax_cnt.get(ax, 0) + 1
        red_axes = sorted(ax for ax, c in ax_cnt.items() if c >= 2)
    par_axes = par_axes or sorted(out_t.axes())
    clusters, pes = machine.chip.clusters, machine.chip.cluster.pes
    cluster_slices, first_ext = pes * machine.chip.cluster.pe.slices, ext_list[0]
    if (
        not red_axes or not par_axes or clusters < 2
        or out_t.cluster.allocated(first_ext) < clusters or out_t.slice.allocated(first_ext) < 2
    ):  # fmt: skip
        return ()
    k_ax = red_axes[0]
    k_dms = [d for d in dm_views if k_ax in d.axes()]
    if not k_dms:
        return ()
    act_t = min(
        k_dms,
        key=lambda t: (
            int(bool(t.axes() & out_t.slice.axes())),
            int(bool(t.axes() & out_t.cluster.axes())),
            t.per_chip_size(first_ext),
        ),
    )
    wt_t = next((d for d in dm_views if d is not act_t and k_ax in d.axes()), None)
    act_orig, wt_orig = orig_map[act_t.name], orig_map[wt_t.name] if wt_t else None
    col_ax = next(
        (ax for ax in par_axes if ax in out_t.axes() and ax not in act_t.axes()),
        next((ax for ax in sorted(out_t.axes() - act_t.axes())), par_axes[-1]),
    )
    trf_cap = machine.chip.cluster.pe.sram.trf // (2 if has_trf else 1)

    def mk_trf(dm: DmTensor, cl: Mapping, sl: Mapping, el: Mapping) -> TrfTensor:
        return TrfTensor(
            name=f"{dm.name}_trf", scalar=dm.scalar, chip=dm.chip,
            cluster=cl, slice=sl, lane=Broadcast(size=1), element=el,
        )  # fmt: skip

    def req_in(orig: Tensor, req: Tensor) -> tuple[str, Tensor] | None:
        if type(orig) is type(req) and orig.model_copy(update={"name": req.name}) == req:
            return None
        suf = "trf" if isinstance(req, TrfTensor) else "dm"
        return (orig.name, req.model_copy(update={"name": f"{orig.name}_{suf}"}))

    def build_mode(
        cl_m: ClusterSharding, trf_m: TrfOperand, sizes: PyMapping[str, int]
    ) -> tuple[TensorRealization, ...]:
        ax_name = col_ax if cl_m == ClusterSharding.OUT_CLUSTER else k_ax
        cl_map = next(
            (
                t.cluster for t in (out_t, wt_t, act_t)
                if isinstance(t, DmTensor) and t.cluster.axes() == frozenset({ax_name})
                and t.cluster.allocated(sizes) == clusters
            ),
            Modulo(inner=Symbol(symbol=ax_name, size=sizes.get(ax_name, 0)), modulo=clusters),
        )  # fmt: skip
        out_p = out_t.model_copy(update={"cluster": cl_map})
        out_a = Transfer(out_p, out_t, f"{run.named}_out").alternatives(sizes, machine).items
        act_cl = cl_map if cl_m == ClusterSharding.REDUCE_CLUSTER else act_t.cluster
        wt_in: Tensor | None = None
        if trf_m == TrfOperand.ACTIVATION:
            if isinstance(act_orig, TrfTensor):
                act_in: Tensor = act_orig.model_copy(update={"cluster": act_cl})
            elif isinstance(act_t.slice, Pair) and not isinstance(act_t.slice.left, Broadcast):
                sl = Pair(left=Broadcast(size=pes), right=act_t.slice.right)
                el = Pair(left=act_t.element, right=act_t.slice.left)
                act_in = mk_trf(act_t, act_cl, sl, el)
            else:
                act_in = mk_trf(act_t, act_cl, act_t.slice, act_t.element)
            trf_b = act_in.slice_size(sizes)
            if wt_t is not None:
                wt_in = wt_t.model_copy(update={"name": f"{wt_t.name}_dm", "cluster": cl_map})
        else:
            if isinstance(act_orig, TrfTensor):
                act_in = act_t.model_copy(update={"name": f"{act_t.name}_dm", "cluster": act_cl})
            else:
                el = (
                    Pair(left=act_t.element, right=Symbol(symbol=k_ax, size=sizes.get(k_ax, 1)))
                    if k_ax not in act_t.element.axes() else act_t.element
                )  # fmt: skip
                act_in = DmTensor(
                    name=f"{act_t.name}_mc", scalar=act_t.scalar, chip=act_t.chip,
                    cluster=act_cl, slice=Broadcast(size=cluster_slices), element=el,
                )  # fmt: skip
            wt_in = (
                wt_orig.model_copy(update={"cluster": cl_map}) if isinstance(wt_orig, TrfTensor)
                else mk_trf(wt_t, cl_map, wt_t.slice, wt_t.element) if wt_t is not None else None
            )  # fmt: skip
            trf_b = (
                (wt_in.slice_size(sizes) if has_trf else min(wt_t.slice_size(sizes), trf_cap))
                if wt_t is not None and wt_in is not None else 0
            )  # fmt: skip
        if trf_b > trf_cap:
            return ()
        act_a = Transfer(act_orig, act_in, f"{run.named}_act").alternatives(sizes, machine).items
        wt_ps: tuple[TransferPlan, ...] = ()
        if wt_orig is not None and wt_in is not None:
            wp = Transfer(wt_orig, wt_in, f"{run.named}_wt").primary(sizes, machine)
            wt_ps = (wp,) if wp.items else ()
        in_t = (
            tuple(
                p for orig, req in ((act_orig, act_in), (wt_orig, wt_in))
                if orig is not None and req is not None and (p := req_in(orig, req)) is not None
            ) if has_trf else ()
        )  # fmt: skip
        p_tps = tuple(p for p in (act_a[0], *wt_ps, out_a[0]) if p.items)
        out = [TensorRealization(cl_m, trf_m, out_p, trf_b, p_tps, input_layouts=in_t)]
        mc = next((p for p in act_a[1:] if p.kind is TransferKind.HBM_MULTICAST), None)
        if mc is not None and act_a[0].kind is TransferKind.SWITCH:
            alt_tps = tuple(p for p in (mc, *wt_ps, out_a[0]) if p.items)
            out.append(TensorRealization(cl_m, trf_m, out_p, trf_b, alt_tps, input_layouts=in_t))
        return tuple(out)

    modes = (
        (ClusterSharding.OUT_CLUSTER, TrfOperand.ACTIVATION),
        (ClusterSharding.OUT_CLUSTER, TrfOperand.WEIGHT),
        (ClusterSharding.REDUCE_CLUSTER, TrfOperand.ACTIVATION),
        (ClusterSharding.REDUCE_CLUSTER, TrfOperand.WEIGHT),
    )
    rows: list[tuple[TensorRealization, ...]] = []
    for cl, trf in modes:
        per = tuple(build_mode(cl, trf, ext) for ext in ext_list)
        rows.extend(tuple(r[k] for r in per) for k in range(min((len(r) for r in per), default=0)))
    return tuple(rows)


def realization_delta(
    real: TensorRealization | None, w_fac: float, bus: MemoryContention, machine: Machine
) -> RealizationCost:
    """Prices a `TensorRealization`'s derived transfers into duration and resource flags."""
    if real is None:
        return RealizationCost()
    dur, uses_hbm, uses_dma, uses_switch = Interval.ZERO, False, False, False
    for tp in real.transfers:
        for item in tp.items:
            dur = dur + duration(item.scale(w_fac), bus, machine)
            if isinstance(item, work.Hbm):
                uses_hbm = uses_dma = True
            elif isinstance(item, work.Switch):
                uses_switch = uses_dma = True
            elif isinstance(item, work.Sram) and item.slice_bytes is None:
                uses_dma = True
    return RealizationCost(dur, uses_hbm, uses_dma, uses_switch, real.trf_slice_bytes)
