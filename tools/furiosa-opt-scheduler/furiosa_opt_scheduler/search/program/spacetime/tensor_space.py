"""Contraction and transfer `TensorMapping` search space priced via `Transfer.alternatives`."""

from __future__ import annotations

from collections.abc import Mapping as PyMapping
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum

from ....cost import duration
from ....ir import work
from ....ir.mapping import Broadcast, Modulo, Pair, Symbol
from ....ir.schedule import IteratorKind, Run
from ....ir.schedule.layout import DmTensor, Tensor, TrfTensor
from ....machine import Interval, Machine, MemoryContention
from ...space.transfer import Transfer, TransferKind, TransferPlan

__all__ = [
    "ClusterSharding", "RealizationCost", "TensorRealization", "TrfOperand",
    "contraction_realizations", "realization_delta", "transfer_realizations",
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

    def __post_init__(self) -> None:
        if self.trf_slice_bytes < 0:
            raise ValueError(f"invalid trf_slice_bytes={self.trf_slice_bytes}")

    def key(self) -> tuple[str, str]:
        """Returns compact `(cluster, trf_operand:transfer_kinds)` signature."""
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
    op_tensors = [layouts[o.name] for o in run.operands if o.name in layouts]
    if any(isinstance(t, TrfTensor) for t in op_tensors):
        return ()
    red_axes = [ax for ax, k in run.axes if k == IteratorKind.REDUCTION]
    par_axes = [ax for ax, k in run.axes if k == IteratorKind.PARALLEL]
    if not red_axes:
        out_ax, dm_ops = out_t.axes(), [t for t in op_tensors if isinstance(t, DmTensor)]
        ax_cnt: dict[str, int] = {}
        for t in dm_ops if len(dm_ops) >= 2 else ():
            for ax in t.axes() - out_ax:
                ax_cnt[ax] = ax_cnt.get(ax, 0) + 1
        red_axes = sorted(ax for ax, c in ax_cnt.items() if c >= 2)
    par_axes = par_axes or sorted(out_t.axes())
    clusters = machine.chip.clusters
    pe_slices, pes = machine.chip.cluster.pe.slices, machine.chip.cluster.pes
    cluster_slices, first_ext = pes * pe_slices, ext_list[0]
    if (
        not red_axes or not par_axes or clusters < 2
        or out_t.cluster.allocated(first_ext) < clusters or out_t.slice.allocated(first_ext) < 2
    ):  # fmt: skip
        return ()

    k_ax = red_axes[0]
    k_dms = [t for t in op_tensors if isinstance(t, DmTensor) and k_ax in t.axes()]
    if not k_dms:
        return ()

    def act_rank(t: DmTensor) -> tuple[int, int, int]:
        ax = t.axes()
        return (
            int(bool(ax & out_t.slice.axes())),
            int(bool(ax & out_t.cluster.axes())),
            t.per_chip_size(first_ext),
        )

    act_t = min(k_dms, key=act_rank)
    wt_t = next((t for t in op_tensors if t is not act_t and k_ax in t.axes()), None)
    act_axes, out_axes = act_t.axes(), out_t.axes()
    col_ax = next(
        (ax for ax in par_axes if ax in out_axes and ax not in act_axes),
        next((ax for ax in sorted(out_axes - act_axes)), par_axes[-1]),
    )
    trf_cap = machine.chip.cluster.pe.sram.trf

    def build_mode(
        cl_mode: ClusterSharding, trf_mode: TrfOperand, sizes: PyMapping[str, int]
    ) -> tuple[TensorRealization, ...]:
        ax_name = col_ax if cl_mode == ClusterSharding.OUT_CLUSTER else k_ax
        cl_map = next(
            (
                t.cluster for t in (out_t, wt_t, act_t)
                if isinstance(t, DmTensor) and t.cluster.axes() == frozenset({ax_name})
                and t.cluster.allocated(sizes) == clusters
            ),
            Modulo(inner=Symbol(symbol=ax_name, size=sizes.get(ax_name, 0)), modulo=clusters),
        )  # fmt: skip
        out_prod = out_t.model_copy(update={"cluster": cl_map})
        out_alts = Transfer(out_prod, out_t, f"{run.named}_out").alternatives(sizes, machine).items

        act_cl = cl_map if cl_mode == ClusterSharding.REDUCE_CLUSTER else act_t.cluster
        if trf_mode == TrfOperand.ACTIVATION:
            act_sl, act_el = (
                (
                    Pair(left=Broadcast(size=pes), right=act_t.slice.right),
                    Pair(left=act_t.element, right=act_t.slice.left),
                )
                if isinstance(act_t.slice, Pair) and not isinstance(act_t.slice.left, Broadcast)
                else (act_t.slice, act_t.element)
            )
            act_in: Tensor = TrfTensor(
                name=f"{act_t.name}_trf", scalar=act_t.scalar, chip=act_t.chip,
                cluster=act_cl, slice=act_sl, lane=Broadcast(size=1), element=act_el,
            )  # fmt: skip
            trf_b = act_in.slice_size(sizes)
        else:
            act_el = (
                Pair(left=act_t.element, right=Symbol(symbol=k_ax, size=sizes.get(k_ax, 1)))
                if k_ax not in act_t.element.axes()
                else act_t.element
            )
            act_in = DmTensor(
                name=f"{act_t.name}_mc", scalar=act_t.scalar, chip=act_t.chip,
                cluster=act_cl, slice=Broadcast(size=cluster_slices), element=act_el,
            )  # fmt: skip
            trf_b = min(wt_t.slice_size(sizes), trf_cap) if isinstance(wt_t, DmTensor) else 0
        if trf_b > trf_cap:
            return ()
        act_alts = Transfer(act_t, act_in, f"{run.named}_act").alternatives(sizes, machine).items

        wt_plans: tuple[TransferPlan, ...] = ()
        if isinstance(wt_t, DmTensor):
            wt_in: Tensor = (
                TrfTensor(
                    name=f"{wt_t.name}_trf",
                    scalar=wt_t.scalar,
                    chip=wt_t.chip,
                    cluster=cl_map,
                    slice=wt_t.slice,
                    lane=Broadcast(size=1),
                    element=wt_t.element,
                )  # fmt: skip
                if trf_mode == TrfOperand.WEIGHT
                else wt_t.model_copy(update={"cluster": cl_map})
            )
            wt_p = Transfer(wt_t, wt_in, f"{run.named}_wt").primary(sizes, machine)
            wt_plans = (wt_p,) if wt_p.items else ()

        primary_tps = tuple(p for p in (act_alts[0], *wt_plans, out_alts[0]) if p.items)
        out = [TensorRealization(cl_mode, trf_mode, out_prod, trf_b, primary_tps)]
        act_mc = next((p for p in act_alts[1:] if p.kind is TransferKind.HBM_MULTICAST), None)
        if act_mc is not None and act_alts[0].kind is TransferKind.SWITCH:
            alt_tps = tuple(p for p in (act_mc, *wt_plans, out_alts[0]) if p.items)
            out.append(TensorRealization(cl_mode, trf_mode, out_prod, trf_b, alt_tps))
        return tuple(out)

    modes = (
        (ClusterSharding.OUT_CLUSTER, TrfOperand.ACTIVATION),
        (ClusterSharding.OUT_CLUSTER, TrfOperand.WEIGHT),
        (ClusterSharding.REDUCE_CLUSTER, TrfOperand.ACTIVATION),
        (ClusterSharding.REDUCE_CLUSTER, TrfOperand.WEIGHT),
    )
    rows: list[tuple[TensorRealization, ...]] = []
    for cl, trf in modes:
        per_shape = tuple(build_mode(cl, trf, ext) for ext in ext_list)
        for k in range(min((len(r) for r in per_shape), default=0)):
            rows.append(tuple(r[k] for r in per_shape))
    return tuple(rows)


def transfer_realizations(
    run: Run, layouts: PyMapping[str, Tensor], ext_list: Sequence[PyMapping[str, int]],
    machine: Machine,
) -> tuple[tuple[TensorRealization, ...], ...]:  # fmt: skip
    """Enumerates Pareto-optimal `Switch` vs `HbmMulticast` alternatives for a transfer run."""
    if len(run.operands) != 1 or not ext_list:
        return ()
    src_t, dst_t = layouts.get(run.operands[0].name), layouts.get(run.output)
    if not isinstance(src_t, DmTensor) or not isinstance(dst_t, DmTensor | TrfTensor):
        return ()
    per_shape = tuple(
        Transfer(src_t, dst_t, run.named).alternatives(ext, machine).items for ext in ext_list
    )
    if (n_alt := min((len(r) for r in per_shape), default=0)) < 2:
        return ()
    return tuple(
        tuple(
            TensorRealization(
                ClusterSharding.OUT_CLUSTER,
                TrfOperand.ACTIVATION,
                dst_t,
                dst_t.slice_size(ext) if isinstance(dst_t, TrfTensor) else 0,
                (alts[k],),
                True,
            )  # fmt: skip
            for alts, ext in zip(per_shape, ext_list, strict=True)
        )
        for k in range(n_alt)
    )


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
