"""Model-independent contraction `TensorMapping` search space priced via `delta.derive_transfer`."""

from __future__ import annotations

from collections.abc import Mapping as PyMapping
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum

from ....cost import duration
from ....ir import work
from ....ir.mapping import Broadcast, Modulo, Pair, Symbol, size
from ....ir.schedule import IteratorKind, Run
from ....ir.schedule.layout import DmTensor, Tensor, TrfTensor
from ....machine import Interval, Machine, MemoryContention
from .delta import TransferKind, TransferPlan, derive_transfer

__all__ = [
    "ClusterSharding",
    "TensorRealization",
    "TrfOperand",
    "contraction_realizations",
    "realization_delta",
]


class ClusterSharding(StrEnum):
    """Cluster-level axis assignment for a contraction's `TensorMapping`."""

    OUT_CLUSTER = "out_cluster"
    REDUCE_CLUSTER = "reduce_cluster"


class TrfOperand(StrEnum):
    """Which contraction operand resides in TRF (`Activation` vs `Weight`)."""

    ACTIVATION = "activation"
    WEIGHT = "weight"


@dataclass(frozen=True, slots=True)
class TensorRealization:
    """One legal `(ClusterSharding, TrfOperand)` realization with its derived `TransferPlan`s."""

    cluster: ClusterSharding
    trf_operand: TrfOperand
    output: Tensor
    trf_slice_bytes: int
    transfers: tuple[TransferPlan, ...]

    def __post_init__(self) -> None:
        if self.trf_slice_bytes < 0:
            raise ValueError(f"invalid trf_slice_bytes={self.trf_slice_bytes}")

    def count_kind(self, kind: TransferKind) -> int:
        """Counts derived transfers matching `kind` in this realization."""
        return sum(1 for tp in self.transfers if tp.kind == kind)


def contraction_realizations(
    run: Run,
    layouts: PyMapping[str, Tensor],
    ext_list: Sequence[PyMapping[str, int]],
    machine: Machine,
    has_dpe: bool,
) -> tuple[tuple[TensorRealization, ...], ...]:
    """Enumerates `(Cluster=Cols|Reduce, TrfOperand=Act|Weight)` realizations per shape."""
    if not has_dpe or not ext_list:
        return ()
    out_t = layouts.get(run.output)
    if not isinstance(out_t, DmTensor):
        return ()
    red_axes = [ax for ax, k in run.axes if k == IteratorKind.REDUCTION]
    par_axes = [ax for ax, k in run.axes if k == IteratorKind.PARALLEL]
    if not red_axes or not par_axes:
        return ()
    clusters = machine.chip.clusters
    pe_slices = machine.chip.cluster.pe.slices
    pes = machine.chip.cluster.pes
    cluster_slices = pes * pe_slices
    if clusters < 2:
        return ()
    first_ext = ext_list[0]
    if size(out_t.cluster, first_ext) < clusters or size(out_t.slice, first_ext) < 2:
        return ()

    k_ax = red_axes[0]
    op_tensors = [layouts[o.name] for o in run.operands if o.name in layouts]

    def tensor_axes(t: Tensor) -> frozenset[str]:
        if isinstance(t, DmTensor):
            return t.cluster.axes() | t.slice.axes() | t.element.axes()
        return t.chip.axes()

    k_dms = [t for t in op_tensors if isinstance(t, DmTensor) and k_ax in tensor_axes(t)]
    if not k_dms:
        return ()

    def act_rank(t: DmTensor) -> tuple[int, int, int]:
        ax = tensor_axes(t)
        return (
            int(bool(ax & out_t.slice.axes())),
            int(bool(ax & out_t.cluster.axes())),
            t.total_size(first_ext),
        )

    act_t = min(k_dms, key=act_rank)
    wt_t = next((t for t in op_tensors if t is not act_t and k_ax in tensor_axes(t)), None)
    act_axes = tensor_axes(act_t)
    out_axes = tensor_axes(out_t)
    col_ax = next((ax for ax in par_axes if ax in out_axes and ax not in act_axes), par_axes[-1])
    trf_cap = machine.chip.cluster.pe.sram.trf

    def build_one(
        cl_mode: ClusterSharding, trf_mode: TrfOperand, sizes: PyMapping[str, int]
    ) -> TensorRealization:
        ax_name = col_ax if cl_mode == ClusterSharding.OUT_CLUSTER else k_ax
        cl_map = Modulo(inner=Symbol(symbol=ax_name, size=sizes.get(ax_name, 0)), modulo=clusters)
        out_prod = out_t.model_copy(update={"cluster": cl_map})
        t_out = derive_transfer(out_prod, out_t, sizes, machine, f"{run.named}_out")

        plans: list[TransferPlan] = []
        act_cl = cl_map if cl_mode == ClusterSharding.REDUCE_CLUSTER else act_t.cluster
        if trf_mode == TrfOperand.ACTIVATION:
            act_sl = (
                Pair(left=Broadcast(size=pes), right=act_t.slice.right)
                if isinstance(act_t.slice, Pair)
                else act_t.slice
            )
            act_in: Tensor = TrfTensor(
                name=f"{act_t.name}_trf",
                scalar=act_t.scalar,
                chip=act_t.chip,
                cluster=act_cl,
                slice=act_sl,
                lane=Broadcast(size=1),
                element=act_t.element,
            )
            trf_b = act_in.slice_size(sizes)
        else:
            act_el = (
                Pair(left=act_t.element, right=Symbol(symbol=k_ax, size=sizes.get(k_ax, 1)))
                if k_ax not in act_t.element.axes()
                else act_t.element
            )
            act_in = DmTensor(
                name=f"{act_t.name}_mc",
                scalar=act_t.scalar,
                chip=act_t.chip,
                cluster=act_cl,
                slice=Broadcast(size=cluster_slices),
                element=act_el,
            )
            trf_b = min(wt_t.slice_size(sizes), trf_cap) if isinstance(wt_t, DmTensor) else 0
        t_act = derive_transfer(act_t, act_in, sizes, machine, f"{run.named}_act")
        if t_act.items:
            plans.append(t_act)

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
                )
                if trf_mode == TrfOperand.WEIGHT
                else wt_t.model_copy(update={"cluster": cl_map})
            )
            t_wt = derive_transfer(wt_t, wt_in, sizes, machine, f"{run.named}_wt")
            if t_wt.items:
                plans.append(t_wt)

        if t_out.items:
            plans.append(t_out)
        return TensorRealization(cl_mode, trf_mode, out_prod, trf_b, tuple(plans))

    modes = (
        (ClusterSharding.OUT_CLUSTER, TrfOperand.ACTIVATION),
        (ClusterSharding.OUT_CLUSTER, TrfOperand.WEIGHT),
        (ClusterSharding.REDUCE_CLUSTER, TrfOperand.ACTIVATION),
        (ClusterSharding.REDUCE_CLUSTER, TrfOperand.WEIGHT),
    )
    return tuple(tuple(build_one(cl, trf, ext) for ext in ext_list) for cl, trf in modes)


def realization_delta(
    real: TensorRealization | None,
    w_fac: float,
    bus: MemoryContention,
    machine: Machine,
) -> tuple[Interval, bool, bool, int]:
    """Prices a `TensorRealization`'s derived transfers into `(dur, uses_hbm, uses_dma, trf_b)`."""
    if real is None:
        return Interval.ZERO, False, False, 0
    dur = Interval.ZERO
    uses_hbm = False
    uses_dma = False
    for tp in real.transfers:
        for item in tp.items:
            dur = dur + duration(item.scale(w_fac), bus, machine)
            if isinstance(item, work.Hbm):
                uses_hbm = True
                uses_dma = True
            elif isinstance(item, work.Switch) or (
                isinstance(item, work.Sram) and item.slice_bytes is None
            ):
                uses_dma = True
    return dur, uses_hbm, uses_dma, real.trf_slice_bytes
