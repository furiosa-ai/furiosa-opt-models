"""Power-of-2 `TensorMapping` `slice_factor` and `reduce_pass` search space."""

from __future__ import annotations

import math
from collections.abc import Mapping as PyMapping
from collections.abc import Sequence
from dataclasses import dataclass

from ...cost import duration
from ...ir.mapping import Broadcast, Mapping, Modulo, Pair, Stride, Symbol, UnaryMapping
from ...ir.schedule import Run
from ...ir.schedule import layout as ly
from ...machine import Interval, Machine, MemoryContention
from ...space import Space
from .proof import Funnel, Proof
from .transfer import Transfer, TransferPlan
from .translayout import compute_slice_plans, hbm_layout_plans

__all__ = [
    "LayoutSpec",
    "TensorLayoutChoice",
    "compute_slice_plans",
    "hbm_layout_plans",
    "scatter_plans",
    "scored_slice_layouts",
    "slice_factor_space",
]


@dataclass(frozen=True, slots=True)
class LayoutSpec:
    """Target `DmTensor`, scatter axis, and hardware invariant filters for `slice_factor`."""

    base: ly.DmTensor
    axis: str
    hbm_aligned: bool = False
    reduce_axes: frozenset[str] = frozenset()
    allow_multi_pass: bool = True


@dataclass(frozen=True, slots=True)
class TensorLayoutChoice:
    """One legal `(DmTensor, slice_factor, reduce_pass)` point in `Space[TensorMapping]`."""

    tensor: ly.DmTensor
    slice_factor: int
    reduce_pass: int = 1
    trf_bytes: int = 0
    vrf_bytes: int = 0


def slice_factor_space(
    spec: LayoutSpec,
    sizes: PyMapping[str, int],
    machine: Machine,
) -> Space[TensorLayoutChoice, Proof]:
    """Enumerates legal power-of-2 `slice_factor` and `reduce_pass` layouts for `spec`."""
    base, axis = spec.base, spec.axis
    pe = machine.chip.cluster.pe
    cluster_slices = machine.chip.cluster.pes * pe.slices
    sram, sector = pe.sram, machine.chip.hbm.write_sector

    def find_extent(node: Mapping) -> tuple[int, int]:
        if isinstance(node, Symbol) and node.symbol == axis:
            return (sizes.get(axis, node.size) if node.size == 0 else node.size), node.size
        if isinstance(node, Pair):
            left, right = find_extent(node.left), find_extent(node.right)
            return left if left[0] >= right[0] else right
        if isinstance(node, UnaryMapping):
            return find_extent(node.inner)
        return 0, 0

    def split_elem(node: Mapping, factor: int) -> tuple[Mapping, bool]:
        if isinstance(node, Symbol) and node.symbol == axis:
            return Stride(inner=node, stride=factor), True
        if isinstance(node, Pair):
            left, hit_l = split_elem(node.left, factor)
            if hit_l:
                return Pair(left=left, right=node.right), True
            right, hit_r = split_elem(node.right, factor)
            return Pair(left=node.left, right=right), hit_r
        if isinstance(node, Stride):
            inner, hit = split_elem(node.inner, factor)
            return (Stride(inner=inner, stride=node.stride), True) if hit else (node, False)
        if isinstance(node, Modulo):
            inner, hit = split_elem(node.inner, factor)
            return (Modulo(inner=inner, modulo=node.modulo), True) if hit else (node, False)
        return node, False

    def wrap_slice(cur: Mapping, factor: int, sym_size: int) -> Mapping:
        scattered = Modulo(inner=Symbol(symbol=axis, size=sym_size), modulo=factor)
        if isinstance(cur, Broadcast) and cur.size == 1:
            return scattered
        return Pair(left=scattered, right=cur)

    ext, sym_size = find_extent(base.element)
    cur_slices = max(1, base.slice.allocated(sizes))

    factors: list[int] = [1]
    fac = 2
    while fac <= ext and cur_slices * fac <= cluster_slices:
        if ext % fac == 0:
            factors.append(fac)
        fac *= 2

    choices: list[TensorLayoutChoice] = []
    reasons: list[str] = []
    for f in factors:
        if f == 1:
            cand = base
        else:
            new_el, hit = split_elem(base.element, f)
            if not hit:
                continue
            new_sl = wrap_slice(base.slice, f, sym_size)
            cand = base.model_copy(update={"slice": new_sl, "element": new_el})
        if cand.slice.allocated(sizes) > cluster_slices:
            reasons.append(f"slice_limit:{f}")
            continue
        sl_bytes = cand.slice_size(sizes)
        if spec.hbm_aligned and sl_bytes % sector != 0:
            reasons.append(f"hbm_alignment:{f}")
            continue
        if sl_bytes > sram.trf:
            reasons.append(f"trf_limit:{f}")
            continue
        if sl_bytes <= sram.vrf_usable:
            choices.append(TensorLayoutChoice(cand, f, 1, sl_bytes, sl_bytes))
            continue
        if not spec.allow_multi_pass:
            reasons.append(f"vrf_limit:{f}")
            continue
        min_pass = max(2, math.ceil(sl_bytes / sram.vrf_usable))
        rpass = 1
        while rpass < min_pass:
            rpass *= 2
        per_pass = math.ceil(sl_bytes / rpass)
        if per_pass <= sram.vrf_usable:
            choices.append(TensorLayoutChoice(cand, f, rpass, sl_bytes, per_pass))
        else:
            reasons.append(f"vrf_limit:{f}")

    log = Proof(
        funnel=Funnel(raw=len(factors), valid=len(choices)),
        reasons=tuple(reasons),
    )
    return Space.of(tuple(choices), log)


def scored_slice_layouts(
    src: ly.Tensor,
    spec: LayoutSpec,
    sizes: PyMapping[str, int],
    machine: Machine,
) -> tuple[tuple[TensorLayoutChoice, TransferPlan, Interval], ...]:
    """Scores legal `slice_factor` candidates through `Transfer` deltas, fastest first."""
    space = slice_factor_space(spec, sizes, machine)
    scored: list[tuple[TensorLayoutChoice, TransferPlan, Interval]] = []
    for cand in space.items:
        plan = Transfer(src, cand.tensor, f"{spec.base.name}_sf{cand.slice_factor}").primary(
            sizes, machine
        )
        cost_iv = sum(
            (duration(it, MemoryContention.UNCONTENDED, machine) for it in plan.items),
            Interval.ZERO,
        )
        scored.append((cand, plan, cost_iv))
    scored.sort(key=lambda row: (row[2].midpoint.microseconds, -row[0].slice_factor))
    return tuple(scored)


def scatter_plans(
    run: Run,
    layouts: PyMapping[str, ly.Tensor],
    ext_list: Sequence[PyMapping[str, int]],
    machine: Machine,
) -> tuple[tuple[tuple[ly.DmTensor, TransferPlan], ...], ...]:
    """Enumerates top idle-slice row-scattered `(DmTensor, TransferPlan)` options per shape."""
    if len(run.operands) != 1 or not ext_list:
        return ()
    src_t, dst_t = layouts.get(run.operands[0].name), layouts.get(run.output)
    if not isinstance(src_t, ly.HbmTensor) or not isinstance(dst_t, ly.DmTensor):
        return ()
    cluster_slices = machine.chip.cluster.pes * machine.chip.cluster.pe.slices
    if any(dst_t.slice.allocated(ext) >= cluster_slices for ext in ext_list):
        return ()
    sc_ax = next(iter(sorted(dst_t.element.axes())), None)
    if sc_ax is None:
        return ()
    spec = LayoutSpec(dst_t, sc_ax, hbm_aligned=True)
    by_corner = tuple(
        {
            (
                cand.slice_factor,
                cand.reduce_pass,
                ly.render(cand.tensor.slice),
                ly.render(cand.tensor.element),
            ): (cand, plan, cost_iv)
            for cand, plan, cost_iv in scored_slice_layouts(src_t, spec, ext, machine)
        }
        for ext in ext_list
    )
    common = [key for key in by_corner[0] if all(key in row for row in by_corner[1:])]
    if len(common) < 2:
        return ()
    common.sort(key=lambda k: (max(row[k][2].midpoint.microseconds for row in by_corner), -k[0]))
    return tuple(tuple((row[k][0].tensor, row[k][1]) for row in by_corner) for k in common[:2])
