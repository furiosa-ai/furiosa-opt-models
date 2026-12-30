from __future__ import annotations

from functools import lru_cache
from math import ceil, gcd, prod
from typing import TYPE_CHECKING

from ...cost.atoms import divisors
from ...ir import mapping as mp
from ...ir.graph import Order
from ...ir.plan import Factors, Kind, Layout, Plan, Tensor, Undecided

if TYPE_CHECKING:
    from .legality import Limits

__all__ = [
    "build_partition",
    "extents",
    "pinned_splits",
    "recurrent_slice",
    "recurrent_stripe",
    "valid_cut",
]


@lru_cache(maxsize=32768)
def build_partition(
    axis_items: tuple[tuple[str, int], ...],
    spec: tuple[tuple[tuple[str, int], ...], ...],
    order_in: tuple[str, ...],
) -> Layout | None:
    """Constructs a cached five-level `Layout` from axis extents and partition counts."""
    axes, left, levels = dict(axis_items), dict(axis_items), list[mp.Mapping]()
    for index, level in enumerate(spec):
        factors: list[mp.Factor] = []
        for axis, count in level:
            if axis == "_":
                factors.append(mp.Factor("", 0, count, mp.FactorKind.BROADCAST))
                continue
            if axis not in left or left[axis] % count:
                return None
            left[axis] //= count
            factors.append(mp.Factor(axis, 1 if index == 3 else left[axis], count))
        levels.append(mp.factors_to_mapping(factors, axes))
    order = order_in or tuple(axes)
    if set(order) != axes.keys() or len(order) != len(axes):
        return None
    lane = dict(spec[3])
    elem = mp.factors_to_mapping([mp.Factor(a, lane.get(a, 1), left[a]) for a in order], axes)
    c, cl, sl, ln = levels
    return Layout(chip=c, cluster=cl, slice=sl, lane=ln, element=elem)


def valid_cut(
    order: Order,
    values: dict[str, Tensor[Undecided]],
    common: frozenset[str],
    carries: dict[str, dict[str, str]],
) -> bool:
    """Checks connectivity and indirect-remap barriers for a multi-op non-scan region."""
    if not common and not carries:
        return False
    written = {n for op in order for n in op.outputs}
    for op in order:
        if op.kind in (Kind.GATHER, Kind.ROUTE) and op.inputs:
            src, dst = values[op.inputs[0]].axes.keys(), values[op.outputs[0]].axes.keys()
            if src - dst and (
                op.inputs[0] in written or (not carries and not (dst - src) <= common)
            ):
                return False
    seen, queue = {order[0].id}, [order[0]]
    while queue:
        touched = {n for cur in queue for n in (*cur.inputs, *cur.outputs)}
        queue = [
            o for o in order if o.id not in seen and touched.intersection((*o.inputs, *o.outputs))
        ]
        seen.update(o.id for o in queue)
    return len(seen) == len(order)


def extents(n: int, quantum: int, limits: Limits, shard: bool) -> list[int]:
    chip = limits.machine.chip
    sizes = {d for d in divisors(n) if not d % gcd(n, quantum)}
    if shard:
        width = limits.machine.chips * chip.clusters
        sizes.update(
            (width, ceil(n / width) * width, ceil(n / (width * quantum)) * width * quantum)
        )
    packet = chip.cluster.pe.tu.ve.ways
    stripe = chip.slices // chip.clusters
    step = stripe // chip.cluster.pe.tu.dpe.mac_rows * packet
    if n >= step:
        sizes.update(range(step, n + 1, step))
    return sorted(sizes, reverse=True)


def pinned_splits(plan: Plan[Undecided]) -> list[Factors]:
    """Extracts unique non-empty chip-sharded axis maps from pinned tensor layouts."""
    seen: list[Factors] = []
    for t in plan.tensors:
        if t.space and t.space.chip.axes():
            cand = {a: t.space.chip.allocated(t.axes) for a in t.space.chip.axes()}
            if cand not in seen:
                seen.append(cand)
    return seen


def recurrent_stripe(
    outer: list[str], sizes: Factors, rows: int, slices: int
) -> tuple[Factors, Factors] | None:
    """Finds packet-aligned `(outer_rows, outer_full)` slice factors for recurrent reductions."""
    for a in outer:
        if sizes[a] % (slices * 8) == 0:
            return ({a: rows}, {a: slices})
    fan = slices // rows
    fallback: tuple[Factors, Factors] | None = None
    for lead in reversed(outer):
        if sizes[lead] % fan:
            continue
        cap = gcd(rows, sizes[lead] // fan)
        for lead_r in divisors(cap):
            if lead_r < 2:
                continue
            rem = rows // lead_r
            row_sl: Factors = {}
            for b in outer:
                if b == lead:
                    continue
                f = gcd(rem, sizes[b])
                if f > 1:
                    row_sl[b] = f
                    rem //= f
            if rem == 1:
                row_sl[lead] = lead_r
                full_sl = dict(row_sl)
                full_sl[lead] = lead_r * fan
                pair = (row_sl, full_sl)
                if (sizes[lead] // (lead_r * fan)) % 8 == 0:
                    return pair
                if fallback is None:
                    fallback = pair
    for a in outer:
        if sizes[a] % slices == 0:
            return ({a: rows}, {a: slices})
    if fallback is not None:
        return fallback
    total = prod(sizes[a] for a in outer)
    if total < 2:
        return None
    rem = rows
    row_sl = {}
    for a in outer:
        cap = gcd(rem, sizes[a])
        while cap > 1 and total // cap < 2:
            cap //= 2
        if cap > 1:
            row_sl[a] = cap
            rem //= cap
            total //= cap
    full_sl = dict(row_sl)
    full_sl["_"] = rem * fan
    if rem > 1:
        row_sl["_"] = rem
    return (row_sl, full_sl)


def recurrent_slice(
    stripe: tuple[Factors, Factors], shape: Factors, inner: str, rows: int, fan: int
) -> tuple[Factors, bool]:
    """Maps a tensor onto `(slice_factors, needs_lane)` for a recurrent reduction stripe."""
    outer_rows, outer_full = stripe
    if inner in shape:
        missing = prod(f for a, f in outer_rows.items() if a not in shape)
        kept = {a: f for a, f in outer_rows.items() if a in shape}
        if all(shape[a] % f == 0 for a, f in kept.items()):
            sl = dict(kept)
            if missing > 1:
                sl["_"] = missing
            sl[inner] = fan
            return sl, missing > 1 and shape[inner] % (fan * rows) == 0
        return {}, False
    if all(a == "_" or (a in shape and shape[a] % f == 0) for a, f in outer_full.items()):
        return dict(outer_full), False
    return {}, False
