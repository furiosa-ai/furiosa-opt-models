from __future__ import annotations

from math import ceil, gcd, prod

from ...cost.atoms import divisors
from ...ir.plan import Factors, Plan, Undecided
from .legality import Limits

__all__ = ["extents", "pinned_splits", "recurrent_slice", "recurrent_stripe"]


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
    return fallback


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
    if all(a in shape and shape[a] % f == 0 for a, f in outer_full.items()):
        return dict(outer_full), False
    return {}, False
