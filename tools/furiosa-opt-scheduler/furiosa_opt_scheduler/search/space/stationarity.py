"""Stationarity cut synthesis, idle-row wave pricing, and panel double-buffering rules."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import NamedTuple

from ...ir.program import AxisCut
from ...machine.spec import Machine

CutTuple = tuple[AxisCut, ...]


class StationarityCuts(NamedTuple):
    act: CutTuple
    weight: CutTuple
    out: CutTuple


def row_wave_slice(ml: int, tr: int, pm: int) -> int:
    if pm > 1 or ml < 2:
        return pm
    lim = min(ml, tr, 8)
    f = 1
    while f * 2 <= lim and ml % (f * 2) == 0:
        f *= 2
    return f


def act_cuts(
    base_act: Sequence[AxisCut],
    base_wei: Sequence[AxisCut],
    base_out: Sequence[AxisCut],
    *,
    ml: int,
    pm: int,
    pk: int,
) -> StationarityCuts:
    """Emit activation-stationary cuts: canonical Rows-tile + K innermost in slice."""
    mw = max(1, math.ceil(ml / 128))
    ac = [c for c in base_act if c.level != "time"]
    oc = [c for c in base_out if c.level != "time"]
    if mw > 1:
        ac.insert(0, AxisCut("Rows", mw, "time"))
        oc.insert(0, AxisCut("Rows", mw, "time"))
    rw = row_wave_slice(ml, 8, pm)
    if rw > 1 and pm == 1 and not any(c.axis == "Rows" and c.level == "slice" for c in ac):
        ac = [c for c in ac if not (c.axis == "K" and c.level == "slice")]
        ac.append(AxisCut("Rows", rw, "slice"))
        if pk > 1:
            ac.append(AxisCut("K", pk, "slice"))
    return StationarityCuts(tuple(ac), tuple(base_wei), tuple(oc))


def wei_cuts(
    base_act: Sequence[AxisCut],
    base_wei: Sequence[AxisCut],
    base_out: Sequence[AxisCut],
    *,
    w_tiles: int,
    pk: int,
    pn: int,
) -> StationarityCuts:
    """Emit weight-stationary cuts: canonical N-panel time cut + N,K slice separation."""
    panels = min(w_tiles, max(2, pn)) if w_tiles > 1 else 1
    ac = [c for c in base_act if c.level != "time"]
    wc = [c for c in base_wei if c.level != "time"]
    oc = [c for c in base_out if c.level != "time"]
    if panels > 1:
        wc.insert(0, AxisCut("N", panels, "time"))
        oc.insert(0, AxisCut("N", panels, "time"))
    elif pk > 1:
        pe_k = min(4, pk)
        sl_k = pk // pe_k
        ac = [c for c in ac if not (c.axis == "K" and c.level == "slice")]
        ac.append(AxisCut("K", pe_k, "pe"))
        if sl_k > 1:
            ac.append(AxisCut("K", sl_k, "slice"))
    if pn > 1 and pk > 1:
        wc = [c for c in wc if not (c.level == "slice" and c.axis in ("K", "N"))]
        wc.extend((AxisCut("N", pn, "slice"), AxisCut("K", pk, "slice")))
    return StationarityCuts(tuple(ac), tuple(wc), tuple(oc))


def act_trf_slabs(m: Machine, ab_eff: int, asl: int) -> float:
    return max(0.02, (ab_eff / max(1, asl)) / m.slab_bytes)


def panel_pipe_ok(stat: str, w_tiles: int, wpg: float, m: Machine) -> bool:
    """Unlock double-buffered K/N weight panels <= 64 KiB/slice across all mc >= 1."""
    return stat == "wei" and w_tiles > 1 and (wpg / max(1, w_tiles)) <= m.trf_total_kib + 1e-6


def live_wave_count(live_ml: int, tr: int, envelope_waves: int) -> int:
    return min(envelope_waves, max(1, math.ceil(live_ml / max(1, tr))))
