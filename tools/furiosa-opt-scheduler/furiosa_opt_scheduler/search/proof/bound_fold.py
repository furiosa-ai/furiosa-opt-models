"""Exact translation-invariant fixed-point jump for repeated Fold iterations in TCB bounds."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from ...cost.clock import EngineClock, EngineJob
from ...ir.unroll import UnrollTrace
from ...machine.spec import Machine
from . import bound_state as bs

FoldEntry = tuple[int, tuple[int, ...], tuple[int, ...], int]


def eval_single_port(
    r_vid: Mapping[int, float], did: int, bt: Sequence[float], m: Machine, it: bs.CutInterner
) -> tuple[float, list[float]] | None:
    bp, ok, mt = float("inf"), False, [float("inf")] * 5
    for sk, rt in r_vid.items():
        if (alts := it.bridge_alts(sk, did, m)) is None:
            continue
        ok = True
        for alt in alts or (bs.EngineBridgeAlt(-1, 0.0),):
            cd = rt if alt.eng_idx < 0 else max(bt[alt.eng_idx], rt) + alt.us
            bp = cd if cd < bp else bp
            for e in range(5):
                val = cd if e == alt.eng_idx else bt[e]
                if val < mt[e]:
                    mt[e] = val
    return (bp, mt) if ok else None


@dataclass(slots=True)
class BlockAcc:
    rdy: dict[int, dict[int, float]]
    lout: dict[tuple[int, int], float]
    jobs: list[list[EngineJob | None]]
    ends: list[list[float]]


@dataclass(frozen=True, slots=True)
class BlockCtx:
    tin: tuple[float, ...]
    st: bs.BoundState
    ext_c: Mapping[int, int]
    mx: int
    is_s: bool


def build_fold_table(tr: UnrollTrace, blks: Sequence[tuple[int, ...]]) -> dict[int, FoldEntry]:
    e2b = {max(b): bi for bi, b in enumerate(blks)}
    return {
        it[1] - 1: (len(fit) - 2 - k, it[2:], fit[-2][2:], e2b[fit[-2][1] - 1])
        for fit in tr.fold_iters
        if len(fit) >= 4 and (fit[-2][1] - 1) in e2b
        for k, it in enumerate(fit[:-2])
        if (it[1] - 1) in e2b
    }


def try_fold_jump(
    mx: int,
    f_end: dict[int, FoldEntry],
    prev: dict[int, tuple[float, tuple[object, ...]]],
    states: list[bs.BoundState],
    live: set[int],
) -> tuple[list[bs.BoundState], set[int], int] | None:
    if mx not in f_end:
        return None
    rem, cs, dst_c, jbi = f_end[mx]
    if not states or not live <= set(cs):
        return None
    t0, sig = min(s.clock.makespan for s in states), []
    for s in states:
        cv = s.clock.values()
        nz = [x for x in cv if x > 0.0]
        if any(lv > (min(nz) if nz else 0.0) + 1e-9 for lv in s.loaded.values()):
            return None
        rp = tuple(
            tuple((k, round(v - t0, 6)) for k, v in sorted(s.ready.get(c, {}).items())) for c in cs
        )
        c_s = tuple(None if x == 0.0 else round(x - t0, 6) for x in cv)
        sig.append((c_s, rp, tuple(sorted(s.loaded))))
    fp = (t0, tuple(sig))
    if jbi in prev and prev[jbi][1] == fp[1] and rem > 0:
        sh, vm = rem * (fp[0] - prev[jbi][0]), dict(zip(cs, dst_c, strict=True))
        nxt = [
            bs.BoundState(
                EngineClock(*(0.0 if x == 0.0 else x + sh for x in s.clock.values())),
                {
                    vm[v]: {ck: rt + sh for ck, rt in mp.items()}
                    for v, mp in s.ready.items()
                    if v in vm
                },
                s.loaded,
            )
            for s in states
        ]
        return nxt, {vm[v] for v in live if v in vm}, jbi + 1
    prev[jbi] = fp
    return None
