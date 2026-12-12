"""Exact translation-invariant fixed-point jump for repeated Fold iterations in TCB bounds."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from ...cost.clock import EngineClock, EngineJob
from ...ir.dag import DagPoset
from ...ir.program import Branch, Fold, Node, Program, Space, Window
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


def eval_ext_port(
    vid: int,
    dk: int,
    ein: Mapping[tuple[int, int], tuple[bs.EngineBridgeAlt, ...]],
    ta: Sequence[float],
    bt: list[float],
    bw: list[float],
    br_r: list[float],
    be: list[float],
    loc: set[tuple[int, int]],
    acc: BlockAcc,
    ctx: BlockCtx,
    m: Machine,
    it: bs.CutInterner,
    last_use: int,
) -> tuple[float, list[float]] | None:
    ek = (vid, dk)
    if ek in ctx.st.loaded:
        return ctx.st.loaded[ek], bt
    if ek not in ein:
        return None
    dm_rdy = (
        {
            sk: rt
            for (v0, sk), rt in ctx.st.loaded.items()
            if v0 == vid and it.templates[sk].space == Space.DM
        }
        if it.templates[dk].space == Space.DM
        else {}
    )
    uv = ctx.ext_c.get(vid, 0) == 1
    if dm_rdy:
        cb_h = list(bt if ctx.is_s else (ta if uv else ctx.tin))
        p_h = 0.0
        for alt in ein[ek]:
            ei = alt.eng_idx
            rd = cb_h[ei] if cb_h[ei] > p_h else p_h
            cb_h[ei] = p_h = rd + alt.us
        if ctx.is_s:
            sr = eval_single_port(dm_rdy, dk, bt, m, it)
            p_out = min(p_h, sr[0]) if sr is not None else p_h
            nt = [min(cb_h[e], sr[1][e]) for e in range(5)] if sr is not None else cb_h
            for e in range(5):
                if nt[e] > ta[e] and nt[e] > be[e]:
                    be[e] = nt[e]
            if last_use > ctx.mx:
                acc.lout[ek] = min(acc.lout.get(ek, p_out), p_out)
            return p_out, nt
        pb = bs.eval_internal_port(dm_rdy, dk, tuple(ta), m, it)
        p_out = min(p_h, pb.ready_us) if pb is not None else p_h
        if last_use > ctx.mx:
            acc.lout[ek] = min(acc.lout.get(ek, p_out), p_out) if uv else 0.0
        return p_out, bt
    cb = bt if ctx.is_s else list(ta if uv else ctx.tin)
    dep, uq = 0.0, (ek not in loc and uv)
    for alt in ein[ek]:
        ei = alt.eng_idx
        rd = cb[ei] if cb[ei] > dep else dep
        cb[ei] = dep = rd + alt.us
        if uq and alt.us > 0.0:
            bw[ei] += alt.us
            br_r[ei], be[ei] = min(br_r[ei], rd), max(be[ei], dep)
    loc.add(ek)
    if not uv and it.templates[dk].space == Space.DM:
        dep = 0.0
    if last_use > ctx.mx:
        acc.lout[ek] = min(acc.lout.get(ek, dep), dep) if uv else 0.0
    return dep, bt


def build_fold_table(tr: UnrollTrace, blks: Sequence[Sequence[int]]) -> dict[int, FoldEntry]:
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


def lb_branch_assignments(
    program: Program, *, max_combos: int = 8, for_lb: bool = True
) -> list[dict[str, int]] | None:
    """Enumerate feasible arm choices for unknown branches; None if alternating or >max_combos."""
    combos: list[dict[str, int]] = [{}]

    def walk(nodes: Sequence[Node], multi_fold: bool) -> bool:
        nonlocal combos
        for nd in nodes:
            if isinstance(nd, Fold):
                trips = 0 if (for_lb and nd.dynamic_bound) else nd.count
                if trips > 0 and not walk(nd.body, multi_fold or trips >= 2):
                    return False
            elif isinstance(nd, Branch):
                if nd.active_arm is not None:
                    if not walk(nd.arms[nd.active_arm].body, multi_fold):
                        return False
                    continue
                act = [i for i, a in enumerate(nd.arms) if a.active] or list(range(len(nd.arms)))
                if len(act) == 1:
                    for c in combos:
                        c[nd.name] = act[0]
                    if not walk(nd.arms[act[0]].body, multi_fold):
                        return False
                    continue
                if multi_fold or len(combos) * len(act) > max_combos:
                    return False
                nxt: list[dict[str, int]] = []
                for base in combos:
                    for ai in act:
                        combos = [{**base, nd.name: ai}]
                        if not walk(nd.arms[ai].body, multi_fold):
                            return False
                        nxt.extend(combos)
                        if len(nxt) > max_combos:
                            return False
                combos = nxt
            elif isinstance(nd, Window):
                for blk in (nd.prologue, nd.body, nd.epilogue):
                    if not walk(blk, multi_fold):
                        return False
        return True

    return combos if walk(program.nodes, False) else None


def build_lb_blocks(tr: UnrollTrace, order_mode: str) -> list[Sequence[int]]:
    if order_mode != "dag":
        return [(i,) for i in range(len(tr.ops))]
    blks: list[Sequence[int]] = []
    for s, e in tr.run_spans:
        blks.extend(DagPoset.from_ops([u.op for u in tr.ops[s:e]]).series_blocks(s))
    return blks
