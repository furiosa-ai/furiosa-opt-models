"""Generic multi-objective Pareto frontier filter."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from typing import TYPE_CHECKING, Any, Generic, NamedTuple, TypeVar

from ...ir.program import Engine

if TYPE_CHECKING:
    from .cuts import CutCandidate

T = TypeVar("T")
K = TypeVar("K")


class ParetoEntry(NamedTuple):
    sort_key: Any
    vec: Any
    cand: Any


class ParetoFrontier(Generic[T]):
    @staticmethod
    def filter_vectors(
        items: Sequence[T], cost_fn: Callable[[T], tuple[float, ...]], *, tol: float = 1e-12
    ) -> list[T]:
        if len(items) <= 1:
            return list(items)
        raw = sorted(
            ((cost_fn(x), i, x) for i, x in enumerate(items)),
            key=lambda r: (sum(r[0]), r[0], r[1]),
        )
        kcs: list[tuple[float, ...]] = []
        out: list[T] = []
        for vec, _, item in raw:
            n = len(vec)
            if not any(all(kc[i] <= vec[i] + tol for i in range(n)) for kc in kcs):
                kcs.append(vec)
                out.append(item)
        return out

    @staticmethod
    def filter_grouped(
        items: Iterable[T],
        key_fn: Callable[[T], K],
        cost_fn: Callable[[T], tuple[float, ...]],
        *,
        tol: float = 1e-12,
    ) -> list[T]:
        bks: dict[K, list[T]] = {}
        for x in items:
            bks.setdefault(key_fn(x), []).append(x)
        return [y for g in bks.values() for y in ParetoFrontier.filter_vectors(g, cost_fn, tol=tol)]


def pareto_filter_candidates(cands: Sequence[CutCandidate]) -> list[CutCandidate]:
    """Single-pass Pareto filter computing cp_us, engine_us, and step_skeleton once per cut."""
    if len(cands) <= 1:
        return list(cands)
    eng_main, eng_dma = Engine.MAIN, Engine.DMA
    eng_sub, eng_coll = Engine.SUB, Engine.COLLECTIVE
    groups: dict[object, list[ParetoEntry]] = {}
    for c in cands:
        steps = c.steps
        n_st = len(steps)
        if n_st:
            dp = [0.0] * n_st
            tot = cp = m_u = d_u = s_u = c_u = 0.0
            hbm_b = pcie_b = 0
            skel = []
            for i, st in enumerate(steps):
                best = 0.0
                for d in st.deps:
                    if 0 <= d < i and dp[d] > best:
                        best = dp[d]
                v = best + st.us
                dp[i] = v
                if v > cp:
                    cp = v
                tot += st.us
                e = st.engine
                if e is eng_main:
                    m_u += st.us
                elif e is eng_dma:
                    d_u += st.us
                elif e is eng_sub:
                    s_u += st.us
                elif e is eng_coll:
                    c_u += st.us
                hbm_b += st.hbm_bytes
                pcie_b += st.pcie_bytes
                skel.append((e, st.deps, st.input_ports))
            skel_t = tuple(skel)
        else:
            cp = tot = m_u = d_u = s_u = c_u = 0.0
            hbm_b = pcie_b = 0
            skel_t = ()
        gk = (c.boundary_key(), c.topology, c.name.split("_", 1)[0], skel_t, c.output_steps)
        vec = (float(c.sram_pages), cp, m_u, d_u, s_u, c_u, float(hbm_b), float(pcie_b))
        skey = (cp, tot, c.sram_pages, abs(c.tile_rows - 64), c.name)
        groups.setdefault(gk, []).append(ParetoEntry(skey, vec, c))

    ordered_groups: list[list[ParetoEntry]] = []
    for g in groups.values():
        if len(g) > 1:
            g.sort(key=lambda x: x.sort_key)
        ordered_groups.append(g)
    ordered_groups.sort(key=lambda g: g[0].sort_key)

    out: list[CutCandidate] = []
    tol = 1e-12
    for g in ordered_groups:
        if len(g) == 1:
            out.append(g[0].cand)
            continue
        raw = sorted(
            ((entry.vec, i, entry.cand) for i, entry in enumerate(g)),
            key=lambda r: (sum(r[0]), r[0], r[1]),
        )
        kcs = []
        for vec, _, item in raw:
            v0, v1, v2, v3, v4, v5, v6, v7 = vec
            dom = False
            for kc in kcs:
                if (
                    kc[0] <= v0 + tol
                    and kc[1] <= v1 + tol
                    and kc[2] <= v2 + tol
                    and kc[3] <= v3 + tol
                    and kc[4] <= v4 + tol
                    and kc[5] <= v5 + tol
                    and kc[6] <= v6 + tol
                    and kc[7] <= v7 + tol
                ):
                    dom = True
                    break
            if not dom:
                kcs.append(vec)
                out.append(item)
    return out
