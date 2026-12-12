"""Primal replay legality checks: duplicate names, nested carries, and bridge step insertion."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace

from ...cost.timeline import TimelineStep
from ...ir.program import Branch, Fold, Node, Op, ShapeKey
from ...machine.spec import Machine
from ..space import translayout
from ..space.cuts import CutCandidate


def check_duplicate_names(domains: Mapping[str, Sequence[CutCandidate]]) -> list[str]:
    errs: list[str] = []
    for nm, cs in domains.items():
        seen: set[str] = set()
        for c in cs:
            if c.name in seen:
                errs.append(f"duplicate candidate name {c.name!r} in op {nm!r}")
            seen.add(c.name)
    return errs


def check_nested_carry(
    nodes: Sequence[Node],
    chosen: Mapping[str, str],
    by_name: Mapping[str, Mapping[str, CutCandidate]],
    m: Machine,
    limit: int | None,
    errs: list[str],
) -> None:
    for n in nodes:
        if isinstance(n, Fold):
            lim = n.max_back_edge_pages if n.count >= 2 else None
            check_nested_carry(n.body, chosen, by_name, m, lim, errs)
        elif isinstance(n, Branch) and limit is not None:
            ak: list[Sequence[ShapeKey]] = []
            for arm in n.arms:
                if not arm.active:
                    continue
                ks: list[ShapeKey] = []
                for o in arm.body:
                    if not isinstance(o, Op):
                        continue
                    c = by_name.get(o.name, {}).get(chosen.get(o.name, ""))
                    if c is None:
                        continue
                    for oi, ov in enumerate(o.outputs):
                        if ov in arm.outputs and oi < len(c.out_cuts):
                            oc = c.out_cuts[oi]
                            if translayout.tensor_sram_pages(oc, m) > limit:
                                errs.append(f"Fold->Branch {arm.name!r} carry > {limit} pages")
                            ks.append(oc.canonical_key())
                if ks:
                    ak.append(tuple(ks))
            if len(ak) >= 2 and any(k != ak[0] for k in ak[1:]):
                errs.append(f"Fold->Branch {n.name!r} active arms disagree on carry cut")


def push_bridge(
    steps: list[TimelineStep], bs_all: Sequence[TimelineStep], dep: int, oi: int
) -> int:
    cur = dep
    for bs in bs_all:
        steps.append(replace(bs, deps=(cur,) if cur >= 0 else (), op_index=oi))
        cur = len(steps) - 1
    return cur
