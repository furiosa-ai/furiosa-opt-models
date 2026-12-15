"""Disjunctive topology candidate enumeration (`interchange`, `split_axis`, `fission`)."""

from __future__ import annotations

from dataclasses import dataclass

from ....ir.schedule import ScheduleIr
from ....ir.visa import VisaIr
from ... import program as pg
from .validate import RegionQuery

__all__ = ["TopologyCandidate", "topology_candidates"]


@dataclass(frozen=True, slots=True)
class TopologyCandidate:
    """One legal structural loop topology fed into `solve_best`'s disjunctive search."""

    schedule: ScheduleIr
    interchange: tuple[pg.AxisSwap, ...] = ()
    fission: tuple[str, ...] = ()
    splits: tuple[pg.AxisSplit, ...] = ()


def topology_candidates(
    schedule: ScheduleIr, visa: VisaIr, query: RegionQuery
) -> tuple[TopologyCandidate, ...]:
    """Enumerates base, interchanged, axis-split, and fissioned schedule topologies."""
    cands: list[TopologyCandidate] = [
        TopologyCandidate(sc, interchange=swaps)
        for sc, swaps in pg.spacetime.interchange_plans(schedule)
    ]
    for f_sched, f_cuts in pg.fission.fission_plans(
        schedule, visa, query.envelope, query.target.machine, query.target.compiler
    ):
        cands.append(TopologyCandidate(f_sched, fission=f_cuts))
    for s_sched, splits in pg.spacetime.split_plans(schedule, query.envelope, query.target.machine):
        cands.append(TopologyCandidate(s_sched, splits=splits))
    return tuple(cands)
