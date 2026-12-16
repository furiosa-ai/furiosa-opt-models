"""Thin re-export of `search.space.topology` for partition consumers."""

from __future__ import annotations

from collections.abc import Callable

from ....ir.schedule import ScheduleIr
from ....ir.visa import VisaIr
from ....machine import Duration
from ... import program as pg
from ...program import AxisRange, Envelope
from ...space import ops
from ...space import topology as space_topology
from ...space.topology import Topology
from .validate import (
    CornerTargets,
    RegionQuery,
    Side,
    SolveBestOutcome,
    SolvedRegion,
    corner_targets_of,
)

__all__ = [
    "TopologyCandidate",
    "max_partition_depth",
    "sub_targets",
    "topology_candidates",
]

TopologyCandidate = Topology


def topology_candidates(
    schedule: ScheduleIr, visa: VisaIr, query: RegionQuery
) -> tuple[TopologyCandidate, ...]:
    """Enumerates deduplicated depth-1 and depth-2 structural loop topologies."""
    expanded = space_topology.expand(Topology(schedule), visa, query.envelope, query.target)
    return ops.unique(expanded, space_topology.canonical).items


def max_partition_depth(
    schedule: ScheduleIr, visa: VisaIr, envelope: Envelope, target: pg.Target
) -> tuple[VisaIr, int]:
    """Joins `visa` onto `schedule` and computes bounded recursive partition split depth."""
    layouts = {t.name: t for t in schedule.tensors}
    orig_sites, _, tiled = pg.loops.collect_sites(schedule.body, schedule.counts, layouts)
    joined = visa.join([site.run for site in orig_sites])
    pe = target.machine.chip.cluster.pe
    t_lim = pg.loops.TileLimits(
        pe.sram.vrf_usable, target.compiler.slice_dm_limit(target.machine), pe.tu.te.reduce_rows
    )
    cands = (
        len(
            pg.loops.prune_vrf_tiles(
                e,
                pg.loops.tile_candidates(e, envelope, len(tiled), pe.tu.te.narrow_rows, layouts),
                joined,
                t_lim,
                layouts,
            )
        )
        for e in tiled
    )
    var_n = sum(len(e.span) > 1 for e in envelope.axes)
    return joined, max(2, min(6, max(cands, default=1) - 1), var_n)


def sub_targets(
    ctx: tuple[ScheduleIr, VisaIr, Envelope, pg.Target, int, ScheduleIr | None],
    bounds: tuple[int, int],
    known: CornerTargets,
    budget_side: tuple[Duration, Side],
    solver: Callable[[ScheduleIr, VisaIr, RegionQuery], SolveBestOutcome],
) -> CornerTargets:
    """Solves the missing split-point corner target to calibrate sub-regime relative regret."""
    if bounds[0] == bounds[1]:
        return ()
    base_s, visa, env, target, ax_idx, fl = ctx
    budget, known_side = budget_side
    other = bounds[1] if known_side == Side.LOWER else bounds[0]
    axes = list(env.axes)
    axes[ax_idx] = AxisRange(axes[ax_idx].axis, range(other, other + 1))
    q = RegionQuery(Envelope(tuple(axes)), target, budget, floor_schedule=fl or base_s)
    if not isinstance(sol := solver(base_s, visa, q), SolvedRegion):
        return ()
    other_t = corner_targets_of(sol.program, sol.solution.assignment)
    return (known + other_t) if known_side == Side.LOWER else (other_t + known)
