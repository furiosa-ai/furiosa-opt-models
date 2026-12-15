"""Thin re-export of `search.space.topology` for partition consumers."""

from __future__ import annotations

from ....ir.schedule import ScheduleIr
from ....ir.visa import VisaIr
from ...space import ops
from ...space import topology as space_topology
from ...space.topology import Topology
from .validate import RegionQuery

__all__ = ["TopologyCandidate", "topology_candidates"]

TopologyCandidate = Topology


def topology_candidates(
    schedule: ScheduleIr, visa: VisaIr, query: RegionQuery
) -> tuple[TopologyCandidate, ...]:
    """Enumerates deduplicated depth-1 and depth-2 structural loop topologies."""
    expanded = space_topology.expand(Topology(schedule), visa, query.envelope, query.target)
    return ops.unique(expanded, space_topology.canonical).items
