"""Canonical 4-part `Program(variables, parameters, constraints, objective)` ADTs."""

from __future__ import annotations

import math
from collections.abc import Mapping as PyMapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import NewType

from ...cost.events import Shape
from ...ir import work
from ...ir.schedule.ir import OpId, ValId, ValueType
from ...ir.schedule.method import ExecMethod
from ...machine import Compiler, Duration, Interval
from ..space.operand import LayoutChoice
from .law import Constraint, ObjectiveMetric, ResourceId, ShiftScope
from .records import DomainPage, TransferPlan
from .solution import (
    BlockPath,
    MethodSol,
    SequenceSol,
    ShapeTiming,
    Solution,
    TensorSol,
    WitnessLike,
)

__all__ = [
    "BlockPath", "BuildConfig", "EdgeDomain", "EdgeId", "EdgeKey", "MethodSol", "MethodVars",
    "Objective", "ObjectiveMetric", "OpKey", "Parameters", "Program", "SegmentSpec",
    "SequenceSol", "SequenceVars", "ShapeCost", "ShapeTiming", "Solution", "TensorSol",
    "TensorVars", "Variables",
]  # fmt: skip

EdgeId = NewType("EdgeId", int)
OpKey = tuple[int, int, int, bool]
EdgeKey = tuple[int, int, int, int]
EMPTY_ENCLOSING: PyMapping[int, tuple[int, ...]] = MappingProxyType({})
EMPTY_MIN_TRIPS: PyMapping[tuple[int, int], int] = MappingProxyType({})


@dataclass(frozen=True, slots=True)
class BuildConfig:
    """Optional compiler debt, objective metric, layer count, target floors, and paging config."""

    compiler: Compiler = field(default_factory=Compiler)
    metric: ObjectiveMetric = ObjectiveMetric.STEADY_STATE_PERIOD
    layers: int = 1
    targets: tuple[Duration, ...] = ()
    scale: int = 1000
    layout_overrides: PyMapping[OpId, tuple[LayoutChoice, ...]] | None = None
    page_budget: int | None = None


@dataclass(frozen=True, slots=True)
class SegmentSpec:
    """One reorderable contiguous `Op` segment addressed by structural `BlockPath`."""

    path: BlockPath
    scope: str
    op_ids: tuple[int, ...]
    fold_id: int | None = None


@dataclass(frozen=True, slots=True)
class SequenceVars:
    """Axis 1 decision domains: per-fold tiles, hoist/shift metadata, segments, and trip bounds."""

    folds: PyMapping[int, tuple[int, ...]]
    hoistable: frozenset[OpId]
    shift_max: PyMapping[OpId, int]
    fold_of: PyMapping[OpId, int | None]
    inner_shift: frozenset[OpId] = frozenset()
    deferred: frozenset[OpId] = frozenset()
    segments: tuple[SegmentSpec, ...] = ()
    fold_enclosing: PyMapping[int, tuple[int, ...]] = field(
        default_factory=lambda: EMPTY_ENCLOSING
    )
    fold_min_trips: PyMapping[tuple[int, int], int] = field(
        default_factory=lambda: EMPTY_MIN_TRIPS
    )


@dataclass(frozen=True, slots=True)
class EdgeDomain:
    """Boundary transfer plans keyed strictly by mismatching `(u_layout_idx, w_layout_idx)`."""

    id: EdgeId
    producer: OpId | None
    consumer: OpId
    val: ValId
    plans: PyMapping[tuple[int, int], tuple[TransferPlan, ...]]
    distance: int = 0
    scope: ShiftScope = ShiftScope.BOTH
    consumers: tuple[OpId, ...] = ()
    war: bool = False


@dataclass(frozen=True, slots=True)
class TensorVars:
    """Axis 2 decision domains: per-op `LayoutChoice`s and compact mismatch `EdgeDomain`s."""

    layouts: PyMapping[OpId, tuple[LayoutChoice, ...]]
    edges: tuple[EdgeDomain, ...]


@dataclass(frozen=True, slots=True)
class MethodVars:
    """Axis 3 decision domains: per-op legal `ExecMethod`s."""

    methods: PyMapping[OpId, tuple[ExecMethod, ...]]


@dataclass(frozen=True, slots=True)
class Variables:
    """Factored 3-axis decision variables `(sequence, tensor, method)`."""

    op_ids: tuple[OpId, ...]
    sequence: SequenceVars
    tensor: TensorVars
    method: MethodVars


@dataclass(frozen=True, slots=True)
class ShapeCost:
    """Compact physical cost for one `(op | edge, key, shape)` point."""

    duration: Interval
    output: work.Memory
    scratch: work.Memory
    engines: frozenset[ResourceId]
    output_ppn: int = 0

    @property
    def duration_ticks(self) -> int:
        return math.ceil(self.duration.upper.nanoseconds)

    @property
    def resource_demands(self) -> tuple[tuple[int, int], ...]:
        rows: list[tuple[int, int]] = [(int(r), 1) for r in sorted(self.engines)]
        dm = self.output.dm + self.scratch.dm
        sl = self.output.slice_dm + self.scratch.slice_dm
        trf = self.output.trf + self.scratch.trf
        vrf = self.output.vrf + self.scratch.vrf
        if dm > 0:
            rows.append((int(ResourceId.DM), dm))
        if sl > 0:
            rows.append((int(ResourceId.SLICE_DM), sl))
        if trf > 0:
            rows.append((int(ResourceId.TRF), trf))
        if vrf > 0:
            rows.append((int(ResourceId.VRF), vrf))
        if self.output_ppn > 0:
            rows.append((int(ResourceId.DM_PPN), self.output_ppn))
        return tuple(rows)


@dataclass(frozen=True, slots=True)
class Parameters:
    """Fixed per-shape pricing tables and horizons indexed directly by `OpId`/`EdgeId`."""

    shapes: tuple[Shape, ...]
    op_costs: PyMapping[OpId, PyMapping[OpKey, tuple[ShapeCost, ...]]]
    edge_costs: PyMapping[EdgeId, PyMapping[EdgeKey, tuple[ShapeCost, ...]]]
    horizons: tuple[int, ...]
    resource_limits: PyMapping[int, int]


@dataclass(frozen=True, slots=True)
class Objective:
    """Minimax regret objective over corner `targets` and execution `layers`."""

    metric: ObjectiveMetric
    targets: tuple[Duration, ...]
    layers: int = 1
    scale: int = 1000

    @property
    def target_ticks(self) -> tuple[int, ...]:
        return tuple(max(1, d.to_ticks()) for d in self.targets)


@dataclass(frozen=True, slots=True)
class Program:
    """4-part scheduling program consumed directly by `solve_program`."""

    variables: Variables
    parameters: Parameters
    constraints: tuple[Constraint, ...]
    objective: Objective
    frontier_pages: PyMapping[OpId, DomainPage] = field(
        default_factory=lambda: MappingProxyType({})
    )
    unresolved_counts: tuple[str, ...] = ()

    def build_solution(self, witness: WitnessLike) -> Solution:
        """Lifts a backend `WitnessLike` into a typed `Solution` binding layouts and methods."""
        timings = tuple(
            ShapeTiming(
                tm.shape,
                tm.period,
                dict(tm.starts),
                dict(tm.ends),
                dict(tm.edge_starts),
            )
            for tm in witness.timings
        )
        seq = SequenceSol(
            dict(witness.tiles),
            dict(witness.hoists),
            dict(witness.shifts),
            timings,
            ranks=dict(witness.ranks),
            edge_ranks=dict(witness.edge_ranks),
            edge_shifts=dict(witness.edge_shifts),
        )
        ten_v, meth_v = self.variables.tensor, self.variables.method
        sel_l: dict[int, ValueType] = {}
        sel_ol: dict[int, ValueType] = {}
        sel_m: dict[int, ExecMethod] = {}
        for oid in self.variables.op_ids:
            oi = int(oid)
            lu = witness.layouts.get(oi, 0)
            l_dom = ten_v.layouts.get(oid, ())
            if 0 <= lu < len(l_dom) and not l_dom[lu].elided:
                sel_l[oi] = l_dom[lu].out_layout
                for vid, ovt in l_dom[lu].out_layouts.items():
                    sel_ol[int(vid)] = ovt
            mu = witness.methods.get(oi, 0)
            m_dom = meth_v.methods.get(oid, ())
            if 0 <= mu < len(m_dom):
                sel_m[oi] = m_dom[mu]
        sel_em: dict[int, ExecMethod] = {}
        for ed in ten_v.edges:
            eid = int(ed.id)
            if eid not in witness.edges:
                continue
            lu = 0 if ed.producer is None else witness.layouts.get(int(ed.producer), 0)
            lw = witness.layouts.get(int(ed.consumer), 0)
            pidx = witness.edges[eid]
            plans = ed.plans.get((lu, lw), ())
            if 0 <= pidx < len(plans):
                sel_em[eid] = plans[pidx].to_method()
        ten = TensorSol(dict(witness.layouts), dict(witness.edges), sel_l, sel_em, sel_ol)
        meth = MethodSol(dict(witness.methods), sel_m)
        return Solution(seq, ten, meth)
