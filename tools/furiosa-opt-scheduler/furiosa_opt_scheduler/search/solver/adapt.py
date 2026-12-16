"""Pure functional adapter translating `Program` to `optimization.CspSpec` and back."""

from __future__ import annotations

import math
from dataclasses import dataclass

from ... import optimization as opt
from ...ir import work
from ...machine import Duration
from .. import program as pg
from ..program.assignment import modulo_bounds
from ..space.transfer import TransferKind
from .hints import choose_hints

__all__ = [
    "ModelInvalid", "ProvenInfeasible", "RegionOutcome",
    "RegionSolution", "Unknown", "solve_region",
]  # fmt: skip


@dataclass(frozen=True, slots=True)
class RegionSolution:
    """Solved primal assignment and solver bounds for one single-regime `Program`."""

    assignment: pg.Assignment
    dual_lower: float
    primal_upper: float
    optimal: bool


@dataclass(frozen=True, slots=True)
class ProvenInfeasible:
    """Proven-unsatisfiable program outcome carrying participating constraint names."""

    constraints: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class Unknown:
    """Time-budget-exhausted outcome preserving the solver's dual lower bound."""

    lower_bound: float


@dataclass(frozen=True, slots=True)
class ModelInvalid:
    """Malformed scheduling program rejected before search."""

    reason: str


RegionOutcome = RegionSolution | ProvenInfeasible | Unknown | ModelInvalid


def solve_region(program: pg.Program, budget: Duration) -> RegionOutcome:
    """Solves a single-regime `Program` via `optimization.solve_csp`."""
    params = program.parameters
    if not params.operations:
        for entry in program.laws:
            if isinstance(entry, pg.law.Capacity):
                load = sum(d.amount for d in entry.demands if d.amount > 0 and d.choice is None)
                if load > entry.limit:
                    return ProvenInfeasible(constraints=(entry.name,))
        empty = pg.Assignment(
            tuple((a.name, 1) for a in params.axes), tuple(a.name for a in params.axes), (), (),
            tuple(pg.ShapeTiming(s, Duration.ZERO, (), ()) for s in range(len(params.shapes))),
        )  # fmt: skip
        return RegionSolution(empty, 1.0, 1.0, True)

    def to_csp_allowed(entry: pg.law.Allowed) -> opt.CspAllowed:
        choices = params.choices
        if len(entry.operations) == 2 and entry.kind == pg.AllowedKind.TILE_LOCK:
            o0, o1 = entry.operations
            eq = opt.CspLinearEquality(
                tuple(c.tile for c in choices[o0]), tuple(c.tile for c in choices[o1])
            )
            return opt.CspAllowed(entry.name, entry.operations, equalities=(eq,))
        if len(entry.operations) == 2 and entry.kind == pg.AllowedKind.GROUP_LOCK:
            o0, o1 = entry.operations
            eq = opt.CspLinearEquality(
                tuple(c.group_rows for c in choices[o0]), tuple(c.group_rows for c in choices[o1])
            )
            return opt.CspAllowed(entry.name, entry.operations, equalities=(eq,))
        if len(entry.operations) == 2 and entry.kind == pg.AllowedKind.CARRY_HOIST:
            o0, o1 = entry.operations
            eq_h = opt.CspLinearEquality(
                tuple(int(ch.hoisted) for ch in choices[o0]),
                tuple(int(ch.hoisted) for ch in choices[o1]),
            )
            eq_t = opt.CspLinearEquality(
                tuple(ch.tile for ch in choices[o0]), tuple(ch.tile for ch in choices[o1])
            )
            return opt.CspAllowed(entry.name, entry.operations, equalities=(eq_h, eq_t))
        return opt.CspAllowed(entry.name, entry.operations, tuples=entry.tuples)

    n_ops, n_shapes = len(params.operations), len(params.shapes)
    choice_shift_max = tuple(tuple(ch.shift_max for ch in chs) for chs in params.choices)
    shape_floors = tuple(
        max(1, program.objective.target_duration(s).to_ticks()) for s in range(n_shapes)
    )
    durations: list[opt.CspDuration] = []
    precedences: list[opt.CspPrecedence] = []
    capacities: list[opt.CspCapacity] = []
    allowed: list[opt.CspAllowed] = []
    for entry in program.laws:
        match entry:
            case pg.law.Duration():
                table = tuple((cid, math.ceil(iv.upper.nanoseconds)) for cid, iv in entry.table)
                durations.append(opt.CspDuration(entry.name, entry.operation, entry.shape, table))
            case pg.law.Precedence():
                precedences.append(
                    opt.CspPrecedence(
                        entry.name, entry.producer, entry.consumer,
                        entry.shape, entry.distance, entry.shift_scope,
                    )
                )  # fmt: skip
            case pg.law.Capacity():
                dems = tuple(
                    opt.CspDemand(
                        begin=d.begin, ends=d.ends, amount=d.amount, choice=d.choice,
                        wrap=d.wrap, operation=d.operation, distance=d.distance, begins=d.begins,
                    )
                    for d in entry.demands
                )  # fmt: skip
                capacities.append(
                    opt.CspCapacity(
                        entry.name, entry.shape, entry.limit, dems,
                        pg.ResourceId(entry.resource).is_memory,
                    )
                )  # fmt: skip
            case pg.law.Allowed():
                allowed.append(to_csp_allowed(entry))

    edge_xfers: list[opt.CspEdgeTransfer] = []
    if params.edge_transfers:
        m, comp, sram = params.machine, params.compiler, params.machine.chip.cluster.pe.sram
        dm_lim, sl_lim, ppn_lim = comp.dm_limit(m), comp.slice_dm_limit(m), comp.ppn_limit(m)
        prec_map = {(p.producer, p.consumer): (p.distance, p.shift_scope) for p in precedences}
        tdma_k = (TransferKind.DMA_COPY, TransferKind.HBM_MULTICAST)
        for idx, bt in enumerate(params.edge_transfers):
            u, v = int(bt.producer), int(bt.consumer)
            dist, scope = prec_map.get((u, v), (0, opt.ShiftScope.BOTH))
            durs = tuple(math.ceil(c.duration.upper.nanoseconds) for c in bt.costs)
            edge_dems: list[opt.CspEdgeDemand] = []
            tdma = bt.plan.kind in tdma_k or any(isinstance(it, work.Hbm) for it in bt.plan.items)
            pcie = bt.plan.kind is TransferKind.INTER_CHIP or any(
                isinstance(it, work.Link) for it in bt.plan.items
            )
            for s, c in enumerate(bt.costs):
                rows = (
                    (f"cap_r{int(pg.ResourceId.TDMA)}_s{s}", 1, int(tdma)),
                    (f"cap_r{int(pg.ResourceId.PCIE)}_s{s}", 1, int(pcie)),
                    (f"cap_switch_s{s}", 1, c.switch),
                    (f"cap_hbm_s{s}", 2, c.hbm_bus),
                    (f"cap_dma_fifo_s{s}", m.chip.dma.fifo_depth, c.dma_fifo),
                    (f"cap_dm_port_s{s}", 3, c.dm_port),
                    (f"cap_dm_s{s}", dm_lim, c.out_dm),
                    (f"cap_sl_s{s}", sl_lim, c.out_slice_dm),
                    (f"cap_dm_ppn_s{s}", ppn_lim, c.out_ppn if comp.enforce_ppn else 0),
                    (f"cap_trf_s{s}", sram.trf, c.trf),
                    (f"cap_vrf_s{s}", sram.vrf_usable, c.vrf),
                )
                edge_dems.extend(opt.CspEdgeDemand(nm, s, lm, a) for nm, lm, a in rows if a > 0)
            edge_xfers.append(
                opt.CspEdgeTransfer(
                    f"et_{idx}_{u}_{v}", u, v, int(bt.producer_choice), int(bt.consumer_choice),
                    durs, tuple(edge_dems), dist, scope,
                )
            )  # fmt: skip

    spec = opt.CspSpec(
        num_ops=n_ops,
        num_shapes=n_shapes,
        choice_shift_max=choice_shift_max,
        shape_floors=shape_floors,
        durations=tuple(durations),
        precedences=tuple(precedences),
        capacities=tuple(capacities),
        allowed=tuple(allowed),
        edge_transfers=tuple(edge_xfers),
        budget_seconds=max(0.05, budget.microseconds * 1e-6),
        scale=program.objective.scale,
        hint_choices=choose_hints(program),
        deferred_ops=frozenset(i for i, op in enumerate(params.operations) if not op.inputs),
        inner_shift_ops=frozenset(i for i, op in enumerate(params.operations) if op.inner_shift),
        metric=program.objective.metric,
        layers=program.objective.layers,
    )
    outcome = opt.solve_csp(spec)
    match outcome:
        case opt.CspOptimal() | opt.CspFeasible():
            op_choices = tuple(
                pg.OperationChoice(i, pg.ChoiceId(outcome.choices[i]), outcome.shifts[i])
                for i in range(n_ops)
            )
            outer_shifts = tuple(
                0 if params.operations[i].inner_shift else outcome.shifts[i] for i in range(n_ops)
            )
            timings: list[pg.ShapeTiming] = []
            for sh in outcome.shapes:
                pro, epi = modulo_bounds(sh.period, sh.starts, sh.ends, outer_shifts)
                timings.append(
                    pg.ShapeTiming(
                        sh.shape, Duration.from_ticks(sh.period),
                        tuple(Duration.from_ticks(v) for v in sh.starts),
                        tuple(Duration.from_ticks(v) for v in sh.ends),
                        Duration.from_ticks(pro), Duration.from_ticks(epi),
                    )
                )  # fmt: skip
            tid_tile: dict[int, int] = {}
            for c in op_choices:
                if (tid := params.operations[c.operation].tiled_id) is not None:
                    t_val = params.choices[c.operation][int(c.choice)].tile
                    tid_tile[tid] = max(tid_tile.get(tid, 1), t_val)
            axes_t = tuple(
                (ax, tid_tile.get(tid, dom[0] if dom else 1))
                for tid, (ax, dom) in enumerate(program.variables.tile_domains)
            ) or tuple((axis.name, 1) for axis in params.axes)
            t_choices = tuple(
                pg.TensorChoice(int(params.operations[c.operation].output), m.output)
                for c in op_choices
                if (m := params.choices[c.operation][int(c.choice)].mapping) is not None
            )
            assignment = pg.Assignment(
                axes_t, tuple(a.name for a in params.axes), op_choices, t_choices, tuple(timings),
            )  # fmt: skip
            return RegionSolution(
                assignment, outcome.dual_lower, outcome.primal_upper,
                isinstance(outcome, opt.CspOptimal),
            )  # fmt: skip
        case opt.CspProvenInfeasible():
            return ProvenInfeasible(constraints=outcome.constraints)
        case opt.CspUnknown():
            return Unknown(lower_bound=outcome.lower_bound)
        case opt.CspModelInvalid():
            return ModelInvalid(reason=outcome.reason)
