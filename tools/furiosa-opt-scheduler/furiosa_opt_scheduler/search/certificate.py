from __future__ import annotations

from itertools import product
from math import prod
from typing import Literal, NamedTuple

from pydantic import Field

from ..cost.logical import Floor
from ..ir.fusion import variants
from ..ir.graph import Graph
from ..ir.plan import Decided, Kind, Plan, PlanError, Undecided
from ..ir.schema import StrictModel
from ..machine import Machine
from .space.domain import Choice, Domain, Timing, ticks
from .space.fold import verify_shards
from .space.legality import Limits
from .space.tiles import Table
from .space.topology import Region
from .space.transitions import regions

__all__ = ["PrunedCandidate", "Proof", "Certificate", "certify", "serial"]


class PrunedCandidate(NamedTuple):
    """Record of one candidate pruned during branch-and-bound or search."""

    name: str
    reason: str
    witness: str


class Stage(StrictModel):
    lower_us: float
    upper_us: float


class Proof(Timing):
    floor: Floor | None = None
    array_floor_us: float
    objective: Literal["fluid_midpoint_ps", "sum_loop_midpoint_ps"] = "fluid_midpoint_ps"
    domain: Literal["generated"]
    lower_us: float
    upper_us: float
    breakdown: dict[str, Stage]
    choice: Choice
    feasible: int
    pruned: tuple[PrunedCandidate, ...]


class Certificate(StrictModel):
    plan: Plan[Decided]
    proof: Proof
    counts: dict[str, int] = Field(default_factory=dict)

    @staticmethod
    def array_floor(source: Plan[Decided]) -> float:
        chip = Machine(chips=source.chips).chip
        dpe = chip.cluster.pe.tu.dpe
        tensors = {t.id: t for t in source.tensors}
        total = 0.0
        for op in source.ops:
            if op.kind is Kind.CONTRACT:
                axes = {k: v for name in op.inputs for k, v in tensors[name].axes.items()}
                cols = dpe.fp8_cols if tensors[op.inputs[0]].dtype.bits <= 8 else dpe.bf16_cols
                output = tensors[op.outputs[0]]
                assert output.space is not None
                split = output.space.chip
                shards = split.allocated(output.axes) if split.axes() else 1
                total += prod(axes.values()) / (dpe.mac_rows * cols * shards)
        return total * 1e6 / (chip.slices * chip.tcp_clock)

    def verify(self, source: Plan[Undecided] | Graph) -> None:
        if isinstance(source, Graph):
            fixed = Plan[Undecided].model_validate_json(self.plan.model_dump_json())
            point = {a: n for t in fixed.tensors for a, n in t.axes.items() if a in source.runtime}
            ids = {o.id for o in fixed.ops} | {
                n for o in fixed.ops if len(o.outputs) > 1 for n in o.fused
            }
            logical_ids = {op.id for op in source.expand()[1]}
            candidate = next(
                (g for g in variants(source) if {o.id for o in g.expand()[1]} == logical_ids & ids),
                None,
            )
            if candidate is None:
                raise PlanError("invalid command fusion")
            source = candidate
            logical = source.bind(point)
            if not fixed.loops or fixed.chips != logical.chips:
                raise PlanError("invalid graph order")
            limits = Limits(Machine(chips=fixed.chips))
            for local in regions(fixed, logical, limits):
                (loop,) = local.loops
                rows = local.ops
                verify_shards(source, local, loop)
                if not loop.clock and (
                    loop.repeat > 1
                    or any(o.carry for o in rows)
                    and any(
                        (loop.tile[loop.axis] or 0) < t.axes.get(loop.axis, 0)
                        for t in local.tensors
                    )
                ):
                    raise PlanError("missing periodic schedule")
                names = {n for o in rows for n in (o.id, *o.fused)}
                members = tuple(o for o in logical.ops if o.id in names)
                if not members:
                    raise PlanError("empty logical region")
                region = Region.cut(source, members, limits, point)
                if not region or loop.model_copy(
                    update={"boundary": None, "clock": None}
                ) not in region.tiles(source.extents, loop.shard):
                    raise PlanError("invalid fusion or tile")

                def matches(stage: Plan[Undecided], actual: Plan[Undecided] = local) -> bool:
                    if len(stage.ops) != len(actual.ops):
                        return False
                    tensors = {t.id: t for t in actual.tensors}
                    for t in stage.tensors:
                        value = tensors.get(t.id)
                        if (
                            not value
                            or (t.axes, t.dtype) != (value.axes, value.dtype)
                            or (t.memory and t.memory != value.memory)
                            or (t.space and t.space != value.space)
                        ):
                            return False
                    return all(
                        o.model_copy(
                            update={
                                "method": None,
                                "packets": None,
                                "sequence": s.sequence,
                                "routes": {},
                                "port_partitions": {},
                            }
                        )
                        == s
                        for o, s in zip(actual.ops, stage.ops, strict=True)
                    )

                if not any(matches(stage) for stage in region.stages(loop)):
                    raise PlanError("logical dataflow differs from graph")
            floor = Floor.of(logical, source.scan.count if source.scan else 1)
            replay = serial(fixed, self.proof.choice, floor)
            if self.plan != replay.plan or self.proof != replay.proof:
                raise PlanError("graph certificate differs from replay")
            return
        if self != certify(source, self.proof.choice):
            raise PlanError("certificate differs from independent replay")


def certify(source: Plan[Undecided], choice: Choice) -> Certificate:
    if source.loops:
        return serial(source, choice)
    domain = Domain.of(source)
    best: int | None = None
    selected = None
    feasible = 0
    minima: dict[str, float] = {}
    pruned: list[PrunedCandidate] = []
    for key in product(*(range(len(row)) for row in domain.bounds)):
        evaluated = domain.evaluate(key)
        if evaluated is None:
            pruned.append(
                PrunedCandidate(str(key), "infeasible", "storage, dependency or layout conflict")
            )
            continue
        timing = evaluated.timing
        feasible += 1
        cost = ticks(timing.us)
        best = cost if best is None else min(best, cost)
        for stage, us in timing.stages.items():
            minima[stage] = min(us, minima.get(stage, us))
        if choice == key:
            selected = evaluated
        else:
            pruned.append(PrunedCandidate(str(key), "replayed", f"{cost} ps"))
    if selected is None or best is None or ticks(selected.timing.us) != best:
        raise PlanError("selected assignment is infeasible or not optimal")
    win = selected.timing
    proof = Proof(
        array_floor_us=Certificate.array_floor(selected.plan),
        **win.model_dump(),
        domain="generated",
        lower_us=best / 1e6,
        upper_us=ticks(win.us) / 1e6,
        breakdown={s: Stage(lower_us=minima[s], upper_us=u) for s, u in win.stages.items()},
        choice=choice,
        feasible=feasible,
        pruned=tuple(pruned),
    )
    return Certificate(plan=selected.plan, proof=proof)


class Paths(NamedTuple):
    cost: int
    feasible: int
    minima: dict[str, float]


def serial(source: Plan[Undecided], choice: Choice, floor: Floor | None = None) -> Certificate:
    table = Table.of(source)
    if len(choice) != len(table.groups):
        raise PlanError("wrong number of loop choices")
    states: dict[tuple[tuple[str, int], ...], Paths] = {(): Paths(0, 1, {})}
    selected: dict[str, int] = {}
    stages: dict[str, float] = {}
    for i, (group, labels, pick) in enumerate(
        zip(table.groups, table.bindings, choice, strict=True)
    ):
        future = {key for row in table.bindings[i + 1 :] for key in row[0]}
        if not 0 <= pick < len(group) or any(
            selected.setdefault(k, v) != v for k, v in labels[pick].items()
        ):
            raise PlanError("inconsistent loop decision")
        stage = next(iter(group[pick].timing.stages))
        stages[stage] = stages.get(stage, 0.0) + group[pick].timing.us
        following: dict[tuple[tuple[str, int], ...], Paths] = {}
        for state, paths in states.items():
            previous = dict(state)
            for block, label in zip(group, labels, strict=True):
                if any(previous.get(k, v) != v for k, v in label.items()):
                    continue
                key = tuple(sorted((k, v) for k, v in (previous | label).items() if k in future))
                cost = paths.cost + block.cost
                minima = paths.minima.copy()
                minima[stage] = minima.get(stage, 0.0) + block.timing.us
                count = paths.feasible
                if other := following.get(key):
                    cost = min(cost, other.cost)
                    count += other.feasible
                    minima = {s: min(v, other.minima[s]) for s, v in minima.items()}
                following[key] = Paths(cost, count, minima)
        states = following

    best = states[()]
    blocks = [group[j] for group, j in zip(table.groups, choice, strict=True)]
    if sum(b.cost for b in blocks) != best.cost:
        raise PlanError("nonoptimal loop decision")
    tensors = {k: t for b in blocks for k, t in b.tensors.items()}
    plan = Plan[Decided](
        chips=source.chips,
        tensors=tuple(tensors[t.id] for t in source.tensors),
        ops=tuple(r.op for b in blocks for r in b.rows),
        loops=tuple(b.loop for b in blocks),
    )
    timing = [b.timing for b in blocks]
    proof = Proof(
        floor=floor,
        array_floor_us=floor.array_us if floor else Certificate.array_floor(plan),
        objective="sum_loop_midpoint_ps",
        domain="generated",
        choice=choice,
        feasible=best.feasible,
        lower_us=floor.us if floor else best.cost / 1e6,
        upper_us=best.cost / 1e6,
        us=sum(stages.values()),
        fast_us=sum(t.fast_us for t in timing),
        slow_us=sum(t.slow_us for t in timing),
        peak_dm=max(t.peak_dm for t in timing),
        vrf_per_slice=max(t.vrf_per_slice for t in timing),
        peak_ppn=max(t.peak_ppn for t in timing),
        events=sum(t.events for t in timing),
        bottleneck=max(timing, key=lambda t: t.us).bottleneck,
        stages=stages,
        breakdown={b.loop.id: Stage(lower_us=b.bound / 1e6, upper_us=b.timing.us) for b in blocks}
        if floor
        else {s: Stage(lower_us=best.minima[s], upper_us=v) for s, v in stages.items()},
        pruned=(),
    )
    return Certificate(plan=plan, proof=proof)
