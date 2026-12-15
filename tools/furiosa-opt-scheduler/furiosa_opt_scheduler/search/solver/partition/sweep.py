"""1D breakpoint evaluation, DM feasibility lookup, and choice-signature costing for `partition`."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import NamedTuple

from ....ir.schedule import ScheduleIr
from ....ir.visa import VisaIr
from ....ir.work import ComputeUnit, MemorySpace
from ....machine import MemoryContention
from ....optimization import RegimeSplit, breakpoint_cover, collect_breakpoints, find_threshold
from ... import program as pg
from ...program import Assignment, AxisRange, Choice, Envelope, Program, ResourceId, Target, law

__all__ = [
    "AxisEvaluation", "ChoicePoint", "SweepContext", "choice_sig", "collect_tiles",
    "dm_feasible", "dm_usage", "eval_point", "evaluate_axis", "match_choice", "slice_envelope",
]  # fmt: skip


class ChoicePoint(NamedTuple):
    """Per-operation discrete choice signature evaluated across 1D breakpoints."""

    unit: ComputeUnit
    memory: MemorySpace
    tile: int
    hoisted: bool
    shift_max: int = 0
    group_rows: int = 0
    bus: MemoryContention = MemoryContention.UNCONTENDED
    layout_key: tuple[str, str] = ("", "")

    @classmethod
    def from_choice(cls, c: Choice) -> ChoicePoint:
        lk = c.mapping.key() if c.mapping is not None else ("", "")
        return cls(c.unit, c.memory, c.tile, c.hoisted, c.shift_max, c.group_rows, c.bus, lk)


@dataclass(frozen=True, slots=True)
class SweepContext:
    """Fixed problem inputs shared while sweeping 1D breakpoints on `axis_idx`."""

    base_schedule: ScheduleIr
    visa: VisaIr
    envelope: Envelope
    target: Target
    axis_idx: int
    tolerance: float = 0.03
    cache: dict[tuple[int, int, bool], Program] = field(default_factory=dict, compare=False)

    def build_at(self, candidate: ScheduleIr, point: int, use_tile_env: bool = True) -> Program:
        """Builds and caches `Program` at integer `point` along `axis_idx`."""
        key = (id(candidate), point, use_tile_env)
        if key not in self.cache:
            fl = None if candidate is self.base_schedule else self.base_schedule
            opts = pg.BuildOptions(fl, tile_envelope=self.envelope if use_tile_env else None)
            env_pt = slice_envelope(self.envelope, self.axis_idx, point)
            self.cache[key] = pg.build(candidate, self.visa, env_pt, self.target, opts)
        return self.cache[key]


@dataclass(frozen=True, slots=True)
class AxisEvaluation:
    """1D hardware capacity and crossover evaluation for one candidate split axis."""

    ctx: SweepContext
    axis: str
    bounds: tuple[int, int]
    cover: RegimeSplit
    is_cap: bool
    has_fission: bool
    regret: float
    lower_candidate: tuple[ScheduleIr, tuple[ChoicePoint, ...]]
    upper_candidate: tuple[ScheduleIr, tuple[ChoicePoint, ...]]

    @property
    def needs_split(self) -> bool:
        return self.is_cap or not self.cover.single_covers


def evaluate_axis(
    ctx: SweepContext,
    lower: tuple[ScheduleIr, Program, Assignment],
    upper: tuple[ScheduleIr, Program, Assignment],
    has_fission: bool,
    tolerance: float,
) -> AxisEvaluation:
    """Evaluates capacity transitions and minimax breakpoint regret along `ctx.axis_idx`."""
    entry = ctx.envelope.axes[ctx.axis_idx]
    lo, hi = entry.span.start, entry.span.stop - 1
    lower_schedule, lower_program, lower_assign = lower
    upper_schedule, upper_program, upper_assign = upper
    lower_sig = choice_sig(lower_program, lower_assign)
    upper_sig = choice_sig(upper_program, upper_assign)
    lower_mems = tuple(pt.memory for pt in lower_sig)
    upper_mems = tuple(pt.memory for pt in upper_sig)
    is_cap = (
        lower_mems != upper_mems
        and MemorySpace.DM in lower_mems
        and dm_feasible(lower_program, lower_mems)
    )

    def dm_threshold() -> int | None:
        return find_threshold(
            lo, hi,
            feasible=lambda x: dm_feasible(ctx.build_at(lower_schedule, x, False), lower_mems),
            usage=lambda x: dm_usage(ctx.build_at(lower_schedule, x, False), lower_mems),
        )  # fmt: skip

    cap_th = dm_threshold() if is_cap else None
    tiles = collect_tiles(lower_program, upper_program)
    narrow = ctx.target.machine.chip.cluster.pe.tu.te.narrow_rows
    extra = (
        *((cap_th, cap_th + 1) if cap_th is not None else ()),
        *((narrow, narrow + 1) if lo <= narrow < hi and any(t > narrow for t in tiles) else ()),
    )
    same = lower_schedule == upper_schedule and lower_sig == upper_sig
    raw_pts = (lo, hi) if same else collect_breakpoints(lo, hi, tiles, extra=extra)
    must = {lo, hi, *(x for x in extra if lo <= x <= hi)}
    if len(raw_pts) > 12:
        pts = tuple(
            x for x in raw_pts
            if x in must or any(
                (k := v // t) > 0 and (k & (k - 1)) == 0
                for t in tiles for v in (x, x - 1) if v > 0 and v % t == 0
            )
        )  # fmt: skip
    else:
        pts = raw_pts
    cover = breakpoint_cover(
        (lo, hi),
        lambda x: eval_point(ctx, lower_schedule, lower_sig, x, check_dm=is_cap),
        lambda x: eval_point(ctx, upper_schedule, upper_sig, x, check_dm=False),
        breakpoints=pts, tolerance=tolerance,
    )  # fmt: skip

    def max_cost_regret(costs: tuple[float, ...], best: tuple[float, ...]) -> float:
        return max(
            (
                math.inf if math.isinf(c) else (c / b if b > 0.0 else 1.0)
                for c, b in zip(costs, best, strict=True)
            ),
            default=1.0,
        )

    regret = (
        math.inf if is_cap
        else min(
            max_cost_regret(cover.lower_costs, cover.best_costs),
            max_cost_regret(cover.upper_costs, cover.best_costs),
        )
    )  # fmt: skip
    return AxisEvaluation(
        ctx, entry.axis, (lo, hi), cover, is_cap, has_fission, regret,
        (lower_schedule, lower_sig), (upper_schedule, upper_sig),
    )  # fmt: skip


def dm_usage(prog: Program, mems: tuple[MemorySpace, ...]) -> tuple[int, int]:
    """Returns `(worst_dm, limit)` for static non-hoisted DM checks."""
    chs, worst_use, lim = prog.parameters.choices, 0, 1
    for entry in prog.laws:
        if isinstance(entry, law.Capacity) and entry.resource == ResourceId.DM:
            lim, by_op = entry.limit, dict[int, int]()
            for d in entry.demands:
                if (
                    (o := d.owner) is not None and o < len(mems) and mems[o] is MemorySpace.DM
                    and d.choice is not None and chs[o][d.choice].memory is MemorySpace.DM
                    and not chs[o][d.choice].hoisted
                ):  # fmt: skip
                    by_op[o] = max(by_op.get(o, 0), d.amount)
            worst_use = max(worst_use, sum(by_op.values()))
    return worst_use, lim


def dm_feasible(prog: Program, mems: tuple[MemorySpace, ...]) -> bool:
    """Returns `True` iff non-hoisted DM demands fit within the DM limit."""
    used, lim = dm_usage(prog, mems)
    return used <= lim


def eval_point(
    ctx: SweepContext, candidate: ScheduleIr, sig: tuple[ChoicePoint, ...],
    point: int, *, check_dm: bool,
) -> float:  # fmt: skip
    """Evaluates candidate cost at integer `point`, returning `inf` if DM-infeasible."""
    prog = ctx.build_at(candidate, point)
    if check_dm and not dm_feasible(prog, tuple(pt.memory for pt in sig)):
        return math.inf
    n_shapes = max(1, len(prog.parameters.shapes))
    by_shape: list[dict[int, dict[int, float]]] = [{} for _ in range(n_shapes)]
    for entry in prog.laws:
        if isinstance(entry, law.Duration):
            by_shape[entry.shape][entry.operation] = {
                c: iv.upper.microseconds for c, iv in entry.table
            }
    worst = 0.0
    for s in range(n_shapes):
        dur_t, tdma_cost, compute_cost = by_shape[s], 0.0, 0.0
        for i, op in enumerate(prog.parameters.operations):
            if i >= len(sig):
                continue
            if (matched := match_choice(prog.parameters.choices[i], sig[i])) is None:
                return math.inf
            cost = dur_t.get(i, {}).get(int(matched.id), 0.0)
            if len(op.legal_units) == 1:
                tdma_cost += cost
            else:
                compute_cost += cost
        worst = max(worst, tdma_cost, compute_cost)
    return worst


def match_choice(choices: tuple[Choice, ...], pt: ChoicePoint) -> Choice | None:
    """Matches a `ChoicePoint` signature to the closest compatible `Choice` in `choices`."""
    if (exact := next((c for c in choices if ChoicePoint.from_choice(c) == pt), None)) is not None:
        return exact
    k4, k3 = (pt.tile, pt.hoisted, pt.group_rows, pt.bus), (pt.tile, pt.hoisted, pt.group_rows)
    hit = next((c for c in choices if (c.tile, c.hoisted, c.group_rows, c.bus) == k4), None)
    hit = hit or next((c for c in choices if (c.tile, c.hoisted, c.group_rows) == k3), None)
    if hit is not None:
        return hit
    hg = (pt.hoisted, pt.group_rows)
    return max(
        (c for c in choices if (c.hoisted, c.group_rows) == hg and c.tile <= pt.tile),
        key=lambda c: c.tile, default=None,
    )  # fmt: skip


def collect_tiles(lower_program: Program, upper_program: Program) -> tuple[int, ...]:
    """Collects sorted nontrivial tile widths across endpoint programs."""
    doms = (*lower_program.variables.tile_domains, *upper_program.variables.tile_domains)
    return tuple(sorted({t for _, dom in doms for t in dom if t > 1}))


def choice_sig(program: Program, assignment: Assignment) -> tuple[ChoicePoint, ...]:
    """Extracts the per-operation `ChoicePoint` signature from a solved `Assignment`."""
    chs = program.parameters.choices
    return tuple(
        ChoicePoint.from_choice(chs[c.operation][int(c.choice)]) for c in assignment.operations
    )


def slice_envelope(env: Envelope, idx: int, rng: int | range) -> Envelope:
    """Replaces axis `idx` of `env` with a point or sub-range."""
    axes = list(env.axes)
    axes[idx] = AxisRange(axes[idx].axis, range(rng, rng + 1) if isinstance(rng, int) else rng)
    return Envelope(tuple(axes))
