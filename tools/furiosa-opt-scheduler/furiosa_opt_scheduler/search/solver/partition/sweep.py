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
from ...program import Assignment, AxisRange, Choice, Envelope, Program, Target, law
from ...program.assignment import dm_feasible, dm_usage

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
    floor_schedule: ScheduleIr | None = None
    cache: dict[tuple[int, int, bool], Program] = field(default_factory=dict, compare=False)

    def build_at(self, candidate: ScheduleIr, point: int, use_tile_env: bool = True) -> Program:
        """Builds and caches `Program` at integer `point` along `axis_idx`."""
        key = (id(candidate), point, use_tile_env)
        if key not in self.cache:
            fl = self.floor_schedule or (
                None if candidate is self.base_schedule else self.base_schedule
            )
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
    ctx: SweepContext, lower: tuple[ScheduleIr, Program, Assignment],
    upper: tuple[ScheduleIr, Program, Assignment], has_fission: bool, tolerance: float,
) -> AxisEvaluation:  # fmt: skip
    """Evaluates capacity transitions and minimax breakpoint regret along `ctx.axis_idx`."""
    entry = ctx.envelope.axes[ctx.axis_idx]
    lo, hi = entry.span.start, entry.span.stop - 1
    lower_schedule, lower_program, lower_assign = lower
    upper_schedule, upper_program, upper_assign = upper
    lower_sig, upper_sig = (
        choice_sig(lower_program, lower_assign),
        choice_sig(upper_program, upper_assign),
    )
    lower_mems = tuple(pt.memory for pt in lower_sig)
    upper_mems = tuple(pt.memory for pt in upper_sig)
    is_cap = (
        lower_mems != upper_mems and MemorySpace.DM in lower_mems
        and dm_feasible(lower_program, lower_mems)
        and not dm_feasible(ctx.build_at(lower_schedule, hi, False), lower_mems)
    )  # fmt: skip

    def dm_threshold() -> int | None:
        return find_threshold(
            lo, hi,
            feasible=lambda x: dm_feasible(ctx.build_at(lower_schedule, x, False), lower_mems),
            usage=lambda x: dm_usage(ctx.build_at(lower_schedule, x, False), lower_mems),
        )  # fmt: skip

    cap_th, tiles = dm_threshold() if is_cap else None, collect_tiles(lower_program, upper_program)
    narrow = ctx.target.machine.chip.cluster.pe.tu.te.narrow_rows
    tile_cuts = tuple(x for t in tiles for x in (t, t + 1) if lo <= x <= hi)
    extra = (
        *((cap_th, cap_th + 1) if cap_th is not None else ()),
        *((narrow, narrow + 1) if lo <= narrow < hi and any(t > narrow for t in tiles) else ()),
        *tile_cuts,
    )
    same = lower_schedule == upper_schedule and lower_sig == upper_sig
    raw_pts = (lo, hi) if same else collect_breakpoints(lo, hi, tiles, extra=extra)
    must = {lo, hi, *(x for x in extra if lo <= x <= hi)}
    pts = (
        tuple(
            x for x in raw_pts
            if x in must or any(
                (k := v // t) > 0 and (k & (k - 1)) == 0
                for t in tiles for v in (x, x - 1) if v > 0 and v % t == 0
            )
        )
        if len(raw_pts) > 12 else raw_pts
    )  # fmt: skip
    cover = breakpoint_cover(
        (lo, hi),
        lambda x: eval_point(ctx, lower_schedule, lower_sig, x, check_dm=is_cap),
        lambda x: eval_point(ctx, upper_schedule, upper_sig, x, check_dm=False),
        breakpoints=pts, tolerance=tolerance,
    )  # fmt: skip

    def max_r(cs: tuple[float, ...], bs: tuple[float, ...]) -> float:
        ratios = (
            math.inf if math.isinf(c) else (c / b if b > 0.0 else 1.0)
            for c, b in zip(cs, bs, strict=True)
        )
        return max(ratios, default=1.0)

    regret = (
        math.inf if is_cap else min(
            max_r(cover.lower_costs, cover.best_costs), max_r(cover.upper_costs, cover.best_costs)
        )
    )  # fmt: skip
    return AxisEvaluation(
        ctx, entry.axis, (lo, hi), cover, is_cap, has_fission, regret,
        (lower_schedule, lower_sig), (upper_schedule, upper_sig),
    )  # fmt: skip


def eval_point(
    ctx: SweepContext, candidate: ScheduleIr, sig: tuple[ChoicePoint, ...],
    point: int, *, check_dm: bool,
) -> float:  # fmt: skip
    """Evaluates candidate cost at integer `point`, returning `inf` if DM-infeasible."""
    prog = ctx.build_at(candidate, point)
    if check_dm and not dm_feasible(prog, tuple(pt.memory for pt in sig)):
        return math.inf
    n_sh = max(1, len(prog.parameters.shapes))
    by_s: list[dict[int, dict[int, float]]] = [{} for _ in range(n_sh)]
    for e in prog.laws:
        if isinstance(e, law.Duration):
            by_s[e.shape][e.operation] = {c: iv.upper.microseconds for c, iv in e.table}
    worst = 0.0
    for s in range(n_sh):
        dt, tdma_c, comp_c = by_s[s], 0.0, 0.0
        for i in range(min(len(prog.parameters.operations), len(sig))):
            if (m := match_choice(prog.parameters.choices[i], sig[i])) is None:
                return math.inf
            c = dt.get(i, {}).get(int(m.id), 0.0)
            if m.fixed_engine is not None:
                tdma_c += c
            else:
                comp_c += c
        worst = max(worst, tdma_c, comp_c)
    return worst


def match_choice(choices: tuple[Choice, ...], pt: ChoicePoint) -> Choice | None:
    """Matches a `ChoicePoint` signature to the closest compatible `Choice` in `choices`."""
    if (exact := next((c for c in choices if ChoicePoint.from_choice(c) == pt), None)) is not None:
        return exact
    k4, k3 = (pt.tile, pt.hoisted, pt.group_rows, pt.bus), (pt.tile, pt.hoisted, pt.group_rows)
    hit = next((c for c in choices if (c.tile, c.hoisted, c.group_rows, c.bus) == k4), None)
    if (
        hit := hit or next((c for c in choices if (c.tile, c.hoisted, c.group_rows) == k3), None)
    ) is not None:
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
