"""Envelope partition and multi-axis runtime `Branch` cover verification."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import product

from ..ir.schedule import Branch, DirectMethod, Each, Run, ScheduleIr, Step, SwitchMethod
from .program import Assignment, AxisRange, Envelope, Program
from .solver import RegimeProof

__all__ = ["Violation", "Violations", "check_realization", "regime_bodies", "verify_cover"]


@dataclass(frozen=True, slots=True)
class Violation:
    """Single counterexample identifying why a certificate failed verification."""

    reason: str
    site: str


@dataclass(frozen=True, slots=True)
class Violations:
    """`Monoid` accumulating independent proof-check violations."""

    items: tuple[Violation, ...] = ()

    @property
    def messages(self) -> tuple[str, ...]:
        return tuple(f"{v.site}: {v.reason}" for v in self.items)

    def combine(self, other: Violations) -> Violations:
        return Violations(self.items + other.items)

    @staticmethod
    def one(reason: str, site: str) -> Violations:
        return Violations((Violation(reason, site),))


def regime_bodies(steps: tuple[Step, ...]) -> tuple[tuple[Step, ...], ...]:
    """Extracts leaf regime bodies from `steps` in left-to-right `Branch` order."""
    if len(steps) == 1 and isinstance(steps[0], Branch):
        return (*regime_bodies(steps[0].then_body), *regime_bodies(steps[0].else_body))
    return (steps,)


def check_realization(prog: Program, assign: Assignment, emitted: ScheduleIr) -> Violations:
    """Verifies `emitted` preserves `assign` ops, tiled `Each` widths, and compute units."""
    by_key: dict[tuple[str, str], list[Run]] = {}
    by_name: dict[str, list[Run]] = {}
    tiled_loops: list[tuple[str, int]] = []

    def base_name(name: str) -> str:
        for suf in ("_next", "_init", "_last"):
            if suf in name:
                name = name.split(suf, 1)[0]
        return name

    def walk(steps: tuple[Step, ...]) -> None:
        for step in steps:
            match step:
                case Run():
                    by_key.setdefault((step.named, base_name(step.output)), []).append(step)
                    by_name.setdefault(step.named, []).append(step)
                case Each():
                    if step.tile is not None:
                        tiled_loops.append((step.axis, step.tile))
                    walk(step.body)
                case Branch():
                    walk(step.then_body)
                    walk(step.else_body)

    walk(emitted.body)
    viols: list[Violation] = []
    for dec in assign.operations:
        op = prog.parameters.operations[dec.operation]
        out_name = prog.parameters.tensors[int(op.output)].name
        ch = prog.parameters.choices[dec.operation][int(dec.choice)]
        matched = by_key.get((op.named, out_name)) or by_name.get(op.named)
        if not matched:
            msg = f"operation {op.named!r} missing from emitted schedule"
            viols.append(Violation(msg, f"realization.op.{op.named}"))
            continue
        for run in matched:
            if isinstance(run.method, DirectMethod | SwitchMethod) and run.method.tu != ch.unit:
                msg = f"unit mismatch for {op.named!r}: {run.method.tu} != {ch.unit}"
                viols.append(Violation(msg, f"realization.unit.{op.named}"))
    has_inner_shift = any(
        dec.shift > 0 and prog.parameters.operations[dec.operation].inner_shift
        for dec in assign.operations
    )
    expected_tiles: dict[str, set[int]] = {}
    for ax, tile in assign.tiles:
        expected_tiles.setdefault(ax, set()).add(tile)
    for ax, tile in tiled_loops:
        allowed = expected_tiles.get(ax)
        if allowed is None:
            continue
        valid = allowed | {2} if has_inner_shift and allowed == {1} else allowed
        if tile not in valid:
            msg = f"tile mismatch on {ax}: {tile} not in {sorted(valid)}"
            viols.append(Violation(msg, f"realization.tile.{ax}"))
    return Violations(tuple(viols))


def verify_cover(
    out_sched: ScheduleIr,
    envelope: Envelope,
    regimes: tuple[RegimeProof, ...],
    extra_points: Mapping[str, Sequence[int]] | None = None,
) -> Violation | None:
    """Verifies partition legality plus exact corner/breakpoint dispatch across all axes."""
    if not regimes:
        return Violation("certificate has no regimes", "certificate.regimes")
    parent = envelope.axes
    envs = tuple(r.envelope for r in regimes)
    vol = 0
    for env in envs:
        if len(env.axes) != len(parent):
            return Violation("regime axis count mismatch", "certificate.regimes")
        for par, reg in zip(parent, env.axes, strict=True):
            valid = reg.axis == par.axis and reg.span.step == 1 and len(reg.span) > 0
            if not valid or reg.span.start < par.span.start or reg.span.stop > par.span.stop:
                return Violation(f"regime range invalid on {par.axis}", f"regime.{par.axis}")
        vol += math.prod(len(entry.span) for entry in env.axes)
    for i, a in enumerate(envs):
        for b in envs[i + 1 :]:
            if not any(
                ra.span.stop <= rb.span.start or rb.span.stop <= ra.span.start
                for ra, rb in zip(a.axes, b.axes, strict=True)
            ):
                return Violation("overlapping regime envelopes", "certificate.regimes")
    if vol != math.prod(len(entry.span) for entry in parent):
        return Violation("regimes do not cover full envelope", "certificate.regimes")

    def branch_envelopes(steps: tuple[Step, ...], env: Envelope) -> list[Envelope] | Violation:
        if len(steps) != 1 or not isinstance(steps[0], Branch):
            return [env]
        br = steps[0]
        axes = env.axes
        for idx, entry in enumerate(axes):
            if entry.axis != br.axis:
                continue
            rng = entry.span
            if not (rng.start <= br.threshold < rng.stop - 1):
                return Violation("branch threshold outside envelope", f"branch.{br.axis}")
            lo_r = range(rng.start, br.threshold + 1)
            hi_r = range(br.threshold + 1, rng.stop)
            lo = Envelope((*axes[:idx], AxisRange(entry.axis, lo_r), *axes[idx + 1 :]))
            hi = Envelope((*axes[:idx], AxisRange(entry.axis, hi_r), *axes[idx + 1 :]))
            left = branch_envelopes(br.then_body, lo)
            if isinstance(left, Violation):
                return left
            right = branch_envelopes(br.else_body, hi)
            return right if isinstance(right, Violation) else left + right
        return Violation(f"branch axis {br.axis} missing from envelope", f"branch.{br.axis}")

    br_envs = branch_envelopes(out_sched.body, envelope)
    if isinstance(br_envs, Violation):
        return br_envs
    if tuple(br_envs) != envs:
        return Violation("schedule branches mismatch certificate regimes", "certificate.regimes")
    if not envelope.axes:
        return None

    extra = extra_points or {}
    per_axis: list[tuple[int, ...]] = []
    for idx, par in enumerate(envelope.axes):
        lo, hi = par.span.start, par.span.stop - 1
        pts = {lo, hi}
        for reg in regimes:
            sp = reg.envelope.axes[idx].span
            for x in (sp.start - 1, sp.start, sp.stop - 1, sp.stop):
                if lo <= x <= hi:
                    pts.add(x)
        for x in extra.get(par.axis, ()):
            if lo <= x <= hi:
                pts.add(x)
        per_axis.append(tuple(sorted(pts)))

    def count_leaves(steps: tuple[Step, ...]) -> int:
        if len(steps) != 1 or not isinstance(steps[0], Branch):
            return 1
        br = steps[0]
        return count_leaves(br.then_body) + count_leaves(br.else_body)

    def dispatch_leaf(steps: tuple[Step, ...], point: Mapping[str, int]) -> int | Violation:
        if len(steps) != 1 or not isinstance(steps[0], Branch):
            return 0
        br = steps[0]
        if br.axis not in point:
            return Violation(f"branch axis {br.axis} missing from point", f"branch.{br.axis}")
        if point[br.axis] <= br.threshold:
            return dispatch_leaf(br.then_body, point)
        offset = count_leaves(br.then_body)
        right = dispatch_leaf(br.else_body, point)
        return right if isinstance(right, Violation) else offset + right

    names = tuple(entry.axis for entry in envelope.axes)
    for combo in product(*per_axis):
        point = dict(zip(names, combo, strict=True))
        hits = [
            idx
            for idx, reg in enumerate(regimes)
            if all(point[e.axis] in e.span for e in reg.envelope.axes)
        ]
        if len(hits) != 1:
            return Violation(f"point {point} matched {len(hits)} regimes", "certificate.regimes")
        leaf = dispatch_leaf(out_sched.body, point)
        if isinstance(leaf, Violation):
            return leaf
        if leaf != hits[0]:
            return Violation(
                f"branch dispatch {leaf} != regime {hits[0]} at {point}", "certificate.regimes"
            )
    return None
