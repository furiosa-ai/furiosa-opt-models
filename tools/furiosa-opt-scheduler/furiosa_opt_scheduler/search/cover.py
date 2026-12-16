"""Envelope partition and multi-axis runtime `Branch` cover verification."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from itertools import product

from ..ir.schedule import Branch, CountLe, ScheduleIr, Step
from .certificate import RegimeProof
from .program import AxisRange, Envelope
from .proof import Violation, Violations, check_realization

__all__ = [
    "Violation", "Violations", "check_realization", "regime_bodies", "regime_narrowed",
    "verify_cover",
]  # fmt: skip


def regime_bodies(steps: tuple[Step, ...]) -> tuple[tuple[Step, ...], ...]:
    """Extracts leaf regime bodies from `steps` in left-to-right `Branch` order."""
    if len(steps) == 1 and isinstance(steps[0], Branch):
        return (*regime_bodies(steps[0].then_body), *regime_bodies(steps[0].else_body))
    return (steps,)


def regime_narrowed(
    steps: tuple[Step, ...], cur: Mapping[str, str | None] | None = None
) -> tuple[dict[str, str | None], ...]:
    """Returns per-leaf `{axis: count}` branch-narrowing maps matching `regime_bodies` order."""
    base = dict(cur) if cur is not None else {}
    if len(steps) == 1 and isinstance(steps[0], Branch):
        gd = steps[0].effective_guard
        nxt = {**base, gd.axis: gd.count} if isinstance(gd, CountLe) else base
        return (
            *regime_narrowed(steps[0].then_body, nxt),
            *regime_narrowed(steps[0].else_body, nxt),
        )
    return (base,)


def verify_cover(
    emitted: ScheduleIr,
    envelope: Envelope,
    regimes: tuple[RegimeProof, ...],
    extra_points: Mapping[str, Sequence[int]] | None = None,
    source: ScheduleIr | None = None,
) -> Violation | None:
    """Verifies partition legality plus exact corner/breakpoint dispatch across all axes."""
    if not regimes:
        return Violation("certificate has no regimes", "certificate.regimes")
    parent = envelope.axes
    envelopes = tuple(regime.envelope for regime in regimes)
    volume = 0
    for env in envelopes:
        if len(env.axes) != len(parent):
            return Violation("regime axis count mismatch", "certificate.regimes")
        for par, reg in zip(parent, env.axes, strict=True):
            valid = reg.axis == par.axis and reg.span.step == 1 and len(reg.span) > 0
            if not valid or reg.span.start < par.span.start or reg.span.stop > par.span.stop:
                return Violation(f"regime range invalid on {par.axis}", f"regime.{par.axis}")
        volume += math.prod(len(entry.span) for entry in env.axes)
    for idx, left_env in enumerate(envelopes):
        for right_env in envelopes[idx + 1 :]:
            if not any(
                left_axis.span.stop <= right_axis.span.start
                or right_axis.span.stop <= left_axis.span.start
                for left_axis, right_axis in zip(left_env.axes, right_env.axes, strict=True)
            ):
                return Violation("overlapping regime envelopes", "certificate.regimes")
    if volume != math.prod(len(entry.span) for entry in parent):
        return Violation("regimes do not cover full envelope", "certificate.regimes")

    count_axes: dict[str, set[str]] = {}
    axis_counts: dict[str, set[str]] = {}
    for axis, name, _ in emitted.counts:
        count_axes.setdefault(name, set()).add(axis)
        axis_counts.setdefault(axis, set()).add(name)

    src_counts: dict[tuple[str, int], set[str]] = {}

    def scan_source(steps: tuple[Step, ...]) -> None:
        if len(steps) != 1 or not isinstance(steps[0], Branch):
            return
        g = steps[0].effective_guard
        if isinstance(g, CountLe) and g.tile is None and g.trip_offset == 0 and g.count is not None:
            src_counts.setdefault((g.axis, g.threshold), set()).add(g.count)
        scan_source(steps[0].then_body)
        scan_source(steps[0].else_body)

    if source is not None:
        scan_source(source.body)

    def guard_err(branch: Branch) -> Violation | None:
        guard = branch.effective_guard
        if not isinstance(guard, CountLe) or guard.tile is not None or guard.trip_offset != 0:
            return Violation(f"unsupported regime branch guard {guard!r}", f"branch.{branch.axis}")
        if guard.count is None and len(axis_counts.get(guard.axis, ())) > 1:
            msg = f"ambiguous regime branch on multi-count axis {guard.axis!r} without count"
            return Violation(msg, f"branch.{guard.axis}")
        if guard.count is not None and count_axes.get(guard.count) != {guard.axis}:
            msg = f"branch count {guard.count!r} not uniquely bound to axis {guard.axis!r}"
            return Violation(msg, f"branch.{guard.axis}")
        expected = src_counts.get((guard.axis, guard.threshold))
        if expected is not None and guard.count not in expected:
            msg = f"branch count {guard.count!r} mismatches source {sorted(expected)}"
            return Violation(msg, f"branch.{guard.axis}")
        return None

    def branch_envelopes(steps: tuple[Step, ...], env: Envelope) -> list[Envelope] | Violation:
        if len(steps) != 1 or not isinstance(steps[0], Branch):
            return [env]
        branch, axes = steps[0], env.axes
        if (err := guard_err(branch)) is not None:
            return err
        guard = branch.effective_guard
        assert isinstance(guard, CountLe)
        for idx, entry in enumerate(axes):
            if entry.axis != guard.axis:
                continue
            span = entry.span
            if not (span.start <= guard.threshold < span.stop - 1):
                return Violation("branch threshold outside envelope", f"branch.{guard.axis}")
            lower = Envelope(
                (
                    *axes[:idx],
                    AxisRange(entry.axis, range(span.start, guard.threshold + 1)),
                    *axes[idx + 1 :],
                )
            )
            upper = Envelope(
                (
                    *axes[:idx],
                    AxisRange(entry.axis, range(guard.threshold + 1, span.stop)),
                    *axes[idx + 1 :],
                )
            )
            left = branch_envelopes(branch.then_body, lower)
            if isinstance(left, Violation):
                return left
            right = branch_envelopes(branch.else_body, upper)
            return right if isinstance(right, Violation) else left + right
        return Violation(f"branch axis {guard.axis} missing from envelope", f"branch.{guard.axis}")

    branch_envs = branch_envelopes(emitted.body, envelope)
    if isinstance(branch_envs, Violation):
        return branch_envs
    if tuple(branch_envs) != envelopes:
        return Violation("schedule branches mismatch certificate regimes", "certificate.regimes")
    if not envelope.axes:
        return None

    extra = extra_points or {}
    per_axis: list[tuple[int, ...]] = []
    for idx, par in enumerate(envelope.axes):
        lower_bound, upper_bound = par.span.start, par.span.stop - 1
        points = {lower_bound, upper_bound}
        for regime in regimes:
            span = regime.envelope.axes[idx].span
            points.update(
                val
                for val in (span.start - 1, span.start, span.stop - 1, span.stop)
                if lower_bound <= val <= upper_bound
            )
        points.update(val for val in extra.get(par.axis, ()) if lower_bound <= val <= upper_bound)
        per_axis.append(tuple(sorted(points)))

    def count_leaves(steps: tuple[Step, ...]) -> int:
        if len(steps) != 1 or not isinstance(steps[0], Branch):
            return 1
        return count_leaves(steps[0].then_body) + count_leaves(steps[0].else_body)

    def dispatch_leaf(steps: tuple[Step, ...], point: Mapping[str, int]) -> int | Violation:
        if len(steps) != 1 or not isinstance(steps[0], Branch):
            return 0
        branch = steps[0]
        if (err := guard_err(branch)) is not None:
            return err
        guard = branch.effective_guard
        assert isinstance(guard, CountLe)
        if guard.axis not in point:
            return Violation(f"branch axis {guard.axis} missing from point", f"branch.{guard.axis}")
        if guard.holds(point[guard.axis]):
            return dispatch_leaf(branch.then_body, point)
        offset = count_leaves(branch.then_body)
        right = dispatch_leaf(branch.else_body, point)
        return right if isinstance(right, Violation) else offset + right

    names = tuple(entry.axis for entry in envelope.axes)
    for combo in product(*per_axis):
        point = dict(zip(names, combo, strict=True))
        hits = [
            idx
            for idx, regime in enumerate(regimes)
            if all(point[entry.axis] in entry.span for entry in regime.envelope.axes)
        ]
        if len(hits) != 1:
            return Violation(f"point {point} matched {len(hits)} regimes", "certificate.regimes")
        leaf = dispatch_leaf(emitted.body, point)
        if isinstance(leaf, Violation):
            return leaf
        if leaf != hits[0]:
            msg = f"branch dispatch {leaf} != regime {hits[0]} at {point}"
            return Violation(msg, "certificate.regimes")
    return None
