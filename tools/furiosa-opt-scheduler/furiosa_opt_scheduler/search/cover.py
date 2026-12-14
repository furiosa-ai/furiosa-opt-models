"""Envelope partition and multi-axis runtime `Branch` cover verification."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import product

from ..ir.schedule import Branch, ScheduleIr, Step
from .program import AxisRange, Envelope
from .solver import RegimeProof

__all__ = ["Violation", "verify_cover"]


@dataclass(frozen=True, slots=True)
class Violation:
    """Single counterexample identifying why a certificate failed verification."""

    reason: str
    site: str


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
