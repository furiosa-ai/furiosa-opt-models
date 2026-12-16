"""Composed topology expansion (`interchange`, `fission`, `split`, depth-2) and canonicalization."""

from __future__ import annotations

from dataclasses import dataclass

from ...ir import mapping
from ...ir.schedule import Each, Run, ScheduleIr, Step
from ...ir.visa import VisaIr
from ...space import Space
from ..program import AxisSplit, AxisSwap, Envelope, Target, fission, spacetime
from . import ops
from .proof import Proof

__all__ = ["Topology", "canonical", "expand"]


@dataclass(frozen=True, slots=True)
class Topology:
    """One structural loop topology candidate carrying replay witnesses and co-live keys."""

    schedule: ScheduleIr
    interchange: tuple[AxisSwap, ...] = ()
    fission: tuple[str, ...] = ()
    splits: tuple[AxisSplit, ...] = ()
    keys: frozenset[str] = frozenset()

    def live(self) -> frozenset[str]:
        """Returns mandatory co-live keys used by `ops.reject` nogood pruning."""
        return self.keys


def canonical(cand: Topology) -> tuple[tuple[str, str, str], ...]:
    """Computes a canonical `SequenceMapping` symmetry-breaking key for `cand`."""
    runs: list[Run] = []

    def walk(steps: tuple[Step, ...]) -> None:
        _, fallbacks = spacetime.canonical_slot_pairs(steps, cand.schedule.counts)
        for idx, step in enumerate(steps):
            if idx in fallbacks:
                continue
            if isinstance(step, Run):
                runs.append(step)
            elif isinstance(step, Each):
                walk(step.body)
            else:
                walk(step.then_body)
                walk(step.else_body)

    walk(cand.schedule.body)
    lifted = spacetime.from_schedule(cand.schedule)
    return tuple(
        (run.named, run.bind, mapping.render(item.sequence))
        for run, item in zip(runs, lifted, strict=True)
    )


def expand(
    seed: Topology, visa: VisaIr, envelope: Envelope, target: Target
) -> Space[Topology, Proof]:
    """Expands depth-1 (`interchange`, `fission`, `split`) and legal depth-2 compositions."""
    base = seed.schedule
    machine, compiler = target.machine, target.compiler
    cands: list[Topology] = [
        Topology(sc, interchange=swaps) for sc, swaps in spacetime.interchange_plans(base)
    ]
    fiss = fission.fission_plans(base, visa, envelope, machine, compiler)
    for f_sched, f_cuts in fiss:
        cands.append(Topology(f_sched, fission=f_cuts))
    splits = spacetime.split_plans(base, envelope, machine)
    for s_sched, sp in splits:
        cands.append(Topology(s_sched, splits=sp))
    for s_sched, sp in splits[:2]:
        for si_sched, swaps in spacetime.interchange_plans(s_sched, limit=3):
            if swaps:
                cands.append(Topology(si_sched, interchange=swaps, splits=sp))
        for sf_sched, cuts in fission.fission_plans(s_sched, visa, envelope, machine, compiler):
            if cuts:
                cands.append(Topology(sf_sched, fission=cuts, splits=sp))
    for f_sched, cuts in fiss[:2]:
        for _, sp in spacetime.split_plans(f_sched, envelope, machine, limit=2):
            replayed = spacetime.apply_splits(base, sp)
            if replayed is not None:
                composed = fission.apply_fission(replayed, cuts)
                if composed is not None:
                    cands.append(Topology(composed, fission=cuts, splits=sp))
    return ops.of(cands)
