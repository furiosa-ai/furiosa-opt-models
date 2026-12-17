"""Composed topology expansion (`interchange`, `fission`, `split`, depth-2) and canonicalization."""

from __future__ import annotations

from dataclasses import dataclass

from ...ir import mapping
from ...ir.schedule import Each, Run, ScheduleIr, Step
from ...ir.schedule.rewrite import Fuse, SubTile
from ...ir.visa import VisaIr
from ...space import Space
from ..program import AxisSplit, AxisSwap, Envelope, Target, fission, spacetime
from ..program.spacetime import fuse as fuse_mod
from ..program.spacetime import split as split_mod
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
    fusions: tuple[Fuse, ...] = ()
    subtiles: tuple[SubTile, ...] = ()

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
    """Expands depth-1 (`interchange`, `fission`, `split`, `fuse`, `subtile`) and depth-2."""
    base = seed.schedule
    machine, compiler = target.machine, target.compiler
    layouts = {t.name: t for t in base.tensors}
    cands: list[Topology] = [
        Topology(sc, interchange=swaps) for sc, swaps in spacetime.interchange_plans(base)
    ]
    fiss = fission.fission_plans(base, visa, envelope, machine, compiler)
    for f_sched, f_cuts in fiss:
        cands.append(Topology(f_sched, fission=f_cuts))
    splits = spacetime.split_plans(base, envelope, machine)
    for s_sched, sp in splits:
        cands.append(Topology(s_sched, splits=sp))
    fuses = fuse_mod.fuse_plans(base, layouts, machine)
    for fu_sched, fu in fuses:
        cands.append(Topology(fu_sched, fusions=fu))
    for st_sched, st in split_mod.subtile_plans(base, visa, envelope, target):
        cands.append(Topology(st_sched, subtiles=st))
    for s_sched, sp in splits[:2]:
        for si_sched, swaps in spacetime.interchange_plans(s_sched, limit=3):
            if swaps:
                cands.append(Topology(si_sched, interchange=swaps, splits=sp))
        for sf_sched, cuts in fission.fission_plans(s_sched, visa, envelope, machine, compiler):
            if cuts:
                cands.append(Topology(sf_sched, fission=cuts, splits=sp))
        s_lay = {t.name: t for t in s_sched.tensors}
        for sfu_sched, fu in fuse_mod.fuse_plans(s_sched, s_lay, machine, limit=2):
            cands.append(Topology(sfu_sched, splits=sp, fusions=fu))
        for sst_sched, st in split_mod.subtile_plans(s_sched, visa, envelope, target, limit=2):
            cands.append(Topology(sst_sched, splits=sp, subtiles=st))
    for fu_sched, fu in fuses[:2]:
        fu_visa = fuse_mod.prune_visa(visa, base, fu_sched)
        for fst_sched, st in split_mod.subtile_plans(fu_sched, fu_visa, envelope, target, limit=2):
            cands.append(Topology(fst_sched, fusions=fu, subtiles=st))
    for f_sched, cuts in fiss[:2]:
        for _, sp in spacetime.split_plans(f_sched, envelope, machine, limit=2):
            replayed = spacetime.apply_splits(base, sp)
            if replayed is not None:
                composed = fission.apply_fission(replayed, cuts)
                if composed is not None:
                    cands.append(Topology(composed, fission=cuts, splits=sp))
    return ops.of(cands)
