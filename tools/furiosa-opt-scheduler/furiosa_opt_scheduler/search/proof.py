"""Forward proof-carrying realization equivalence and `Violation` monoid."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from ..ir import schedule as sc
from ..ir.schedule import rewrite as rw
from ..result import Err
from . import program as pg
from .solver.synthesize import apply_assignment

__all__ = ["Violation", "Violations", "check_counts", "check_realization"]


@dataclass(frozen=True, slots=True)
class Violation:
    """Single counterexample identifying why a certificate failed certification."""

    reason: str
    site: str


@dataclass(frozen=True, slots=True)
class Violations:
    """`Monoid` accumulating independent proof-check violations."""

    items: tuple[Violation, ...] = ()

    @property
    def messages(self) -> tuple[str, ...]:
        return tuple(f"{violation.site}: {violation.reason}" for violation in self.items)

    def combine(self, other: Violations) -> Violations:
        return Violations(self.items + other.items)

    @staticmethod
    def one(reason: str, site: str) -> Violations:
        return Violations((Violation(reason, site),))


def check_counts(
    schedule: sc.ScheduleIr,
    base: sc.ScheduleIr | None = None,
    splits: Sequence[pg.AxisSplit] = (),
) -> Violations:
    """Verifies unique count declarations and `Each`/`CountLe` count matches."""
    viols: list[Violation] = []
    seen_names, seen_pairs = set[str](), set[tuple[str, str]]()
    for decl in schedule.counts:
        if decl.name in seen_names or (decl.axis, decl.name) in seen_pairs:
            msg = f"duplicate count {decl.name!r} on axis {decl.axis!r}"
            viols.append(Violation(msg, f"scope.count.{decl.axis}"))
        seen_names.add(decl.name)
        seen_pairs.add((decl.axis, decl.name))
    declared = frozenset(seen_pairs)

    def walk(steps: tuple[sc.Step, ...]) -> None:
        for step in steps:
            if isinstance(step, sc.Each):
                if (step.axis, step.count) not in declared:
                    msg = f"undeclared loop count {step.count!r} on axis {step.axis!r}"
                    viols.append(Violation(msg, f"scope.count.{step.axis}"))
                walk(step.body)
            elif isinstance(step, sc.Branch):
                gd = step.effective_guard
                if (
                    isinstance(gd, sc.CountLe)
                    and gd.count is not None
                    and (gd.axis, gd.count) not in declared
                ):
                    msg = f"undeclared branch count {gd.count!r} on axis {gd.axis!r}"
                    viols.append(Violation(msg, f"scope.count.{gd.axis}"))
                walk(step.then_body)
                walk(step.else_body)

    walk(schedule.body)
    if base is not None:
        sym_ext: dict[str, int] = {}
        for t in base.tensors:
            for sym, sz in t.axis_sizes().items():
                sym_ext[sym] = max(sym_ext.get(sym, 0), sz)
        allowed = set(base.counts) | {
            sc.CountDecl(sp.axis, sp.count, sym_ext.get(sp.axis)) for sp in splits
        }
        got_counts = set(schedule.counts)
        for decl in base.counts:
            if decl not in got_counts:
                msg = f"missing source count {decl.name!r} on axis {decl.axis!r}"
                viols.append(Violation(msg, f"scope.count.{decl.axis}"))
        for decl in schedule.counts:
            if decl not in allowed:
                msg = f"unapproved count {decl.name!r} on axis {decl.axis!r}"
                viols.append(Violation(msg, f"scope.count.{decl.axis}"))
    return Violations(tuple(viols))


def check_realization(
    prog: pg.Program,
    assign: pg.Assignment,
    emitted: sc.ScheduleIr,
    source: sc.ScheduleIr | None = None,
    derivation: Sequence[rw.Rewrite] = (),
) -> Violations:
    """Proves `emitted` matches forward lowering of `(source, prog, assign)` and `derivation`."""
    src = source if source is not None else emitted
    if derivation:
        replayed = rw.replay(src, derivation, prog.parameters.machine)
        if isinstance(replayed, Err):
            return Violations.one(replayed.error.reason, f"derivation.{replayed.error.rule}")
        if replayed.value.body != emitted.body:
            return Violations.one(
                "emitted schedule diverges from forward derivation replay", "realization.derivation"
            )
    expected = apply_assignment(src, prog, assign)
    viols: list[Violation] = []
    if emitted.family != src.family or emitted.chips != src.chips:
        viols.append(Violation("schedule header (family/chips) mutated", "realization.header"))
    got_tensors = {t.name: t for t in emitted.tensors}
    exp_tensors = {t.name: t for t in expected.tensors}
    alias_map: dict[str, str] = {}

    def normalize(steps: tuple[sc.Step, ...]) -> tuple[sc.Step, ...]:
        out: list[sc.Step] = []
        for s in steps:
            if (
                isinstance(s, sc.Run)
                and s.synthesized_dst
                and s.dst_tensor
                and s.dst_tensor != s.output
                and s.dst_tensor in got_tensors
                and s.output in exp_tensors
            ):
                alias_map[s.output] = s.dst_tensor
                out.append(s.model_copy(update={"dst_tensor": None}))
                continue
            if isinstance(s, sc.Each):
                out.append(s.model_copy(update={"body": normalize(s.body)}))
            elif isinstance(s, sc.Branch):
                out.append(
                    s.model_copy(
                        update={
                            "then_body": normalize(s.then_body),
                            "else_body": normalize(s.else_body),
                        }
                    )
                )
            else:
                out.append(s)
        return tuple(out)

    if normalize(emitted.body) != expected.body:
        viols.append(
            Violation(
                "emitted schedule body diverges from forward realization of assignment",
                "realization.body",
            )
        )
    synth_outs: set[str] = set()

    def collect_synth(steps: tuple[sc.Step, ...]) -> None:
        for s in steps:
            if isinstance(s, sc.Run) and s.synthesized_dst:
                synth_outs.add(s.dst_tensor or s.output)
            elif isinstance(s, sc.Each):
                collect_synth(s.body)
            elif isinstance(s, sc.Branch):
                collect_synth((*s.then_body, *s.else_body))

    collect_synth(expected.body)
    for name in synth_outs:
        if (exp_t := exp_tensors.get(name)) is None:
            continue
        got_t = got_tensors.get(alias_map.get(name, name))
        if got_t is not None and got_t.name != name:
            got_t = got_t.model_copy(update={"name": name})
        if got_t != exp_t:
            viols.append(
                Violation(
                    f"tensor {name!r} diverges from forward realization",
                    f"realization.tensor.{name}",
                )
            )
    return Violations(tuple(viols))
