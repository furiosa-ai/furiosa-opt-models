"""`SequenceMapping`-based realization equivalence checker and `Violation` diagnostics."""

from __future__ import annotations

from dataclasses import dataclass

from ..ir.schedule import Branch, DirectMethod, Each, Run, ScheduleIr, Step, SwitchMethod
from .program import Assignment, Program
from .program.spacetime import decode_loop, flatten_sequence, from_schedule

__all__ = ["Violation", "Violations", "check_realization"]

SYNTH_TAGS = frozenset({"next", "init", "last", "a", "b"})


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
        return tuple(f"{violation.site}: {violation.reason}" for violation in self.items)

    def combine(self, other: Violations) -> Violations:
        return Violations(self.items + other.items)

    @staticmethod
    def one(reason: str, site: str) -> Violations:
        return Violations((Violation(reason, site),))


def check_realization(program: Program, assignment: Assignment, emitted: ScheduleIr) -> Violations:
    """Verifies `emitted` via `SequenceMapping`: exact ops, units, bidirectional tiles, shifts."""
    runs: list[Run] = []
    emitted_tiles: set[tuple[str, int]] = set()
    has_loop = False

    def walk(steps: tuple[Step, ...]) -> None:
        nonlocal has_loop
        for step in steps:
            match step:
                case Run():
                    runs.append(step)
                case Each():
                    has_loop = True
                    if step.tile is not None:
                        emitted_tiles.add((step.axis, step.tile))
                    walk(step.body)
                case Branch():
                    walk(step.then_body)
                    walk(step.else_body)

    walk(emitted.body)
    realized = tuple(zip(runs, from_schedule(emitted), strict=True))
    for _, mapping in realized:
        for coord in flatten_sequence(mapping.sequence):
            if (decoded := decode_loop(coord)) is not None and decoded[1] is not None:
                emitted_tiles.add((decoded[0], decoded[1]))

    exact_outputs = frozenset(
        program.parameters.tensors[int(op.output)].name for op in program.parameters.operations
    )

    def matches_output(actual: str, expected: str) -> bool:
        if actual == expected:
            return True
        if actual in exact_outputs or not actual.startswith(f"{expected}_"):
            return False
        return all(
            tok in SYNTH_TAGS or tok.isdigit() for tok in actual[len(expected) + 1 :].split("_")
        )

    violations: list[Violation] = []
    for decision in assignment.operations:
        operation = program.parameters.operations[decision.operation]
        output_name = program.parameters.tensors[int(operation.output)].name
        choice = program.parameters.choices[decision.operation][int(decision.choice)]
        matched = [
            (run, mapping)
            for run, mapping in realized
            if run.named == operation.named and matches_output(run.output, output_name)
        ]
        if not matched:
            msg = f"operation {operation.named!r} missing from emitted schedule"
            violations.append(Violation(msg, f"realization.op.{operation.named}"))
            continue
        for run, _ in matched:
            if isinstance(run.method, DirectMethod | SwitchMethod) and run.method.tu != choice.unit:
                msg = f"unit mismatch for {operation.named!r}: {run.method.tu} != {choice.unit}"
                violations.append(Violation(msg, f"realization.unit.{operation.named}"))
        if decision.shift > 0 and (operation.inner_shift or has_loop):
            realized_shift = max(
                (
                    decoded[2]
                    for _, mapping in matched
                    for coord in flatten_sequence(mapping.sequence)
                    if (decoded := decode_loop(coord)) is not None
                ),
                default=0,
            )
            if realized_shift < decision.shift:
                msg = f"shift mismatch for {operation.named!r}: {realized_shift} < {decision.shift}"
                violations.append(Violation(msg, f"realization.shift.{operation.named}"))

    has_inner_shift = any(
        decision.shift > 0 and program.parameters.operations[decision.operation].inner_shift
        for decision in assignment.operations
    )
    expected_tiles: dict[str, set[int]] = {}
    for axis, tile in assignment.tiles:
        expected_tiles.setdefault(axis, set()).add(tile)
    for axis, tile in sorted(emitted_tiles):
        allowed = expected_tiles.get(axis)
        if allowed is None:
            if not (has_inner_shift and tile == 2):
                msg = f"unexpected tiled axis {axis} with tile {tile}"
                violations.append(Violation(msg, f"realization.tile.{axis}"))
            continue
        valid = allowed | {2} if has_inner_shift and allowed == {1} else allowed
        if tile not in valid:
            msg = f"tile mismatch on {axis}: {tile} not in {sorted(valid)}"
            violations.append(Violation(msg, f"realization.tile.{axis}"))

    axis_caps = {axis.name: axis.capacity for axis in program.parameters.axes}
    count_caps = {axis: bound for axis, _, bound in emitted.counts if bound is not None}
    realized_axes = {axis for axis, _ in emitted_tiles}
    for axis, tile in assignment.tiles:
        if tile <= 1:
            continue
        max_extent = axis_caps.get(axis, count_caps.get(axis, 0))
        if max_extent > tile and axis not in realized_axes:
            msg = f"tiled axis {axis} (tile={tile}) dropped from emitted schedule"
            violations.append(Violation(msg, f"realization.tile.{axis}"))
    return Violations(tuple(violations))
