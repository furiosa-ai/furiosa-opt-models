"""`optimize-visa` command: choice selection from a compiler dump alone."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Literal, TypeVar

from cyclopts import Parameter
from pydantic import JsonValue, ValidationError

from ..ir.schema import InputModel
from ..ir.visa.program import (
    ProgBranch,
    ProgCmd,
    ProgFor,
    ProgStmt,
    VisaProgram,
    parse_visa_program,
)
from ..machine import Compiler
from ..result import Err, Ok, Result
from ..search.direct import (
    DirectDecision,
    emit_rust_choices,
    format_decision_json,
    optimize_visa_program,
)
from .commands import CliResult
from .io import CliError, ExitCode, parse_target

__all__ = [
    "DEFAULT_DIRECT", "DEFAULT_PLAN", "DirectOpts", "PlanOutputs", "optimize_visa", "summarize",
]  # fmt: skip

T = TypeVar("T")
Bindings = Annotated[tuple[str, ...], Parameter(consume_multiple=True, negative=())]


class LaunchDocument(InputModel):
    """The launch list of a VISA dump, with every other field carried through."""

    functions: dict[str, JsonValue]
    launches: tuple[tuple[str, dict[str, JsonValue]], ...] = ()

    def on_chips(self, chips: int) -> str:
        """Serializes the dump with its first launch moved to `chips`."""
        launches = self.launches or ((next(iter(self.functions), ""), {}),)
        name, config = launches[0]
        launches = ((name, {**config, "chip": chips}), *launches[1:])
        return self.model_copy(update={"launches": launches}).model_dump_json()


def input_error(message: str) -> CliError:
    return CliError(ExitCode.INPUT_ERROR, message)


def parse_bindings(
    flag: str, specs: tuple[str, ...], parse: Callable[[str], T]
) -> Result[dict[int, T], CliError]:
    """Parses `VAR=value` entries keyed by numeric VISA variable."""
    out: dict[int, T] = {}
    for spec in specs:
        var, _, value = spec.partition("=")
        try:
            out[int(var)] = parse(value)
        except (KeyError, ValueError):
            return Err(input_error(f"invalid --{flag} {spec!r}"))
    return Ok(out)


@Parameter(name="*")
@dataclass(frozen=True, slots=True)
class DirectOpts:
    """Chip count and `VAR=value` bindings of the dump's loop and branch variables."""

    chips: int | None = None
    trip: Bindings = ()
    runtime: Bindings = ()
    compiler: Literal["implicit-zero", "rngd", "ideal"] = "implicit-zero"

    def load(self, visa: Path) -> Result[tuple[VisaProgram, dict[int, bool]], CliError]:
        """Parses the dump, lowered for `chips` when given, and the runtime branch values."""
        if isinstance(trips := parse_bindings("trip", self.trip, int), Err):
            return trips
        arms = {"true": True, "false": False}
        if isinstance(runtime := parse_bindings("runtime", self.runtime, arms.__getitem__), Err):
            return runtime
        if self.chips is not None and isinstance(bad := parse_target(self.chips, 0.0), Err):
            return bad
        try:
            raw = visa.read_text(encoding="utf-8")
            if self.chips is not None:
                raw = LaunchDocument.model_validate_json(raw).on_chips(self.chips)
        except (OSError, UnicodeDecodeError, ValidationError) as exc:
            return Err(input_error(f"visa error ({visa}): {exc}"))
        if isinstance(prog := parse_visa_program(raw, trips.value), Err):
            return Err(input_error(f"visa error ({visa}): {prog.error}"))
        known = set(self.variables(prog.value.body))
        given = [*(("trip", v) for v in trips.value), *(("runtime", v) for v in runtime.value)]
        if unknown := [f"--{flag} {var}" for flag, var in given if (flag, var) not in known]:
            return Err(input_error(f"no such variable in {prog.value.function}: {unknown}"))
        return Ok((prog.value, runtime.value))

    @classmethod
    def variables(cls, stmts: tuple[ProgStmt, ...]) -> Iterator[tuple[str, int | None]]:
        """Yields the flag and variable of every loop and runtime branch."""
        for st in stmts:
            match st:
                case ProgCmd():
                    pass
                case ProgFor(axis_var=var, body=body):
                    yield "trip", var
                    yield from cls.variables(body)
                case ProgBranch(choice=choice, cond_var=var, then_body=yes, else_body=no):
                    if choice is None:
                        yield "runtime", var
                    yield from cls.variables((*yes, *no))


@Parameter(name="*")
@dataclass(frozen=True, slots=True)
class PlanOutputs:
    """Optional paths of the Rust constants and the JSON decision report."""

    rust_out: Path | None = None
    report_out: Path | None = None

    def write(self, decision: DirectDecision) -> Result[CliResult, CliError]:
        """Writes the requested files and returns the printed summary."""
        try:
            if self.rust_out is not None:
                self.rust_out.write_text(emit_rust_choices(decision), encoding="utf-8")
            if self.report_out is not None:
                self.report_out.write_text(format_decision_json(decision), encoding="utf-8")
        except OSError as exc:
            return Err(input_error(f"output write error: {exc}"))
        return Ok(CliResult(summarize(decision)))


DEFAULT_DIRECT = DirectOpts()
DEFAULT_PLAN = PlanOutputs()


def format_time(us: float) -> str:
    return f"{us:.3f} us" if us < float("inf") else "over DM limit"


def summarize(decision: DirectDecision) -> str:
    """Renders the decision as one line per fact, choice, and engine."""
    total = decision.total
    scope = "exhaustive" if decision.exhaustive else "heuristic"
    lines = [
        f"{decision.function}: chips={decision.chips} choices={len(decision.picks)} "
        f"evaluated={decision.evaluated} ({scope})",
        f"makespan: {format_time(total.midpoint.microseconds)} "
        f"[{total.lower.microseconds:.3f}, {total.upper.microseconds:.3f}]",
        f"peak DM: {decision.dm_bytes} / {decision.dm_limit} bytes "
        f"({decision.dm_bytes / max(1, decision.dm_limit):.2%})",
    ]
    lines += [
        f"choice {m.name} = {str(m.picked).lower()} (true {format_time(m.true_us)}, "
        f"false {format_time(m.false_us)}, margin {m.margin_us:.3f} us)"
        for m in decision.margins
    ]
    lines.append("engines: " + " ".join(f"{e}={use:.1%}" for e, use in decision.engines))
    return "\n".join(lines) + "\n"


def optimize_visa(
    *, visa: Path, opts: DirectOpts = DEFAULT_DIRECT, outputs: PlanOutputs = DEFAULT_PLAN
) -> Result[CliResult, CliError]:
    """Selects every `choice:<name>` arm of a VISA dump, writing Rust constants and a report."""
    if isinstance(loaded := opts.load(visa), Err):
        return loaded
    prog, runtime = loaded.value
    compiler = {
        "implicit-zero": Compiler.implicit_zero,
        "rngd": Compiler.rngd,
        "ideal": Compiler.ideal,
    }[opts.compiler]()
    return parse_target(prog.chips, compiler.sram_reserve).bind(
        lambda target: (
            optimize_visa_program(prog, target.machine, compiler, runtime)
            .map_err(lambda e: CliError(ExitCode.INFEASIBLE, e))
            .bind(outputs.write)
        )
    )
