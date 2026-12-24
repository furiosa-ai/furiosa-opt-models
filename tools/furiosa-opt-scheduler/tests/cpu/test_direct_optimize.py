"""TDD tests for direct choice optimization of a `VisaProgram` and its `optimize-visa` command."""

from __future__ import annotations

import json
import math
import subprocess
import sys
from itertools import product
from pathlib import Path

import pytest
from test_visa_program import CAPTURE, parsed

from furiosa_opt_scheduler.cli import ExitCode, run_cli
from furiosa_opt_scheduler.cost.fabric import simulate_fluid
from furiosa_opt_scheduler.cost.visa_events import build_event_graph
from furiosa_opt_scheduler.ir import work as wk
from furiosa_opt_scheduler.ir.mapping import Scalar
from furiosa_opt_scheduler.ir.visa.program import ProgBranch, ProgCmd, ProgStmt, VisaProgram
from furiosa_opt_scheduler.ir.work import ComputeUnit, Engine, HbmDirection
from furiosa_opt_scheduler.machine import Compiler, Interval, Machine
from furiosa_opt_scheduler.result import Err, Ok
from furiosa_opt_scheduler.search.direct import (
    ChoiceMargin,
    DirectDecision,
    emit_rust_choices,
    format_decision_json,
    optimize_visa_program,
)

ROOT = Path(__file__).resolve().parents[2]
MIB = 1 << 20
MACHINE = Machine()
LIMIT = Compiler.rngd().dm_limit(MACHINE)
DPE = wk.Dpe("dpe", 2_000_000_000, Scalar.BF16, ComputeUnit.MAIN, rows=64, uses_ve=False)


def ve(unit: ComputeUnit, ops: int = 50_000_000) -> wk.Ve:
    return wk.Ve("ve", ops, 0, unit)


def read(size: int, channel: Engine = Engine.TDMA) -> wk.Hbm:
    assert channel is Engine.TDMA or channel is Engine.PDMA
    return wk.Hbm("read", size, 256, HbmDirection.READ, channel)


def make(tensor: int, item: wk.Item, dm: int = 0) -> ProgCmd:
    """A command creating `tensor`, whose id also numbers the statement."""
    return ProgCmd(tensor, "op", (), (item,), defs=(tensor,), dm_bytes=dm)


def choose(name: str, result: int, yes: ProgCmd, no: ProgCmd) -> ProgBranch:
    return ProgBranch(name, None, (yes,), (no,), ((result, yes.defs[0], no.defs[0]),))


def program(*body: ProgStmt, chips: int = 1) -> VisaProgram:
    names = tuple(st.choice for st in body if isinstance(st, ProgBranch) and st.choice)
    return VisaProgram("kernel", chips, names, body)


def decide(prog: VisaProgram) -> DirectDecision:
    result = optimize_visa_program(prog, MACHINE)
    assert isinstance(result, Ok), result
    return result.value


def total_of(prog: VisaProgram, picks: tuple[bool, ...]) -> float:
    """Prices one assignment without the optimizer; an assignment over capacity is infinite."""
    graph = build_event_graph(prog, dict(zip(prog.choices, picks, strict=True)))
    assert isinstance(graph, Ok), graph
    if graph.value.memory.dm > LIMIT:
        return math.inf
    run = simulate_fluid(graph.value, MACHINE, Compiler().extra_sync.interval, Compiler())
    assert isinstance(run, Ok), run
    return run.value[1].midpoint.microseconds


def resident_pair(base: int = 0) -> tuple[ProgStmt, ...]:
    """Two buffers of which only one fits in DM; `large` saves the bigger reload."""
    dm = LIMIT * 3 // 5
    return (
        choose("small", base + 90, make(base + 1, read(MIB), dm), make(base + 2, read(8 * MIB))),
        choose("large", base + 91, make(base + 3, read(MIB), dm), make(base + 4, read(64 * MIB))),
        ProgCmd(base + 5, "use", (), (ve(ComputeUnit.MAIN),), uses=(base + 90, base + 91)),
    )


@pytest.mark.parametrize(
    ("busy", "same", "other"),
    [
        (DPE, ve(ComputeUnit.MAIN), ve(ComputeUnit.SUB)),
        (wk.Sram("copy", 256 * MIB, 8, True), read(MIB), read(MIB, Engine.PDMA)),
    ],
    ids=["sub_beside_main", "pdma_beside_tdma"],
)
def test_picks_the_arm_that_overlaps_a_busy_engine(
    busy: wk.Item, same: wk.Item, other: wk.Item
) -> None:
    for swap in (False, True):
        arms = (make(2, other), make(3, same)) if swap else (make(2, same), make(3, other))
        prog = program(make(1, busy), choose("engine", 9, *arms))
        got = decide(prog)
        assert got.picks == (("engine", swap),)
        true_us, false_us = total_of(prog, (True,)), total_of(prog, (False,))
        assert got.margins == (
            ChoiceMargin("engine", swap, true_us, false_us, abs(true_us - false_us)),
        )
        assert got.margins[0].margin_us > 0.0
        assert got.total.midpoint.microseconds == min(true_us, false_us)
        assert (got.evaluated, got.exhaustive, got.chips) == (2, True, 1)


def test_exhaustive_search_escapes_the_greedy_optimum() -> None:
    """Taking `small` first blocks `large`: no single flip leaves that worse assignment."""
    prog = program(*resident_pair())
    cost = {picks: total_of(prog, picks) for picks in product((False, True), repeat=2)}
    assert cost[True, True] == math.inf
    assert cost[False, True] < cost[True, False] < cost[False, False]
    got = decide(prog)
    assert got.picks == (("small", False), ("large", True))
    assert got.dm_bytes == LIMIT * 3 // 5
    assert got.dm_limit == LIMIT
    small, large = got.margins
    assert (small.true_us, small.margin_us) == (math.inf, math.inf)
    assert (large.true_us, large.false_us) == (cost[False, True], cost[False, False])


def test_many_choices_search_from_several_starts() -> None:
    """Above the exhaustive bound the report says so, and an interacting pair is still solved."""
    extra = tuple(
        choose(f"c{i}", 200 + i, make(300 + i, read(MIB)), make(400 + i, read(4 * MIB)))
        for i in range(11)
    )
    got = decide(program(*resident_pair(), *extra))
    assert got.picks == (("small", False), ("large", True), *((f"c{i}", True) for i in range(11)))
    assert not got.exhaustive
    assert 13 < got.evaluated < 2**13
    assert len(got.margins) == 13


def test_faster_arm_over_dm_capacity_is_rejected() -> None:
    fast, slow = make(1, read(MIB), LIMIT + 1), make(2, read(64 * MIB), LIMIT)
    got = decide(program(choose("resident", 9, fast, slow)))
    assert (got.picks, got.dm_bytes) == ((("resident", False),), LIMIT)
    margin = json.loads(format_decision_json(got))["margins"][0]
    assert (margin["true_us"], margin["margin_us"]) == (None, None)
    assert margin["false_us"] == got.margins[0].false_us


@pytest.mark.parametrize("count", [1, 13])
def test_every_assignment_over_dm_capacity_is_an_error(count: int) -> None:
    body = [
        choose(
            f"c{i}", 100 + i, make(200 + i, read(1), LIMIT + 1), make(300 + i, read(1), LIMIT + 2)
        )
        for i in range(count)
    ]
    got = optimize_visa_program(program(*body), MACHINE)
    assert isinstance(got, Err)
    assert got.error.startswith("no feasible choice assignment within DM limit")


def test_equal_times_prefer_less_dm_then_the_false_arm() -> None:
    lean = choose("lean", 9, make(1, read(MIB), 1024), make(2, read(MIB), 2048))
    even = choose("even", 10, make(3, read(MIB), 512), make(4, read(MIB), 512))
    got = decide(program(lean, even))
    assert got.picks == (("lean", True), ("even", False))
    assert [m.margin_us for m in got.margins] == [0.0, 0.0]
    assert got == decide(program(lean, even))


def test_reports_engine_utilization_of_the_winner() -> None:
    got = decide(program(make(1, ve(ComputeUnit.MAIN))))
    use = dict(got.engines)
    assert set(use) == set(Engine)
    assert use[Engine.MAIN] == pytest.approx(1.0)
    assert sum(use.values()) == pytest.approx(1.0)


def test_chip_count_mismatch_is_an_error() -> None:
    got = optimize_visa_program(program(make(1, read(MIB)), chips=4), MACHINE)
    assert isinstance(got, Err)
    assert "4 chips" in got.error


def test_emits_one_rust_constant_per_choice() -> None:
    picks = (("strategy", True), ("mlp-tile.8", False))
    decision = DirectDecision("kernel", 1, picks, Interval.ZERO, 0, LIMIT, 4, True, ())
    source = emit_rust_choices(decision)
    assert source.splitlines() == [
        "//! Selected schedule choices.",
        "",
        "pub const STRATEGY: bool = true;",
        "pub const MLP_TILE_8: bool = false;",
    ]
    assert source.endswith(";\n")


@pytest.mark.parametrize("names", [("a-b", "a.b"), ("2way",), ("-",), ("é",)])
def test_choice_without_its_own_rust_constant_is_an_error(names: tuple[str, ...]) -> None:
    body = [
        choose(name, 100 + i, make(200 + i, read(MIB)), make(300 + i, read(MIB)))
        for i, name in enumerate(names)
    ]
    got = optimize_visa_program(program(*body), MACHINE)
    assert isinstance(got, Err)
    assert "Rust constant" in got.error


def test_implicit_zero() -> None:
    """Zero implicit work retains page packing and the reserved SRAM budget."""
    compiler = Compiler.implicit_zero()
    assert compiler.enforce_ppn and compiler.sram_reserve == 0.125
    assert compiler.ppn_limit(MACHINE) == Compiler.rngd().ppn_limit(MACHINE)
    assert compiler.sub_ve_scale == compiler.sub_switch_scale == 1.0
    assert compiler.main_transposed_bcast_scale == 1.0
    assert not compiler.pdma_forward_barrier
    prog = program(make(1, ve(ComputeUnit.SUB)))
    assert optimize_visa_program(prog, MACHINE) == optimize_visa_program(prog, MACHINE, compiler)


@pytest.mark.parametrize("profile", [None, "implicit-zero", "rngd", "ideal"])
def test_cli_compiler(profile: str | None, tmp_path: Path) -> None:
    """Only the ideal profile makes the reserved SRAM available to choices."""
    visa, report = tmp_path / "k.visa.json", tmp_path / "decision.json"
    visa.write_text(CAPTURE, encoding="utf-8")
    args = ["optimize-visa", "--visa", str(visa), "--report-out", str(report)]
    if profile is not None:
        args.extend(["--compiler", profile])
    assert run_cli(args) is ExitCode.OK
    compiler = {"ideal": Compiler.ideal(), "rngd": Compiler.rngd()}.get(
        profile or "implicit-zero", Compiler.implicit_zero()
    )
    expected = optimize_visa_program(parsed(CAPTURE), MACHINE, compiler)
    assert isinstance(expected, Ok)
    decision = json.loads(report.read_text(encoding="utf-8"))
    assert decision["dm_limit"] == compiler.dm_limit(MACHINE)
    assert decision["margins"][0]["false_us"] == expected.value.margins[0].false_us


def test_cli_needs_only_a_visa_dump(tmp_path: Path) -> None:
    visa, rust, report = (tmp_path / n for n in ("k.visa.json", "plan.rs", "decision.json"))
    visa.write_text(CAPTURE, encoding="utf-8")
    argv = ["optimize-visa", "--visa", str(visa), "--runtime", "1=true"]
    argv += ["--rust-out", str(rust), "--report-out", str(report)]
    done = subprocess.run(
        [sys.executable, "-m", "furiosa_opt_scheduler.cli", *argv],
        capture_output=True, text=True, cwd=ROOT, check=False,
    )  # fmt: skip
    assert (done.returncode, done.stderr) == (0, "")
    assert "strategy = true" in done.stdout
    assert "pub const STRATEGY: bool = true;" in rust.read_text(encoding="utf-8")
    decision = json.loads(report.read_text(encoding="utf-8"))
    assert decision["picks"] == [["strategy", True]]
    assert decision["exhaustive"] is True
    assert decision["dm_bytes"] <= decision["dm_limit"]


def test_cli_chips_override_reaches_the_lowered_program(tmp_path: Path) -> None:
    visa, report = tmp_path / "k.visa.json", tmp_path / "decision.json"
    visa.write_text(CAPTURE, encoding="utf-8")
    argv = ["optimize-visa", "--visa", str(visa), "--chips", "2", "--report-out", str(report)]
    assert run_cli(argv) is ExitCode.OK
    assert json.loads(report.read_text(encoding="utf-8"))["chips"] == 2


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        (("--runtime", "1=maybe"), "1=maybe"),
        (("--runtime", "77=true"), "77"),
        (("--trip", "3=4"), "3"),
        (("--trip", "x=4"), "x=4"),
        (("--chips", "0"), "chips"),
    ],
)
def test_cli_refuses_bad_bindings(
    extra: tuple[str, ...], message: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    visa = tmp_path / "k.visa.json"
    visa.write_text(CAPTURE, encoding="utf-8")
    assert run_cli(["optimize-visa", "--visa", str(visa), *extra]) is ExitCode.INPUT_ERROR
    assert message in capsys.readouterr().err


def test_search_package_loads_neither_direct_nor_solver() -> None:
    probe = (
        "import sys, furiosa_opt_scheduler.search as s;"
        "p = s.__name__;"
        "assert not {p + '.direct', p + '.solver', 'ortools'} & sys.modules.keys();"
        "import furiosa_opt_scheduler.search.direct;"
        "assert not {p + '.solver', 'ortools'} & sys.modules.keys()"
    )
    done = subprocess.run(
        [sys.executable, "-c", probe], capture_output=True, text=True, cwd=ROOT, check=False
    )
    assert done.returncode == 0, done.stderr
