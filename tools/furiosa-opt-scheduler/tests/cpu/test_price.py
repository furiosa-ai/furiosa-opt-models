import json
from pathlib import Path

import pytest
from test_visa_program import CAPTURE, DRAM, MAIN, dma, document, fresh, loop

from furiosa_opt_scheduler.cli import ExitCode, run_cli


def test_fixed_arm(tmp_path: Path) -> None:
    visa, report = tmp_path / "kernel.json", tmp_path / "report.json"
    visa.write_text(CAPTURE)
    argv = ["price", "--dump-visa", str(visa), "--out", str(report), "--runtime", "1=true"]
    assert run_cli(argv) == ExitCode.INPUT_ERROR
    assert run_cli([*argv, "--arm", "1", "--chips", "2"]) == ExitCode.OK
    data = json.loads(report.read_text())
    assert data["chips"] == 2 and data["bindings"] == {"strategy": True}
    point = data["points"][0]
    assert point["commands"] and point["utilization"]["Main"] > 0
    assert 0 < point["floor_us"] <= point["lower_us"] <= point["upper_us"]
    check = ["verify", "--report", str(report), "--measured-us"]
    assert run_cli([*check, str(point["lower_us"])]) == ExitCode.OK
    assert run_cli([*check, str(point["upper_us"] + 1)]) == ExitCode.VERIFICATION_FAILED
    assert run_cli([*check, "nan"]) == ExitCode.INPUT_ERROR


def test_runtime_curve(tmp_path: Path) -> None:
    visa, report, points = (tmp_path / name for name in ("kernel", "report", "points"))
    visa.write_text(document([loop(1, {"Var": 8}, [dma(0, fresh(2), (DRAM, MAIN))])]))
    points.write_text(json.dumps([{"M": n, "L": 0, "trip": [f"1={n}"]} for n in (2, 4)]))
    argv = ["price", "--dump-visa", str(visa), "--points", str(points), "--out", str(report)]
    assert run_cli(argv) == ExitCode.OK
    first, last = json.loads(report.read_text())["points"]
    assert first["M"] == 2 and last["M"] == 4 and first["lower_us"] < last["lower_us"]
    check = ["verify", "--report", str(report), "--measured-us", str(first["lower_us"])]
    assert run_cli(check) == ExitCode.INPUT_ERROR
    assert run_cli([*check, "0"]) == ExitCode.VERIFICATION_FAILED


@pytest.mark.parametrize("extra", [("--runtime", "1=maybe"), ("--trip", "x=2"), ("--chips", "0")])
def test_invalid_binding(tmp_path: Path, extra: tuple[str, str]) -> None:
    visa = tmp_path / "kernel.json"
    visa.write_text(CAPTURE)
    argv = ["price", "--dump-visa", str(visa), "--arm", "1", *extra]
    assert run_cli(argv) == ExitCode.INPUT_ERROR
