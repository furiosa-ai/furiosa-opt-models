import json
import shutil
import subprocess
from pathlib import Path

import pytest
from test_visa_program import CAPTURE, DRAM, MAIN, const, dma, document, fresh, load, loop, stmt

from furiosa_opt_scheduler.cli import ExitCode, run_cli
from furiosa_opt_scheduler.cli.analysis import Point, Runtime
from furiosa_opt_scheduler.cli.direct import DirectOpts
from furiosa_opt_scheduler.cost.duration import duration
from furiosa_opt_scheduler.cost.events import Event, EventGraph
from furiosa_opt_scheduler.ir.work import ComputeUnit, Engine, Ve
from furiosa_opt_scheduler.machine import Machine, MemoryContention
from furiosa_opt_scheduler.result import Err, Ok


def test_reversed_issue() -> None:
    """Reversing two queued commands at one rate leaves a saturated engine busy."""
    machine = Machine()
    item = Ve("pass", 1 << 22, 0, ComputeUnit.MAIN)
    release = duration(item, MemoryContention.UNCONTENDED, machine).midpoint.microseconds
    ready = Event(None, (), item)
    graph = EventGraph((ready, Event(None, (), item, release=release), ready), ())
    result = Point.replay(Runtime(), graph, machine)
    assert isinstance(result, Ok)
    assert result.value.utilization[Engine.MAIN] == pytest.approx(1.0)


@pytest.mark.skipif(not shutil.which("zstd"), reason="requires zstd")
def test_compressed_dump(tmp_path: Path) -> None:
    path = tmp_path / "kernel.json.zst"
    data = subprocess.check_output(["zstd", "-c"], input=CAPTURE.encode())
    path.write_bytes(data)
    loaded = DirectOpts(chips=2).load(path)
    assert isinstance(loaded, Ok) and loaded.value[0].chips == 2
    path.write_bytes(data[:-1])
    assert isinstance(DirectOpts().load(path), Err)


def test_price_diff(tmp_path: Path) -> None:
    before, after, report = (tmp_path / name for name in ("before", "after", "report"))
    read = dma(0, fresh(1), (DRAM, MAIN))
    read["metadata"] = stmt({}, scopes=("outer", "read"))["metadata"]
    body = [load(2, 9), loop(3, {"Var": 2}, [read])]
    before.write_text(document(body))
    after.write_text(document([*body, loop(4, const(2), [read])]))
    argv = ["price", "--diff", str(before), str(after), "--param", "9=2", "--out", str(report)]
    assert run_cli(argv) == ExitCode.OK
    delta = json.loads(report.read_bytes())["points"][0]
    assert delta["sign"] == "+" and delta["delta_us"] == pytest.approx(delta["before_us"])
    for field, key in (("scopes", "outer/read"), ("loops", "v4"), ("engines", "Tdma")):
        assert delta[field][key] == pytest.approx(delta["delta_us"])
    assert delta["top_scopes"] == ["outer/read"]
    assert run_cli([*argv, "--dump-visa", str(before)]) == ExitCode.INPUT_ERROR


@pytest.mark.parametrize("tag", ["Dma", "PcieDma"])
def test_system_step(tmp_path: Path, tag: str) -> None:
    path, report = tmp_path / "kernel", tmp_path / "report"
    shape = {"region": "Dram", "mappings": {"InSlice": {"Broadcast": {"size": 1 << 26}}}}
    args = {
        "input_shape": shape,
        "input_element_type": "Int8",
        "input_buffer_type": "Dram",
        "output_shape": MAIN,
        "output_buffer_type": "Sram",
    }
    path.write_text(document([stmt({"TensorOp": {tag: {"args": args, "input": 0}}})]))
    argv = ["price", "--dump-visa", str(path), "--out", str(report)]
    assert run_cli(argv) == ExitCode.OK
    default = report.read_bytes()
    times: list[float] = []
    for rate, bubble in ((0, 0), (10, 0), (30, 12.5)):
        flags = ["--bg-pcie-gbps", str(rate), "--inter-step-host-us", str(bubble)]
        assert run_cli([*argv, *flags]) == ExitCode.OK
        if rate == 0:
            assert report.read_bytes() == default
        point = json.loads(report.read_bytes())["points"][0]
        assert point["system_step_us"] == point["device_us"] + bubble
        times.append(point["device_us"])
    assert times[0] < times[1] < times[2]
    for flag, value in (("--bg-pcie-gbps", "64"), ("--inter-step-host-us", "nan")):
        assert run_cli([*argv, flag, value]) == ExitCode.INPUT_ERROR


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


def test_unbound_scalar_diagnostic(tmp_path: Path) -> None:
    """Unbound loop scalar errors name the source tensor or origin and hint `--scalar`."""
    visa = tmp_path / "unbound.json"
    doc = json.loads(
        document(
            [
                stmt({"ScalarFromTensor": {"var": 0, "tensor": 29, "limit": 8}}),
                loop(7, {"Var": 0}, [dma(0, fresh(1), (DRAM, MAIN))]),
            ]
        )
    )
    fn = next(iter(doc["functions"].values()))
    fn["params"] = [{"Tensor": {"decl": {"var": 29}, "metadata": {"name": "input.live"}}}]
    visa.write_text(json.dumps(doc))
    loaded = DirectOpts().load(visa)
    assert isinstance(loaded, Err)
    msg = loaded.error.message
    assert "input.live" in msg
    assert "--scalar 0=<value>" in msg


def test_price_diff_per_side_bindings(tmp_path: Path) -> None:
    """`price --diff` accepts distinct right-side scalar and param bindings via `--diff-*`."""
    before, after, report = (tmp_path / name for name in ("before", "after", "report"))
    read = dma(0, fresh(1), (DRAM, MAIN))
    before.write_text(document([loop(3, {"Var": 13}, [read])]))
    after.write_text(document([loop(4, {"Var": 19}, [read]), loop(5, {"Var": 22}, [read])]))
    argv = [
        "price",
        "--diff",
        str(before),
        str(after),
        "--scalar",
        "13=2",
        "--diff-scalar",
        "19=2",
        "22=2",
        "--out",
        str(report),
    ]
    assert run_cli(argv) == ExitCode.OK
    delta = json.loads(report.read_bytes())["points"][0]
    assert delta["sign"] == "+" and delta["delta_us"] == pytest.approx(delta["before_us"])
    assert run_cli(["price", "--dump-visa", str(before), "--diff-scalar", "19=2"]) == (
        ExitCode.INPUT_ERROR
    )
