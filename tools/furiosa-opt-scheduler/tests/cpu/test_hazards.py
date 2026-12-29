import json
from pathlib import Path

import pytest
from test_visa_program import DRAM, MAIN, Json, alias, dma, document, fresh, stmt, tu, write

from furiosa_opt_scheduler.cli import ExitCode, run_cli


@pytest.mark.parametrize("kind", ["RAW", "WAR", "WAW"])
def test_unordered_access(tmp_path: Path, kind: str) -> None:
    path, out = tmp_path / "dump", tmp_path / "report"
    first = dma(0, fresh(1), (DRAM, MAIN))
    second = tu(2, 3, main=True, line=2)
    first["writes" if kind != "WAR" else "reads"] = [{"buffer": 8, "offset": 16, "size": 32}]
    access = {"buffer": 8, "offset": 47, "size": 32}
    second["reads" if kind == "RAW" else "writes"] = [access]
    path.write_text(document([first, second]))
    argv = ["price", "--dump-visa", str(path), "--out", str(out)]
    assert run_cli(argv) == ExitCode.OK
    point = json.loads(out.read_bytes())["points"][0]
    assert point["hazards"][0]["kind"] == kind
    strict = [*argv, "--check-hazards"]
    assert run_cli(strict) == ExitCode.VERIFICATION_FAILED
    check = ["verify", "--report", str(out), "--measured-us", str(point["lower_us"])]
    assert run_cli(check) == ExitCode.VERIFICATION_FAILED
    access["offset"] = 48
    path.write_text(document([first, second]))
    assert run_cli(strict) == ExitCode.OK
    access["offset"] = 47
    middle = dma(0, fresh(9), (DRAM, MAIN))
    middle["deps"], second["waits"] = [0], [1]
    path.write_text(document([first, middle, second]))
    assert run_cli(strict) == ExitCode.OK


def test_missing_wait(tmp_path: Path) -> None:
    path = tmp_path / "dump"
    first = dma(0, fresh(1), (DRAM, MAIN))
    second = tu(2, 3, main=True, line=2)
    argv = ["price", "--dump-visa", str(path), "--check-hazards"]
    for waits, code in (([], ExitCode.VERIFICATION_FAILED), ([0], ExitCode.OK)):
        second["waits"] = waits
        path.write_text(document([first, alias(2, 1), second]))
        assert run_cli(argv) == code


def test_reshaped_stride(tmp_path: Path) -> None:
    def table(rows: int) -> Json:
        groups = {"Symbol": {"symbol": "group", "size": 2}}
        row = {"Symbol": {"symbol": "row", "size": rows}}
        width = {"Symbol": {"symbol": "width", "size": 8}}
        matrix = {"Pair": {"left": row, "right": width}}
        layout = {"Pair": {"left": groups, "right": matrix}}
        return {"region": "Dram", "mappings": {"InSlice": layout}}

    path = tmp_path / "dump"
    args = {"values_shape": MAIN, "element_type": "RawInt32", "table_shape": table(4096)}
    read = stmt({"TensorOp": {"DmaGather": {"args": args, "table": 4, "indices": 2}}})
    for rows, code in ((2048, ExitCode.VERIFICATION_FAILED), (4096, ExitCode.OK)):
        store = dma(0, write(3, 1), (MAIN, table(rows)))
        view = {"input": 3, "result": 4, "output_shape": table(4096)}
        path.write_text(document([store, stmt({"TensorOp": {"LowLevelReshape": view}}), read]))
        assert run_cli(["price", "--dump-visa", str(path), "--check-hazards"]) == code


@pytest.mark.parametrize("tag", ["DmaGather", "DmaScatter"])
def test_indirect_view(tmp_path: Path, tag: str) -> None:
    path = tmp_path / "dump"
    store = dma(0, write(3, 1), (MAIN, DRAM))
    view = stmt({"TensorOp": {"LowLevelReshape": {"input": 3, "result": 4, "output_shape": DRAM}}})
    args: Json = {
        "values_shape": MAIN,
        "updates_shape": MAIN,
        "element_type": "RawInt32",
        "table_shape": DRAM,
        "indices_shape": MAIN,
        "index_stride": 4096,
        "row_stride": 2048,
        "index_min": 0,
        "index_max": 2047,
    }
    op: Json = {"args": args, "table": 4, "indices": 2, "result": 5}
    path.write_text(document([store, view, stmt({"TensorOp": {tag: op}})]))
    argv = ["price", "--dump-visa", str(path), "--check-hazards"]
    assert run_cli(argv) == ExitCode.VERIFICATION_FAILED
    args["index_stride"] = 2048
    for end, code in ((2048, ExitCode.VERIFICATION_FAILED), (2047, ExitCode.OK)):
        args["index_max"] = end
        path.write_text(document([store, view, stmt({"TensorOp": {tag: op}})]))
        assert run_cli(argv) == code
