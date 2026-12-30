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


def check_kind(tmp_path: Path, body: list[Json], expected: str | None) -> None:
    path, out = tmp_path / "dump", tmp_path / "report"
    path.write_text(document(body))
    argv = ["price", "--dump-visa", str(path), "--out", str(out)]
    assert run_cli(argv) == ExitCode.OK
    hazards = json.loads(out.read_bytes())["points"][0]["hazards"]
    strict = run_cli([*argv, "--check-hazards"])
    if expected is None:
        assert not hazards and strict == ExitCode.OK
    else:
        assert hazards[0]["kind"] == expected and strict == ExitCode.VERIFICATION_FAILED


@pytest.mark.parametrize("ring", [16, 64, 128, 256])
def test_short_single_slice_custom_broadcast(tmp_path: Path, ring: int) -> None:
    one_slice: Json = {
        "region": "Sram",
        "mappings": {
            "Partitioning": {"Padding": {"inner": {"Broadcast": {"size": 1}}, "padding": 256}},
            "InSlice": {"Symbol": {"symbol": "X", "size": 8}},
        },
    }
    sto: Json = {
        "args": {
            "fetch": {
                "sram_input_shape": one_slice,
                "sram_input_element_type": "Float32",
                "broadcast_kind": {"CustomBroadcast": {"ring_size": ring}},
                "is_main_context": False,
            },
            "vrf_shape": one_slice,
            "vrf_element_type": "Float32",
        },
        "input": 0,
        "result": 1,
    }
    expected = "BROADCAST_RING" if ring in (16, 64, 128) else None
    check_kind(tmp_path, [stmt({"TensorOp": {"StoVrf": sto}})], expected)


def test_intra_slice_reduce_accumulator_limit(tmp_path: Path) -> None:
    def ax(name: str, size: int) -> Json:
        tag = {"LabelStride": {"label": {"inner": name}, "stride": 1}}
        return {"Axis": {"axis": {"tag": tag, "size": size}}}

    bad = [ax("J", 4), ax("N", 8), ax("N", 4)]
    ok = [ax("N", 4), ax("J", 4), ax("N", 2), ax("N", 4)]
    for in_axes, expected in ((bad, "INTRA_REDUCE_ACC"), (ok, None)):
        vau: Json = {
            "input_element_type": "Float32",
            "input_shape": {"shape": [["InSlice", in_axes]]},
            "local_reduce": {"op": "LocalReduceMaxF", "reduce_axes": [{"inner": "J"}]},
        }
        op: Json = {
            "args": {
                "sram_input_shape": MAIN,
                "sram_input_element_type": "Float32",
                "output_shape": MAIN,
                "output_element_type": "Float32",
                "is_main_context": True,
                "ve_args": {"vau": vau},
            },
            "inputs": {"sram_input": 0},
            "result": 1,
        }
        check_kind(tmp_path, [stmt({"TensorOp": {"Tu": op}})], expected)


def test_table_lookup_direct_to_trf(tmp_path: Path) -> None:
    fetch: Json = {
        "sram_input_shape": MAIN,
        "sram_input_element_type": "Float4e2m1",
        "output_element_type": "Bfloat16",
        "special_fetch_option": {"table_lookup": {"SingleNibble": {"value_type": "Bfloat16"}}},
        "is_main_context": True,
    }
    sto: Json = {
        "args": {
            "fetch": fetch,
            "trf_shape": {"region": "Trf", "mappings": MAIN["mappings"]},
            "trf_element_type": "Bfloat16",
        },
        "input": 0,
        "result": 1,
    }
    check_kind(tmp_path, [stmt({"TensorOp": {"StoTrf": sto}})], "LUT_TO_TRF")
    tu_dm: Json = {
        "args": {
            "fetch_args": fetch,
            "output_shape": MAIN,
            "output_element_type": "Bfloat16",
            "ve_args": {"vau": {"input_element_type": "Bfloat16"}},
        },
        "inputs": {"sram_input": 0},
        "result": 1,
    }
    check_kind(tmp_path, [stmt({"TensorOp": {"Tu": tu_dm}})], None)


def test_contraction_half_pe_packet_crossing(tmp_path: Path) -> None:
    sq_q: Json = {
        "Pair": {
            "left": {"Symbol": {"symbol": "Sq", "size": 28}},
            "right": {"Symbol": {"symbol": "Quad", "size": 4}},
        }
    }
    bad_in: Json = {"Pair": {"left": {"Symbol": {"symbol": "Hf", "size": 2}}, "right": sq_q}}
    ok_in: Json = {"Symbol": {"symbol": "Sm", "size": 224}}
    for trf_in, expected in ((bad_in, "HALF_PE_PACKET"), (ok_in, None)):
        sh: Json = {
            "region": "Trf",
            "mappings": {"TrfMacRows": {"Symbol": {"symbol": "M", "size": 8}}, "InSlice": trf_in},
        }
        ca: Json = {
            "input_element_type": "Bfloat16",
            "trf_element_type": "Bfloat16",
            "trf_shape": sh,
            "computation_shape": sh,
            "output_shape": MAIN,
        }
        op: Json = {
            "args": {
                "is_main_context": True,
                "output_shape": MAIN,
                "output_element_type": "Bfloat16",
                "contraction_args": ca,
            },
            "inputs": {"sram_input": 0},
            "result": 1,
        }
        check_kind(tmp_path, [stmt({"TensorOp": {"Tu": op}})], expected)


def test_dm_copy_padded_slice_pair(tmp_path: Path) -> None:
    pair: Json = {
        "Pair": {
            "left": {"Symbol": {"symbol": "Fold", "size": 2}},
            "right": {"Symbol": {"symbol": "Five", "size": 5}},
        }
    }
    ten: Json = {"Symbol": {"symbol": "Ten", "size": 10}}
    bad_part: Json = {"Padding": {"inner": pair, "padding": 16, "kind": "Top"}}
    ok_part: Json = {"Padding": {"inner": ten, "padding": 16, "kind": "Top"}}
    for part, expected in ((bad_part, "PADDED_SLICE_PAIR"), (ok_part, None)):
        sh: Json = {
            "region": "Sram",
            "mappings": {"Partitioning": part, "InSlice": {"Symbol": {"symbol": "W", "size": 32}}},
        }
        check_kind(tmp_path, [dma(0, fresh(1), (sh, sh))], expected)
