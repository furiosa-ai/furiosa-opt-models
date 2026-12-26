"""TDD tests for the choice-preserving `VisaProgram` tree and its `EventGraph` projection."""

from __future__ import annotations

import json

from furiosa_opt_scheduler.cost.events import EventGraph
from furiosa_opt_scheduler.cost.visa_events import build_event_graph
from furiosa_opt_scheduler.ir import work as wk
from furiosa_opt_scheduler.ir.visa.program import (
    ProgBranch,
    ProgCmd,
    ProgFor,
    ProgStmt,
    VisaProgram,
    parse_visa_program,
)
from furiosa_opt_scheduler.result import Err, Ok

Json = dict[str, object]

W: Json = {"Symbol": {"symbol": "W", "size": 2048}}
CHIP: Json = {"Broadcast": {"size": 1}}
DRAM: Json = {"region": "Dram", "mappings": {"Chip": CHIP, "InSlice": W}}
DTYPE_BYTES = {"RawInt32": 4, "Int8": 1}


def stride(inner: Json, by: int) -> Json:
    return {"Stride": {"inner": inner, "stride": by}}


def modulo(inner: Json, by: int) -> Json:
    return {"Modulo": {"inner": inner, "modulo": by}}


def sram(slices: int, elements: int) -> Json:
    """`W` split over two clusters, `slices` slices each, and `elements` per slice."""
    mappings: Json = {
        "Chip": CHIP,
        "Cluster": stride(W, 1024),
        "Partitioning": modulo(stride(W, elements), slices),
        "InSlice": modulo(W, elements),
    }
    return {"region": "Sram", "mappings": mappings}


MAIN, SUB = sram(256, 4), sram(128, 8)


def stmt(kind: Json, source: str = "src/lib.rs:1:1", scopes: tuple[str, ...] = ()) -> Json:
    operator: Json = {"description": "", "source": source}
    if scopes:
        operator["scopes"] = list(scopes)
    return {"kind": kind, "metadata": {"operator": operator, "result": None}}


def fresh(var: int) -> Json:
    return {"Fresh": {"result": var}}


def write(var: int, target: int) -> Json:
    return {"WriteView": {"result": var, "target": target}}


def dma(src: int, out: Json, shapes: tuple[Json, Json], line: int = 1) -> Json:
    args: Json = {}
    for side, shape in zip(("input", "output"), shapes, strict=True):
        args[f"{side}_shape"] = shape
        args[f"{side}_element_type"] = "RawInt32"
        args[f"{side}_buffer_type"] = shape["region"]
    body: Json = {
        "args": args, "input": src, "output": out,
        "span_depth": None, "dma_engine_type": "Tdma", "extent": None,
    }  # fmt: skip
    return stmt({"TensorOp": {"Dma": body}}, f"src/lib.rs:{line}:1")


def level(label: str, size: int) -> list[object]:
    axis: Json = {"kind": "Orig", "axis": {"tag": label, "size": size}, "aliases": []}
    return [label, [{"Axis": axis}]]


def tu(src: int, out: int, *, main: bool, line: int, inputs: Json | None = None) -> Json:
    """One fixed-point add over `W`, run by the Main or the Sub context."""
    shape = MAIN if main else SUB
    slices, elements = (256, 4) if main else (128, 8)
    levels = [level("Cluster", 2), level("Partitioning", slices), level("InSlice", elements)]
    vau: Json = {
        "input_shape": {"shape": levels},
        "fxp_cluster": [{"op": {"AddFxp": "Mode01"}, "operand": None}],
    }
    args: Json = {
        "sram_input_shape": shape,
        "sram_input_element_type": "RawInt32",
        "fetch_args": {
            "sram_input_shape": shape, "sram_input_element_type": "RawInt32",
            "broadcast_kind": "Direct", "is_main_context": main,
        },
        "ve_args": {"vau": vau},
        "output_shape": shape,
        "output_element_type": "RawInt32",
    }  # fmt: skip
    slots: Json = {
        "sram_input": src, "interleaved_input": None, "vrf_inputs": [], "trf_input": None,
        "scalar_inputs": [], "extent": None, "reduce_depth": None, **(inputs or {}),
    }  # fmt: skip
    body: Json = {"args": args, "inputs": slots, "output": fresh(out)}
    return stmt({"TensorOp": {"Tu": body}}, f"src/lib.rs:{line}:1")


def alias(var: int, src: int, tag: str = "Alias") -> Json:
    return stmt({tag: {"var": var, "src": src, "tiles": []}})


def load(var: int, src: int, scopes: tuple[str, ...] = ()) -> Json:
    return stmt({"ScalarLoad": {"var": var, "src": src, "ty": "Bool"}}, scopes=scopes)


def phi(lhs: int, rhs1: int, rhs2: int) -> Json:
    return {"lhs": lhs, "rhs1": rhs1, "rhs2": rhs2}


def branch(condition: object, arms: tuple[list[Json], list[Json]], *phis: Json) -> Json:
    body: Json = {
        "condition": condition, "then_branch": arms[0], "else_branch": arms[1],
        "phi_functions": list(phis), "scalar_phis": [],
    }  # fmt: skip
    return {"kind": {"Branch": body}, "metadata": None}


def loop(var: int, end: object, inner: list[Json], *phis: Json, extent: object = None) -> Json:
    body: Json = {
        "variable": var, "variable_type": "U64", "loop_hint": None, "begin": const(0),
        "end": end, "extent": extent, "inner": inner, "phi_functions": list(phis),
    }  # fmt: skip
    return {"kind": {"For": body}, "metadata": None}


def const(value: int) -> Json:
    return {"Const": {"Int": {"U64": value}}}


def document(body: list[Json], *, name: str = "kernel", chip: int = 1) -> str:
    launches = [[name, {"chip": chip, "pe": 8}]]
    return json.dumps({"functions": {name: {"params": [], "body": body}}, "launches": launches})


def main_arm(run: int, ids: int) -> list[Json]:
    """Arm 0: read to DM, then a runtime branch over two Main additions."""
    a, b = ids, ids + 1
    arms = (
        [alias(b, a), tu(b, ids + 2, main=True, line=20)],
        [alias(ids + 3, a), tu(ids + 3, ids + 4, main=True, line=20)],
    )
    merge = phi(ids + 5, ids + 2, ids + 4)
    return [dma(0, fresh(a), (DRAM, MAIN), 51), branch({"Var": run}, arms, merge)]


def sub_arm(run: int, ids: int) -> list[Json]:
    """Arm 1: read to DM, a runtime branch over two Sub additions, spill, and reload."""
    a, b = ids, ids + 1
    arms = (
        [alias(b, a), tu(b, ids + 2, main=False, line=35)],
        [alias(ids + 3, a), tu(ids + 3, ids + 4, main=False, line=35)],
    )
    return [
        dma(0, fresh(a), (DRAM, SUB), 61),
        branch({"Var": run}, arms, phi(ids + 5, ids + 2, ids + 4)),
        dma(ids + 5, fresh(ids + 6), (SUB, DRAM), 67),
        dma(ids + 6, fresh(ids + 7), (DRAM, MAIN), 68),
    ]


def write_out(src: int, ids: int) -> list[Json]:
    """Commits `src` into output parameter `1` through a mutable view."""
    return [
        alias(ids, src),
        alias(ids + 1, 1, "AliasMut"),
        dma(ids, write(ids + 2, ids + 1), (MAIN, DRAM), 77),
        {"kind": {"Return": {"values": []}}, "metadata": None},
    ]


CAPTURE = document([
    load(0, 2, ("choice:strategy",)),
    load(1, 3),
    branch({"Var": 0}, (main_arm(1, 22), sub_arm(1, 28)), phi(36, 27, 35)),
    *write_out(36, 37),
])  # fmt: skip
PROD_ARM0 = document([load(0, 2), *main_arm(0, 12), *write_out(17, 18)])
PROD_ARM1 = document([load(0, 2), *sub_arm(0, 14), *write_out(21, 22)])


def parsed(raw: str, trips: dict[int, int] | None = None) -> VisaProgram:
    result = parse_visa_program(raw, trips)
    assert isinstance(result, Ok), result
    return result.value


def graph_of(
    raw: str, picks: dict[str, bool] | None = None, runtime: dict[int, bool] | None = None
) -> EventGraph:
    result = build_event_graph(parsed(raw), picks or {}, runtime)
    assert isinstance(result, Ok), result
    return result.value


def flat_cmds(stmts: tuple[ProgStmt, ...]) -> tuple[ProgCmd, ...]:
    out: list[ProgCmd] = []
    for st in stmts:
        match st:
            case ProgCmd():
                out.append(st)
            case ProgFor(body=body):
                out.extend(flat_cmds(body))
            case ProgBranch(then_body=then_body, else_body=else_body):
                out.extend((*flat_cmds(then_body), *flat_cmds(else_body)))
    return tuple(out)


def flat_items(stmts: tuple[ProgStmt, ...]) -> tuple[wk.Item, ...]:
    return tuple(it for cmd in flat_cmds(stmts) for it in cmd.items)


def error_of(raw: str) -> str:
    result = parse_visa_program(raw)
    assert isinstance(result, Err), result
    return result.error
