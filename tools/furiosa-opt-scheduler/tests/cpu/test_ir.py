"""TDD suite for canonical `ScheduleIr`, 13-rule `rewrite`, `unquote`, `VisaIr`, and `Trace`."""

from __future__ import annotations

import ast
import json
from pathlib import Path
from typing import get_args

import pytest
from pydantic import ValidationError

from furiosa_opt_scheduler.ir import mapping, work
from furiosa_opt_scheduler.ir.scalar import Scalar
from furiosa_opt_scheduler.ir.schedule import algebra as alg
from furiosa_opt_scheduler.ir.schedule import ir as sc
from furiosa_opt_scheduler.ir.schedule import method as mt
from furiosa_opt_scheduler.ir.schedule import rewrite as rw
from furiosa_opt_scheduler.ir.schedule import unquote as em
from furiosa_opt_scheduler.ir.schedule.rewrite.axis_sem import (
    AxisRole,
    candidate_fold_axes,
    find_tilable_spans,
    op_axis_role,
)
from furiosa_opt_scheduler.ir.trace import TraceError, TraceKind, parse_trace
from furiosa_opt_scheduler.ir.visa import schema as vs
from furiosa_opt_scheduler.ir.visa.ir import load_visa_ir
from furiosa_opt_scheduler.machine import Machine
from furiosa_opt_scheduler.result import Err, Ok
from furiosa_opt_scheduler.structures.graph import (
    break_cycles,
    longest_path,
    reachability,
    reachable,
    toposort,
)
from furiosa_opt_scheduler.structures.interval import union_length

ROOT = Path(__file__).resolve().parents[2]
SCHEMA_FILE = ROOT / "schema" / "schedule-ir.schema.json"
ONE = mapping.Broadcast(size=1)
CL2 = mapping.Broadcast(size=2)
SL8 = mapping.Broadcast(size=8)
BF16 = mapping.Scalar.BF16
FP8 = mapping.Scalar.F8E4M3


def make_dm(rows: int = 16, cols: int = 64, sl: int = 8) -> sc.Dm:
    """Builds a nameless DM tensor mapped over `(RowTile, Hidden)`."""
    el = mapping.Pair(
        left=mapping.Symbol(symbol="RowTile", size=rows),
        right=mapping.Symbol(symbol="Hidden", size=cols),
    )
    return sc.Dm(scalar=BF16, chip=ONE, cluster=CL2, slice=mapping.Broadcast(size=sl), element=el)


def make_hbm(rows: int = 64, cols: int = 64) -> sc.Hbm:
    """Builds a nameless HBM tensor mapped over `(Row, Hidden)`."""
    el = mapping.Pair(
        left=mapping.Symbol(symbol="Row", size=rows),
        right=mapping.Symbol(symbol="Hidden", size=cols),
    )
    return sc.Hbm(scalar=BF16, chip=ONE, element=el)


def make_scaled_hbm() -> sc.Scaled:
    """Builds a nameless FP8 block-scaled HBM tensor pairing data and scale layouts."""
    return sc.Scaled(
        data=sc.Hbm(
            scalar=FP8,
            chip=ONE,
            element=mapping.Pair(
                left=mapping.Symbol(symbol="Row", size=64),
                right=mapping.Symbol(symbol="Hidden", size=128),
            ),
        ),
        scale=sc.Hbm(
            scalar=BF16,
            chip=ONE,
            element=mapping.Stride(inner=mapping.Symbol(symbol="Hidden", size=128), stride=16),
        ),
        format=sc.ScaleFormat.FP8_BLOCK,
    )


def make_tiled_loop_ir() -> sc.ScheduleIr:
    """Builds a tiled `Fold` with `Empty`, `Transfer`, `Contract`, and `Opaque` weights."""
    values: dict[sc.ValId, sc.ValueType] = {
        sc.ValId(0): make_hbm(),
        sc.ValId(1): sc.Opaque(rust_type="BlockWeights"),
        sc.ValId(2): make_dm(),
        sc.ValId(3): make_dm(),
        sc.ValId(4): make_dm(),
        sc.ValId(5): make_dm(),
        sc.ValId(6): make_dm(),
    }
    body: tuple[sc.Stmt, ...] = (
        sc.Empty(out=sc.ValId(2)),
        sc.Fold(
            axis="Row",
            tile=16,
            start=sc.Start(axis="Row"),
            end=sc.End(axis="Row"),
            var="r",
            carries=(
                sc.Carry(
                    init=sc.ValId(2),
                    param=sc.ValId(3),
                    result=sc.ValId(5),
                    out=sc.ValId(6),
                ),
            ),
            body=(
                sc.Op(
                    id=sc.OpId(0),
                    op="Transfer",
                    params=(sc.TensorParam(tensor=make_dm()),),
                    method=mt.TdmaMethod(),
                    args=(sc.Val(val=sc.ValId(0)), sc.Idx(index=sc.Loop(var="r"))),
                    outs=(sc.ValId(4),),
                ),
                sc.Op(
                    id=sc.OpId(1),
                    op="Contract",
                    params=(
                        sc.AxisParam(axis=mapping.Symbol(symbol="RowTile", size=16)),
                        sc.IntParam(value=128),
                    ),
                    method=mt.DirectMethod(tu=work.ComputeUnit.MAIN),
                    args=(
                        sc.Val(val=sc.ValId(3)),
                        sc.Val(val=sc.ValId(4)),
                        sc.Val(val=sc.ValId(1)),
                    ),
                    outs=(sc.ValId(5),),
                    aliases=((0, 0),),
                ),
            ),
        ),
    )
    return sc.ScheduleIr(
        family="block::tiled",
        chips=1,
        inputs=(sc.ValId(0), sc.ValId(1)),
        outputs=(sc.ValId(6),),
        values=values,
        body=body,
    )


def test_schema_sot_and_validation() -> None:
    """`schema/schedule-ir.schema.json` matches Pydantic SoT and `check()` catches defects."""
    assert SCHEMA_FILE.is_file()
    on_disk = json.loads(SCHEMA_FILE.read_text(encoding="utf-8"))
    expected = sc.ScheduleIr.model_json_schema()
    assert on_disk == expected
    assert json.loads(sc.export_schema()) == expected
    assert on_disk.get("additionalProperties") is False

    base = make_tiled_loop_ir()
    assert isinstance(base.check(), Ok)
    assert base.values[sc.ValId(2)] == base.values[sc.ValId(4)]
    dumped = base.model_dump_json()
    assert '"name"' not in dumped
    roundtrip = sc.ScheduleIr.model_validate_json(dumped)
    assert roundtrip == base

    # Invalid alias bounds returns Err(Violation) rather than raising ValueError
    bad_op = sc.Op(
        id=sc.OpId(0),
        op="Add",
        method=mt.DirectMethod(tu=work.ComputeUnit.MAIN),
        args=(sc.Val(val=sc.ValId(0)),),
        outs=(sc.ValId(1),),
        aliases=((5, 0),),
    )
    bad_ir = sc.ScheduleIr(
        family="bad",
        chips=1,
        inputs=(sc.ValId(0),),
        outputs=(sc.ValId(1),),
        values={sc.ValId(0): make_dm(), sc.ValId(1): make_dm()},
        body=(bad_op,),
    )
    res = bad_ir.check()
    assert isinstance(res, Err)
    assert "alias" in res.error.reason


def test_rewrite_calculus_has_exact_13_rules() -> None:
    """`Rewrite` consists of 9 Sequence + 3 Tensor + 1 Method rules with zero `CaseSplit`."""
    seq_rules = set(get_args(rw.SequenceRewrite))
    ten_rules = set(get_args(rw.TensorRewrite))
    meth_rules = {rw.MethodRewrite}
    assert seq_rules == {
        rw.Tile,
        rw.Split,
        rw.Fuse,
        rw.Fission,
        rw.Interchange,
        rw.Elide,
        rw.Hoist,
        rw.Shift,
        rw.Reorder,
    }
    assert ten_rules == {rw.Relayout, rw.InsertTransfer, rw.RemoveTransfer}
    assert meth_rules == {rw.Route}
    assert len(seq_rules | ten_rules | meth_rules) == 13
    assert set(get_args(rw.Rewrite)) == (seq_rules | ten_rules | meth_rules)
    assert not hasattr(rw, "CaseSplit")
    assert not hasattr(rw, "SetTensor")
    assert not hasattr(rw, "SetMethod")


def test_rust_format_nameless_schema_parity() -> None:
    """Nameless Rust `ScheduleIr` JSON parses verbatim, passes `check()`, and emits Rust."""
    raw = {
        "schema_version": 1,
        "family": "decoder::parity",
        "chips": 1,
        "inputs": [0, 1, 2],
        "outputs": [9],
        "values": {
            "0": {
                "kind": "Hbm",
                "scalar": "bf16",
                "chip": {"kind": "Broadcast", "size": 1},
                "element": {
                    "kind": "Pair",
                    "left": {"kind": "Symbol", "symbol": "Row", "size": 64},
                    "right": {"kind": "Symbol", "symbol": "Hidden", "size": 128},
                },
            },
            "1": {
                "kind": "Scaled",
                "format": "Fp8Block",
                "data": {
                    "kind": "Hbm",
                    "scalar": "f8e4m3",
                    "chip": {"kind": "Broadcast", "size": 1},
                    "element": {"kind": "Symbol", "symbol": "Hidden", "size": 128},
                },
                "scale": {
                    "kind": "Hbm",
                    "scalar": "f32",
                    "chip": {"kind": "Broadcast", "size": 1},
                    "element": {
                        "kind": "Stride",
                        "inner": {"kind": "Symbol", "symbol": "Hidden", "size": 128},
                        "stride": 128,
                    },
                },
            },
            "2": {"kind": "Opaque", "rust_type": "KvState<Heads, Head, Reach, 5>"},
            "3": {
                "kind": "Dm",
                "scalar": "bf16",
                "chip": {"kind": "Broadcast", "size": 1},
                "cluster": {"kind": "Broadcast", "size": 2},
                "slice": {"kind": "Broadcast", "size": 8},
                "element": {"kind": "Symbol", "symbol": "Hidden", "size": 128},
            },
            "4": {
                "kind": "Trf",
                "scalar": "f8e4m3",
                "chip": {"kind": "Broadcast", "size": 1},
                "cluster": {"kind": "Broadcast", "size": 2},
                "slice": {"kind": "Broadcast", "size": 8},
                "lane": {"kind": "Broadcast", "size": 8},
                "element": {"kind": "Symbol", "symbol": "Hidden", "size": 128},
            },
            "5": {
                "kind": "Vrf",
                "scalar": "f32",
                "chip": {"kind": "Broadcast", "size": 1},
                "cluster": {"kind": "Broadcast", "size": 2},
                "slice": {"kind": "Broadcast", "size": 8},
                "element": {"kind": "Broadcast", "size": 16},
            },
            "6": {
                "kind": "Dm",
                "scalar": "bf16",
                "chip": {"kind": "Broadcast", "size": 1},
                "cluster": {"kind": "Broadcast", "size": 2},
                "slice": {"kind": "Broadcast", "size": 8},
                "element": {"kind": "Symbol", "symbol": "Hidden", "size": 128},
            },
            "7": {
                "kind": "Dm",
                "scalar": "bf16",
                "chip": {"kind": "Broadcast", "size": 1},
                "cluster": {"kind": "Broadcast", "size": 2},
                "slice": {"kind": "Broadcast", "size": 8},
                "element": {"kind": "Symbol", "symbol": "Hidden", "size": 128},
            },
            "8": {
                "kind": "Dm",
                "scalar": "bf16",
                "chip": {"kind": "Broadcast", "size": 1},
                "cluster": {"kind": "Broadcast", "size": 2},
                "slice": {"kind": "Broadcast", "size": 8},
                "element": {"kind": "Symbol", "symbol": "Hidden", "size": 128},
            },
            "9": {
                "kind": "Dm",
                "scalar": "bf16",
                "chip": {"kind": "Broadcast", "size": 1},
                "cluster": {"kind": "Broadcast", "size": 2},
                "slice": {"kind": "Broadcast", "size": 8},
                "element": {"kind": "Symbol", "symbol": "Hidden", "size": 128},
            },
        },
        "body": [
            {"kind": "Empty", "out": 3},
            {
                "kind": "Branch",
                "axis": "Row",
                "threshold": 32,
                "inputs": [0, 1, 2, 3],
                "merges": [{"then_val": 7, "else_val": 8, "out": 9}],
                "then_body": [
                    {
                        "kind": "Fold",
                        "axis": "Layer",
                        "tile": None,
                        "start": {"kind": "Start", "axis": "Layer", "off": 0},
                        "end": {"kind": "End", "axis": "Layer", "off": 0},
                        "var": "l",
                        "carries": [{"init": 3, "param": 6, "result": 6, "out": 7}],
                        "body": [
                            {
                                "kind": "Op",
                                "id": 0,
                                "op": "Transfer",
                                "params": [],
                                "method": {"kind": "Tdma"},
                                "args": [
                                    {"kind": "Val", "val": 1},
                                    {
                                        "kind": "Idx",
                                        "index": {"kind": "Loop", "var": "l", "off": 0},
                                    },
                                ],
                                "outs": [4],
                                "aliases": [],
                            },
                            {
                                "kind": "Op",
                                "id": 1,
                                "op": "Normalize",
                                "params": [
                                    {"kind": "Axis", "axis": {"symbol": "Hidden", "size": 128}},
                                    {"kind": "Int", "value": 897988541},
                                    {
                                        "kind": "Mapping",
                                        "mapping": {"kind": "Broadcast", "size": 8},
                                    },
                                ],
                                "method": {"kind": "Direct", "tu": "Main"},
                                "args": [{"kind": "Val", "val": 6}, {"kind": "Val", "val": 4}],
                                "outs": [5],
                                "aliases": [],
                            },
                        ],
                    }
                ],
                "else_body": [
                    {
                        "kind": "Op",
                        "id": 2,
                        "op": "Contract",
                        "params": [
                            {
                                "kind": "Tensor",
                                "tensor": {
                                    "kind": "Dm",
                                    "scalar": "bf16",
                                    "chip": {"kind": "Broadcast", "size": 1},
                                    "cluster": {"kind": "Broadcast", "size": 2},
                                    "slice": {"kind": "Broadcast", "size": 8},
                                    "element": {"kind": "Symbol", "symbol": "Hidden", "size": 128},
                                },
                            }
                        ],
                        "method": {
                            "kind": "Switch",
                            "tu": "Main",
                            "switch": {"kind": "Broadcast1", "slice1": 8, "slice0": 1},
                        },
                        "args": [
                            {"kind": "Val", "val": 3},
                            {"kind": "Val", "val": 0},
                            {"kind": "Val", "val": 2},
                        ],
                        "outs": [8],
                        "aliases": [[0, 0]],
                    }
                ],
            },
        ],
    }
    ir = sc.ScheduleIr.model_validate_json(json.dumps(raw))
    assert isinstance(ir.check(), Ok)
    assert ir.values[sc.ValId(3)] == ir.values[sc.ValId(6)]
    assert '"name"' not in ir.model_dump_json()

    rust = em.emit_rust(ir)
    assert "s.empty::<mapping::V3Dm>()" in rust
    assert "s.branch(" in rust
    assert "s.fold(layers" in rust
    assert "Transfer::<mapping::V4Trf, Tdma>::new()" in rust
    assert "Contract::<mapping::V3Dm, Switch<Main>>::new()" in rust
    assert "(v3, &v0, &v2)" in rust

    # Stray `name` field on ValueType is refused fail-closed by `extra="forbid"`
    bad_raw = json.loads(json.dumps(raw))
    bad_raw["values"]["0"]["name"] = "legacy"
    with pytest.raises(ValidationError):
        sc.ScheduleIr.model_validate_json(json.dumps(bad_raw))


def test_memory_monoid_laws() -> None:
    """`work.Memory` satisfies monoid identity/associativity and componentwise `max`."""
    zero = work.Memory()
    a = work.Memory(dm=1024, slice_dm=128, trf=4096, vrf=256)
    b = work.Memory(dm=2048, slice_dm=64, trf=8192, vrf=512)
    c = work.Memory(dm=512, slice_dm=256, trf=2048, vrf=128)
    assert a.combine(zero) == a
    assert zero.combine(a) == a
    assert a.combine(b).combine(c) == a.combine(b.combine(c))
    assert a.max(b) == work.Memory(dm=2048, slice_dm=128, trf=8192, vrf=512)


def test_tensor_axis_relayout_insert_and_remove_transfer() -> None:
    """`Relayout`, `InsertTransfer` (multi-consumer), and `RemoveTransfer` preserve SSA."""
    mach = Machine()
    values: dict[sc.ValId, sc.ValueType] = {
        sc.ValId(0): make_hbm(),
        sc.ValId(1): make_scaled_hbm(),
        sc.ValId(2): make_dm(),
        sc.ValId(3): make_dm(),
        sc.ValId(4): make_dm(),
    }
    base = sc.ScheduleIr(
        family="tensor::axis",
        chips=1,
        inputs=(sc.ValId(0), sc.ValId(1)),
        outputs=(sc.ValId(4),),
        values=values,
        body=(
            sc.Op(
                id=sc.OpId(0),
                op="Norm",
                method=mt.DirectMethod(tu=work.ComputeUnit.MAIN),
                args=(sc.Val(val=sc.ValId(0)),),
                outs=(sc.ValId(2),),
            ),
            sc.Op(
                id=sc.OpId(1),
                op="ProjA",
                method=mt.DirectMethod(tu=work.ComputeUnit.MAIN),
                args=(sc.Val(val=sc.ValId(2)), sc.Val(val=sc.ValId(1))),
                outs=(sc.ValId(3),),
            ),
            sc.Op(
                id=sc.OpId(2),
                op="ProjB",
                method=mt.DirectMethod(tu=work.ComputeUnit.MAIN),
                args=(sc.Val(val=sc.ValId(2)), sc.Val(val=sc.ValId(3))),
                outs=(sc.ValId(4),),
            ),
        ),
    )
    assert isinstance(base.check(), Ok)

    # Relayout: DM -> SliceFactor 16, then InsertTransfer
    repacked = make_dm(sl=16)
    sw = mt.SwitchMethod(tu=work.ComputeUnit.MAIN, switch=mt.Forwarding())
    res = rw.replay(
        base,
        (
            rw.Relayout(val=sc.ValId(2), layout=repacked),
            rw.InsertTransfer(
                producer=sc.ValId(2),
                consumers=(sc.OpId(1), sc.OpId(2)),
                val=sc.ValId(5),
                layout=make_dm(sl=8),
                method=sw,
            ),
        ),
        target=mach,
    )
    assert isinstance(res, Ok)
    ir1 = res.value.value
    assert isinstance(ir1.check(), Ok)
    assert len(res.value.steps) == 2
    ops = [st for st in ir1.body if isinstance(st, sc.Op)]
    assert [op.op for op in ops] == ["Norm", "Transfer", "ProjA", "ProjB"]
    assert ops[1].id == sc.OpId(3)
    assert ops[2].args[0] == sc.Val(val=sc.ValId(5))
    assert ops[3].args[0] == sc.Val(val=sc.ValId(5))

    # RemoveTransfer rejects mismatched layouts, succeeds once layouts match via `==`
    bad_rm = rw.apply(ir1, rw.RemoveTransfer(op_id=sc.OpId(3)))
    assert isinstance(bad_rm, Err)
    match_res = rw.replay(
        ir1,
        (
            rw.Relayout(val=sc.ValId(5), layout=repacked),
            rw.RemoveTransfer(op_id=sc.OpId(3)),
        ),
        target=mach,
    )
    assert isinstance(match_res, Ok)
    ir2 = match_res.value.value
    assert isinstance(ir2.check(), Ok)
    assert [st.id for st in ir2.body if isinstance(st, sc.Op)] == [
        sc.OpId(0),
        sc.OpId(1),
        sc.OpId(2),
    ]
    assert sc.ValId(5) not in ir2.values

    # Relayout rejects TRF overflow on RNGD
    huge_trf = sc.Trf(
        scalar=BF16,
        chip=ONE,
        cluster=CL2,
        slice=SL8,
        lane=mapping.Broadcast(size=8),
        element=mapping.Broadcast(size=16384),
    )
    assert isinstance(rw.apply(base, rw.Relayout(sc.ValId(2), huge_trf), target=mach), Err)


def test_method_axis_route_and_contract_guard() -> None:
    """`Route` updates legal methods and refuses `Sub`/DMA on `Contract` via `Err`."""
    base = make_tiled_loop_ir()
    ok = rw.apply(
        base,
        rw.Route(
            op_id=sc.OpId(1),
            method=mt.SwitchMethod(
                tu=work.ComputeUnit.MAIN, switch=mt.Broadcast1(slice1=4, slice0=2)
            ),
        ),
    )
    assert isinstance(ok, Ok)
    assert isinstance(ok.value.check(), Ok)

    bad_sub = rw.apply(
        base, rw.Route(op_id=sc.OpId(1), method=mt.DirectMethod(tu=work.ComputeUnit.SUB))
    )
    assert isinstance(bad_sub, Err)
    assert "Main" in bad_sub.error.reason

    bad_dma = rw.apply(base, rw.Route(op_id=sc.OpId(1), method=mt.TdmaMethod()))
    assert isinstance(bad_dma, Err)


def test_sequence_tile_and_split() -> None:
    """`Tile` rescales loop-local layouts and `Split` tiles or sub-tiles cleanly."""
    mach = Machine()
    base = make_tiled_loop_ir()
    tiled = rw.apply(base, rw.Tile(axis="Row", factor=32), target=mach)
    assert isinstance(tiled, Ok)
    ir_t = tiled.value
    assert isinstance(ir_t.check(), Ok)
    fold = next(st for st in ir_t.body if isinstance(st, sc.Fold))
    assert fold.tile == 32
    assert ir_t.values[sc.ValId(4)].axis_sizes()["RowTile"] == 32
    assert ir_t.values[sc.ValId(0)].axis_sizes()["Row"] == 64  # HBM untouched

    # Sub-tile 32 -> 16
    sub = rw.apply(ir_t, rw.Split(axis="Row", factor=16, inner_axis="RowInner"))
    assert isinstance(sub, Ok)
    assert isinstance(sub.value.check(), Ok)
    outer_f = next(st for st in sub.value.body if isinstance(st, sc.Fold))
    assert len(outer_f.body) == 1 and isinstance(outer_f.body[0], sc.Fold)
    assert outer_f.body[0].axis == "RowInner" and outer_f.body[0].tile == 16

    # Reject non-divisor sub-tile
    assert isinstance(rw.apply(ir_t, rw.Split(axis="Row", factor=12)), Err)

    # Untiled Fold -> Split into tiled Fold
    untiled = sc.ScheduleIr(
        family="untiled",
        chips=1,
        inputs=(sc.ValId(0),),
        outputs=(sc.ValId(2),),
        values={sc.ValId(0): make_dm(), sc.ValId(1): make_dm(), sc.ValId(2): make_dm()},
        body=(
            sc.Fold(
                axis="Seq",
                start=sc.Start(axis="Seq"),
                end=sc.End(axis="Seq"),
                var="s",
                carries=(
                    sc.Carry(
                        init=sc.ValId(0), param=sc.ValId(1), result=sc.ValId(1), out=sc.ValId(2)
                    ),
                ),
                body=(),
            ),
        ),
    )
    sp = rw.apply(untiled, rw.Split(axis="Seq", factor=8))
    assert isinstance(sp, Ok)
    assert isinstance(sp.value.body[0], sc.Fold) and sp.value.body[0].tile == 8


def test_sequence_fission_fuse_interchange_elide() -> None:
    """`Fission`, `Fuse`, `Interchange`, and `Elide` preserve SSA and reject illegal cases."""
    values: dict[sc.ValId, sc.ValueType] = {sc.ValId(i): make_dm() for i in range(9)}
    base = sc.ScheduleIr(
        family="loop::nest",
        chips=1,
        inputs=(sc.ValId(0), sc.ValId(1)),
        outputs=(sc.ValId(6), sc.ValId(7)),
        values=values,
        body=(
            sc.Fold(
                axis="Row",
                tile=16,
                start=sc.Start(axis="Row"),
                end=sc.End(axis="Row"),
                var="r",
                carries=(
                    sc.Carry(
                        init=sc.ValId(0), param=sc.ValId(2), result=sc.ValId(4), out=sc.ValId(6)
                    ),
                    sc.Carry(
                        init=sc.ValId(1), param=sc.ValId(3), result=sc.ValId(5), out=sc.ValId(7)
                    ),
                ),
                body=(
                    sc.Op(
                        id=sc.OpId(0),
                        op="OpA",
                        method=mt.DirectMethod(tu=work.ComputeUnit.MAIN),
                        args=(sc.Val(val=sc.ValId(2)), sc.Idx(index=sc.Loop(var="r"))),
                        outs=(sc.ValId(4),),
                    ),
                    sc.Op(
                        id=sc.OpId(1),
                        op="OpB",
                        method=mt.DirectMethod(tu=work.ComputeUnit.MAIN),
                        args=(sc.Val(val=sc.ValId(3)), sc.Idx(index=sc.Loop(var="r"))),
                        outs=(sc.ValId(5),),
                    ),
                ),
            ),
        ),
    )
    assert isinstance(base.check(), Ok)

    # Fission at cut=1 -> two Folds, then Fuse back -> one Fold
    fis_fuse = rw.replay(base, (rw.Fission(axis="Row", cut=1), rw.Fuse(axis="Row")))
    assert isinstance(fis_fuse, Ok)
    assert isinstance(fis_fuse.value.value.check(), Ok)
    assert len(fis_fuse.value.value.body) == 1
    assert isinstance(fis_fuse.value.value.body[0], sc.Fold)
    assert len(fis_fuse.value.value.body[0].body) == 2

    # Elide when Row == 16 (1 trip), reject when Row == 32 (2 trips)
    assert isinstance(rw.apply(base, rw.Elide(axis="Row"), bounds={"Row": 32}), Err)
    elided = rw.apply(base, rw.Elide(axis="Row"), bounds={"Row": 16})
    assert isinstance(elided, Ok)
    assert isinstance(elided.value.check(), Ok)
    assert all(isinstance(st, sc.Op) for st in elided.value.body)
    assert elided.value.outputs == (sc.ValId(4), sc.ValId(5))

    # Interchange nested Fold(Outer) -> Fold(Inner)
    nested = sc.ScheduleIr(
        family="nest",
        chips=1,
        inputs=(sc.ValId(0),),
        outputs=(sc.ValId(3),),
        values={sc.ValId(i): make_dm() for i in range(5)},
        body=(
            sc.Fold(
                axis="Outer",
                start=sc.Start(axis="Outer"),
                end=sc.End(axis="Outer"),
                var="o",
                carries=(
                    sc.Carry(
                        init=sc.ValId(0), param=sc.ValId(1), result=sc.ValId(4), out=sc.ValId(3)
                    ),
                ),
                body=(
                    sc.Fold(
                        axis="Inner",
                        start=sc.Start(axis="Inner"),
                        end=sc.End(axis="Inner"),
                        var="i",
                        carries=(
                            sc.Carry(
                                init=sc.ValId(1),
                                param=sc.ValId(2),
                                result=sc.ValId(2),
                                out=sc.ValId(4),
                            ),
                        ),
                        body=(),
                    ),
                ),
            ),
        ),
    )
    swapped = rw.apply(nested, rw.Interchange(outer="Outer", inner="Inner"))
    assert isinstance(swapped, Ok)
    assert isinstance(swapped.value.check(), Ok)
    assert isinstance(swapped.value.body[0], sc.Fold) and swapped.value.body[0].axis == "Inner"
    assert isinstance(swapped.value.body[0].body[0], sc.Fold)
    assert swapped.value.body[0].body[0].axis == "Outer"


def test_sequence_reorder_hoist_shift_and_emit_rust() -> None:
    """`Reorder`, `Hoist`, `Shift` (`1+n+1`), and `emit_rust` work end-to-end."""
    # Hoist + Reorder
    ir_h = sc.ScheduleIr(
        family="hoist::demo",
        chips=1,
        inputs=(sc.ValId(0), sc.ValId(1)),
        outputs=(sc.ValId(5),),
        values={sc.ValId(i): make_dm() for i in range(6)},
        body=(
            sc.Fold(
                axis="Layer",
                start=sc.Start(axis="Layer"),
                end=sc.End(axis="Layer"),
                var="l",
                carries=(
                    sc.Carry(
                        init=sc.ValId(0), param=sc.ValId(2), result=sc.ValId(4), out=sc.ValId(5)
                    ),
                ),
                body=(
                    sc.Op(
                        id=sc.OpId(0),
                        op="InvLoad",
                        method=mt.TdmaMethod(),
                        args=(sc.Val(val=sc.ValId(1)),),
                        outs=(sc.ValId(3),),
                    ),
                    sc.Op(
                        id=sc.OpId(1),
                        op="Step",
                        method=mt.DirectMethod(tu=work.ComputeUnit.MAIN),
                        args=(
                            sc.Val(val=sc.ValId(2)),
                            sc.Val(val=sc.ValId(3)),
                            sc.Idx(index=sc.Loop(var="l")),
                        ),
                        outs=(sc.ValId(4),),
                    ),
                ),
            ),
        ),
    )
    assert isinstance(rw.apply(ir_h, rw.Hoist(op_id=sc.OpId(1), axis="Layer")), Err)
    hoisted = rw.apply(ir_h, rw.Hoist(op_id=sc.OpId(0), axis="Layer"))
    assert isinstance(hoisted, Ok)
    assert isinstance(hoisted.value.check(), Ok)
    assert isinstance(hoisted.value.body[0], sc.Op) and hoisted.value.body[0].id == sc.OpId(0)

    # Reorder independent ops vs rejecting dependency inversion
    ir_r = sc.ScheduleIr(
        family="reorder::demo",
        chips=1,
        inputs=(sc.ValId(0),),
        outputs=(sc.ValId(3),),
        values={sc.ValId(i): make_dm() for i in range(4)},
        body=(
            sc.Op(
                id=sc.OpId(0),
                op="A",
                method=mt.DirectMethod(tu=work.ComputeUnit.MAIN),
                args=(sc.Val(val=sc.ValId(0)),),
                outs=(sc.ValId(1),),
            ),
            sc.Op(
                id=sc.OpId(1),
                op="B",
                method=mt.DirectMethod(tu=work.ComputeUnit.MAIN),
                args=(sc.Val(val=sc.ValId(0)),),
                outs=(sc.ValId(2),),
            ),
            sc.Op(
                id=sc.OpId(2),
                op="C",
                method=mt.DirectMethod(tu=work.ComputeUnit.MAIN),
                args=(sc.Val(val=sc.ValId(1)), sc.Val(val=sc.ValId(2))),
                outs=(sc.ValId(3),),
            ),
        ),
    )
    ok_ord = rw.apply(ir_r, rw.Reorder(scope="", order=(sc.OpId(1), sc.OpId(0), sc.OpId(2))))
    assert isinstance(ok_ord, Ok)
    bad_ord = rw.apply(ir_r, rw.Reorder(scope="", order=(sc.OpId(2), sc.OpId(0), sc.OpId(1))))
    assert isinstance(bad_ord, Err)

    # Shift (1+n+1) + emit_rust
    base = make_tiled_loop_ir()
    shifted = rw.apply(base, rw.Shift(axis="Row", shifts=((sc.OpId(0), 1),)))
    assert isinstance(shifted, Ok)
    ir_s = shifted.value
    assert isinstance(ir_s.check(), Ok)
    rust_src = em.emit_rust(ir_s)
    assert "let tiles = rows.tiled::<16>();" in rust_src
    assert "Range { start: tiles.start, end: tiles.end - 1 }" in rust_src
    assert "tiles.start" in rust_src
    assert "tiles.end - 1" in rust_src
    assert "Transfer::<mapping::" in rust_src
    assert "TileLoad" not in rust_src and "TileStore" not in rust_src and "HbmTile" not in rust_src
    # Op(1) has aliases=((0, 0),) -> arg 0 by value, args 1 & 2 by &
    assert "(v3, &v4, &v1)" in rust_src


def test_visa_ir_loader_projects_op_ids_and_static_memory(tmp_path: Path) -> None:
    """`load_visa_ir` projects scoped `"op:{id}"` commands onto `OpId` with `Memory` budgets."""
    visa_doc = {
        "functions": {
            "sample_fn": {
                "body": [
                    {
                        "metadata": {"operator": {"scopes": ["outer", "op:0"]}},
                        "kind": {
                            "TensorOp": {
                                "Dma": {
                                    "args": {
                                        "input_buffer_type": "Dram",
                                        "output_buffer_type": "Dm",
                                        "input_element_type": "BFloat16",
                                        "output_element_type": "BFloat16",
                                        "input_shape": {
                                            "region": "Dram",
                                            "mappings": {
                                                "Element": {"Symbol": {"symbol": "X", "size": 256}}
                                            },
                                        },
                                        "output_shape": {
                                            "region": "Dm",
                                            "mappings": {
                                                "Slice": {"Broadcast": {"size": 8}},
                                                "Element": {"Symbol": {"symbol": "X", "size": 256}},
                                            },
                                        },
                                    },
                                    "output": {"Fresh": 1},
                                }
                            }
                        },
                    }
                ]
            }
        },
        "launches": [["sample_fn", {"chip": 1}]],
    }
    p = tmp_path / "sample.visa.json"
    p.write_text(json.dumps(visa_doc), encoding="utf-8")
    res = load_visa_ir(p)
    assert isinstance(res, Ok)
    vir = res.value
    assert vir.function == "sample_fn"
    assert vir.chips == 1
    assert set(vir.ops) == {sc.OpId(0)}
    assert len(vir.ops[sc.OpId(0)].items) == 1
    assert vir.static == work.Memory()
    assert isinstance(load_visa_ir(tmp_path / "missing.json"), Err)


def test_trace_parser_scopes_and_lost_hits_rejection() -> None:
    """`parse_trace` extracts `scope=op:{id}` / `scope=outer/op:7` windows and rejects drops."""
    tsv = "\n".join(
        (
            "attempted=3\tbegin_cycle=1000\tcluster=0\tdur=2000\tend_cycle=3000\tkernel=k\tkind=task\tname=Task\trecorded=3",
            "begin_cycle=1100\tcluster=0\tdur=400\tend_cycle=1500\tkernel=k\tkind=dma\tname=DMA\tscope=op:42",
            "begin_cycle=1500\tcluster=0\tdur=600\tend_cycle=2100\tkernel=k\tkind=main\tname=Main\tscope=outer/op:7",
            "begin_cycle=1200\tcluster=1\tdur=500\tend_cycle=1700\tkernel=k\tkind=dma\tname=DMA\tscopes=a/op:42",
        )
    )
    res = parse_trace(tsv, clock_hz=2.0e9)
    assert isinstance(res, Ok)
    tr = res.value
    assert tr.kernel == "k"
    assert tr.total.microseconds == pytest.approx(1.0)
    assert tr.tasks == 1
    assert len(tr.spans) == 3
    assert [w.op for w in tr.windows] == [sc.OpId(7), sc.OpId(42)]
    assert tr.windows[0].elapsed.microseconds == pytest.approx(0.3)
    assert tr.windows[1].elapsed.microseconds == pytest.approx(0.25)

    # Rejects lost_hits > 0 and attempted > recorded
    dropped_1 = "begin_cycle=0\tend_cycle=100\tdur=100\tkind=task\tlost_hits=2"
    dropped_2 = "attempted=10\trecorded=9\tbegin_cycle=0\tend_cycle=100\tdur=100\tkind=task"
    r1, r2 = parse_trace(dropped_1), parse_trace(dropped_2)
    assert isinstance(r1, Err) and isinstance(r1.error, TraceError)
    assert isinstance(r2, Err) and isinstance(r2.error, TraceError)


def test_zero_raise_in_ir_modules() -> None:
    """Canonical IR modules use `Result` exclusively and never execute `raise`."""
    pkg = ROOT / "furiosa_opt_scheduler"
    ir_files = (
        pkg / "ir/schedule/algebra.py",
        pkg / "ir/schedule/tensors.py",
        pkg / "ir/schedule/values.py",
        pkg / "ir/schedule/ir.py",
        pkg / "ir/schedule/unquote.py",
        *sorted((pkg / "ir/schedule/rewrite").glob("*.py")),
        pkg / "ir/visa/ir.py",
        *sorted((pkg / "ir/trace").glob("*.py")),
    )
    offenders: list[str] = []
    for path in ir_files:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Raise):
                offenders.append(f"{path.relative_to(ROOT)}:{node.lineno}")
    assert not offenders, f"IR modules must use Result, not raise: {offenders}"


def test_stmt_algebra_op_tags_and_trace_union() -> None:
    """Generic `Stmt` algebra, `op_tag`/`parse_op_id`, `OpName`, and `TraceKind` invariants."""
    ir = make_tiled_loop_ir()
    ops = tuple(alg.iter_ops(ir.body))
    assert [op.id for op in ops] == [sc.OpId(0), sc.OpId(1)]
    assert ops[0].is_transfer and not ops[0].is_contract and ops[0].tag == "op:0"
    assert ops[1].is_contract and not ops[1].is_transfer and ops[1].tag == "op:1"
    assert sc.parse_op_id(sc.op_tag(sc.OpId(42))) == sc.OpId(42)
    assert sc.parse_op_id("op:abc") is None
    assert sc.extract_op_tag(("outer", "op:9", "op:3")) == "op:9"

    count = alg.fold_stmts(ir.body, 0, lambda acc, _st: acc + 1)
    assert count == 4

    short = alg.rewrite_stmts_result(
        ir.body,
        lambda st: Err("stop") if isinstance(st, sc.Op) and st.id == sc.OpId(1) else Ok(None),
    )
    assert short == Err("stop")

    assert union_length([(10, 30), (20, 40), (50, 60)]) == 40
    tsv = "\n".join(
        (
            f"begin_cycle=0\tend_cycle=200\tdur=200\tkind={TraceKind.TASK}\tcluster=0",
            "begin_cycle=0\tend_cycle=50\tdur=50\tkind=dma\tcluster=0\tscope=op:0",
            "begin_cycle=100\tend_cycle=150\tdur=50\tkind=dma\tcluster=0\tscope=op:0",
            f"begin_cycle=50\tend_cycle=200\tdur=150\tkind={TraceKind.SYNC}\tcluster=0\tscope=op:0",
        )
    )
    tr_res = parse_trace(tsv, clock_hz=1.0e6)
    assert isinstance(tr_res, Ok)
    assert len(tr_res.value.windows) == 1
    assert tr_res.value.windows[0].elapsed.microseconds == pytest.approx(100.0)


def test_visa_statement_kind_discriminated_union_variants() -> None:
    """`RawStatementKind` parses externally-tagged VISA statements into typed union variants."""
    samples: tuple[tuple[dict[str, object], type[object]], ...] = (
        ({"kind": {"Alias": {"var": 1, "src": 0}}}, vs.RawAlias),
        ({"kind": {"AliasMut": {"var": 2, "src": 1}}}, vs.RawAlias),
        ({"kind": {"Decl": {"var": 3, "element_type": "BFloat16"}}}, vs.RawDecl),
        ({"kind": {"TensorOp": {"Dma": {"output": 4}}}}, vs.RawTensorOpStmt),
        ({"kind": {"ScalarFromTensor": {"tensor": 4}}}, vs.RawScalarFromTensor),
        ({"kind": {"Return": {"values": [4]}}}, vs.RawReturn),
        ({"kind": {"For": {"count": 2, "inner": []}}}, vs.RawFor),
        ({"kind": {"Branch": {"then_branch": [], "else_branch": []}}}, vs.RawBranch),
        ({"kind": {"ScalarOp": {"op": "Add"}}}, vs.RawOtherStmt),
        ({"kind": "Nop"}, vs.RawOtherStmt),
    )
    for payload, expected in samples:
        stmt = vs.RawStatement.model_validate(payload)
        assert isinstance(stmt.kind, expected)
    alias_mut = vs.RawStatement.model_validate({"kind": {"AliasMut": {"var": 2, "src": 1}}})
    assert isinstance(alias_mut.kind, vs.RawAlias) and alias_mut.kind.kind == "AliasMut"
    other = vs.RawStatement.model_validate({"kind": {"ScalarLoad": {"var": 9}}})
    assert isinstance(other.kind, vs.RawOtherStmt) and other.kind.tag == "ScalarLoad"


def test_graph_rustworkx_deterministic_semantics() -> None:
    """`structures.graph` preserves exact DFS back-edge removal, tie-breaking, and DAG DP."""
    assert break_cycles([("a", "a"), ("a", "b"), ("a", "c"), ("b", "c"), ("c", "a")]) == (
        ("a", "b"),
        ("a", "c"),
        ("b", "c"),
    )
    assert toposort(["c", "a", "b", "d"], [("a", "d"), ("c", "b")]) == ("c", "a", "b", "d")
    assert toposort(["x", "y", "z"], [("y", "z"), ("z", "y")]) == ("x", "y", "z")
    assert reachable(["a", "solo"], [("a", "b"), ("b", "c"), ("d", "e")]) == frozenset(
        {"a", "b", "c", "solo"}
    )
    assert reachability([("a", "b"), ("b", "c"), ("d", "e")]) == {
        "a": frozenset({"a", "b", "c"}),
        "b": frozenset({"b", "c"}),
        "d": frozenset({"d", "e"}),
    }
    weights = {"a": 2.5, "b": 3.0, "c": 1.5, "d": 4.0}
    lp = longest_path(
        ["a", "b", "c", "d"], [("a", "b"), ("b", "c"), ("a", "d")], lambda n: weights[n]
    )
    assert lp == pytest.approx(7.0)
    neg = {"a": -2.0, "b": -5.0}
    assert longest_path(["a", "b"], [("a", "b")], lambda n: neg[n]) == pytest.approx(-2.0)
    assert longest_path([], [], lambda _: 1.0) == 0.0


def test_unquote_branch_preserves_fold_axis_order() -> None:
    """Wrapping a `Fold(Layer)` inside a `Branch(Row)` keeps `(layers, rows)` parameter order."""
    dm = make_dm()
    fold = sc.Fold(
        axis="Layer",
        start=sc.Start(axis="Layer"),
        end=sc.End(axis="Layer"),
        var="l",
        carries=(
            sc.Carry(init=sc.ValId(0), param=sc.ValId(1), result=sc.ValId(1), out=sc.ValId(2)),
        ),
        body=(),
    )
    ir = sc.ScheduleIr(
        family="branch::axis_order",
        chips=1,
        inputs=(sc.ValId(0),),
        outputs=(sc.ValId(4),),
        values={sc.ValId(i): dm for i in range(5)},
        body=(
            sc.Branch(
                axis="Row",
                threshold=16,
                inputs=(sc.ValId(0),),
                merges=(sc.Merge(then_val=sc.ValId(2), else_val=sc.ValId(3), out=sc.ValId(4)),),
                then_body=(fold,),
                else_body=(
                    fold.model_copy(
                        update={
                            "carries": (
                                sc.Carry(
                                    init=sc.ValId(0),
                                    param=sc.ValId(1),
                                    result=sc.ValId(1),
                                    out=sc.ValId(3),
                                ),
                            )
                        }
                    ),
                ),
            ),
        ),
    )
    rs = em.emit_rust(ir)
    assert rs.index("layers: Range<Layer>") < rs.index("rows: Range<Row>")


def test_tile_introduces_sum_reduce_fold() -> None:
    """`Tile(..., span=...)` wraps a flat `SumReduce` `Contract` span in `Fold` + `Zero` + `Add`."""
    k_sym = mapping.Symbol(symbol="Inter", size=128)
    r_sym = mapping.Symbol(symbol="RowTile", size=16)
    h_sym = mapping.Symbol(symbol="Hidden", size=64)
    c1, s1 = mapping.Broadcast(size=1), mapping.Broadcast(size=1)
    act_t = sc.Dm(
        scalar=Scalar.BF16,
        chip=c1,
        cluster=c1,
        slice=s1,
        element=mapping.Pair(left=r_sym, right=k_sym),
    )
    w_t = sc.Dm(
        scalar=Scalar.BF16,
        chip=c1,
        cluster=c1,
        slice=s1,
        element=mapping.Pair(left=h_sym, right=k_sym),
    )
    out_t = sc.Dm(
        scalar=Scalar.BF16,
        chip=c1,
        cluster=c1,
        slice=s1,
        element=mapping.Pair(left=r_sym, right=h_sym),
    )
    op = sc.Op(
        id=sc.OpId(0),
        op=sc.OpName.CONTRACT,
        method=mt.DirectMethod(tu=mt.ComputeUnit.MAIN),
        args=(sc.Val(val=sc.ValId(0)), sc.Val(val=sc.ValId(1))),
        outs=(sc.ValId(2),),
    )
    ir = sc.ScheduleIr(
        family="test::intro_fold",
        chips=1,
        inputs=(sc.ValId(0), sc.ValId(1)),
        outputs=(sc.ValId(2),),
        values={sc.ValId(0): act_t, sc.ValId(1): w_t, sc.ValId(2): out_t},
        body=(op,),
    )
    assert op_axis_role(op, ir, "Inter") is AxisRole.SUM_REDUCE
    assert "Inter" in candidate_fold_axes(ir)
    spans = find_tilable_spans(ir, "Inter")
    assert len(spans) == 1 and spans[0].op_ids == (sc.OpId(0),)
    tiled = rw.apply(ir, rw.Tile("Inter", 64, span=spans[0].op_ids))
    assert isinstance(tiled, Ok)
    rs = em.emit_rust(tiled.value)
    assert "Range::<ReduceTile>::new(Inter::SIZE)" in rs
    assert "Zero::" in rs and "Add::new()" in rs and "s.fold(" in rs
