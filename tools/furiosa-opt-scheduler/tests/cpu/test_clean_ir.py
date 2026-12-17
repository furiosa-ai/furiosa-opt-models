"""TDD suite for clean `ScheduleIr`, 3-axis `rewrites`, `emit_rust`, `VisaIr`, and `Trace`."""

from __future__ import annotations

import ast
import json
from pathlib import Path

import pytest

from furiosa_opt_scheduler.ir import mapping, work
from furiosa_opt_scheduler.ir.schedule import emit_rust as em
from furiosa_opt_scheduler.ir.schedule import ir as sc
from furiosa_opt_scheduler.ir.schedule import layout as ly
from furiosa_opt_scheduler.ir.schedule import method as mt
from furiosa_opt_scheduler.ir.schedule import rewrites as rw
from furiosa_opt_scheduler.ir.trace import TraceError, parse_trace
from furiosa_opt_scheduler.ir.visa.ir import load_visa_ir
from furiosa_opt_scheduler.machine import Machine
from furiosa_opt_scheduler.result import Err, Ok

ROOT = Path(__file__).resolve().parents[2]
CLEAN_SCHEMA = ROOT / "schema" / "schedule-ir-clean.schema.json"
ONE = mapping.Broadcast(size=1)
CL2 = mapping.Broadcast(size=2)
SL8 = mapping.Broadcast(size=8)
BF16 = mapping.Scalar.BF16
FP8 = mapping.Scalar.F8E4M3


def make_dm(name: str, rows: int = 16, cols: int = 64, sl: int = 8) -> ly.DmTensor:
    """Builds a small DM tensor mapped over `(RowTile, Hidden)`."""
    el = mapping.Pair(
        left=mapping.Symbol(symbol="RowTile", size=rows),
        right=mapping.Symbol(symbol="Hidden", size=cols),
    )
    return ly.DmTensor(
        name=name, scalar=BF16, chip=ONE, cluster=CL2, slice=mapping.Broadcast(size=sl), element=el
    )


def make_hbm(name: str, rows: int = 64, cols: int = 64) -> ly.HbmTensor:
    """Builds a small HBM tensor mapped over `(Row, Hidden)`."""
    el = mapping.Pair(
        left=mapping.Symbol(symbol="Row", size=rows),
        right=mapping.Symbol(symbol="Hidden", size=cols),
    )
    return ly.HbmTensor(name=name, scalar=BF16, chip=ONE, element=el)


def make_scaled_hbm(name: str) -> sc.Scaled:
    """Builds an FP8 block-scaled HBM tensor pairing data and scale layouts."""
    return sc.Scaled(
        name=name,
        data=ly.HbmTensor(
            name=f"{name}_data",
            scalar=FP8,
            chip=ONE,
            element=mapping.Pair(
                left=mapping.Symbol(symbol="Row", size=64),
                right=mapping.Symbol(symbol="Hidden", size=128),
            ),
        ),
        scale=ly.HbmTensor(
            name=f"{name}_scale",
            scalar=BF16,
            chip=ONE,
            element=mapping.Stride(inner=mapping.Symbol(symbol="Hidden", size=128), stride=16),
        ),
    )


def make_tiled_loop_ir() -> sc.ScheduleIr:
    """Builds a tiled `Fold` with `Empty`, `Transfer`, `Contract`, and `Opaque` weights."""
    values: dict[sc.ValId, sc.ValueType] = {
        sc.ValId(0): make_hbm("x_hbm"),
        sc.ValId(1): sc.Opaque(name="weights", rust_type="BlockWeights"),
        sc.ValId(2): make_dm("acc_init"),
        sc.ValId(3): make_dm("acc_p"),
        sc.ValId(4): make_dm("x_dm"),
        sc.ValId(5): make_dm("acc_next"),
        sc.ValId(6): make_dm("acc_out"),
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
                    params=(sc.TensorParam(tensor=make_dm("x_dm")),),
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


def test_clean_schema_sot_and_validation() -> None:
    """`schema/schedule-ir-clean.schema.json` matches Pydantic SoT and `check()` catches defects."""
    assert CLEAN_SCHEMA.is_file()
    on_disk = json.loads(CLEAN_SCHEMA.read_text(encoding="utf-8"))
    expected = sc.ScheduleIr.model_json_schema()
    assert on_disk == expected
    assert json.loads(sc.export_schema()) == expected
    assert on_disk.get("additionalProperties") is False

    base = make_tiled_loop_ir()
    assert isinstance(base.check(), Ok)
    roundtrip = sc.ScheduleIr.model_validate_json(base.model_dump_json())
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
        values={sc.ValId(0): make_dm("a"), sc.ValId(1): make_dm("b")},
        body=(bad_op,),
    )
    res = bad_ir.check()
    assert isinstance(res, Err)
    assert "alias" in res.error.reason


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


def test_tensor_axis_set_insert_and_remove_transfer() -> None:
    """`SetTensor`, `InsertTransfer` (multi-consumer), and `RemoveTransfer` preserve SSA."""
    mach = Machine()
    values: dict[sc.ValId, sc.ValueType] = {
        sc.ValId(0): make_hbm("x_hbm"),
        sc.ValId(1): make_scaled_hbm("w_fp8"),
        sc.ValId(2): make_dm("h0"),
        sc.ValId(3): make_dm("h1"),
        sc.ValId(4): make_dm("out"),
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

    # SetTensor: DM -> SliceFactor 16, and Scaled update
    repacked = make_dm("h0_sl16", sl=16)
    sw = mt.SwitchMethod(tu=work.ComputeUnit.MAIN, switch=mt.Forwarding())
    res = rw.replay(
        base,
        (
            rw.SetTensor(val=sc.ValId(2), layout=repacked),
            rw.InsertTransfer(
                producer=sc.ValId(2),
                consumers=(sc.OpId(1), sc.OpId(2)),
                val=sc.ValId(5),
                layout=make_dm("h0_sw", sl=8),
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

    # RemoveTransfer rejects mismatched layouts, succeeds once layouts match
    bad_rm = rw.apply(ir1, rw.RemoveTransfer(op_id=sc.OpId(3)))
    assert isinstance(bad_rm, Err)
    match_res = rw.replay(
        ir1,
        (
            rw.SetTensor(val=sc.ValId(5), layout=repacked),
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

    # SetTensor rejects TRF overflow on RNGD
    huge_trf = ly.TrfTensor(
        name="too_big",
        scalar=BF16,
        chip=ONE,
        cluster=CL2,
        slice=SL8,
        lane=mapping.Broadcast(size=8),
        element=mapping.Broadcast(size=16384),
    )
    assert isinstance(rw.apply(base, rw.SetTensor(sc.ValId(2), huge_trf), target=mach), Err)


def test_method_axis_set_method_and_contract_guard() -> None:
    """`SetMethod` updates legal methods and refuses `Sub`/DMA on `Contract` via `Err`."""
    base = make_tiled_loop_ir()
    ok = rw.apply(
        base,
        rw.SetMethod(
            op_id=sc.OpId(1),
            method=mt.SwitchMethod(
                tu=work.ComputeUnit.MAIN, switch=mt.Broadcast1(slice1=4, slice0=2)
            ),
        ),
    )
    assert isinstance(ok, Ok)
    assert isinstance(ok.value.check(), Ok)

    bad_sub = rw.apply(
        base, rw.SetMethod(op_id=sc.OpId(1), method=mt.DirectMethod(tu=work.ComputeUnit.SUB))
    )
    assert isinstance(bad_sub, Err)
    assert "Main" in bad_sub.error.reason

    bad_dma = rw.apply(base, rw.SetMethod(op_id=sc.OpId(1), method=mt.TdmaMethod()))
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
        values={sc.ValId(0): make_dm("a"), sc.ValId(1): make_dm("p"), sc.ValId(2): make_dm("o")},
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
    values: dict[sc.ValId, sc.ValueType] = {sc.ValId(i): make_dm(f"v{i}") for i in range(9)}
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
        values={sc.ValId(i): make_dm(f"n{i}") for i in range(5)},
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


def test_sequence_reorder_hoist_shift_case_split_and_emit_rust() -> None:
    """`Reorder`, `Hoist`, `Shift` (`1+n+1`), `CaseSplit`, and `emit_rust` work end-to-end."""
    # Hoist + Reorder
    ir_h = sc.ScheduleIr(
        family="hoist::demo",
        chips=1,
        inputs=(sc.ValId(0), sc.ValId(1)),
        outputs=(sc.ValId(5),),
        values={sc.ValId(i): make_dm(f"t{i}") for i in range(6)},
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
        values={sc.ValId(i): make_dm(f"r{i}") for i in range(4)},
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

    # Shift (1+n+1) + CaseSplit + emit_rust
    base = make_tiled_loop_ir()
    shifted = rw.apply(base, rw.Shift(axis="Row", shifts=((sc.OpId(0), 1),)))
    assert isinstance(shifted, Ok)
    ir_s = shifted.value
    assert isinstance(ir_s.check(), Ok)
    rust_src = em.emit_rust(ir_s)
    assert "let tiles = rows.tiled::<16>();" in rust_src
    assert "tiles.start..tiles.end - 1" in rust_src
    assert "tiles.start" in rust_src
    assert "tiles.end - 1" in rust_src
    assert "Transfer::<mapping::" in rust_src
    assert "TileLoad" not in rust_src and "TileStore" not in rust_src and "HbmTile" not in rust_src
    # Op(1) has aliases=((0, 0),) -> arg 0 by value, args 1 & 2 by &
    assert "(acc_p, &x_dm, &weights)" in rust_src

    # CaseSplit after Shift
    branched = rw.apply(ir_s, rw.CaseSplit(axis="Row", threshold=32))
    assert isinstance(branched, Ok)
    assert isinstance(branched.value.check(), Ok)
    br_rust = em.emit_rust(branched.value)
    assert "s.branch(" in br_rust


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


def test_zero_raise_value_error_in_clean_ir_modules() -> None:
    """Clean IR modules use `Result` exclusively and never execute `raise`."""
    pkg = ROOT / "furiosa_opt_scheduler"
    clean_files = (
        pkg / "ir/schedule/values.py",
        pkg / "ir/schedule/ir.py",
        pkg / "ir/schedule/emit_rust.py",
        *sorted((pkg / "ir/schedule/rewrites").glob("*.py")),
        pkg / "ir/visa/ir.py",
        *sorted((pkg / "ir/trace").glob("*.py")),
    )
    offenders: list[str] = []
    for path in clean_files:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Raise):
                offenders.append(f"{path.relative_to(ROOT)}:{node.lineno}")
    assert not offenders, f"clean IR modules must use Result, not raise: {offenders}"
