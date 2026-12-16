"""Level 3 contracts for canonical v1 Typed SSA `SsaSchedule`, bridge, and `visa.Profile`."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from furiosa_opt_scheduler.ir import visa, work
from furiosa_opt_scheduler.ir.mapping import Broadcast, Pair, Scalar, Stride, Symbol
from furiosa_opt_scheduler.ir.schedule import (
    At,
    Branch,
    CrossoverReason,
    DirectMethod,
    Each,
    Index,
    Run,
    ScheduleIr,
    TdmaMethod,
    Tu,
    unquote_ssa,
)
from furiosa_opt_scheduler.ir.schedule import rewrite as rw
from furiosa_opt_scheduler.ir.schedule.bridge import to_schedule_ir, to_ssa
from furiosa_opt_scheduler.ir.schedule.layout import (
    DmTensor,
    DpeTensor,
    HbmTensor,
    SpmTensor,
    TrfTensor,
    VrfTensor,
)
from furiosa_opt_scheduler.ir.schedule.ssa import (
    BranchStep,
    CarryEdge,
    End,
    FoldStep,
    IndexRef,
    Loop,
    MergeEdge,
    OpStep,
    ScaledTensor,
    SsaSchedule,
    SsaTensor,
    Start,
    StepId,
    TensorRef,
    ValId,
    export_schema,
)
from furiosa_opt_scheduler.ir.visa.schema import RawOperatorMeta
from furiosa_opt_scheduler.result import Err, Ok

SCHEMA_PATH = Path(__file__).resolve().parents[2] / "schema" / "schedule-ir.schema.json"


def sample_ssa_schedule() -> SsaSchedule:
    """Builds a canonical v1 `SsaSchedule` covering all tensor layouts, fold, and branch."""
    chip = Broadcast(size=1)
    cl = Broadcast(size=2)
    sl = Broadcast(size=8)
    pe = Broadcast(size=4)
    row = Symbol(symbol="Row", size=64)
    hidden = Symbol(symbol="Hidden", size=128)
    tensors: dict[ValId, SsaTensor] = {
        ValId(0): HbmTensor(name="x_hbm", scalar=Scalar.BF16, chip=chip, element=row),
        ValId(1): ScaledTensor(
            name="w_fp8",
            data=HbmTensor(
                name="w_fp8_data",
                scalar=Scalar.F8E4M3,
                chip=chip,
                element=Pair(left=row, right=hidden),
            ),
            scale=HbmTensor(
                name="w_fp8_scale",
                scalar=Scalar.BF16,
                chip=chip,
                element=Stride(inner=hidden, stride=16),
            ),
        ),
        ValId(2): DmTensor(
            name="acc_init", scalar=Scalar.BF16, chip=chip, cluster=cl, slice=sl, element=row
        ),
        ValId(3): DmTensor(
            name="acc_param", scalar=Scalar.BF16, chip=chip, cluster=cl, slice=sl, element=row
        ),
        ValId(4): DmTensor(
            name="x_dm", scalar=Scalar.BF16, chip=chip, cluster=cl, slice=sl, element=row
        ),
        ValId(5): DmTensor(
            name="acc_next", scalar=Scalar.BF16, chip=chip, cluster=cl, slice=sl, element=row
        ),
        ValId(6): DmTensor(
            name="acc_out", scalar=Scalar.BF16, chip=chip, cluster=cl, slice=sl, element=row
        ),
        ValId(7): DmTensor(
            name="fast_out", scalar=Scalar.BF16, chip=chip, cluster=cl, slice=sl, element=row
        ),
        ValId(8): DmTensor(
            name="merged_out", scalar=Scalar.BF16, chip=chip, cluster=cl, slice=sl, element=row
        ),
        ValId(9): TrfTensor(
            name="trf_buf",
            scalar=Scalar.BF16,
            chip=chip,
            cluster=cl,
            slice=sl,
            lane=Broadcast(size=8),
            element=row,
        ),
        ValId(10): VrfTensor(
            name="vrf_buf", scalar=Scalar.BF16, chip=chip, cluster=cl, slice=sl, element=row
        ),
        ValId(11): SpmTensor(
            name="spm_buf", scalar=Scalar.BF16, chip=chip, cluster=cl, pe=pe, element=row
        ),
        ValId(12): DpeTensor(
            name="dpe_buf",
            scalar=Scalar.F8E4M3,
            chip=chip,
            cluster=cl,
            slice=sl,
            time=Broadcast(size=4),
            lane=Broadcast(size=8),
            packet=Broadcast(size=16),
        ),
    }
    fold = FoldStep(
        axis="Row",
        tile=16,
        start=Start(axis="Row", off=0),
        end=End(axis="Row", off=0),
        var="r",
        carries=(CarryEdge(init=ValId(2), param=ValId(3), result=ValId(5), out=ValId(6)),),
        body=(
            OpStep(
                id=StepId(0),
                op="Load",
                const_args=(("Tile", "16"),),
                method=TdmaMethod(),
                args=(TensorRef(val=ValId(0)), IndexRef(index=Loop(var="r", off=0))),
                outs=(ValId(4),),
            ),
            OpStep(
                id=StepId(1),
                op="Linear",
                const_args=(("K", "128"),),
                method=DirectMethod(tu=Tu.MAIN),
                args=(
                    TensorRef(val=ValId(4)),
                    TensorRef(val=ValId(1)),
                    TensorRef(val=ValId(3)),
                    IndexRef(index=Loop(var="r", off=1)),
                ),
                outs=(ValId(5),),
            ),
        ),
    )
    branch = BranchStep(
        axis="Row",
        threshold=32,
        inputs=(ValId(0), ValId(1), ValId(2)),
        merges=(MergeEdge(then_val=ValId(7), else_val=ValId(6), out=ValId(8)),),
        then_body=(
            OpStep(
                id=StepId(2),
                op="FastLinear",
                method=DirectMethod(tu=Tu.SUB),
                args=(
                    TensorRef(val=ValId(0)),
                    TensorRef(val=ValId(1)),
                    IndexRef(index=Start(axis="Row", off=0)),
                ),
                outs=(ValId(7),),
            ),
        ),
        else_body=(fold,),
    )
    return SsaSchedule(
        family="block",
        chips=1,
        inputs=(ValId(0), ValId(1), ValId(2)),
        outputs=(ValId(8),),
        tensors=tensors,
        body=(branch,),
    )


def test_schedule_ir_schema_matches_pydantic_sot() -> None:
    """`schema/schedule-ir.schema.json` matches `SsaSchedule.model_json_schema()` exactly."""
    assert SCHEMA_PATH.is_file(), f"missing schema SoT: {SCHEMA_PATH}"
    on_disk = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    expected = SsaSchedule.model_json_schema()
    assert on_disk == expected
    assert json.loads(export_schema()) == expected
    assert on_disk.get("additionalProperties") is False


def test_ssa_schedule_rejects_unknown_and_legacy_fields() -> None:
    """Canonical `SsaSchedule` rejects unknown keys, legacy `counts`/`reason`, and bad SSA refs."""
    base = json.loads(sample_ssa_schedule().model_dump_json())

    bad_fields: tuple[tuple[str, int | tuple[str, ...]], ...] = (
        ("unknown_key", 1),
        ("counts", ()),
        ("ranges", ()),
    )
    for bad_key, bad_val in bad_fields:
        payload = {**base, bad_key: bad_val}
        with pytest.raises(ValidationError):
            SsaSchedule.model_validate_json(json.dumps(payload))

    bad_ver = {**base, "schema_version": 2}
    with pytest.raises(ValidationError):
        SsaSchedule.model_validate_json(json.dumps(bad_ver))

    bad_branch = json.loads(sample_ssa_schedule().model_dump_json())
    bad_branch["body"][0]["reason"] = {"kind": "Crossover", "low_label": "a", "high_label": "b"}
    with pytest.raises(ValidationError):
        SsaSchedule.model_validate_json(json.dumps(bad_branch))

    dangling = json.loads(sample_ssa_schedule().model_dump_json())
    dangling["outputs"] = [999]
    with pytest.raises(ValidationError):
        SsaSchedule.model_validate_json(json.dumps(dangling))

    dup_step = json.loads(sample_ssa_schedule().model_dump_json())
    dup_step["body"][0]["then_body"][0]["id"] = 0
    with pytest.raises(ValidationError):
        SsaSchedule.model_validate_json(json.dumps(dup_step))


def test_ssa_schedule_roundtrip_and_scaled_tensor_algebra() -> None:
    """`SsaSchedule` JSON round-trips losslessly and `ScaledTensor` delegates layout algebra."""
    sched = sample_ssa_schedule()
    raw = sched.model_dump_json()
    assert SsaSchedule.model_validate_json(raw) == sched

    scaled = sched.tensors[ValId(1)]
    assert isinstance(scaled, ScaledTensor)
    assert scaled.axes() == frozenset({"Row", "Hidden"})
    assert scaled.axis_sizes() == {"Row": 64, "Hidden": 128}
    assert scaled.total_size() == scaled.data.total_size() + scaled.scale.total_size()
    assert scaled.per_chip_size() == scaled.data.per_chip_size() + scaled.scale.per_chip_size()
    assert scaled.slice_size() == scaled.data.slice_size() + scaled.scale.slice_size()
    rescaled = scaled.rescale("Row", 64, 32)
    assert isinstance(rescaled, ScaledTensor)
    assert rescaled.axis_sizes()["Row"] == 32


def test_ssa_schedule_decodes_externally_tagged_json() -> None:
    """`SsaSchedule` decodes externally-tagged JSON identically to internally-tagged JSON."""
    ext_payload = {
        "schema_version": 1,
        "family": "ext_block",
        "chips": 2,
        "inputs": [0, 1],
        "outputs": [3],
        "tensors": {
            "0": {
                "Hbm": {
                    "name": "x",
                    "scalar": "bf16",
                    "chip": {"Broadcast": {"size": 2}},
                    "element": {"Symbol": {"symbol": "Row", "size": 32}},
                }
            },
            "1": {
                "Scaled": {
                    "name": "w",
                    "data": {
                        "Hbm": {
                            "name": "w_d",
                            "scalar": "f8e4m3",
                            "chip": {"Broadcast": {"size": 2}},
                            "element": {"Symbol": {"symbol": "Row", "size": 32}},
                        }
                    },
                    "scale": {
                        "Hbm": {
                            "name": "w_s",
                            "scalar": "bf16",
                            "chip": {"Broadcast": {"size": 2}},
                            "element": {"Broadcast": {"size": 1}},
                        }
                    },
                }
            },
            "2": {
                "Dm": {
                    "name": "acc_p",
                    "scalar": "bf16",
                    "chip": {"Broadcast": {"size": 2}},
                    "cluster": {"Broadcast": {"size": 2}},
                    "slice": {"Broadcast": {"size": 4}},
                    "element": {"Symbol": {"symbol": "Row", "size": 32}},
                }
            },
            "3": {
                "Dm": {
                    "name": "acc_o",
                    "scalar": "bf16",
                    "chip": {"Broadcast": {"size": 2}},
                    "cluster": {"Broadcast": {"size": 2}},
                    "slice": {"Broadcast": {"size": 4}},
                    "element": {"Symbol": {"symbol": "Row", "size": 32}},
                }
            },
        },
        "body": [
            {
                "Fold": {
                    "axis": "Row",
                    "tile": 16,
                    "start": {"Start": {"axis": "Row", "off": 0}},
                    "end": {"End": {"axis": "Row", "off": -1}},
                    "var": "i",
                    "carries": [{"init": 0, "param": 2, "result": 3, "out": 3}],
                    "body": [
                        {
                            "Op": {
                                "id": 0,
                                "op": "Gemm",
                                "const_args": [["Tile", "16"]],
                                "method": {"Direct": {"tu": "Main"}},
                                "args": [
                                    {"Tensor": {"val": 2}},
                                    {"Tensor": {"val": 1}},
                                    {"Index": {"index": {"Loop": {"var": "i", "off": 1}}}},
                                ],
                                "outs": [3],
                            }
                        }
                    ],
                }
            }
        ],
    }
    parsed = SsaSchedule.model_validate_json(json.dumps(ext_payload))
    assert parsed.chips == 2
    assert isinstance(parsed.tensors[ValId(1)], ScaledTensor)
    fold = parsed.body[0]
    assert isinstance(fold, FoldStep)
    assert fold.start == Start(axis="Row", off=0)
    assert fold.end == End(axis="Row", off=-1)
    op = fold.body[0]
    assert isinstance(op, OpStep)
    assert op.id == StepId(0)
    assert op.method == DirectMethod(tu=Tu.MAIN)
    assert op.args[2] == IndexRef(index=Loop(var="i", off=1))


def test_to_schedule_ir_preserves_ops_carries_branches_and_scaled_layouts() -> None:
    """`to_schedule_ir` losslessly bridges `SsaSchedule` into valid legacy `ScheduleIr`."""
    ssa = sample_ssa_schedule()
    legacy = to_schedule_ir(ssa)
    assert isinstance(legacy, ScheduleIr)
    assert ScheduleIr.model_validate_json(legacy.model_dump_json()) == legacy
    assert legacy.family == ssa.family
    assert legacy.chips == ssa.chips

    by_name = {t.name: t for t in legacy.tensors}
    assert "w_fp8" in by_name
    assert "w_fp8_scale" in by_name
    assert by_name["w_fp8"].scalar is Scalar.F8E4M3
    assert by_name["w_fp8_scale"].scalar is Scalar.BF16

    br = legacy.body[0]
    assert isinstance(br, Branch)
    assert br.axis == "Row"
    assert br.threshold == 32
    then_op = br.then_body[0]
    assert isinstance(then_op, Run)
    assert then_op.named == "op:2"
    assert then_op.op == "FastLinear"
    assert then_op.method == DirectMethod(tu=Tu.SUB)
    assert then_op.position == (At(step=0),)

    each = br.else_body[0]
    assert isinstance(each, Each)
    assert each.axis == "Row"
    assert each.tile == 16
    assert each.var == "r"
    assert each.carry == "acc_param"
    assert each.init == "acc_init"
    assert each.result == "acc_next"
    assert each.bind == "acc_out"

    load_run, lin_run = each.body
    assert isinstance(load_run, Run)
    assert load_run.named == "op:0"
    assert load_run.method == TdmaMethod()
    assert load_run.position == (Index(var="r", shift=0),)
    assert isinstance(lin_run, Run)
    assert lin_run.named == "op:1"
    assert lin_run.type_args == ("128",)
    assert lin_run.position == (Index(var="r", shift=1),)


def test_visa_profile_loads_scopes_directly_without_shift_or_rs_reads(tmp_path: Path) -> None:
    """`visa.Profile.load` keys `steps` by `StepId` from `scopes`, preserving gaps with 0 `.rs`."""
    dm_shape = {
        "region": "Dm",
        "mappings": {
            "Chip": {"Broadcast": {"size": 1}},
            "Cluster": {"Broadcast": {"size": 2}},
            "Slice": {"Broadcast": {"size": 4}},
            "Element": {"Symbol": {"symbol": "Row", "size": 64}},
        },
    }
    dram_shape = {
        "region": "Dram",
        "mappings": {
            "Chip": {"Broadcast": {"size": 1}},
            "Element": {"Symbol": {"symbol": "Row", "size": 64}},
        },
    }
    trf_shape = {
        "region": "Trf",
        "mappings": {
            "Chip": {"Broadcast": {"size": 1}},
            "Cluster": {"Broadcast": {"size": 2}},
            "Slice": {"Broadcast": {"size": 4}},
            "Element": {"Symbol": {"symbol": "Row", "size": 64}},
        },
    }
    vrf_shape = {
        "region": "Vrf",
        "mappings": {
            "Chip": {"Broadcast": {"size": 1}},
            "Cluster": {"Broadcast": {"size": 2}},
            "Slice": {"Broadcast": {"size": 4}},
            "Element": {"Symbol": {"symbol": "Row", "size": 32}},
        },
    }
    missing_rs = str(tmp_path / "must_not_read.rs")
    doc = {
        "launches": [["step_fn", {"chip": 2}]],
        "pinned_outer_ppns": 3,
        "functions": {
            "step_fn": {
                "body": [
                    {
                        "metadata": {
                            "origin": "stale_legacy_name",
                            "operator": {
                                "caller_spans": [f"{missing_rs}:10:1"],
                                "scopes": ["outer", "op:0"],
                            },
                        },
                        "kind": {
                            "Decl": {"var": 100, "shape": dm_shape, "element_type": "Bfloat16"}
                        },
                    },
                    {
                        "metadata": {
                            "operator": {
                                "caller_spans": [f"{missing_rs}:11:1"],
                                "scopes": ["outer", "op:0"],
                            },
                        },
                        "kind": {
                            "Decl": {"var": 101, "shape": trf_shape, "element_type": "Bfloat16"}
                        },
                    },
                    {
                        "metadata": {
                            "operator": {
                                "caller_spans": [f"{missing_rs}:12:1"],
                                "scopes": ["outer", "op:0"],
                            },
                        },
                        "kind": {
                            "Decl": {"var": 102, "shape": vrf_shape, "element_type": "Bfloat16"}
                        },
                    },
                    {
                        "metadata": {
                            "origin": "stale_legacy_name",
                            "operator": {
                                "caller_spans": [f"{missing_rs}:13:1"],
                                "scopes": ["outer", "op:0"],
                            },
                        },
                        "kind": {
                            "TensorOp": {
                                "Dma": {
                                    "args": {
                                        "input_buffer_type": "Dram",
                                        "output_buffer_type": "Dm",
                                        "input_shape": dram_shape,
                                        "input_element_type": "Bfloat16",
                                        "output_shape": dm_shape,
                                        "output_element_type": "Bfloat16",
                                    },
                                    "input": 100,
                                    "output": 10,
                                }
                            }
                        },
                    },
                    {
                        "metadata": {
                            "operator": {
                                "caller_spans": [f"{missing_rs}:25:1"],
                                "scopes": ["op:2"],
                            },
                        },
                        "kind": {
                            "TensorOp": {
                                "Dma": {
                                    "args": {
                                        "input_buffer_type": "Dm",
                                        "output_buffer_type": "Dram",
                                        "input_shape": dm_shape,
                                        "input_element_type": "Bfloat16",
                                        "output_shape": dram_shape,
                                        "output_element_type": "Bfloat16",
                                    },
                                    "input": 10,
                                    "output": 20,
                                }
                            }
                        },
                    },
                ]
            }
        },
    }
    path = tmp_path / "scoped.visa.json"
    path.write_text(json.dumps(doc), encoding="utf-8")

    res = visa.Profile.load(path)
    assert isinstance(res, Ok)
    profile = res.value
    assert profile.function == "step_fn"
    assert profile.chips == 2
    assert profile.pinned_outer_ppns == 3
    assert set(profile.steps.keys()) == {StepId(0), StepId(2)}
    assert StepId(1) not in profile.steps

    w0 = profile.steps[StepId(0)]
    assert isinstance(w0, visa.LeafWork)
    assert len(w0.items) == 1
    assert isinstance(w0.items[0], work.Hbm)
    assert w0.items[0].origin == "op:0"
    dm_slice_quantum = 256
    assert w0.scratch_dm == 2 * 4 * dm_slice_quantum
    assert w0.scratch_slice_dm == dm_slice_quantum
    assert w0.scratch_trf == 64 * 2
    assert w0.scratch_vrf == 32 * 2
    assert w0.axis_sizes == {"Row": 64}

    w2 = profile.steps[StepId(2)]
    assert len(w2.items) == 1
    assert isinstance(w2.items[0], work.Hbm)
    assert w2.items[0].origin == "op:2"
    assert w2.items[0].direction is work.HbmDirection.WRITE
    assert w2.scratch_dm == 0
    assert w2.axis_sizes == {"Row": 64}


def test_visa_scopes_nested_innermost_and_backward_compat(tmp_path: Path) -> None:
    """Innermost `op:{id}` scope wins; dumps without `scopes` remain valid; missing file -> Err."""
    meta = RawOperatorMeta.model_validate({})
    assert meta.scopes == ()

    dram_shape = {
        "region": "Dram",
        "mappings": {
            "Chip": {"Broadcast": {"size": 1}},
            "Element": {"Symbol": {"symbol": "Row", "size": 16}},
        },
    }
    doc = {
        "functions": {
            "nested_fn": {
                "body": [
                    {
                        "metadata": {
                            "operator": {"scopes": ["layer:0", "op:0", "op:5", "inner_helper"]}
                        },
                        "kind": {
                            "TensorOp": {
                                "Dma": {
                                    "args": {
                                        "input_buffer_type": "Dram",
                                        "output_buffer_type": "Dram",
                                        "input_shape": dram_shape,
                                        "input_element_type": "Bfloat16",
                                        "output_shape": dram_shape,
                                        "output_element_type": "Bfloat16",
                                    },
                                    "input": 1,
                                    "output": 2,
                                }
                            }
                        },
                    }
                ]
            }
        }
    }
    path = tmp_path / "nested.visa.json"
    path.write_text(json.dumps(doc), encoding="utf-8")
    loaded = visa.Profile.load(path)
    assert isinstance(loaded, Ok)
    assert set(loaded.value.steps.keys()) == {StepId(5)}

    missing = visa.Profile.load(tmp_path / "does_not_exist.visa.json")
    assert isinstance(missing, Err)


def test_to_ssa_round_trips_interleaved_args_scaled_layouts_and_rewrites() -> None:
    """`to_ssa` preserves layouts, interleaved args, `const_args`, and lowers all rewrites."""
    chip = Broadcast(size=1)
    cl = Broadcast(size=2)
    sl = Broadcast(size=8)
    row = Symbol(symbol="RowTile", size=64)
    hidden = Symbol(symbol="Hidden", size=128)
    tensors: dict[ValId, SsaTensor] = {
        ValId(0): HbmTensor(name="x_hbm", scalar=Scalar.BF16, chip=chip, element=row),
        ValId(1): ScaledTensor(
            name="w_fp8",
            data=HbmTensor(
                name="w_data",
                scalar=Scalar.F8E4M3,
                chip=chip,
                element=Pair(left=row, right=hidden),
            ),
            scale=HbmTensor(
                name="w_scale",
                scalar=Scalar.BF16,
                chip=chip,
                element=Stride(inner=hidden, stride=16),
            ),
        ),
        ValId(2): HbmTensor(name="empty_acc", scalar=Scalar.BF16, chip=chip, element=row),
        ValId(3): HbmTensor(name="acc_p", scalar=Scalar.BF16, chip=chip, element=row),
        ValId(4): DmTensor(
            name="x_dm", scalar=Scalar.BF16, chip=chip, cluster=cl, slice=sl, element=row
        ),
        ValId(5): DmTensor(
            name="y_dm", scalar=Scalar.BF16, chip=chip, cluster=cl, slice=sl, element=row
        ),
        ValId(6): HbmTensor(name="acc_next", scalar=Scalar.BF16, chip=chip, element=row),
        ValId(7): HbmTensor(name="acc_out", scalar=Scalar.BF16, chip=chip, element=row),
    }
    fold = FoldStep(
        axis="Row",
        tile=64,
        start=Start(axis="Row", off=0),
        end=End(axis="Row", off=0),
        var="t",
        carries=(CarryEdge(init=ValId(2), param=ValId(3), result=ValId(6), out=ValId(7)),),
        body=(
            OpStep(
                id=StepId(0),
                op="TileLoad",
                const_args=(("Tile", "HbmTile<RowCap, RowTile, m![Hidden]>"),),
                method=TdmaMethod(),
                args=(TensorRef(val=ValId(0)), IndexRef(index=Loop(var="t", off=0))),
                outs=(ValId(4),),
            ),
            OpStep(
                id=StepId(1),
                op="Transfer",
                const_args=(),
                method=DirectMethod(tu=Tu.MAIN),
                args=(TensorRef(val=ValId(4)), TensorRef(val=ValId(1))),
                outs=(ValId(5),),
            ),
            OpStep(
                id=StepId(2),
                op="TileStore",
                const_args=(("Tile", "HbmTile<RowCap, RowTile, m![Hidden]>"), ("View", "()")),
                method=TdmaMethod(),
                args=(
                    TensorRef(val=ValId(3)),
                    IndexRef(index=Loop(var="t", off=0)),
                    TensorRef(val=ValId(5)),
                ),
                outs=(ValId(6),),
            ),
        ),
    )
    source = SsaSchedule(
        family="unit::block",
        chips=1,
        inputs=(ValId(0), ValId(1)),
        outputs=(ValId(7),),
        tensors=tensors,
        body=(fold,),
    )
    legacy = to_schedule_ir(source)

    rt = to_ssa(legacy, source)
    assert isinstance(rt.tensors[ValId(1)], ScaledTensor)
    assert rt.inputs == source.inputs
    assert rt.outputs == source.outputs
    rt_fold = rt.body[0]
    assert isinstance(rt_fold, FoldStep)
    store_op = rt_fold.body[2]
    assert isinstance(store_op, OpStep)
    assert store_op.const_args == (
        ("Tile", "HbmTile<RowCap, RowTile, m![Hidden]>"),
        ("View", "()"),
    )
    assert [type(a) for a in store_op.args] == [TensorRef, IndexRef, TensorRef]

    shifted = rw.apply(legacy, rw.ModuloShift(bind="x_dm", offset=1, axis="Row", require_exit=True))
    assert isinstance(shifted, Ok)
    routed = rw.apply(shifted.value, rw.Route(bind="y_dm", method=DirectMethod(tu=Tu.SUB)))
    assert isinstance(routed, Ok)
    tiled = rw.apply(routed.value, rw.Tile(axis="Row", factor=128))
    assert isinstance(tiled, Ok)
    res_upd = rw.apply(tiled.value, rw.Residency(tensor="y_dm", memory=work.MemorySpace.HBM))
    assert isinstance(res_upd, Ok)

    out_ssa = to_ssa(res_upd.value, source)
    revalidated = SsaSchedule.model_validate_json(out_ssa.model_dump_json())
    assert revalidated == out_ssa
    assert isinstance(out_ssa.body[0], OpStep)
    assert out_ssa.body[0].args[-1] == IndexRef(index=Start(axis="Row", off=0))
    assert isinstance(out_ssa.body[1], FoldStep)
    assert out_ssa.body[1].tile == 128
    assert out_ssa.body[1].end == End(axis="Row", off=-1)
    assert len(out_ssa.body[1].carries) == 2
    assert isinstance(out_ssa.body[-1], OpStep)
    assert out_ssa.body[-1].args[1] == IndexRef(index=End(axis="Row", off=-1))
    assert isinstance(out_ssa.tensors[ValId(5)], HbmTensor)

    rs = unquote_ssa(out_ssa)
    assert "pub fn forward<S: Sequencer, I0, I1>(" in rs
    assert "axes![RowTile_128 = 128];" in rs
    assert "s.empty::<mapping::" in rs
    assert "TileLoad::<HbmTile<RowCap, RowTile_128, m![Hidden]>, mapping::" in rs
    assert "Transfer::<mapping::" in rs
    assert "TileStore::<HbmTile<RowCap, RowTile_128, m![Hidden]>, (), Tdma>::new()" in rs
    assert "s.fold::<Tile<Row, 128>, _>(rows.start..rows.end - 1," in rs
    assert "rows.start" in rs and "t + 1" in rs and "rows.end - 1" in rs
    assert "(&x_dm, &w_fp8)" in rs
    assert "Direct<Sub>" in rs
    assert "Scaled<" in rs

    split = rw.apply(
        legacy,
        rw.CaseSplit(
            axis="Row",
            threshold=64,
            reason=CrossoverReason(low_label="small", high_label="large"),
        ),
    )
    assert isinstance(split, Ok)
    branch_ssa = to_ssa(split.value, source)
    assert isinstance(branch_ssa.body[0], BranchStep)
    assert len(branch_ssa.body[0].merges) == 1
    assert branch_ssa.outputs == (branch_ssa.body[0].merges[0].out,)
    assert "s.branch::<Row, _>(" in unquote_ssa(branch_ssa)
