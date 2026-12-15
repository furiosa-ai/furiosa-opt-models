"""Level 3 contracts: boundary parsers, algebraic laws, space-time duality, and CLI."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from furiosa_opt_scheduler import cli, cost
from furiosa_opt_scheduler.ir import mapping, rl, schedule, visa, work
from furiosa_opt_scheduler.ir.mapping import (
    At as MapAt,
)
from furiosa_opt_scheduler.ir.mapping import (
    Broadcast,
    Mapping,
    MappingDoc,
    Modulo,
    Padding,
    PaddingKind,
    Pair,
    Resize,
    Scalar,
    Shift,
    Stride,
    Symbol,
)
from furiosa_opt_scheduler.ir.rl.schema import RlSchema
from furiosa_opt_scheduler.ir.schedule import (
    At,
    Branch,
    CapacityReason,
    ClusterSwapMethod,
    DirectMethod,
    Dma,
    Each,
    HbmMulticastMethod,
    Index,
    IteratorKind,
    Operand,
    PdmaMethod,
    Run,
    ScheduleIr,
    SwitchMethod,
    TdmaMethod,
    Tu,
)
from furiosa_opt_scheduler.ir.schedule.layout import (
    Broadcast01,
    Broadcast1,
    CustomBroadcast,
    DmTensor,
    Forwarding,
    HbmTensor,
    InterTranspose,
    Transpose,
    TransposedBroadcast1,
    TrfTensor,
    VrfTensor,
)
from furiosa_opt_scheduler.ir.visa.liveness import DmLive
from furiosa_opt_scheduler.machine import Duration, Interval, Machine, MemoryContention
from furiosa_opt_scheduler.refine import measure
from furiosa_opt_scheduler.result import Err, Ok
from furiosa_opt_scheduler.search.program import AxisSwap, Choice, ChoiceId, ResourceId, spacetime


def test_mapping_roundtrip() -> None:
    """`mapping.parse(mapping.render(m)) == m` and `MappingDoc` decodes both JSON tag styles."""
    samples: tuple[Mapping, ...] = (
        Symbol(symbol="Row"),
        Broadcast(size=16),
        Stride(inner=Symbol(symbol="Hidden"), stride=4),
        Modulo(inner=Symbol(symbol="Head"), modulo=8),
        Resize(inner=Symbol(symbol="Row"), resize=32),
        Padding(inner=Symbol(symbol="Row"), padding=64, padding_kind=PaddingKind.TOP),
        Padding(inner=Symbol(symbol="Row"), padding=64, padding_kind=PaddingKind.BOTTOM),
        Padding(inner=Symbol(symbol="Row"), padding=64, padding_kind=PaddingKind.ZERO),
        Pair(left=Stride(inner=Symbol(symbol="Row"), stride=2), right=Broadcast(size=8)),
        MapAt(index=0),
        MapAt(index=-1),
        Shift(axis=Symbol(symbol="Layer"), offset=1),
        Shift(axis=Stride(inner=Symbol(symbol="Row"), stride=64), offset=-1),
        Pair(
            left=Pair(left=MapAt(index=0), right=Shift(axis=Symbol(symbol="Layer"), offset=1)),
            right=MapAt(index=2),
        ),
    )
    for node in samples:
        assert mapping.parse(mapping.render(node)) == node
    assert mapping.size(samples[8], {"Row": 16}) == 64
    assert mapping.size(MapAt(index=3)) == 1
    assert MapAt(index=3).axes() == frozenset()
    sh_node = Shift(axis=Stride(inner=Symbol(symbol="Row"), stride=64), offset=1)
    assert sh_node.axes() == frozenset({"Row"})
    assert mapping.size(sh_node, {"Row": 256}) == 4
    assert MappingDoc.model_validate_json(
        '{"kind": "Shift", "axis": {"kind": "Symbol", "symbol": "Layer"}, "offset": 1}'
    ).root == Shift(axis=Symbol(symbol="Layer"), offset=1)
    assert MappingDoc.model_validate_json('{"At": {"index": 2}}').root == MapAt(index=2)

    ext = '{"Padding": {"inner": {"Symbol": {"symbol": "Row"}}, "padding": 16, "kind": "Zero"}}'
    intern = '{"kind": "Stride", "inner": {"kind": "Symbol", "symbol": "Row"}, "stride": 2}'
    assert MappingDoc.model_validate_json(ext).root == Padding(
        inner=Symbol(symbol="Row"), padding=16, padding_kind=PaddingKind.ZERO
    )
    assert MappingDoc.model_validate_json(intern).root == Stride(
        inner=Symbol(symbol="Row"), stride=2
    )
    with pytest.raises(ValueError):
        mapping.parse("m![Row @@ 2]")
    with pytest.raises(ValidationError):
        MappingDoc.model_validate_json('{"kind": "Unknown", "size": 1}')


def test_duration_and_interval() -> None:
    """`Duration.parse` and `Interval` obey max-plus arithmetic and reject invalid inputs."""
    assert Duration.parse("5s") == Duration(5_000_000.0)
    assert Duration.parse("250ms") == Duration(250_000.0)
    assert Duration.parse("40us") == Duration(40.0)
    assert Duration.parse("12ns") == Duration(0.012)
    assert Duration(10.0) + Duration(5.0) == Duration(15.0)
    assert Duration(10.0) - Duration(4.0) == Duration(6.0)
    assert Duration(4.0) * 2.5 == Duration(10.0)
    for bad in ("10x", "bad", "-5us", "nanus"):
        with pytest.raises(ValueError):
            Duration.parse(bad)
    with pytest.raises(ValueError):
        _ = Duration(2.0) - Duration(5.0)

    a = Interval(Duration(10.0), Duration(20.0))
    b = Interval(Duration(5.0), Duration(15.0))
    assert a + b == Interval(Duration(15.0), Duration(35.0))
    assert a - b == Interval(Duration(0.0), Duration(15.0))
    assert a * 2.0 == Interval(Duration(20.0), Duration(40.0))
    assert Duration(15.0) in a and Duration(25.0) not in a
    assert a.midpoint == Duration(15.0)
    with pytest.raises(ValueError):
        Interval(Duration(10.0), Duration(5.0))


def test_dsl_roundtrip(fixtures_dir: Path) -> None:
    """`schedule.render` emits valid Rust `forward<S: Sequencer>` including shifts & branches."""
    sched = ScheduleIr.model_validate_json((fixtures_dir / "schedule.json").read_text())
    src = schedule.render(sched)
    assert src.startswith("// @generated by furiosa-opt-scheduler")
    assert "pub mod mapping {" in src
    assert "pub fn forward<S: Sequencer<Row>>(" in src
    assert "Tile<Row, 32>" in src
    assert "run::<LoadAct, _, _>((l, t), &inp)" in src
    assert "run::<Matmul, _, _>((l, t), (&w, &x))" in src

    shifted = Run(
        bind="w_next",
        op="LoadWt",
        named="load_w",
        position=(Index(var="l", shift=1), At(step=0)),
        operands=(),
        output="w_next",
    )
    branch = Branch(
        axis="Row",
        threshold=32,
        reason=CapacityReason(resource=work.MemorySpace.DM, limit=65536),
        then_body=(shifted,),
        else_body=(shifted.model_copy(update={"position": (At(step=-1),)}),),
    )
    br_src = schedule.render(sched.model_copy(update={"body": (branch,)}))
    assert "l + Shift::<1>" in br_src
    assert "First" in br_src and "Last" in br_src
    assert 'BranchReason::Capacity { resource: "Dm", limit: 65536 }' in br_src

    flat = ScheduleIr(
        family="block::split",
        chips=1,
        counts=(),
        tensors=sched.tensors,
        body=(
            Run(
                bind="y",
                op="Matmul",
                named="proj",
                position=(),
                operands=(Operand(name="inp"),),
                output="y",
                axes=(("Row", IteratorKind.PARALLEL),),
            ),
        ),
    )
    split_src = schedule.render(spacetime.split_axis(flat, "Row", 16, "rows"))
    assert "Tile<Row, 16>" in split_src and "rows: ValidCount<Row>" in split_src


def test_spacetime_duality() -> None:
    """`ScheduleMapping <-> ScheduleIr` is lossless and rejects illegal reduction-axis swaps."""
    one, el = Broadcast(size=1), Broadcast(size=4096)
    pos = (Index(var="r"), Index(var="n"))
    runs = (
        Run(
            bind="w",
            op="LoadWt",
            named="lw",
            position=pos,
            operands=(),
            output="w",
            axes=(("Out", IteratorKind.PARALLEL),),
        ),
        Run(
            bind="y",
            op="Matmul",
            named="mm",
            position=pos,
            operands=(Operand(name="w"),),
            output="y",
            axes=(
                ("Row", IteratorKind.PARALLEL),
                ("Out", IteratorKind.PARALLEL),
                ("K", IteratorKind.REDUCTION),
            ),
            tu=Tu.MAIN,
        ),
    )
    inner = Each(
        axis="Out", tile=64, count="outs", var="n", carry="acc",
        bind="in_o", init="acc", result="y", body=runs,
    )  # fmt: skip
    outer = Each(
        axis="Row", tile=32, count="rows", var="r", carry="acc",
        bind="out_o", init="acc", result="in_o", body=(inner,),
    )  # fmt: skip
    tensors = tuple(
        DmTensor(name=nm, scalar=Scalar.BF16, chip=one, cluster=one, slice=one, element=el)
        for nm in ("w", "y")
    )
    sched = ScheduleIr(
        family="dual",
        chips=1,
        counts=(("Row", "rows", 64), ("Out", "outs", 64)),
        tensors=tensors,
        body=(outer,),
    )
    st_orig = spacetime.from_schedule(sched)
    assert spacetime.to_schedule(sched, st_orig) == sched

    topos = spacetime.interchange(sched)
    assert len(topos) == 2
    st_swapped = spacetime.from_schedule(topos[1])
    assert spacetime.sequence_axes(st_swapped[0].sequence) == ("Out", "Row")
    assert spacetime.to_schedule(sched, st_swapped) == topos[1]
    assert spacetime.apply_interchange(sched, (AxisSwap("Row", "K"),)) is None


def test_visa_and_rl_boundaries(fixtures_dir: Path, tmp_path: Path) -> None:
    """`visa.load` tracks SSA DM reuse vs overlap; `rl.load` parses v1/v2 and rejects unknown."""
    v_res = visa.load(fixtures_dir / "visa.json")
    assert isinstance(v_res, Ok)
    v_ir = v_res.value
    assert len(v_ir.by_span("unit.rs", 14)) == 2
    # Scratch var 3 (32 KiB, [2..3]) does not overlap output var 4 (64 KiB, [4..5]).
    assert v_ir.origin_peak_dm["proj"] == 65536
    assert v_ir.origin_output_dm["proj"] == 65536
    # Cross-origin overlap: load_x + load_w + proj output == 192 KiB.
    assert DmLive.sweep_peak(v_ir.dm_lives) == 196608

    r1 = rl.load(fixtures_dir / "rlir_v1.json")
    r2 = rl.load(fixtures_dir / "rlir_v2.json")
    assert isinstance(r1, Ok) and r1.value.schema is RlSchema.V1 and r1.value.tasks == 1
    assert isinstance(r2, Ok) and r2.value.schema is RlSchema.V2
    assert len(r2.value.graph.items) == 4 and len(r2.value.graph.edges) == 3

    bad_schema = tmp_path / "bad_rl.json"
    bad_schema.write_text('{"schema": "rlir-structure/v99", "commands": []}')
    assert isinstance(rl.load(bad_schema), Err)
    bad_tasks = tmp_path / "bad_tasks.json"
    bad_tasks.write_text('{"schema": "rlir-structure/v2", "tasks": 0, "commands": []}')
    assert isinstance(rl.load(bad_tasks), Err)


def test_measurement_boundary() -> None:
    """`refine.measure.parse` accepts valid profiler JSON and refuses dropped hits or bad times."""
    cond: dict[str, object] = {
        "clock_hz": 2.0e9, "chips": 1, "warmup": 2, "iters": 10, "tasks": 1, "binary_sha": "abc",
    }  # fmt: skip
    valid: dict[str, object] = {
        "lost_hits": 0, "shape": {"Row": 64}, "device": 120.5, "noise": 0.8,
        "probe_overhead": 0.2, "blind_spot": 0.1, "condition": cond,
        "windows": {"load_x": 40.0, "proj": 80.5},
    }  # fmt: skip
    parsed = measure.parse(json.dumps(valid))
    assert isinstance(parsed, Ok)
    assert parsed.value.device == Duration(120.5) and len(parsed.value.windows) == 2

    dropped = measure.parse(json.dumps({**valid, "lost_hits": 1}))
    assert isinstance(dropped, Err) and dropped.error.site == "lost_hits"
    assert isinstance(measure.parse(json.dumps({**valid, "device": -1.0})), Err)
    assert isinstance(measure.parse(json.dumps({**valid, "device": float("nan")})), Err)
    assert isinstance(measure.parse(json.dumps({**valid, "condition": {**cond, "iters": 0}})), Err)


def test_cli_groups_and_codes(
    fixtures_dir: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """`cli.main` exposes `scheduler` & `refiner` groups returning typed `ExitCode` and JSON."""
    sched, v_path, r_path = (
        fixtures_dir / "schedule.json",
        fixtures_dir / "visa.json",
        fixtures_dir / "rlir_v2.json",
    )

    rc = cli.main(["scheduler", "solve", str(sched), "--visa", str(v_path), "--budget", "2s"])
    assert rc == cli.ExitCode.OK
    assert "pub fn forward<S: Sequencer<Row>>" in capsys.readouterr().out

    an_args = [
        "scheduler", "analyze", str(sched), "--visa", str(v_path),
        "--budget", "2s", "--dm-scale", "2.0",
    ]  # fmt: skip
    assert cli.main(an_args) == cli.ExitCode.OK
    an_data = json.loads(capsys.readouterr().out)
    stages = {st["level"]: st for st in an_data["hierarchy"]["stages"]}
    phys_lo = stages["physical"]["lower"]["microseconds"]
    assert phys_lo <= an_data["hierarchy"]["primal"]["microseconds"]
    assert "counterfactual" in an_data

    assert cli.main(["refiner", "diff", "--upper", str(v_path), "--lower", str(r_path)]) == (
        cli.ExitCode.OK
    )
    assert not any(json.loads(capsys.readouterr().out).values())

    overflow = tmp_path / "overflow.json"
    raw_rl = json.loads(r_path.read_text())
    raw_rl["pe_text_bytes"] = [40_000_000]
    overflow.write_text(json.dumps(raw_rl))
    rc = cli.main(["refiner", "diff", "--upper", str(v_path), "--lower", str(overflow)])
    assert rc == cli.ExitCode.DRIFT_DETECTED
    assert json.loads(capsys.readouterr().out)["overflow_pes"]

    prof = tmp_path / "profile.json"
    prof.write_text(
        json.dumps(
            {
                "lost_hits": 0,
                "shape": {"Row": 64},
                "device": 12.0,
                "noise": 2.0,
                "probe_overhead": 0.1,
                "blind_spot": 0.1,
                "condition": {
                    "clock_hz": 2.0e9,
                    "chips": 1,
                    "warmup": 2,
                    "iters": 10,
                    "tasks": 1,
                    "binary_sha": "sha0",
                },
            }
        )
    )
    rc = cli.main(["refiner", "fit", "--rlir", str(r_path), "--profile", str(prof)])
    assert rc in (cli.ExitCode.OK, cli.ExitCode.DRIFT_DETECTED)
    assert "explained" in json.loads(capsys.readouterr().out)

    cls_args = [
        "refiner", "classify", "--base", str(sched), "--edited", str(sched),
        "--visa", str(v_path), "--base-profile", str(prof), "--edited-profile", str(prof),
    ]  # fmt: skip
    assert cli.main(cls_args) == cli.ExitCode.OK
    assert json.loads(capsys.readouterr().out)["classification"] == "within_noise"

    bad = tmp_path / "bad.json"
    bad.write_text("{not json")
    assert cli.main(["refiner", "fit", "--rlir", str(bad), "--profile", str(prof)]) == (
        cli.ExitCode.INPUT_ERROR
    )


def test_rl_descriptor_bytes_and_nested_loops(tmp_path: Path) -> None:
    """`rl.load` projects typed `work`/`loop_info`, scales static loops, and skips non-work ops."""
    doc = {
        "schema": "rlir-structure/v2",
        "chips": 1,
        "tasks": 1,
        "commands": [
            {
                "path": "root/0",
                "context": "control",
                "kind": "loop",
                "loop_info": {"limit": 9, "dynamic": False},
            },
            {"path": "root/0/2", "context": "control", "kind": "branch"},
            {
                "path": "root/1",
                "context": "control",
                "kind": "loop",
                "loop_info": {"limit": 5, "dynamic": False},
            },
            {
                "path": "root/1/10",
                "context": "dma",
                "kind": "DmaCommand",
                "name": "wt",
                "begin": 0,
                "end": 100,
                "inputs": [],
                "outputs": [1],
                "work": {
                    "kind": "hbm",
                    "bytes": 2 * 8 * 256,
                    "burst": 256,
                    "direction": "read",
                    "channel": "tdma",
                },
            },
            {
                "path": "root/1/11",
                "context": "dma",
                "kind": "DmaCommand",
                "name": "dm_copy",
                "begin": 100,
                "end": 120,
                "inputs": [1],
                "outputs": [2],
                "work": {
                    "kind": "sram",
                    "bytes": 2 * 256,
                    "active_pes": 8,
                    "cross_cluster": False,
                },
            },
            {
                "path": "root/1/12",
                "context": "dma",
                "kind": "DmaCommandGather",
                "name": "kv",
                "begin": 120,
                "end": 150,
                "inputs": [],
                "outputs": [3],
                "work": {
                    "kind": "hbm",
                    "bytes": 4 * 2 * 256,
                    "burst": 128,
                    "direction": "read",
                    "channel": "tdma",
                },
            },
            {
                "path": "root/1/20",
                "context": "control",
                "kind": "loop",
                "loop_info": {"limit": 24, "dynamic": False},
            },
            {
                "path": "root/1/20/5",
                "context": "control",
                "kind": "loop",
                "loop_info": {"limit": 9, "dynamic": False},
            },
            {"path": "root/1/20/5/2", "context": "control", "kind": "branch"},
            {
                "path": "root/1/20/5/2/then/0",
                "context": "main",
                "kind": "ComputeCommand",
                "name": "mm",
                "begin": 0,
                "end": 680,
                "inputs": [1],
                "outputs": [4],
                "work": {
                    "kind": "dpe",
                    "macs": 2 * 16 * 8 * 4 * 64,
                    "dtype": "f8e4m3",
                    "unit": "main",
                },
            },
            {
                "path": "root/1/30",
                "context": "main",
                "kind": "ComputeCommand",
                "name": "act",
                "begin": 680,
                "end": 750,
                "inputs": [4],
                "outputs": [5],
                "work": {"kind": "ve", "ops": 2 * 16 * 8 * 8, "vrf_slots": 1, "unit": "main"},
            },
            {"path": "root/1/31", "context": "dma", "kind": "View", "name": "view_y"},
            {"path": "root/1/32", "context": "core", "kind": "CoreSync", "name": "core_sync"},
        ],
    }
    rl_path = tmp_path / "desc.rlir.json"
    rl_path.write_text(json.dumps(doc))
    loaded = rl.load(rl_path)
    assert isinstance(loaded, Ok)
    rlir = loaded.value
    assert not rlir.unsupported
    assert rlir.loop_trips == 5
    by_name = {item.origin: item for item in rlir.graph.items}
    assert set(by_name) == {"wt", "dm_copy", "kv", "mm", "act"}
    assert isinstance(by_name["wt"], work.Hbm) and by_name["wt"].bytes_count == 2 * 8 * 256
    assert isinstance(by_name["dm_copy"], work.Sram) and by_name["dm_copy"].bytes_count == 2 * 256
    assert isinstance(by_name["kv"], work.Hbm) and by_name["kv"].bytes_count == 4 * 2 * 256
    assert isinstance(by_name["mm"], work.Dpe)
    assert by_name["mm"].macs == 24 * (2 * 16 * 8 * 4 * 64)
    assert by_name["mm"].dtype is Scalar.F8E4M3
    assert isinstance(by_name["act"], work.Ve) and by_name["act"].ops == 2 * 16 * 8 * 8


def test_visa_gather_and_scatter_lowering(tmp_path: Path) -> None:
    """`DmaGather` lowers to HBM gather + DM alloc; `DmaScatter` lowers to HBM write."""
    gather_shape = {
        "region": "Sram",
        "mappings": {
            "Chip": {"Symbol": {"symbol": "Chips", "size": 4}},
            "Cluster": {"Broadcast": {"size": 2}},
            "Partitioning": {"Broadcast": {"size": 8}},
            "InSlice": {"Broadcast": {"size": 256}},
        },
    }
    scatter_shape = {
        "region": "Sram",
        "mappings": {
            "Chip": {"Symbol": {"symbol": "Chips", "size": 4}},
            "Cluster": {"Broadcast": {"size": 2}},
            "Partitioning": {"Broadcast": {"size": 4}},
            "InSlice": {"Broadcast": {"size": 512}},
        },
    }
    doc = {
        "launches": [["step", {"chip": 4}]],
        "functions": {
            "step": {
                "body": [
                    {
                        "metadata": {"origin": "gather_op"},
                        "kind": {
                            "TensorOp": {
                                "DmaGather": {
                                    "args": {
                                        "values_shape": gather_shape,
                                        "element_type": "Float8e4m3",
                                    },
                                    "output": 10,
                                }
                            }
                        },
                    },
                    {
                        "metadata": {"origin": "gather_empty"},
                        "kind": {
                            "TensorOp": {"DmaGather": {"args": {"element_type": ""}, "output": 11}}
                        },
                    },
                    {
                        "metadata": {"origin": "scatter_op"},
                        "kind": {
                            "TensorOp": {
                                "DmaScatter": {
                                    "args": {
                                        "updates_shape": scatter_shape,
                                        "element_type": "Bfloat16",
                                    },
                                    "updates": 10,
                                    "result": 12,
                                }
                            }
                        },
                    },
                ]
            }
        },
    }
    path = tmp_path / "gather_scatter.visa.json"
    path.write_text(json.dumps(doc))
    loaded = visa.load(path)
    assert isinstance(loaded, Ok)
    vir = loaded.value
    by_origin = {item.origin: item for item in vir.graph.items}
    assert set(by_origin) == {"gather_op", "scatter_op"}
    assert by_origin["gather_op"] == work.Hbm(
        "gather_op", 2 * 8 * 256, 256, work.HbmDirection.GATHER, work.Engine.TDMA
    )
    assert by_origin["scatter_op"] == work.Hbm(
        "scatter_op", 2 * 4 * 512 * 2, 512 * 2, work.HbmDirection.WRITE, work.Engine.TDMA
    )
    assert vir.origin_peak_dm["gather_op"] >= 2 * 8 * 256


def test_visa_active_size_chip_exclusion_and_compute_shape(tmp_path: Path) -> None:
    """VISA lowering uses `active_size()`, excludes `Chip` axis, and prefers `computation_shape`."""
    padded_in = {
        "region": "Dram",
        "mappings": {
            "Chip": {"Symbol": {"symbol": "Chips", "size": 4}},
            "InSlice": {
                "Pair": {
                    "left": {
                        "Padding": {
                            "inner": {
                                "Resize": {
                                    "inner": {"Symbol": {"symbol": "Layers", "size": 43}},
                                    "resize": 1,
                                }
                            },
                            "padding": 43,
                            "kind": "Top",
                        }
                    },
                    "right": {"Broadcast": {"size": 1024}},
                }
            },
        },
    }
    padded_dm = {
        "region": "Sram",
        "mappings": {
            "Chip": {"Symbol": {"symbol": "Chips", "size": 4}},
            "Cluster": {"Broadcast": {"size": 2}},
            "InSlice": {
                "Padding": {
                    "inner": {"Broadcast": {"size": 256}},
                    "padding": 1024,
                    "kind": "Top",
                }
            },
        },
    }
    tu_input = {
        "region": "Sram",
        "mappings": {
            "Chip": {"Symbol": {"symbol": "Chips", "size": 4}},
            "InSlice": {"Broadcast": {"size": 64}},
        },
    }
    tu_comp = {
        "region": "Trf",
        "mappings": {
            "Chip": {"Symbol": {"symbol": "Chips", "size": 4}},
            "Cluster": {"Broadcast": {"size": 2}},
            "InSlice": {"Broadcast": {"size": 64}},
            "TrfMacRows": {"Broadcast": {"size": 8}},
            "Access": {"Broadcast": {"size": 32}},
        },
    }
    doc = {
        "launches": [["step", {"chip": 4}]],
        "functions": {
            "step": {
                "body": [
                    {
                        "metadata": {"origin": "dma_w"},
                        "kind": {
                            "TensorOp": {
                                "Dma": {
                                    "args": {
                                        "input_buffer_type": "Dram",
                                        "output_buffer_type": "Sram",
                                        "input_shape": padded_in,
                                        "input_element_type": "Float8e4m3",
                                        "output_shape": padded_dm,
                                        "output_element_type": "Float8e4m3",
                                    },
                                    "output": 1,
                                }
                            }
                        },
                    },
                    {
                        "metadata": {"origin": "tu_mm"},
                        "kind": {
                            "TensorOp": {
                                "Tu": {
                                    "args": {
                                        "contraction_args": {
                                            "input_shape": tu_input,
                                            "computation_shape": tu_comp,
                                            "input_element_type": "Float8e4m3",
                                        }
                                    },
                                    "input": 1,
                                    "output": 2,
                                }
                            }
                        },
                    },
                ]
            }
        },
    }
    path = tmp_path / "active_comp.visa.json"
    path.write_text(json.dumps(doc))
    loaded = visa.load(path)
    assert isinstance(loaded, Ok)
    vir = loaded.value
    by_origin = {item.origin: item for item in vir.graph.items}
    assert by_origin["dma_w"] == work.Hbm(
        "dma_w", 1024, 1024, work.HbmDirection.READ, work.Engine.TDMA
    )
    dm_allocs = vir.group_allocs(work.MemorySpace.DM)["dma_w"]
    assert dm_allocs[0].live == 2 * 256
    assert dm_allocs[0].allocated == 2 * 256
    assert by_origin["tu_mm"] == work.Dpe(
        "tu_mm", 2 * 64 * 8 * 32, Scalar.F8E4M3, work.ComputeUnit.MAIN
    )


def test_visa_loop_phi_handoff_avoids_double_count(tmp_path: Path) -> None:
    """Loop-carried phi redefinition hands off post-loop ownership without overlapping old buf."""
    buf_shape = {
        "region": "Sram",
        "mappings": {"InSlice": {"Broadcast": {"size": 4096}}},
    }
    gather_args = {"values_shape": buf_shape, "element_type": "Bfloat16"}
    doc = {
        "launches": [["step", {"chip": 1}]],
        "functions": {
            "step": {
                "body": [
                    {
                        "metadata": {"origin": "loop_op"},
                        "kind": {
                            "TensorOp": {"DmaGather": {"args": gather_args, "output": {"Fresh": 1}}}
                        },
                    },
                    {
                        "metadata": {"origin": "loop_op"},
                        "kind": {
                            "For": {
                                "phi_functions": [{"lhs": 2, "rhs1": 1, "rhs2": 4}],
                                "inner": [
                                    {
                                        "metadata": {"origin": "loop_op"},
                                        "kind": {
                                            "TensorOp": {
                                                "DmaGather": {
                                                    "args": gather_args,
                                                    "output": {"Fresh": 3},
                                                }
                                            }
                                        },
                                    },
                                    {
                                        "metadata": {"origin": "loop_op"},
                                        "kind": {"ScalarFromTensor": {"tensor": 2}},
                                    },
                                    {
                                        "metadata": {"origin": "loop_op"},
                                        "kind": {
                                            "TensorOp": {
                                                "DmaGather": {
                                                    "args": gather_args,
                                                    "output": {"Fresh": 4},
                                                }
                                            }
                                        },
                                    },
                                    {
                                        "metadata": {"origin": "loop_op"},
                                        "kind": {"ScalarFromTensor": {"tensor": 3}},
                                    },
                                ],
                            }
                        },
                    },
                    {
                        "metadata": {"origin": "loop_op"},
                        "kind": {"ScalarFromTensor": {"tensor": 2}},
                    },
                ]
            }
        },
    }
    path = tmp_path / "phi_handoff.visa.json"
    path.write_text(json.dumps(doc))
    loaded = visa.load(path)
    assert isinstance(loaded, Ok)
    assert loaded.value.origin_peak_dm["loop_op"] == 2 * 4096 * 2


def test_visa_sto_trf_nested_fetch_and_trf_mac_rows(tmp_path: Path) -> None:
    """`StoTrf` reads nested `args.fetch` SRAM bytes and counts `TrfMacRows` in TRF slice bytes."""
    sram_in = {
        "region": "Sram",
        "mappings": {
            "Chip": {"Broadcast": {"size": 1}},
            "Cluster": {"Broadcast": {"size": 2}},
            "Partitioning": {"Broadcast": {"size": 256}},
            "InSlice": {"Broadcast": {"size": 4096}},
        },
    }
    trf_out = {
        "region": "Trf",
        "mappings": {
            "Chip": {"Broadcast": {"size": 1}},
            "Cluster": {"Broadcast": {"size": 2}},
            "Partitioning": {"Broadcast": {"size": 256}},
            "TrfMacRows": {"Broadcast": {"size": 8}},
            "InSlice": {"Broadcast": {"size": 512}},
        },
    }
    vrf_in = {
        "region": "Sram",
        "mappings": {"InSlice": {"Broadcast": {"size": 256}}},
    }
    doc = {
        "launches": [["step", {"chip": 1}]],
        "functions": {
            "step": {
                "body": [
                    {
                        "metadata": {"origin": "trf_w"},
                        "kind": {
                            "TensorOp": {
                                "StoTrf": {
                                    "args": {
                                        "fetch": {
                                            "sram_input_shape": sram_in,
                                            "sram_input_element_type": "Float8e4m3",
                                            "broadcast_kind": "Direct",
                                            "is_main_context": False,
                                        },
                                        "trf_shape": trf_out,
                                        "trf_element_type": "Float8e4m3",
                                    },
                                    "output": {"Fresh": 1},
                                }
                            }
                        },
                    },
                    {
                        "metadata": {"origin": "vrf_s"},
                        "kind": {
                            "TensorOp": {
                                "StoVrf": {
                                    "args": {
                                        "sram_input_shape": vrf_in,
                                        "sram_input_element_type": "Float32",
                                        "broadcast_kind": "Direct",
                                    },
                                    "output": {"Fresh": 2},
                                }
                            }
                        },
                    },
                ]
            }
        },
    }
    path = tmp_path / "sto_trf_fetch.visa.json"
    path.write_text(json.dumps(doc))
    loaded = visa.load(path)
    assert isinstance(loaded, Ok)
    vir = loaded.value
    by_origin = {item.origin: item for item in vir.graph.items}
    assert by_origin["trf_w"] == work.Sram("trf_w", 2 * 256 * 4096, 8, False, slice_bytes=4096)
    assert by_origin["vrf_s"] == work.Sram("vrf_s", 256 * 4, 8, False, slice_bytes=256 * 4)
    trf_allocs = vir.group_allocs(work.MemorySpace.TRF)["trf_w"]
    assert trf_allocs[0].live == 8 * 512
    assert trf_allocs[0].allocated == 8 * 512


def test_visa_sram_broadcast_uses_max_bytes(tmp_path: Path) -> None:
    """`Sram -> Sram` DMA lowers using `max(in_bytes, out_bytes)` for broadcasts and gathers."""
    sram_small = {
        "region": "Sram",
        "mappings": {
            "Partitioning": {"Broadcast": {"size": 16}},
            "InSlice": {"Broadcast": {"size": 128}},
        },
    }
    sram_wide = {
        "region": "Sram",
        "mappings": {
            "Partitioning": {"Broadcast": {"size": 512}},
            "InSlice": {"Broadcast": {"size": 128}},
        },
    }
    sram_gather_in = {
        "region": "Sram",
        "mappings": {
            "Partitioning": {"Broadcast": {"size": 64}},
            "InSlice": {"Broadcast": {"size": 512}},
        },
    }
    sram_gather_out = {
        "region": "Sram",
        "mappings": {
            "Partitioning": {"Broadcast": {"size": 16}},
            "InSlice": {"Broadcast": {"size": 512}},
        },
    }
    doc = {
        "launches": [["step", {"chip": 1}]],
        "functions": {
            "step": {
                "body": [
                    {
                        "metadata": {"origin": "bcast_scales"},
                        "kind": {
                            "TensorOp": {
                                "Dma": {
                                    "args": {
                                        "input_buffer_type": "Sram",
                                        "output_buffer_type": "Sram",
                                        "input_shape": sram_small,
                                        "input_element_type": "Float32",
                                        "output_shape": sram_wide,
                                        "output_element_type": "Float32",
                                    },
                                    "output": {"Fresh": 1},
                                }
                            }
                        },
                    },
                    {
                        "metadata": {"origin": "gather_act"},
                        "kind": {
                            "TensorOp": {
                                "Dma": {
                                    "args": {
                                        "input_buffer_type": "Sram",
                                        "output_buffer_type": "Sram",
                                        "input_shape": sram_gather_in,
                                        "input_element_type": "Bfloat16",
                                        "output_shape": sram_gather_out,
                                        "output_element_type": "Bfloat16",
                                    },
                                    "output": {"Fresh": 2},
                                }
                            }
                        },
                    },
                ]
            }
        },
    }
    path = tmp_path / "sram_bcast.visa.json"
    path.write_text(json.dumps(doc))
    loaded = visa.load(path)
    assert isinstance(loaded, Ok)
    by_origin = {item.origin: item for item in loaded.value.graph.items}
    assert by_origin["bcast_scales"] == work.Sram("bcast_scales", 262144, 8, False)
    assert by_origin["gather_act"] == work.Sram("gather_act", 65536, 8, False)


def test_visa_branch_takes_heavier_arm(tmp_path: Path) -> None:
    """Mutually exclusive VISA `Branch` arms take the heavier arm per origin and max peak DM."""
    dm_32k = {
        "region": "Sram",
        "mappings": {
            "Partitioning": {"Broadcast": {"size": 64}},
            "InSlice": {"Broadcast": {"size": 256}},
        },
    }
    dm_256k = {
        "region": "Sram",
        "mappings": {
            "Partitioning": {"Broadcast": {"size": 512}},
            "InSlice": {"Broadcast": {"size": 256}},
        },
    }
    then_op = {
        "metadata": {"origin": "br_op"},
        "kind": {
            "TensorOp": {
                "Dma": {
                    "args": {
                        "input_buffer_type": "Dram",
                        "output_buffer_type": "Sram",
                        "input_shape": dm_32k,
                        "input_element_type": "Bfloat16",
                        "output_shape": dm_32k,
                        "output_element_type": "Bfloat16",
                    },
                    "output": {"Fresh": 10},
                }
            }
        },
    }
    else_op = {
        "metadata": {"origin": "br_op"},
        "kind": {
            "TensorOp": {
                "Dma": {
                    "args": {
                        "input_buffer_type": "Dram",
                        "output_buffer_type": "Sram",
                        "input_shape": dm_256k,
                        "input_element_type": "Bfloat16",
                        "output_shape": dm_256k,
                        "output_element_type": "Bfloat16",
                    },
                    "output": {"Fresh": 20},
                }
            }
        },
    }
    consumer = {
        "metadata": {"origin": "use_op"},
        "kind": {
            "TensorOp": {
                "Dma": {
                    "args": {
                        "input_buffer_type": "Sram",
                        "output_buffer_type": "Dram",
                        "input_shape": dm_256k,
                        "input_element_type": "Bfloat16",
                    },
                    "input": 30,
                }
            }
        },
    }
    doc = {
        "launches": [["step", {"chip": 1}]],
        "functions": {
            "step": {
                "body": [
                    {
                        "kind": {
                            "Branch": {
                                "then_branch": [then_op],
                                "else_branch": [else_op],
                                "phi_functions": [{"lhs": 30, "rhs1": 10, "rhs2": 20}],
                            }
                        }
                    },
                    consumer,
                ]
            }
        },
    }
    path = tmp_path / "branch_max.visa.json"
    path.write_text(json.dumps(doc))
    loaded = visa.load(path)
    assert isinstance(loaded, Ok)
    vir = loaded.value
    br_items = vir.by_origin("br_op")
    assert len(br_items) == 1
    assert br_items[0] == work.Hbm("br_op", 262144, 512, work.HbmDirection.READ, work.Engine.TDMA)
    assert vir.origin_peak_dm["br_op"] == 262144
    assert vir.origin_output_dm["br_op"] == 262144


def test_render_peels_nested_tuple_carry_bind() -> None:
    """`schedule.render` peels arbitrarily nested left-associated tuple binds cleanly."""
    hbm = HbmTensor(
        name="x",
        scalar=Scalar.BF16,
        chip=Symbol(symbol="C"),
        element=Pair(left=Symbol(symbol="R"), right=Broadcast(size=64)),
    )
    for bind, carry in (
        ("(layer_out, _)", "(x, a)"),
        ("((layer_out, _), _)", "((x, a), b)"),
        ("((((layer_out, _), _), _), _)", "((((x, a), b), c), d)"),
    ):
        sched = ScheduleIr(
            family="unit::nested_carry",
            chips=4,
            counts=(schedule.CountDecl("Layer", "layers", 2),),
            tensors=(hbm,),
            body=(
                Each(
                    axis="Layer",
                    tile=None,
                    count="layers",
                    var="l",
                    carry=carry,
                    init=carry,
                    bind=bind,
                    result=carry,
                    body=(),
                ),
            ),
        )
        ret_line = schedule.render(sched).splitlines()[-2]
        assert ret_line == "    layer_out"
        assert "(" not in ret_line and ")" not in ret_line


def test_refiner_diff_fails_closed_on_unsupported_rlir(
    fixtures_dir: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """`refiner diff` rejects RLIR dumps with unsupported commands and passes complete ones."""
    v_path = fixtures_dir / "visa.json"
    r_path = fixtures_dir / "rlir_v2.json"
    assert cli.main(["refiner", "diff", "--upper", str(v_path), "--lower", str(r_path)]) == (
        cli.ExitCode.OK
    )
    capsys.readouterr()

    raw = json.loads(r_path.read_text(encoding="utf-8"))
    for cmd in raw["commands"]:
        cmd.pop("work", None)
    untyped = tmp_path / "untyped_rlir.json"
    untyped.write_text(json.dumps(raw), encoding="utf-8")

    rc = cli.main(["refiner", "diff", "--upper", str(v_path), "--lower", str(untyped)])
    captured = capsys.readouterr()
    assert rc == cli.ExitCode.INPUT_ERROR
    assert captured.out == ""
    assert "4 unsupported command(s)" in captured.err


def test_direct_sto_trf_prices_per_slice_rate(tmp_path: Path) -> None:
    """`Direct`/`DirectCast` `StoTrf` prices at per-slice `8 B/cy` (`~0.39-1.67 us`), not fabric."""
    m = Machine()
    uncont, cont = MemoryContention.UNCONTENDED, MemoryContention.CONTENDED
    expected = ((4, 0.388), (8, 0.643), (16, 1.155), (24, 1.667))
    body: list[dict[str, object]] = []
    for idx, (kb, _) in enumerate(expected):
        bcast = "DirectCast" if idx % 2 == 0 else "Direct"
        sram_in = {
            "region": "Sram",
            "mappings": {
                "Chip": {"Broadcast": {"size": 1}},
                "Cluster": {"Broadcast": {"size": 2}},
                "Partitioning": {"Broadcast": {"size": 256}},
                "InSlice": {"Broadcast": {"size": kb * 1024}},
            },
        }
        body.append(
            {
                "metadata": {"origin": f"trf_{kb}k"},
                "kind": {
                    "TensorOp": {
                        "StoTrf": {
                            "args": {
                                "fetch": {
                                    "sram_input_shape": sram_in,
                                    "sram_input_element_type": "Float8e4m3",
                                    "broadcast_kind": bcast,
                                    "is_main_context": False,
                                }
                            },
                            "output": {"Fresh": idx + 1},
                        }
                    }
                },
            }
        )
    path = tmp_path / "direct_sto_trf.visa.json"
    path.write_text(
        json.dumps({"launches": [["step", {"chip": 1}]], "functions": {"step": {"body": body}}})
    )
    loaded = visa.load(path)
    assert isinstance(loaded, Ok)
    vir = loaded.value
    for kb, target_us in expected:
        items = vir.by_origin(f"trf_{kb}k")
        assert len(items) == 1
        item = items[0]
        assert isinstance(item, work.Sram) and item.slice_bytes == kb * 1024
        u = cost.duration(item, uncont, m)
        c = cost.duration(item, cont, m)
        assert u.lower.microseconds <= target_us <= u.upper.microseconds
        assert u.upper.microseconds < 2.0
        assert c.lower > u.lower


def test_sequence_mapping_roundtrips_phases_and_shifts() -> None:
    """`from_schedule`/`to_schedule` bijects loops, `At(k)` phase fusion/fission, and `Shift`."""
    one, el = Broadcast(size=1), Broadcast(size=4096)
    r_w = Run(
        bind="w", op="LoadWt", named="lw", position=(Index(var="l", shift=1),),
        operands=(), output="w",
    )  # fmt: skip
    r_q = Run(
        bind="q", op="Proj", named="proj", position=(Index(var="l"), Index(var="t")),
        operands=(Operand(name="w"),), output="q", axes=(("Row", IteratorKind.PARALLEL),),
    )  # fmt: skip
    r_a = Run(
        bind="a", op="Attn", named="attn", position=(Index(var="l"), Index(var="t")),
        operands=(Operand(name="q"),), output="a", axes=(("Row", IteratorKind.PARALLEL),),
    )  # fmt: skip
    r_mid = Run(
        bind="mid", op="Barrier", named="mid", position=(Index(var="l"),),
        operands=(Operand(name="a"),), output="mid",
    )  # fmt: skip
    r_m = Run(
        bind="m", op="Mlp", named="mlp", position=(Index(var="l"), Index(var="t")),
        operands=(Operand(name="mid"),), output="m", axes=(("Row", IteratorKind.PARALLEL),),
    )  # fmt: skip
    loop1 = Each(
        axis="Row", tile=64, count="rows", var="t", carry="x",
        bind="p1", init="x", result="a", body=(r_q, r_a),
    )  # fmt: skip
    loop2 = Each(
        axis="Row", tile=64, count="rows", var="t", carry="mid",
        bind="p2", init="mid", result="m", body=(r_m,),
    )  # fmt: skip
    layer = Each(
        axis="Layer", tile=None, count="layers", var="l", carry="x",
        bind="out", init="x", result="p2", body=(r_w, loop1, r_mid, loop2),
    )  # fmt: skip
    tensors = tuple(
        DmTensor(name=nm, scalar=Scalar.BF16, chip=one, cluster=one, slice=one, element=el)
        for nm in ("w", "q", "a", "mid", "m")
    )
    sched = ScheduleIr(
        family="seq::phases",
        chips=1,
        counts=(("Layer", "layers", 4), ("Row", "rows", 128)),
        tensors=tensors,
        body=(layer,),
    )

    lifted = spacetime.from_schedule(sched)
    assert len(lifted) == 5
    for item in lifted:
        assert mapping.parse(mapping.render(item.sequence)) == item.sequence
    assert mapping.render(lifted[0].sequence) == "m![At(0), Layer + Shift(1), At(0)]"
    assert mapping.render(lifted[1].sequence) == "m![At(0), Layer, At(1), Row / 64, At(0)]"
    assert mapping.render(lifted[2].sequence) == "m![At(0), Layer, At(1), Row / 64, At(1)]"
    assert mapping.render(lifted[3].sequence) == "m![At(0), Layer, At(2)]"
    assert mapping.render(lifted[4].sequence) == "m![At(0), Layer, At(3), Row / 64, At(0)]"
    assert spacetime.to_schedule(sched, lifted) == sched

    reordered = (
        lifted[0],
        spacetime.ScheduleMapping(
            mapping.parse("m![At(0), Layer, At(1), Row / 64, At(1)]"), lifted[1].tensor
        ),
        spacetime.ScheduleMapping(
            mapping.parse("m![At(0), Layer, At(1), Row / 64, At(0)]"), lifted[2].tensor
        ),
        lifted[3],
        lifted[4],
    )
    reord_sched = spacetime.to_schedule(sched, reordered)
    reord_layer = reord_sched.body[0]
    assert isinstance(reord_layer, Each) and isinstance(reord_layer.body[1], Each)
    assert tuple(r.bind for r in reord_layer.body[1].body if isinstance(r, Run)) == ("a", "q")

    fissioned = (
        lifted[0],
        lifted[1],
        spacetime.ScheduleMapping(
            mapping.parse("m![At(0), Layer, At(2), Row / 64, At(0)]"), lifted[2].tensor
        ),
        spacetime.ScheduleMapping(mapping.parse("m![At(0), Layer, At(3)]"), lifted[3].tensor),
        spacetime.ScheduleMapping(
            mapping.parse("m![At(0), Layer, At(4), Row / 64, At(0)]"), lifted[4].tensor
        ),
    )
    fiss_sched = spacetime.to_schedule(sched, fissioned)
    fiss_layer = fiss_sched.body[0]
    assert isinstance(fiss_layer, Each)
    assert len(fiss_layer.body) == 5
    assert isinstance(fiss_layer.body[1], Each) and isinstance(fiss_layer.body[2], Each)
    assert isinstance(fiss_layer.body[3], Run) and fiss_layer.body[3].bind == "mid"

    fused = (
        lifted[0],
        lifted[1],
        lifted[2],
        lifted[3],
        spacetime.ScheduleMapping(
            mapping.parse("m![At(0), Layer, At(1), Row / 64, At(2)]"), lifted[4].tensor
        ),
    )
    fused_sched = spacetime.to_schedule(sched, fused)
    fused_layer = fused_sched.body[0]
    assert isinstance(fused_layer, Each) and len(fused_layer.body) == 3
    assert isinstance(fused_layer.body[1], Each)
    assert tuple(r.bind for r in fused_layer.body[1].body if isinstance(r, Run)) == ("q", "a", "m")

    br = Branch(
        axis="Row",
        threshold=64,
        reason=CapacityReason(resource=work.MemorySpace.DM, limit=65536),
        then_body=(r_w,),
        else_body=(r_mid,),
    )
    br_sched = sched.model_copy(update={"body": (br,)})
    br_lifted = spacetime.from_schedule(br_sched)
    assert mapping.render(br_lifted[0].sequence) == "m![At(0), At(0), At(0)]"
    assert mapping.render(br_lifted[1].sequence) == "m![At(0), At(1), At(0)]"
    assert spacetime.to_schedule(br_sched, br_lifted) == br_sched


def test_tensor_mapping_delta_derives_transfer_and_switch() -> None:
    """`derive_transfer` algebraically maps `(src, dst)` deltas to `Transfer`, `Switch`, `work`."""
    m = Machine()
    sizes = {"Row": 16, "Cols": 256, "Reduce": 512}
    chip = Broadcast(size=1)
    cl_b = Broadcast(size=2)
    cl_cols = Modulo(inner=Symbol(symbol="Cols", size=256), modulo=2)
    cl_k = Modulo(inner=Symbol(symbol="Reduce", size=512), modulo=2)
    sl_k32 = Pair(
        left=Modulo(inner=Stride(inner=Symbol(symbol="Reduce", size=512), stride=8), modulo=4),
        right=Modulo(inner=Symbol(symbol="Reduce", size=512), modulo=8),
    )
    sl_b1 = Pair(
        left=Broadcast(size=4), right=Modulo(inner=Symbol(symbol="Reduce", size=512), modulo=8)
    )
    el_row = Symbol(symbol="Row", size=16)

    dm_src = DmTensor(
        name="x", scalar=Scalar.F8E4M3, chip=chip, cluster=cl_b, slice=sl_k32, element=el_row
    )
    tp_id = spacetime.derive_transfer(dm_src, dm_src, sizes, m)
    assert tp_id.kind == spacetime.TransferKind.DIRECT and tp_id.items == ()

    hbm_t = HbmTensor(
        name="x_hbm",
        scalar=Scalar.F8E4M3,
        chip=chip,
        element=Pair(left=el_row, right=Symbol(symbol="Reduce", size=512)),
    )
    tp_ld = spacetime.derive_transfer(hbm_t, dm_src, sizes, m)
    tp_st = spacetime.derive_transfer(dm_src, hbm_t, sizes, m)
    assert tp_ld.kind == spacetime.TransferKind.DMA_COPY and isinstance(tp_ld.items[0], work.Hbm)
    assert tp_st.kind == spacetime.TransferKind.DMA_COPY and isinstance(tp_st.items[0], work.Hbm)

    trf_same = TrfTensor(
        name="x_trf",
        scalar=Scalar.F8E4M3,
        chip=chip,
        cluster=cl_b,
        slice=sl_k32,
        lane=Broadcast(size=1),
        element=el_row,
    )
    tp_trf = spacetime.derive_transfer(dm_src, trf_same, sizes, m)
    assert tp_trf.kind == spacetime.TransferKind.DIRECT
    assert len(tp_trf.items) == 1 and isinstance(tp_trf.items[0], work.Sram)
    assert tp_trf.items[0].slice_bytes == trf_same.slice_size(sizes)

    dm_b1 = dm_src.model_copy(update={"slice": sl_b1})
    tp_b1 = spacetime.derive_transfer(dm_src, dm_b1, sizes, m)
    assert tp_b1.kind == spacetime.TransferKind.SWITCH and isinstance(tp_b1.switch, Broadcast1)
    assert tp_b1.switch == Broadcast1(slice1=4, slice0=8)

    sl_tb_src = Pair(
        left=Modulo(inner=Symbol(symbol="Row", size=16), modulo=8),
        right=Modulo(inner=Symbol(symbol="Reduce", size=512), modulo=4),
    )
    sl_tb_dst = Pair(
        left=Broadcast(size=4), right=Modulo(inner=Symbol(symbol="Row", size=16), modulo=8)
    )
    tp_tb = spacetime.derive_transfer(
        dm_src.model_copy(update={"slice": sl_tb_src}),
        dm_src.model_copy(update={"slice": sl_tb_dst}),
        sizes,
        m,
    )
    assert tp_tb.kind == spacetime.TransferKind.SWITCH and isinstance(
        tp_tb.switch, TransposedBroadcast1
    )

    dm_it_src = dm_src.model_copy(
        update={
            "slice": Modulo(inner=Symbol(symbol="Reduce", size=512), modulo=32),
            "element": el_row,
        }
    )
    dm_it_dst = dm_src.model_copy(
        update={
            "slice": Modulo(inner=Symbol(symbol="Row", size=16), modulo=16),
            "element": Symbol(symbol="Reduce", size=512),
        }
    )
    tp_it = spacetime.derive_transfer(dm_it_src, dm_it_dst, sizes, m)
    assert tp_it.kind == spacetime.TransferKind.SWITCH and isinstance(tp_it.switch, InterTranspose)

    dm_mc = dm_src.model_copy(
        update={
            "slice": Broadcast(size=32),
            "element": Pair(left=el_row, right=Symbol(symbol="Reduce", size=512)),
        }
    )
    tp_mc = spacetime.derive_transfer(dm_src, dm_mc, sizes, m)
    assert tp_mc.kind == spacetime.TransferKind.HBM_MULTICAST and tp_mc.switch is None
    assert len(tp_mc.items) == 2 and all(isinstance(it, work.Hbm) for it in tp_mc.items)

    dm_kcl = dm_src.model_copy(update={"cluster": cl_k})
    dm_ocl = dm_src.model_copy(update={"cluster": cl_cols})
    tp_cs = spacetime.derive_transfer(dm_kcl, dm_ocl, sizes, m)
    assert tp_cs.kind == spacetime.TransferKind.CLUSTER_SWAP
    assert isinstance(tp_cs.switch, CustomBroadcast)
    assert any(isinstance(it, work.Switch) for it in tp_cs.items)
    assert any(isinstance(it, work.Sram) and it.cross_cluster for it in tp_cs.items)

    sl_mod8 = Modulo(inner=Symbol(symbol="Reduce", size=512), modulo=8)
    tp_fwd = spacetime.derive_transfer(
        dm_src.model_copy(update={"slice": Pair(left=Broadcast(size=1), right=sl_mod8)}),
        dm_src.model_copy(update={"slice": sl_mod8}),
        sizes,
        m,
    )
    assert tp_fwd.kind == spacetime.TransferKind.SWITCH and tp_fwd.switch == Forwarding()

    sl_tr_src = Pair(
        left=Modulo(inner=Symbol(symbol="Row", size=16), modulo=8),
        right=Modulo(inner=Symbol(symbol="Reduce", size=512), modulo=4),
    )
    sl_tr_dst = Pair(
        left=Modulo(inner=Symbol(symbol="Reduce", size=512), modulo=4),
        right=Modulo(inner=Symbol(symbol="Row", size=16), modulo=8),
    )
    tp_tr = spacetime.derive_transfer(
        dm_src.model_copy(update={"slice": sl_tr_src}),
        dm_src.model_copy(update={"slice": sl_tr_dst}),
        sizes,
        m,
    )
    assert tp_tr.kind == spacetime.TransferKind.SWITCH and tp_tr.switch == Transpose(
        slice1=4, slice0=8
    )

    tp_b01_2d = spacetime.derive_transfer(
        dm_src.model_copy(update={"slice": Broadcast(size=1)}),
        dm_src.model_copy(update={"slice": Pair(left=Broadcast(size=4), right=Broadcast(size=8))}),
        sizes,
        m,
    )
    assert tp_b01_2d.kind == spacetime.TransferKind.SWITCH and isinstance(
        tp_b01_2d.switch, Broadcast01
    )
    assert tp_b01_2d.switch == Broadcast01(slice1=4, slice0=8, time0=2)

    sl_g4 = Modulo(inner=Symbol(symbol="Row", size=16), modulo=4)
    tp_b01_in = spacetime.derive_transfer(
        dm_src.model_copy(update={"slice": Pair(left=sl_g4, right=Broadcast(size=1))}),
        dm_src.model_copy(update={"slice": Pair(left=sl_g4, right=Broadcast(size=8))}),
        sizes,
        m,
    )
    assert tp_b01_in.kind == spacetime.TransferKind.SWITCH and isinstance(
        tp_b01_in.switch, Broadcast01
    )
    assert tp_b01_in.switch.slice1 == 4 and tp_b01_in.switch.slice0 == 8

    tp_cb = spacetime.derive_transfer(
        dm_src.model_copy(update={"slice": Broadcast(size=1)}),
        dm_src.model_copy(update={"slice": Broadcast(size=128)}),
        sizes,
        m,
    )
    assert tp_cb.kind == spacetime.TransferKind.SWITCH and tp_cb.switch == CustomBroadcast(
        ring_size=128
    )


def test_run_exec_method_rejects_invalid_combinations() -> None:
    """`Run` normalizes all 6 `ExecMethod` variants and rejects invalid `(tu, dma, switch)`."""
    sw = Broadcast1(slice1=4, slice0=8)
    valid_runs = (
        (
            Run(bind="a", op="Op", named="a", position=(), operands=(), output="a", tu=Tu.MAIN),
            DirectMethod(tu=Tu.MAIN),
        ),
        (
            Run(
                bind="b",
                op="Op",
                named="b",
                position=(),
                operands=(),
                output="b",
                tu=Tu.SUB,
                switch=sw,
            ),
            SwitchMethod(tu=Tu.SUB, switch=sw),
        ),
        (
            Run(
                bind="c", op="Load", named="c", position=(), operands=(), output="c", dma=Dma.TENSOR
            ),
            TdmaMethod(),
        ),
        (
            Run(bind="d", op="Send", named="d", position=(), operands=(), output="d", dma=Dma.PCIE),
            PdmaMethod(),
        ),
        (
            Run(
                bind="e",
                op="Mcast",
                named="e",
                position=(),
                operands=(),
                output="e",
                exec_method=HbmMulticastMethod(),
            ),
            HbmMulticastMethod(),
        ),
        (
            Run(
                bind="f",
                op="Swap",
                named="f",
                position=(),
                operands=(),
                output="f",
                exec_method=ClusterSwapMethod(),
            ),
            ClusterSwapMethod(),
        ),
    )
    for run, expected in valid_runs:
        assert run.method == expected
        assert Run.model_validate_json(run.model_dump_json()) == run

    with pytest.raises(ValidationError):
        Run(
            bind="x",
            op="Op",
            named="x",
            position=(),
            operands=(),
            output="x",
            tu=Tu.SUB,
            dma=Dma.PCIE,
        )
    with pytest.raises(ValidationError):
        Run(
            bind="x",
            op="Op",
            named="x",
            position=(),
            operands=(),
            output="x",
            tu=Tu.MAIN,
            dma=Dma.TENSOR,
        )
    with pytest.raises(ValidationError):
        Run(
            bind="x",
            op="Op",
            named="x",
            position=(),
            operands=(),
            output="x",
            dma=Dma.PCIE,
            switch=sw,
        )
    with pytest.raises(ValidationError):
        Run(
            bind="x",
            op="Op",
            named="x",
            position=(),
            operands=(),
            output="x",
            dma=Dma.TENSOR,
            switch=sw,
        )
    with pytest.raises(ValidationError):
        Run(bind="x", op="Op", named="x", position=(), operands=(), output="x", switch=sw)
    with pytest.raises(ValidationError):
        Run(
            bind="x",
            op="Op",
            named="x",
            position=(),
            operands=(),
            output="x",
            tu=Tu.MAIN,
            exec_method=PdmaMethod(),
        )
    with pytest.raises(ValidationError):
        Run(
            bind="x",
            op="Op",
            named="x",
            position=(),
            operands=(),
            output="x",
            dma=Dma.TENSOR,
            exec_method=ClusterSwapMethod(),
        )
    with pytest.raises(ValidationError):
        Run.model_validate_json(
            json.dumps(
                {
                    "kind": "Run",
                    "bind": "x",
                    "op": "Op",
                    "named": "x",
                    "position": [],
                    "operands": [],
                    "output": "x",
                    "tu": "Sub",
                    "dma": "Pcie",
                }
            )
        )
    with pytest.raises(ValidationError):
        Each(axis="Row", tile=0, count="rows", var="r", carry="()", body=())
    with pytest.raises(ValidationError):
        ScheduleIr(family="bad", chips=0, counts=(), tensors=(), body=())
    with pytest.raises(ValidationError):
        Stride(inner=Symbol(symbol="Row"), stride=0)
    with pytest.raises(ValidationError):
        CustomBroadcast(ring_size=1)


def test_transfer_plan_choice_and_mapping_reject_invalid_states() -> None:
    """`TransferPlan`, `Choice`, `ScheduleMapping`, and `work` reject invalid hardware states."""
    sw = Broadcast1(slice1=4, slice0=8)
    hbm_item = work.Hbm("x", 64, 64, work.HbmDirection.READ, work.Engine.TDMA)
    for kind in (
        spacetime.TransferKind.DIRECT,
        spacetime.TransferKind.DMA_COPY,
        spacetime.TransferKind.HBM_MULTICAST,
        spacetime.TransferKind.INTER_CHIP,
    ):
        with pytest.raises(ValueError):
            spacetime.TransferPlan(kind, sw, ())
    with pytest.raises(ValueError):
        spacetime.TransferPlan(spacetime.TransferKind.SWITCH, None, ())
    with pytest.raises(ValueError):
        spacetime.TransferPlan(spacetime.TransferKind.CLUSTER_SWAP, None, ())
    with pytest.raises(ValueError):
        spacetime.TransferPlan(spacetime.TransferKind.CLUSTER_SWAP, sw, ())
    with pytest.raises(ValueError):
        spacetime.TransferPlan(spacetime.TransferKind.DIRECT, None, (hbm_item,))

    one = Broadcast(size=1)
    trf_t = TrfTensor(
        name="t", scalar=Scalar.BF16, chip=one, cluster=one, slice=one, lane=one, element=one
    )
    vrf_t = VrfTensor(name="v", scalar=Scalar.BF16, chip=one, cluster=one, slice=one, element=one)
    trf_real = spacetime.TensorRealization(
        spacetime.ClusterSharding.OUT_CLUSTER, spacetime.TrfOperand.ACTIVATION, trf_t, 64, ()
    )
    vrf_real = spacetime.TensorRealization(
        spacetime.ClusterSharding.OUT_CLUSTER, spacetime.TrfOperand.WEIGHT, vrf_t, 0, ()
    )
    with pytest.raises(ValueError):
        Choice(
            ChoiceId(0),
            Tu.MAIN,
            MemoryContention.UNCONTENDED,
            work.MemorySpace.HBM,
            mapping=trf_real,
        )
    with pytest.raises(ValueError):
        Choice(
            ChoiceId(0),
            Tu.MAIN,
            MemoryContention.UNCONTENDED,
            work.MemorySpace.DM,
            mapping=vrf_real,
        )
    with pytest.raises(ValueError):
        Choice(
            ChoiceId(0),
            Tu.MAIN,
            MemoryContention.UNCONTENDED,
            work.MemorySpace.HBM,
            trf_live_to_consumers=True,
        )
    with pytest.raises(ValueError):
        Choice(
            ChoiceId(0),
            Tu.MAIN,
            MemoryContention.UNCONTENDED,
            work.MemorySpace.TRF,
            trf_live_to_consumers=True,
            vrf_live_to_consumers=True,
        )
    with pytest.raises(ValueError):
        Choice(
            ChoiceId(0),
            Tu.MAIN,
            MemoryContention.UNCONTENDED,
            work.MemorySpace.DM,
            fixed_engine=ResourceId.DM,
        )
    with pytest.raises(ValueError):
        Choice(ChoiceId(0), Tu.MAIN, MemoryContention.UNCONTENDED, work.MemorySpace.DM, tile=0)
    with pytest.raises(ValueError):
        spacetime.ScheduleMapping(Broadcast(size=4), None)
    with pytest.raises(ValueError):
        work.Hbm("bad", 64, 0, work.HbmDirection.READ, work.Engine.TDMA)
    with pytest.raises(ValueError):
        work.Switch("bad", 64, 0, "Broadcast1")
    with pytest.raises(ValueError):
        work.Link("bad", 64, 0, work.LinkKind.PCIE)
