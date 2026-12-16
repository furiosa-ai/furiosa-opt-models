"""Level 3 contracts: boundary parsers, algebraic laws, space-time duality, and CLI."""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from itertools import product
from pathlib import Path

import pytest
from pydantic import ValidationError

from furiosa_opt_scheduler import cli, cost, optimization, search
from furiosa_opt_scheduler.cost.floor import WorkTotals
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
from furiosa_opt_scheduler.ir.rl import RlIr
from furiosa_opt_scheduler.ir.rl.schema import RlSchema
from furiosa_opt_scheduler.ir.schedule import (
    At,
    Branch,
    CapacityReason,
    ClusterSwapMethod,
    CrossoverReason,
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
from furiosa_opt_scheduler.machine import Compiler, Duration, Interval, Machine, MemoryContention
from furiosa_opt_scheduler.refine import diff, measure
from furiosa_opt_scheduler.result import Err, Ok, Result, collect
from furiosa_opt_scheduler.search.program import (
    AxisRange,
    AxisSwap,
    Choice,
    ChoiceId,
    Envelope,
    OperationChoice,
    ResourceId,
    Target,
    build,
    ppn_subunits,
    spacetime,
)
from furiosa_opt_scheduler.search.scope import check_scope
from furiosa_opt_scheduler.search.solver import apply_assignment, compose_regimes, solve_region
from furiosa_opt_scheduler.search.solver.partition.validate import Regime, RegionQuery, SolvedRegion
from furiosa_opt_scheduler.search.space import (
    Bounded as SpaceBounded,
)
from furiosa_opt_scheduler.search.space import (
    Infeasible,
    Nogood,
    Proof,
    Solved,
    Storage,
    Transfer,
    TransferKind,
    bound,
    ops,
    topology,
    validity,
)
from furiosa_opt_scheduler.space import Space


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
    assert "pub fn forward<S: Sequencer>(" in src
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
    assert "pub fn forward<S: Sequencer>" in capsys.readouterr().out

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
        "gather_op",
        2 * 8 * 256,
        256,
        work.HbmDirection.GATHER,
        work.Engine.TDMA,
        active_clusters=2,
        active_pes=2,
        active_slices=16,
    )
    assert by_origin["scatter_op"] == work.Hbm(
        "scatter_op",
        2 * 4 * 512 * 2,
        512 * 2,
        work.HbmDirection.WRITE,
        work.Engine.TDMA,
        active_clusters=2,
        active_pes=2,
        active_slices=8,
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
        "dma_w",
        1024,
        1024,
        work.HbmDirection.READ,
        work.Engine.TDMA,
        active_clusters=2,
        active_pes=2,
        active_slices=2,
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
    assert by_origin["bcast_scales"] == work.Sram("bcast_scales", 262144, 1, True, active_slices=16)
    assert by_origin["gather_act"] == work.Sram("gather_act", 65536, 1, False, active_slices=64)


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
    assert br_items[0] == work.Hbm(
        "br_op",
        262144,
        512,
        work.HbmDirection.READ,
        work.Engine.TDMA,
        active_clusters=2,
        active_pes=8,
        active_slices=512,
    )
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


def test_mapping_extents_and_tensor_rescale() -> None:
    """`Mapping.logical/allocated/trips` handle non-divisible tiles and weights stay `1x`."""
    row = Symbol(symbol="Row", size=130)
    tiled = Pair(left=Stride(inner=row, stride=64), right=Modulo(inner=row, modulo=64))
    assert tiled.logical({"Row": 130}) == 130
    assert tiled.trips({"Row": 130}) == 3
    assert tiled.allocated({"Row": 130}) == 192
    assert mapping.size(tiled, {"Row": 130}) == 192
    assert Stride(inner=row, stride=64).trips({"Row": 130}) == 3
    assert Stride(inner=row, stride=64).allocated({"Row": 130}) == 3
    padded = Padding(inner=row, padding=192, padding_kind=PaddingKind.TOP)
    assert padded.logical({"Row": 130}) == 130
    assert padded.allocated({"Row": 130}) == 192

    one = Broadcast(size=1)
    act = DmTensor(
        name="act",
        scalar=Scalar.BF16,
        chip=one,
        cluster=one,
        slice=one,
        element=Pair(left=Symbol(symbol="Tile64", size=64), right=Symbol(symbol="Hidden", size=64)),
    )
    wt = DmTensor(
        name="w",
        scalar=Scalar.F8E4M3,
        chip=one,
        cluster=one,
        slice=one,
        element=Pair(
            left=Symbol(symbol="Queries", size=256), right=Symbol(symbol="Hidden", size=64)
        ),
    )
    act32 = act.rescale("Row", 64, 32)
    assert act32.total_size() * 2 == act.total_size()
    assert wt.rescale("Row", 64, 32) is wt

    r_w = Run(
        bind="w", op="LoadWt", named="lw", position=(Index(var="t"),), operands=(), output="w",
        dma=Dma.TENSOR,
    )  # fmt: skip
    r_a = Run(
        bind="act", op="LoadAct<Tile64>", named="la", position=(Index(var="t"),), operands=(),
        output="act", axes=(("Row", IteratorKind.PARALLEL),), dma=Dma.TENSOR,
    )  # fmt: skip
    r_mm = Run(
        bind="y", op="Matmul<Tile64>", named="mm", position=(Index(var="t"),),
        operands=(Operand(name="act"), Operand(name="w")), output="y",
        axes=(("Row", IteratorKind.PARALLEL),), tu=Tu.MAIN,
    )  # fmt: skip
    loop = Each(
        axis="Row", tile=64, count="rows", var="t", carry="()", bind="out", init="()",
        result="y", body=(r_w, r_a, r_mm),
    )  # fmt: skip
    sched = ScheduleIr(
        family="unit::rescale",
        chips=1,
        counts=(("Row", "rows", 128),),
        tensors=(act, wt, act.model_copy(update={"name": "y"})),
        body=(loop,),
    )
    v_ir = visa.VisaIr(
        "rescale",
        1,
        work.Graph(
            (
                work.Hbm("lw", wt.total_size(), 256, work.HbmDirection.READ, work.Engine.TDMA),
                work.Hbm("la", act.total_size(), 256, work.HbmDirection.READ, work.Engine.TDMA),
                work.Dpe("mm", 64 * 64 * 256, Scalar.F8E4M3, work.ComputeUnit.MAIN, rows=64),
            ),
            (),
        ),
    )
    prog = build(sched, v_ir, Envelope((AxisRange("Row", range(128, 129)),)), Machine())
    by_name = {op.named: i for i, op in enumerate(prog.parameters.operations)}
    lw_dm = {
        c.tile: c.costs[0].out_dm
        for c in prog.parameters.choices[by_name["lw"]]
        if c.shift_max == 0
    }
    la_dm = {
        c.tile: c.costs[0].out_dm
        for c in prog.parameters.choices[by_name["la"]]
        if c.shift_max == 0
    }
    assert lw_dm[32] == lw_dm[64] == wt.total_size()
    assert la_dm[32] * 2 == la_dm[64] == act.total_size()


def test_sequence_bijection_fail_closed_and_loop_identity() -> None:
    """`sequence` keeps `(axis, count)` identity, enforces `lift(project)==M'`, and fails closed."""
    one, el = Broadcast(size=1), Broadcast(size=256)
    r_q = Run(
        bind="q", op="ProjQ", named="pq", position=(Index(var="otq"),), operands=(), output="q",
        axes=(("OutTile", IteratorKind.PARALLEL),),
    )  # fmt: skip
    r_k = Run(
        bind="k", op="ProjK", named="pk", position=(Index(var="otk"),), operands=(), output="k",
        axes=(("OutTile", IteratorKind.PARALLEL),),
    )  # fmt: skip
    lq = Each(
        axis="OutTile", tile=None, count="out_tiles_q", var="otq", carry="()",
        bind="bq", init="()", result="q", body=(r_q,),
    )  # fmt: skip
    lk = Each(
        axis="OutTile", tile=None, count="out_tiles_k", var="otk", carry="()",
        bind="bk", init="()", result="k", body=(r_k,),
    )  # fmt: skip
    sched = ScheduleIr(
        family="seq::counts",
        chips=1,
        counts=(("OutTile", "out_tiles_q", 4), ("OutTile", "out_tiles_k", 2)),
        tensors=(
            DmTensor(name="q", scalar=Scalar.BF16, chip=one, cluster=one, slice=one, element=el),
            DmTensor(name="k", scalar=Scalar.BF16, chip=one, cluster=one, slice=one, element=el),
        ),
        body=(lq, lk),
    )
    lifted = spacetime.from_schedule(sched)
    assert spacetime.to_schedule(sched, lifted) == sched

    swapped = (
        spacetime.ScheduleMapping(mapping.parse("m![At(1), OutTile, At(0)]"), lifted[0].tensor),
        spacetime.ScheduleMapping(mapping.parse("m![At(0), OutTile, At(0)]"), lifted[1].tensor),
    )
    proj = spacetime.to_schedule(sched, swapped)
    assert isinstance(proj.body[0], Each) and proj.body[0].count == "out_tiles_k"
    assert isinstance(proj.body[1], Each) and proj.body[1].count == "out_tiles_q"
    assert spacetime.from_schedule(proj) == (
        spacetime.ScheduleMapping(mapping.parse("m![At(0), OutTile, At(0)]"), lifted[1].tensor),
        spacetime.ScheduleMapping(mapping.parse("m![At(1), OutTile, At(0)]"), lifted[0].tensor),
    )

    bad_fuse = (
        spacetime.ScheduleMapping(mapping.parse("m![At(0), OutTile, At(0)]"), lifted[0].tensor),
        spacetime.ScheduleMapping(mapping.parse("m![At(0), OutTile, At(1)]"), lifted[1].tensor),
    )
    with pytest.raises(ValueError, match="conflicting loop counts"):
        spacetime.to_schedule(sched, bad_fuse)

    bad_branch = (
        spacetime.ScheduleMapping(mapping.parse("m![At(0), At(0), At(0)]"), lifted[0].tensor),
        spacetime.ScheduleMapping(mapping.parse("m![At(0), At(1), At(0)]"), lifted[1].tensor),
    )
    with pytest.raises(ValueError, match="unmatched branch"):
        spacetime.to_schedule(sched, bad_branch)

    r1 = Run(bind="a", op="A", named="a", position=(Index(var="t"),), operands=(), output="a")
    r2 = Run(bind="b", op="B", named="b", position=(Index(var="t"),), operands=(), output="b")
    tl = Each(
        axis="Row", tile=64, count="rows", var="t", carry="()", bind="o", init="()",
        result="b", body=(r1, r2),
    )  # fmt: skip
    t_sched = ScheduleIr(
        family="seq::tiles",
        chips=1,
        counts=(("Row", "rows", 128),),
        tensors=(
            DmTensor(name="a", scalar=Scalar.BF16, chip=one, cluster=one, slice=one, element=el),
            DmTensor(name="b", scalar=Scalar.BF16, chip=one, cluster=one, slice=one, element=el),
        ),
        body=(tl,),
    )
    tl_lifted = spacetime.from_schedule(t_sched)
    mixed_tiles = (
        spacetime.ScheduleMapping(mapping.parse("m![At(0), Row / 64, At(0)]"), tl_lifted[0].tensor),
        spacetime.ScheduleMapping(mapping.parse("m![At(0), Row / 32, At(1)]"), tl_lifted[1].tensor),
    )
    with pytest.raises(ValueError, match="mismatched loop"):
        spacetime.to_schedule(t_sched, mixed_tiles)


def test_transfer_semantic_oracle_and_storage_modes() -> None:
    """Element-level oracle validates all 7 `SwitchConfig`s and rejects `i/4` vs `i%4`."""
    m = Machine()
    sizes = {"Row": 8, "Col": 8, "Reduce": 16}

    def eval_map(node: Mapping, env: dict[str, int]) -> frozenset[int]:
        match node:
            case Symbol(symbol=sym):
                return frozenset({env[sym]})
            case Broadcast(size=n):
                return frozenset(range(n))
            case MapAt(index=idx):
                return frozenset({idx})
            case Stride(inner=inner, stride=n):
                return frozenset(v // n for v in eval_map(inner, env))
            case Modulo(inner=inner, modulo=n):
                return frozenset(v % n for v in eval_map(inner, env))
            case Padding(inner=inner) | Resize(inner=inner):
                return eval_map(inner, env)
            case Shift(axis=ax, offset=off):
                return frozenset(v + off for v in eval_map(ax, env))
            case Pair(left=left, right=right):
                r_sz = right.allocated(sizes)
                return frozenset(
                    lv * r_sz + rv for lv in eval_map(left, env) for rv in eval_map(right, env)
                )

    def reach(
        plan: spacetime.TransferPlan, src_locs: frozenset[tuple[int, int]], src_s0: int, dst_s0: int
    ) -> frozenset[tuple[int, int]]:
        if plan.kind in (TransferKind.DMA_COPY, TransferKind.HBM_MULTICAST):
            return frozenset((cl, sl) for cl in range(2) for sl in range(256))
        if plan.kind is TransferKind.CLUSTER_SWAP:
            return frozenset((cl, sl) for cl in range(2) for _, sl in src_locs)
        if plan.kind is TransferKind.DIRECT or isinstance(plan.switch, Forwarding):
            return src_locs
        match plan.switch:
            case Broadcast1(slice1=s1, slice0=s0):
                return frozenset(
                    (cl, k * s0 + (sl % src_s0)) for cl, sl in src_locs for k in range(s1)
                )
            case Broadcast01(slice1=s1, slice0=s0):
                return frozenset(
                    (cl, s1_i * s0 + s0_i)
                    for cl, sl in src_locs
                    for s1_i in (range(s1) if len(src_locs) == 1 else (sl // src_s0,))
                    for s0_i in range(s0)
                )
            case Transpose(slice1=s1, slice0=s0):
                return frozenset(
                    (cl, (sl % src_s0) * dst_s0 + (sl // src_s0))
                    for cl, sl in src_locs
                    if sl // src_s0 < s0 and sl % src_s0 < s1
                )
            case TransposedBroadcast1(slice1=s1, slice0=s0):
                return frozenset(
                    (cl, k * s0 + (sl // src_s0)) for cl, sl in src_locs for k in range(s1)
                )
            case InterTranspose(slice1=s1, slice0=s0):
                return frozenset(
                    (cl, (sl // max(1, src_s0)) * s0 + d0)
                    for cl, sl in src_locs
                    if sl // max(1, src_s0) < s1
                    for d0 in range(s0)
                )
            case CustomBroadcast(ring_size=rs):
                return frozenset((cl, d) for cl, _ in src_locs for d in range(rs))
            case _:
                return frozenset()

    def assert_oracle(src: DmTensor, dst: DmTensor, plan: spacetime.TransferPlan) -> None:
        src_s0 = (
            src.slice.right.allocated(sizes)
            if isinstance(src.slice, Pair)
            else src.slice.allocated(sizes)
        )
        dst_s0 = (
            dst.slice.right.allocated(sizes)
            if isinstance(dst.slice, Pair)
            else dst.slice.allocated(sizes)
        )
        axes = sorted(src.axes() | dst.axes())
        for vals in product(*(range(sizes[a]) for a in axes)):
            env = dict(zip(axes, vals, strict=True))
            s_locs = frozenset(
                (cl, sl) for cl in eval_map(src.cluster, env) for sl in eval_map(src.slice, env)
            )
            d_locs = frozenset(
                (cl, sl) for cl in eval_map(dst.cluster, env) for sl in eval_map(dst.slice, env)
            )
            assert d_locs <= reach(plan, s_locs, src_s0, dst_s0)

    one = Broadcast(size=1)
    cl_b = Broadcast(size=2)
    row, col, red = (
        Symbol(symbol="Row", size=8),
        Symbol(symbol="Col", size=8),
        Symbol(symbol="Reduce", size=16),
    )

    def mk(name: str, sl: Mapping, el: Mapping, cl: Mapping = one) -> DmTensor:
        return DmTensor(name=name, scalar=Scalar.F8E4M3, chip=one, cluster=cl, slice=sl, element=el)

    base_dm = mk("x", Modulo(inner=red, modulo=4), row)
    assert (
        Transfer(base_dm, base_dm, storage=Storage.REUSE).primary(sizes, m).kind
        is TransferKind.DIRECT
    )
    assert Transfer(base_dm, base_dm, storage=Storage.REUSE).primary(sizes, m).items == ()
    copy_p = Transfer(base_dm, base_dm, storage=Storage.COPY).primary(sizes, m)
    assert copy_p.kind is TransferKind.DMA_COPY and len(copy_p.items) == 1
    assert_oracle(base_dm, base_dm, copy_p)

    cases: tuple[tuple[DmTensor, DmTensor, type[object] | TransferKind], ...] = (
        (
            mk("a", Pair(left=one, right=Modulo(inner=red, modulo=4)), row),
            mk("b", Modulo(inner=red, modulo=4), row),
            Forwarding,
        ),
        (
            mk(
                "a",
                Pair(
                    left=Modulo(inner=Stride(inner=red, stride=4), modulo=4),
                    right=Modulo(inner=red, modulo=4),
                ),
                row,
            ),
            mk("b", Pair(left=Broadcast(size=4), right=Modulo(inner=red, modulo=4)), row),
            Broadcast1,
        ),
        (
            mk("a", one, row),
            mk("b", Pair(left=Broadcast(size=4), right=Broadcast(size=4)), row),
            Broadcast01,
        ),
        (
            mk("a", Pair(left=Modulo(inner=row, modulo=4), right=Modulo(inner=col, modulo=2)), red),
            mk("b", Pair(left=Modulo(inner=col, modulo=2), right=Modulo(inner=row, modulo=4)), red),
            Transpose,
        ),
        (
            mk("a", Pair(left=Modulo(inner=row, modulo=4), right=Modulo(inner=col, modulo=2)), red),
            mk("b", Pair(left=Broadcast(size=2), right=Modulo(inner=row, modulo=4)), red),
            TransposedBroadcast1,
        ),
        (
            mk("a", Modulo(inner=red, modulo=8), row),
            mk("b", Modulo(inner=row, modulo=4), red),
            InterTranspose,
        ),
        (mk("a", one, row), mk("b", Broadcast(size=128), row), CustomBroadcast),
        (
            mk("a", one, row, cl=Modulo(inner=red, modulo=2)),
            mk("b", one, row, cl=Modulo(inner=col, modulo=2)),
            TransferKind.CLUSTER_SWAP,
        ),
    )
    for src, dst, expected in cases:
        alts = Transfer(src, dst).alternatives(sizes, m).items
        assert any(p.kind is TransferKind.HBM_MULTICAST for p in alts)
        if isinstance(expected, TransferKind):
            assert any(p.kind is expected for p in alts)
        else:
            assert any(
                p.kind is TransferKind.SWITCH and isinstance(p.switch, expected) for p in alts
            )
        for plan in alts:
            assert_oracle(src, dst, plan)

    div_src = mk("d0", Stride(inner=row, stride=2), col, cl=cl_b)
    mod_dst = mk("d1", Modulo(inner=row, modulo=4), col, cl=cl_b)
    div_mod_alts = Transfer(div_src, mod_dst).alternatives(sizes, m).items
    assert all(p.kind is TransferKind.HBM_MULTICAST for p in div_mod_alts)

    bad_it_src = mk(
        "i0", Pair(left=Stride(inner=row, stride=2), right=Modulo(inner=col, modulo=4)), red
    )
    bad_it_dst = mk(
        "i1", Pair(left=Modulo(inner=row, modulo=4), right=Modulo(inner=red, modulo=4)), col
    )
    bad_it_alts = Transfer(bad_it_src, bad_it_dst).alternatives(sizes, m).items
    assert all(p.kind is TransferKind.HBM_MULTICAST for p in bad_it_alts)
    for plan in bad_it_alts:
        assert_oracle(bad_it_src, bad_it_dst, plan)


def test_cpsat_picks_hbm_multicast_under_switch_contention() -> None:
    """CP-SAT picks `Switch` uncontended, but picks `HbmMulticast` when `SWITCH` is saturated."""
    m = Machine()
    one = Broadcast(size=1)
    row = Symbol(symbol="Row", size=16)
    red = Symbol(symbol="Reduce", size=512)
    sl_src = Pair(
        left=Modulo(inner=Stride(inner=red, stride=8), modulo=4), right=Modulo(inner=red, modulo=8)
    )
    sl_dst = Pair(left=Broadcast(size=4), right=Modulo(inner=red, modulo=8))
    t_in = DmTensor(
        name="x",
        scalar=Scalar.F8E4M3,
        chip=one,
        cluster=Broadcast(size=2),
        slice=sl_src,
        element=row,
    )
    t_out = DmTensor(
        name="y",
        scalar=Scalar.F8E4M3,
        chip=one,
        cluster=Broadcast(size=2),
        slice=sl_dst,
        element=row,
    )
    t_bg = DmTensor(
        name="bg",
        scalar=Scalar.F8E4M3,
        chip=one,
        cluster=one,
        slice=one,
        element=Broadcast(size=1024),
    )

    r_xfer = Run(
        bind="y", op="Xfer", named="xfer", position=(At(step=0),),
        operands=(Operand(name="x"),), output="y", tu=Tu.MAIN,
    )  # fmt: skip
    r_bg = Run(
        bind="bg", op="BgSw", named="bg_sw", position=(At(step=0),),
        operands=(), output="bg", tu=Tu.SUB,
    )  # fmt: skip
    env = Envelope((AxisRange("Row", range(16, 17)), AxisRange("Reduce", range(512, 513))))

    sched_solo = ScheduleIr(
        family="unit::sw_solo", chips=1, counts=(), tensors=(t_in, t_out), body=(r_xfer,)
    )
    v_solo = visa.VisaIr(
        "sw_solo", 1, work.Graph((work.Switch("xfer", 1024, 4, "Broadcast1"),), ())
    )
    out_solo = search.solve(sched_solo, v_solo, env, m, Duration.parse("3s"))
    assert isinstance(out_solo, search.Optimal | search.Bounded)
    assert isinstance(search.verify(out_solo, sched_solo, v_solo, env, m), Ok)
    prog_solo = build(sched_solo, v_solo, env, m)
    solo_ch = prog_solo.parameters.choices[0][
        int(out_solo.certificate.regimes[0].assignment.operations[0].choice)
    ]
    assert solo_ch.mapping is not None and solo_ch.mapping.count_kind(TransferKind.SWITCH) == 1

    sched_both = ScheduleIr(
        family="unit::sw_contend",
        chips=1,
        counts=(),
        tensors=(t_in, t_out, t_bg),
        body=(r_bg, r_xfer),
    )
    v_both = visa.VisaIr(
        "sw_contend",
        1,
        work.Graph(
            (
                work.Switch("bg_sw", 64 * 1024 * 1024, 4, "Broadcast1"),
                work.Switch("xfer", 1024, 4, "Broadcast1"),
            ),
            (),
        ),
    )
    out_both = search.solve(sched_both, v_both, env, m, Duration.parse("3s"))
    assert isinstance(out_both, search.Optimal | search.Bounded)
    assert isinstance(search.verify(out_both, sched_both, v_both, env, m), Ok)
    prog_both = build(sched_both, v_both, env, m)
    by_name = {op.named: i for i, op in enumerate(prog_both.parameters.operations)}
    xf_idx = by_name["xfer"]
    xf_ch = prog_both.parameters.choices[xf_idx][
        int(out_both.certificate.regimes[0].assignment.operations[xf_idx].choice)
    ]
    assert xf_ch.mapping is not None
    assert xf_ch.mapping.count_kind(TransferKind.HBM_MULTICAST) == 1
    assert xf_ch.costs[0].switch == 0


def test_space_monad_laws_bnb_and_nogood_soundness() -> None:
    """Root `Space[T, W]` satisfies monad laws and `ops.solve` preserves `L <= OPT <= U`."""

    @dataclass(frozen=True, slots=True)
    class SumLog:
        total: int = 0

        def combine(self, other: SumLog) -> SumLog:
            return SumLog(self.total + other.total)

    @dataclass(frozen=True, slots=True)
    class Cand:
        name: str
        lb: float
        keys: frozenset[str] = frozenset()

        def live(self) -> frozenset[str]:
            return self.keys

    empty = SumLog()

    def f(x: int) -> Space[int, SumLog]:
        return Space.of((x, x + 1), SumLog(x))

    def g(x: int) -> Space[int, SumLog]:
        return Space.of((x * 10,), SumLog(1))

    assert Space.pure(3, empty).bind(f) == f(3)
    m_val = Space.of((1, 2), SumLog(5))
    assert m_val.bind(lambda x: Space.pure(x, empty)) == m_val
    assert m_val.bind(f).bind(g) == m_val.bind(lambda x: f(x).bind(g))
    assert m_val.map(lambda x: x * 2) == Space.of((2, 4), SumLog(5))
    assert m_val.fold(0, lambda acc, x: acc + x) == 3

    bad_ng = Nogood(frozenset({"w@300M", "x@100M"}))
    cands = (
        Cand("a", 1.0, frozenset({"w@120M"})),
        Cand("b_ng", 0.5, frozenset({"w@300M", "x@100M", "y@10M"})),
        Cand("c_pruned", 1.2, frozenset({"w@120M"})),
    )
    calls: list[str] = []

    def step_opt(c: Cand, _best: float) -> Solved[str] | Infeasible | SpaceBounded:
        calls.append(c.name)
        return Solved(c.name, 1.0, 1.0, True)

    narrowed = ops.narrow(
        ops.of(cands),
        lambda c: Err(Infeasible("oom", bad_ng)) if c.name == "b_ng" else Ok(c),
    )
    res_opt = ops.solve(
        ops.order(ops.reject(narrowed), lambda c: c.lb),
        step_opt,
        bound=lambda c: c.lb,
    )
    assert res_opt.winner == "a"
    assert res_opt.lower == 1.0 and res_opt.upper == 1.0 and res_opt.optimal
    assert res_opt.funnel.bound == 1 and res_opt.funnel.solved == 1
    assert calls == ["a"]

    def step_mixed(c: Cand, _best: float) -> Solved[str] | Infeasible | SpaceBounded:
        if c.name == "a":
            return Solved("a", 1.1, 1.1, True)
        return SpaceBounded(lower=0.8)

    res_bnd = ops.solve(
        ops.of((Cand("a", 1.0), Cand("u", 0.8))),
        step_mixed,
        bound=lambda c: c.lb,
    )
    assert res_bnd.winner == "a"
    assert res_bnd.lower == 0.8 and res_bnd.upper == 1.1 and not res_bnd.optimal

    m = Machine()
    one = Broadcast(size=1)
    el_w = Pair(left=Symbol(symbol="Cols", size=64), right=Broadcast(size=64))
    w_t = DmTensor(name="w", scalar=Scalar.F8E4M3, chip=one, cluster=one, slice=one, element=el_w)
    y_t = DmTensor(name="y", scalar=Scalar.BF16, chip=one, cluster=one, slice=one, element=el_w)
    rw = Run(
        bind="w", op="LoadWt", named="lw", position=(Index(var="l"),), operands=(), output="w",
        axes=(("Cols", IteratorKind.PARALLEL),), dma=Dma.TENSOR,
    )  # fmt: skip
    rm = Run(
        bind="y",
        op="MM",
        named="mm",
        position=(Index(var="l"),),
        operands=(Operand(name="w"),),
        output="y",
        axes=(("Cols", IteratorKind.PARALLEL),),
        tu=Tu.MAIN,
    )
    lay = Each(
        axis="Layer", tile=None, count="layers", var="l", carry="()", bind="o", init="()",
        result="y", body=(rw, rm),
    )  # fmt: skip
    sched = ScheduleIr(
        family="unit::bnb",
        chips=1,
        counts=(("Layer", "layers", 4), ("Cols", "cols", 64)),
        tensors=(w_t, y_t),
        body=(lay,),
    )
    v_ir = visa.VisaIr(
        "bnb",
        1,
        work.Graph(
            (
                work.Hbm("lw", 4096, 256, work.HbmDirection.READ, work.Engine.TDMA),
                work.Dpe("mm", 64 * 1024 * 1024, Scalar.F8E4M3, work.ComputeUnit.MAIN),
            ),
            (),
        ),
    )
    q = RegionQuery(Envelope(()), Target(m), Duration.parse("3s"))
    expanded = topology.expand(topology.Topology(sched), v_ir, q.envelope, q.target)
    assert expanded.log.funnel.raw >= 2
    assert isinstance(validity.check(expanded.items[0], v_ir, q.envelope, q.target), Ok)
    solved, funnel = bound.solve_space(sched, v_ir, q)
    assert isinstance(solved, SolvedRegion)
    assert solved.solution.dual_lower <= solved.solution.primal_upper + 1e-6
    assert funnel.raw >= funnel.canonical >= funnel.valid >= funnel.solved >= 1
    for cand in expanded.items:
        lb = bound.floor(cand, sched, v_ir, q)
        assert lb >= 0.0
    assert bound.program_floor(solved.program) <= solved.solution.primal_upper + 1e-6


def test_result_map_bind_collect_and_proof_monoid() -> None:
    """`Result.map`/`bind`, `collect`, and `Proof` satisfy monoid and applicative laws."""
    ok_v: Result[int, Proof] = Ok(2)
    err_v: Result[int, Proof] = Err(Proof(lower=2.0, reasons=("r1",)))
    assert ok_v.map(lambda x: x * 3).bind(lambda x: Ok(x + 1)) == Ok(7)
    assert err_v.map(lambda x: x * 3).bind(lambda x: Ok(x + 1)) == err_v

    p1 = Proof(lower=2.0, reasons=("a",))
    p2 = Proof(lower=1.5, reasons=("b",))
    assert collect((Ok(1), Ok(2)), Proof()) == Ok((1, 2))
    collected_err = collect((Ok(1), Err(p1), Err(p2)), Proof())
    assert collected_err == Err(Proof(lower=1.5, reasons=("a", "b")))
    assert Proof().combine(p1) == p1 and p1.combine(Proof()) == p1


def test_broadcast1_ring_cycle_law_and_lowering(tmp_path: Path) -> None:
    """`Broadcast1` lowers `slice0`/`ring_size` and prices at `(2 * slice0 + 3)` cycles/packet."""
    m = Machine()
    uncont = MemoryContention.UNCONTENDED

    def make_sto(origin: str, elem_type: str, elems: int) -> dict[str, object]:
        return {
            "metadata": {"origin": origin},
            "kind": {
                "TensorOp": {
                    "StoTrf": {
                        "args": {
                            "fetch": {
                                "sram_input_shape": {
                                    "region": "Sram",
                                    "mappings": {
                                        "Cluster": {"Broadcast": {"size": 2}},
                                        "Partitioning": {"Broadcast": {"size": 256}},
                                        "InSlice": {"Broadcast": {"size": elems}},
                                    },
                                },
                                "sram_input_element_type": elem_type,
                                "broadcast_kind": {"Broadcast1": {"slice1": 4, "slice0": 64}},
                            }
                        },
                        "output": {"Fresh": 1},
                    }
                }
            },
        }

    doc = {
        "launches": [["step", {"chip": 1}]],
        "functions": {
            "step": {
                "body": [
                    make_sto("b1_bf16", "Bfloat16", 2048),
                    make_sto("b1_fp8", "Float8e4m3", 2048),
                ]
            }
        },
    }
    path = tmp_path / "bcast1.visa.json"
    path.write_text(json.dumps(doc))
    loaded = visa.load(path)
    assert isinstance(loaded, Ok)
    sw_bf16 = next(it for it in loaded.value.by_origin("b1_bf16") if isinstance(it, work.Switch))
    sw_fp8 = next(it for it in loaded.value.by_origin("b1_fp8") if isinstance(it, work.Switch))
    assert sw_bf16.ring_size == 64 and sw_bf16.slice0 == 64 and sw_bf16.slice_bytes == 4096
    assert sw_fp8.ring_size == 64 and sw_fp8.slice0 == 64 and sw_fp8.slice_bytes == 2048

    d_bf16 = cost.duration(sw_bf16, uncont, m)
    d_fp8 = cost.duration(sw_fp8, uncont, m)
    assert 8.5 <= d_bf16.midpoint.microseconds <= 10.0
    assert 4.5 <= d_fp8.midpoint.microseconds <= 5.7
    assert d_bf16.lower > d_fp8.upper


def test_hbm_occupancy_cross_pe_remap_and_gather_floor(tmp_path: Path) -> None:
    """VISA lowering populates HBM occupancy/replicas, cross-PE remap cap, and gather req floor."""
    m = Machine()
    uncont = MemoryContention.UNCONTENDED
    dram_4m = {"region": "Dram", "mappings": {"InSlice": {"Broadcast": {"size": 4 * 1024 * 1024}}}}
    dram_1m = {"region": "Dram", "mappings": {"InSlice": {"Broadcast": {"size": 1024 * 1024}}}}
    sram_1cl = {
        "region": "Sram",
        "mappings": {
            "Cluster": {
                "Padding": {"inner": {"Broadcast": {"size": 1}}, "padding": 2, "kind": "Top"}
            },
            "Partitioning": {"Broadcast": {"size": 256}},
            "InSlice": {"Broadcast": {"size": 16384}},
        },
    }
    sram_2cl_half_pe = {
        "region": "Sram",
        "mappings": {
            "Cluster": {"Broadcast": {"size": 2}},
            "Partitioning": {"Broadcast": {"size": 128}},
            "InSlice": {"Broadcast": {"size": 16384}},
        },
    }
    sram_full = {
        "region": "Sram",
        "mappings": {
            "Cluster": {"Broadcast": {"size": 2}},
            "Partitioning": {"Broadcast": {"size": 256}},
            "InSlice": {"Broadcast": {"size": 8192}},
        },
    }
    sram_remap_dst = {
        "region": "Sram",
        "mappings": {
            "Cluster": {"Broadcast": {"size": 2}},
            "Partitioning": {
                "Pair": {
                    "left": {"Broadcast": {"size": 4}},
                    "right": {"Broadcast": {"size": 64}},
                }
            },
            "InSlice": {"Broadcast": {"size": 8192}},
        },
    }
    sram_rep8 = {
        "region": "Sram",
        "mappings": {
            "Cluster": {"Broadcast": {"size": 2}},
            "Partitioning": {"Broadcast": {"size": 256}},
            "InSlice": {"Broadcast": {"size": 16384}},
        },
    }
    gather_vals = {
        "region": "Sram",
        "mappings": {
            "Cluster": {"Broadcast": {"size": 2}},
            "Partitioning": {"Broadcast": {"size": 256}},
            "InSlice": {"Broadcast": {"size": 256}},
        },
    }
    idx_2048 = {"region": "Dram", "mappings": {"InSlice": {"Broadcast": {"size": 4096}}}}
    idx_512 = {"region": "Dram", "mappings": {"InSlice": {"Broadcast": {"size": 1024}}}}

    doc = {
        "launches": [["step", {"chip": 1}]],
        "functions": {
            "step": {
                "body": [
                    {
                        "metadata": {"origin": "rd_1cl"},
                        "kind": {
                            "TensorOp": {
                                "Dma": {
                                    "args": {
                                        "input_buffer_type": "Dram",
                                        "output_buffer_type": "Sram",
                                        "input_shape": dram_4m,
                                        "input_element_type": "Float8e4m3",
                                        "output_shape": sram_1cl,
                                        "output_element_type": "Float8e4m3",
                                    },
                                    "output": {"Fresh": 1},
                                }
                            }
                        },
                    },
                    {
                        "metadata": {"origin": "rd_half"},
                        "kind": {
                            "TensorOp": {
                                "Dma": {
                                    "args": {
                                        "input_buffer_type": "Dram",
                                        "output_buffer_type": "Sram",
                                        "input_shape": dram_4m,
                                        "input_element_type": "Float8e4m3",
                                        "output_shape": sram_2cl_half_pe,
                                        "output_element_type": "Float8e4m3",
                                    },
                                    "output": {"Fresh": 2},
                                }
                            }
                        },
                    },
                    {
                        "metadata": {"origin": "rd_full"},
                        "kind": {
                            "TensorOp": {
                                "Dma": {
                                    "args": {
                                        "input_buffer_type": "Dram",
                                        "output_buffer_type": "Sram",
                                        "input_shape": dram_4m,
                                        "input_element_type": "Float8e4m3",
                                        "output_shape": sram_full,
                                        "output_element_type": "Float8e4m3",
                                    },
                                    "output": {"Fresh": 3},
                                }
                            }
                        },
                    },
                    {
                        "metadata": {"origin": "rd_rep8"},
                        "kind": {
                            "TensorOp": {
                                "Dma": {
                                    "args": {
                                        "input_buffer_type": "Dram",
                                        "output_buffer_type": "Sram",
                                        "input_shape": dram_1m,
                                        "input_element_type": "Float8e4m3",
                                        "output_shape": sram_rep8,
                                        "output_element_type": "Float8e4m3",
                                    },
                                    "output": {"Fresh": 4},
                                }
                            }
                        },
                    },
                    {
                        "metadata": {"origin": "dm_remap"},
                        "kind": {
                            "TensorOp": {
                                "Dma": {
                                    "args": {
                                        "input_buffer_type": "Sram",
                                        "output_buffer_type": "Sram",
                                        "input_shape": sram_full,
                                        "input_element_type": "Float8e4m3",
                                        "output_shape": sram_remap_dst,
                                        "output_element_type": "Float8e4m3",
                                    },
                                    "output": {"Fresh": 5},
                                }
                            }
                        },
                    },
                    {
                        "metadata": {"origin": "gather_hi"},
                        "kind": {
                            "TensorOp": {
                                "DmaGather": {
                                    "args": {
                                        "values_shape": gather_vals,
                                        "indices_shape": idx_2048,
                                        "element_type": "Float8e4m3",
                                    },
                                    "output": {"Fresh": 6},
                                }
                            }
                        },
                    },
                    {
                        "metadata": {"origin": "gather_lo"},
                        "kind": {
                            "TensorOp": {
                                "DmaGather": {
                                    "args": {
                                        "values_shape": gather_vals,
                                        "indices_shape": idx_512,
                                        "element_type": "Float8e4m3",
                                    },
                                    "output": {"Fresh": 7},
                                }
                            }
                        },
                    },
                ]
            }
        },
    }
    path = tmp_path / "physics.visa.json"
    path.write_text(json.dumps(doc))
    loaded = visa.load(path)
    assert isinstance(loaded, Ok)
    vir = loaded.value

    it_1cl = vir.by_origin("rd_1cl")[0]
    it_half = vir.by_origin("rd_half")[0]
    it_full = vir.by_origin("rd_full")[0]
    it_rep8 = vir.by_origin("rd_rep8")[0]
    assert isinstance(it_1cl, work.Hbm) and it_1cl.active_clusters == 1 and it_1cl.active_pes == 4
    assert (
        isinstance(it_half, work.Hbm) and it_half.active_clusters == 2 and it_half.active_pes == 4
    )
    assert isinstance(it_rep8, work.Hbm) and it_rep8.replicas == 8
    d_1cl = cost.duration(it_1cl, uncont, m)
    d_half = cost.duration(it_half, uncont, m)
    d_full = cost.duration(it_full, uncont, m)
    assert d_1cl.lower > d_half.lower > d_full.lower
    assert d_1cl.midpoint.microseconds >= 6.0

    remap = vir.by_origin("dm_remap")[0]
    assert isinstance(remap, work.Sram) and remap.cross_pe and not remap.cross_cluster
    d_remap = cost.duration(remap, uncont, m)
    d_plain = cost.duration(work.Sram("plain", remap.bytes_count, 8, False), uncont, m)
    assert d_remap.midpoint.microseconds >= 10.5
    assert d_remap.lower > d_plain.upper

    bg_hbm = work.Hbm("bg", 32 * 1024 * 1024, 256, work.HbmDirection.READ, work.Engine.PDMA)
    solo_sram = cost.estimate(visa.VisaIr("s", 1, work.Graph((remap,), ())), cost.Shape(()), m)
    both_sram = cost.estimate(
        visa.VisaIr("b", 1, work.Graph((bg_hbm, remap), ())), cost.Shape(()), m
    )
    sp_both = next(sp for sp in both_sram.spans if sp.origin == "dm_remap")
    assert sp_both.end.midpoint > solo_sram.total.midpoint

    g_hi = vir.by_origin("gather_hi")[0]
    g_lo = vir.by_origin("gather_lo")[0]
    assert isinstance(g_hi, work.Hbm) and g_hi.requests == 4096
    assert isinstance(g_lo, work.Hbm) and g_lo.requests == 1024
    dg_hi = cost.duration(g_hi, uncont, m)
    dg_lo = cost.duration(g_lo, uncont, m)
    assert 5.2 <= dg_hi.midpoint.microseconds <= 6.3
    assert 2.2 <= dg_lo.midpoint.microseconds <= 2.9
    assert dg_hi.lower > dg_lo.upper


def test_render_multi_input_and_compiler_code_limit() -> None:
    """`Printer` renders 0, 1, and multi-HBM/state signatures; `Compiler` caps code at 0x280000."""
    one = Broadcast(size=1)
    el_row = Pair(left=Symbol(symbol="Row", size=64), right=Broadcast(size=64))
    h0 = HbmTensor(name="streams", scalar=Scalar.BF16, chip=one, element=el_row)
    h1 = HbmTensor(name="kv_cache", scalar=Scalar.F8E4M3, chip=one, element=Broadcast(size=4096))
    st = DmTensor(
        name="state",
        scalar=Scalar.F32,
        chip=one,
        cluster=one,
        slice=one,
        element=Broadcast(size=64),
    )
    run = Run(
        bind="out",
        op="Step",
        named="step",
        position=(At(step=0),),
        operands=(Operand(name="streams"), Operand(name="kv_cache"), Operand(name="state")),
        output="out",
    )
    sched = ScheduleIr(
        family="unit::multi_sig",
        chips=1,
        counts=(("Row", "rows", 64),),
        tensors=(h0, h1, st, HbmTensor(name="out", scalar=Scalar.BF16, chip=one, element=el_row)),
        body=(run,),
    )
    src = schedule.render(sched)
    assert "pub type OutputHbm = HbmTensor<bf16, Chip, m![Row, 64]>;" in src
    assert "pub type KvCacheHbm = HbmTensor<f8e4m3, Chip, m![4096]>;" in src
    assert "pub type StateDm = DmTensor<f32, Chip, m![1], m![1], m![64]>;" in src
    assert "streams: S::Handle<mapping::OutputHbm>," in src
    assert "kv_cache: S::Handle<mapping::KvCacheHbm>," in src
    assert "state: S::Handle<mapping::StateDm>," in src

    compiler = Compiler()
    machine = Machine()
    assert compiler.code_limit == 0x280000
    assert compiler.code_budget(machine) == 0x280000
    rlir_over = RlIr(RlSchema.V2, "step", 1, work.Graph((), ()), (0x280000 + 64,), 1)
    default_diff = diff.diff(visa.VisaIr("step", 1, work.Graph((), ())), rlir_over, machine)
    compiler_diff = diff.diff(
        visa.VisaIr("step", 1, work.Graph((), ())), rlir_over, machine, compiler=compiler
    )
    assert default_diff.overflow_pes == ()
    assert compiler_diff.overflow_pes == (diff.CodeOverflow(0, 0x280000 + 64, 0x280000),)

    left = WorkTotals(hbm=100.0, dpe=2.0, max_dpe=2.0)
    right = WorkTotals(hbm=50.0, dpe=5.0, max_dpe=5.0)
    assert WorkTotals().combine(left) == left and left.combine(WorkTotals()) == left
    assert left.combine(right) == WorkTotals(hbm=150.0, dpe=7.0, max_dpe=5.0)


def test_floor_dual_context_single_origin_split_items() -> None:
    """Two independent 40 us `work.Dpe` items sharing one origin yield a 40 us realized floor."""
    machine = Machine()
    macs_40us = round(40e-6 * machine.chip.cluster.pe.tu.dpe.peak_fp8)
    one = Broadcast(size=1)
    run = Run(bind="y", op="MM", named="mm", position=(At(step=0),), operands=(), output="y")
    schedule_ir = ScheduleIr(
        family="unit::dual_ctx_floor",
        chips=1,
        counts=(),
        tensors=(
            DmTensor(name="y", scalar=Scalar.BF16, chip=one, cluster=one, slice=one, element=one),
        ),
        body=(run,),
    )
    visa_ir = visa.VisaIr(
        "dual_ctx",
        1,
        work.Graph(
            (
                work.Dpe("mm", macs_40us, Scalar.F8E4M3, work.ComputeUnit.MAIN),
                work.Dpe("mm", macs_40us, Scalar.F8E4M3, work.ComputeUnit.MAIN),
            ),
            (),
        ),
    )
    floor_bound = cost.floor(schedule_ir, visa_ir, cost.Shape(()), machine)
    assert floor_bound.bottleneck is cost.Resource.DPE
    assert floor_bound.scope is cost.FloorScope.REALIZED
    assert floor_bound.duration.microseconds == pytest.approx(40.0, rel=1e-6)
    assert cost.Floor(Duration(10.0), cost.Resource.HBM).scope is cost.FloorScope.REALIZED


def test_floor_separates_single_execution_from_loop_multiplicity() -> None:
    """Four independent 10 us DPE loop iterations yield `max(10, 40/2) = 20 us`, not `40 us`."""
    machine = Machine()
    macs_10us = round(10e-6 * machine.chip.cluster.pe.tu.dpe.peak_fp8)
    one = Broadcast(size=1)
    run_mm = Run(
        bind="y",
        op="MM",
        named="mm",
        position=(Index(var="k"),),
        operands=(),
        output="y",
        tu=Tu.MAIN,
    )
    loop = Each(axis="Layer", tile=None, count="layers", var="k", carry="()", body=(run_mm,))
    schedule_ir = ScheduleIr(
        family="unit::loop_mult_floor",
        chips=1,
        counts=(("Layer", "layers", 4),),
        tensors=(
            DmTensor(name="y", scalar=Scalar.BF16, chip=one, cluster=one, slice=one, element=one),
        ),
        body=(loop,),
    )
    visa_ir = visa.VisaIr(
        "loop_mult",
        1,
        work.Graph((work.Dpe("mm", macs_10us, Scalar.F8E4M3, work.ComputeUnit.MAIN),), ()),
    )
    floor_bound = cost.floor(schedule_ir, visa_ir, cost.Shape((("Layer", 4),)), machine)
    assert floor_bound.bottleneck is cost.Resource.DPE
    assert floor_bound.scope is cost.FloorScope.REALIZED
    assert floor_bound.duration.microseconds == pytest.approx(20.0, rel=1e-6)


def test_timeline_contention_permutation_invariant() -> None:
    """Independent `Hbm` and `Dpe` ready at t=0 yield identical total and spans in either order."""
    machine = Machine()
    hbm = work.Hbm("h", 32 * 1024 * 1024, 256, work.HbmDirection.READ, work.Engine.TDMA)
    dpe = work.Dpe("d", 4 * 10**10, Scalar.F8E4M3, work.ComputeUnit.MAIN)
    solo = cost.estimate(visa.VisaIr("solo", 1, work.Graph((dpe,), ())), cost.Shape(()), machine)
    forward_tl = cost.estimate(
        visa.VisaIr("hd", 1, work.Graph((hbm, dpe), ())), cost.Shape(()), machine
    )
    reverse_tl = cost.estimate(
        visa.VisaIr("dh", 1, work.Graph((dpe, hbm), ())), cost.Shape(()), machine
    )
    assert forward_tl.total == reverse_tl.total
    assert forward_tl.convergence is cost.Convergence.CONVERGED
    assert reverse_tl.convergence is cost.Convergence.CONVERGED
    forward_spans = {span.origin: (span.start, span.end) for span in forward_tl.spans}
    reverse_spans = {span.origin: (span.start, span.end) for span in reverse_tl.spans}
    assert forward_spans == reverse_spans
    assert forward_spans["d"][1].midpoint > solo.total.midpoint


def test_timeline_expand_replicates_visa_edges_by_coordinate() -> None:
    """A 3-trip `Each` loop preserves intra-iteration VISA-only edges by exact `coord`."""
    machine = Machine()
    one = Broadcast(size=1)
    run_a = Run(
        bind="a",
        op="Load",
        named="a",
        position=(Index(var="r"),),
        operands=(),
        output="a",
        dma=Dma.TENSOR,
    )
    run_b = Run(
        bind="b",
        op="MM",
        named="b",
        position=(Index(var="r"),),
        operands=(),
        output="b",
        tu=Tu.MAIN,
    )
    loop = Each(axis="Row", tile=None, count="rows", var="r", carry="()", body=(run_a, run_b))
    schedule_ir = ScheduleIr(
        family="unit::visa_edges",
        chips=1,
        counts=(("Row", "rows", 3),),
        tensors=(
            DmTensor(name="a", scalar=Scalar.BF16, chip=one, cluster=one, slice=one, element=one),
            DmTensor(name="b", scalar=Scalar.BF16, chip=one, cluster=one, slice=one, element=one),
        ),
        body=(loop,),
    )
    visa_ir = visa.VisaIr(
        "edges",
        1,
        work.Graph(
            (
                work.Hbm("a", 8 * 1024 * 1024, 256, work.HbmDirection.READ, work.Engine.TDMA),
                work.Dpe("b", 10**10, Scalar.F8E4M3, work.ComputeUnit.MAIN),
            ),
            (work.Edge(source="a", target="b", reason="order"),),
        ),
    )
    event_graph = cost.expand(schedule_ir, visa_ir, cost.Shape((("Row", 3),)))
    edge_coords = {
        (
            event_graph.events[src].origin,
            event_graph.events[src].coord,
            event_graph.events[dst].origin,
            event_graph.events[dst].coord,
        )
        for src, dst in event_graph.edges
    }
    expected_coords = {
        ("a", (("Row", iteration),), "b", (("Row", iteration),)) for iteration in range(3)
    }
    assert expected_coords == edge_coords
    assert all("#" not in event.origin for event in event_graph.events)

    timeline = cost.estimate(schedule_ir, cost.Shape((("Row", 3),)), machine, visa=visa_ir)
    assert timeline.convergence is cost.Convergence.CONVERGED
    by_coord = {(span.origin, span.coord): span for span in timeline.spans}
    for iteration in range(3):
        coord = (("Row", iteration),)
        assert by_coord[("b", coord)].start.lower >= by_coord[("a", coord)].end.lower


@pytest.mark.parametrize("direction", ["broadcast", "join"])
def test_event_graph_cross_scope_broadcast_and_join_edges(direction: str) -> None:
    """`EventGraph` connects outer->inner broadcast and inner->outer join VISA-only edges."""
    one = Broadcast(size=1)
    run_outer = Run(
        bind="outer",
        op="Load",
        named="outer",
        position=(At(step=0),),
        operands=(),
        output="outer",
        dma=Dma.TENSOR,
    )
    run_inner = Run(
        bind="inner",
        op="MM",
        named="inner",
        position=(Index(var="r"),),
        operands=(),
        output="inner",
        tu=Tu.MAIN,
    )
    loop = Each(axis="Row", tile=None, count="rows", var="r", carry="()", body=(run_inner,))
    body = (run_outer, loop) if direction == "broadcast" else (loop, run_outer)
    schedule_ir = ScheduleIr(
        family=f"unit::{direction}",
        chips=1,
        counts=(("Row", "rows", 3),),
        tensors=(
            DmTensor(
                name="outer", scalar=Scalar.BF16, chip=one, cluster=one, slice=one, element=one
            ),
            DmTensor(
                name="inner", scalar=Scalar.BF16, chip=one, cluster=one, slice=one, element=one
            ),
        ),
        body=body,
    )
    edge = (
        work.Edge(source="outer", target="inner", reason="order")
        if direction == "broadcast"
        else work.Edge(source="inner", target="outer", reason="order")
    )
    visa_ir = visa.VisaIr(
        direction,
        1,
        work.Graph(
            (
                work.Hbm("outer", 4 * 1024 * 1024, 256, work.HbmDirection.READ, work.Engine.TDMA),
                work.Dpe("inner", 10**9, Scalar.F8E4M3, work.ComputeUnit.MAIN),
            ),
            (edge,),
        ),
    )
    event_graph = cost.expand(schedule_ir, visa_ir, cost.Shape((("Row", 3),)))
    pairs = {
        (
            event_graph.events[src].origin,
            event_graph.events[src].coord,
            event_graph.events[dst].origin,
            event_graph.events[dst].coord,
        )
        for src, dst in event_graph.edges
    }
    if direction == "broadcast":
        assert pairs == {("outer", (), "inner", (("Row", idx),)) for idx in range(3)}
    else:
        assert pairs == {("inner", (("Row", idx),), "outer", ()) for idx in range(3)}


def test_timeline_convergence_detects_oscillation() -> None:
    """`simulate` reports `Convergence.OSCILLATING` when contention modes revisit a prior state."""
    machine = Machine()
    events = (
        cost.Event("e0", (), work.Sram("e0", 2097152, 8, False, cross_pe=True)),
        cost.Event("e1", (), work.Ve("e1", 10**9, 1, work.ComputeUnit.MAIN)),
        cost.Event("e2", (), work.Ve("e2", 2 * 10**8, 1, work.ComputeUnit.SUB)),
        cost.Event(
            "e3", (), work.Hbm("e3", 2097152, 256, work.HbmDirection.READ, work.Engine.TDMA)
        ),
        cost.Event("e4", (), work.Ve("e4", 2 * 10**9, 1, work.ComputeUnit.SUB)),
        cost.Event(
            "e5", (), work.Hbm("e5", 8388608, 256, work.HbmDirection.READ, work.Engine.TDMA)
        ),
        cost.Event(
            "e6", (), work.Hbm("e6", 8388608, 256, work.HbmDirection.READ, work.Engine.TDMA)
        ),
        cost.Event("e7", (), work.Sram("e7", 2097152, 8, False, cross_pe=True)),
        cost.Event("e8", (), work.Hbm("e8", 8388608, 256, work.HbmDirection.RW, work.Engine.TDMA)),
    )
    edges = ((0, 8), (1, 3), (1, 4), (1, 6), (2, 5), (2, 6), (2, 8), (3, 6), (4, 7), (5, 8))
    spans, total, convergence = cost.simulate(
        cost.EventGraph(events, edges), machine, Interval.ZERO
    )
    assert len(spans) == len(events)
    assert total.lower.microseconds > 0.0
    assert convergence is cost.Convergence.OSCILLATING


def test_verify_rejects_tampered_emitted_schedule_realization() -> None:
    """`verify()` rejects tampered tile, unit, dropped op, dropped tile, bogus tile, and shift."""
    machine = Machine()
    one = Broadcast(size=1)
    run_mm = Run(
        bind="x",
        op="MM",
        named="mm",
        position=(Index(var="t"),),
        operands=(),
        output="x",
        axes=(("Row", IteratorKind.PARALLEL),),
        tu=Tu.MAIN,
    )
    loop = Each(axis="Row", tile=32, count="rows", var="t", carry="()", body=(run_mm,))
    schedule_ir = ScheduleIr(
        family="unit::realize",
        chips=1,
        counts=(("Row", "rows", 128),),
        tensors=(
            DmTensor(
                name="x",
                scalar=Scalar.BF16,
                chip=one,
                cluster=one,
                slice=one,
                element=Broadcast(size=32),
            ),
        ),
        body=(loop,),
    )
    visa_ir = visa.VisaIr(
        "realize",
        1,
        work.Graph((work.Dpe("mm", 10**10, Scalar.F8E4M3, work.ComputeUnit.MAIN),), ()),
    )
    envelope = Envelope((AxisRange("Row", range(128, 129)),))
    outcome = search.solve(schedule_ir, visa_ir, envelope, machine, Duration.parse("2s"))
    assert isinstance(outcome, search.Optimal | search.Bounded)
    verified = search.verify(outcome, schedule_ir, visa_ir, envelope, machine)
    assert isinstance(verified, Ok)
    assert verified.value.floor_scope is cost.FloorScope.REALIZED

    emitted_loop = outcome.schedule.body[0]
    assert isinstance(emitted_loop, Each) and emitted_loop.tile is not None
    bad_tile_loop = emitted_loop.model_copy(update={"tile": emitted_loop.tile * 2})
    bad_tile_out = replace(
        outcome, schedule=outcome.schedule.model_copy(update={"body": (bad_tile_loop,)})
    )
    tile_result = search.verify(bad_tile_out, schedule_ir, visa_ir, envelope, machine)
    assert isinstance(tile_result, Err) and tile_result.error.site == "realization.tile.Row"

    dropped_tile_loop = emitted_loop.model_copy(update={"tile": None})
    dropped_tile_out = replace(
        outcome, schedule=outcome.schedule.model_copy(update={"body": (dropped_tile_loop,)})
    )
    dropped_tile_result = search.verify(dropped_tile_out, schedule_ir, visa_ir, envelope, machine)
    assert isinstance(dropped_tile_result, Err)
    assert dropped_tile_result.error.site == "realization.tile.Row"

    bogus_tile_loop = Each(
        axis="Bogus", tile=16, count="bogus", var="b", carry="()", body=(emitted_loop,)
    )
    bogus_tile_out = replace(
        outcome, schedule=outcome.schedule.model_copy(update={"body": (bogus_tile_loop,)})
    )
    bogus_tile_result = search.verify(bogus_tile_out, schedule_ir, visa_ir, envelope, machine)
    assert isinstance(bogus_tile_result, Err)
    assert bogus_tile_result.error.site == "realization.tile.Bogus"

    emitted_run = emitted_loop.body[0]
    assert isinstance(emitted_run, Run) and isinstance(emitted_run.method, DirectMethod)
    flipped = Tu.SUB if emitted_run.method.tu is Tu.MAIN else Tu.MAIN
    bad_unit_loop = emitted_loop.model_copy(
        update={"body": (emitted_run.model_copy(update={"tu": flipped, "exec_method": None}),)}
    )
    bad_unit_out = replace(
        outcome, schedule=outcome.schedule.model_copy(update={"body": (bad_unit_loop,)})
    )
    unit_result = search.verify(bad_unit_out, schedule_ir, visa_ir, envelope, machine)
    assert isinstance(unit_result, Err) and unit_result.error.site == "realization.unit.mm"

    bad_drop_loop = emitted_loop.model_copy(update={"body": ()})
    bad_drop_out = replace(
        outcome, schedule=outcome.schedule.model_copy(update={"body": (bad_drop_loop,)})
    )
    drop_result = search.verify(bad_drop_out, schedule_ir, visa_ir, envelope, machine)
    assert isinstance(drop_result, Err) and drop_result.error.site == "realization.op.mm"

    run_load = Run(
        bind="w",
        op="Load",
        named="lw",
        position=(Index(var="l"),),
        operands=(),
        output="w",
        dma=Dma.TENSOR,
    )
    run_comp = Run(
        bind="y",
        op="MM",
        named="comp",
        position=(Index(var="l"),),
        operands=(Operand(name="w"),),
        output="y",
        tu=Tu.MAIN,
    )
    pipe_loop = Each(
        axis="Layer",
        tile=None,
        count="layers",
        var="l",
        carry="y",
        bind="out",
        init="y",
        result="y",
        body=(run_load, run_comp),
    )
    pipe_sched = ScheduleIr(
        family="unit::pipe_shift",
        chips=1,
        counts=(("Layer", "layers", 4),),
        tensors=(
            DmTensor(name="w", scalar=Scalar.BF16, chip=one, cluster=one, slice=one, element=one),
            DmTensor(name="y", scalar=Scalar.BF16, chip=one, cluster=one, slice=one, element=one),
        ),
        body=(pipe_loop,),
    )
    pipe_visa = visa.VisaIr(
        "pipe_shift",
        1,
        work.Graph(
            (
                work.Hbm("lw", 16 * 1024 * 1024, 256, work.HbmDirection.READ, work.Engine.TDMA),
                work.Dpe("comp", 2 * 10**10, Scalar.F8E4M3, work.ComputeUnit.MAIN),
            ),
            (),
        ),
    )
    pipe_env = Envelope(())
    pipe_out = search.solve(pipe_sched, pipe_visa, pipe_env, machine, Duration.parse("2s"))
    assert isinstance(pipe_out, search.Optimal | search.Bounded)
    assert isinstance(search.verify(pipe_out, pipe_sched, pipe_visa, pipe_env, machine), Ok)

    def strip_shifts(steps: tuple[schedule.Step, ...]) -> tuple[schedule.Step, ...]:
        cleaned: list[schedule.Step] = []
        for step in steps:
            if isinstance(step, Run):
                pos = tuple(
                    Index(var=coord.var, shift=0) if isinstance(coord, Index) else coord
                    for coord in step.position
                )
                cleaned.append(step.model_copy(update={"position": pos}))
            elif isinstance(step, Each):
                cleaned.append(step.model_copy(update={"body": strip_shifts(step.body)}))
            else:
                cleaned.append(step)
        return tuple(cleaned)

    stripped_out = replace(
        pipe_out,
        schedule=pipe_out.schedule.model_copy(
            update={"body": strip_shifts(pipe_out.schedule.body)}
        ),
    )
    shift_result = search.verify(stripped_out, pipe_sched, pipe_visa, pipe_env, machine)
    assert isinstance(shift_result, Err) and shift_result.error.site == "realization.shift.lw"


def test_floor_scope_propagates_to_certified_hierarchy_and_cli(
    fixtures_dir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """`FloorScope` provenance flows into `Certified`, `FloorHierarchy`, `RenderedSchedule`, CLI."""
    sched_path, visa_path = fixtures_dir / "schedule.json", fixtures_dir / "visa.json"
    schedule_ir = ScheduleIr.model_validate_json(sched_path.read_text(encoding="utf-8"))
    loaded_visa = visa.load(visa_path)
    assert isinstance(loaded_visa, Ok)
    solved = cli.solve(schedule_ir, visa=loaded_visa.value, budget=Duration.parse("2s"))
    assert isinstance(solved, Ok) and isinstance(solved.value, cli.RenderedSchedule)
    assert solved.value.floor_scope is cost.FloorScope.REALIZED
    assert solved.value.floor_ratio is not None and solved.value.floor_ratio >= 1.0

    exit_code = cli.main(
        ["scheduler", "solve", str(sched_path), "--visa", str(visa_path), "--budget", "2s"]
    )
    assert exit_code == cli.ExitCode.OK
    captured = capsys.readouterr()
    assert "floor_scope=realized" in captured.err

    analyzed = cli.analyze(schedule_ir, visa=loaded_visa.value, budget=Duration.parse("2s"))
    assert isinstance(analyzed, Ok) and isinstance(analyzed.value, cli.AnalysisOutcome)
    assert analyzed.value.hierarchy is not None
    assert analyzed.value.hierarchy.floor_scope is cost.FloorScope.REALIZED


def test_visa_tensor_dma_sram_redistribute_lowers_to_cross_cluster_sram(tmp_path: Path) -> None:
    """`TensorDmaSramRedistribute` lowers onto `work.Sram(..., cross_cluster=True)`."""
    doc = {
        "functions": {
            "redist": {
                "body": [
                    {
                        "metadata": {"origin": "cluster_swap_0"},
                        "kind": {
                            "TensorOp": {
                                "TensorDmaSramRedistribute": {
                                    "args": {
                                        "output_element_type": "BFloat16",
                                        "output_shape": {
                                            "region": "Sram",
                                            "mappings": {
                                                "Chip": {"Broadcast": {"size": 1}},
                                                "Cluster": {"Broadcast": {"size": 2}},
                                                "Partitioning": {"Broadcast": {"size": 256}},
                                                "InSlice": {"Broadcast": {"size": 1024}},
                                            },
                                        },
                                    },
                                    "input": 1,
                                    "output": {"Fresh": {"result": 2}},
                                }
                            }
                        },
                    }
                ]
            }
        }
    }
    visa_path = tmp_path / "redist.visa.json"
    visa_path.write_text(json.dumps(doc), encoding="utf-8")
    loaded = visa.load(visa_path)
    assert isinstance(loaded, Ok)
    items = loaded.value.by_origin("cluster_swap_0")
    assert len(items) == 1
    assert isinstance(items[0], work.Sram)
    assert items[0].cross_cluster is True
    assert items[0].bytes_count == 2 * 256 * 1024 * 2
    assert items[0].active_pes == 8
    assert items[0].active_slices == 512


def test_dm_ppn_granularity_saturation_infeasibility_and_carry_routing(tmp_path: Path) -> None:
    """`ResourceId.DM_PPN` fits 32/32 half-PPNs, rejects 33>32 under 256 MiB, and routes carries."""
    machine = Machine()
    assert Compiler().ppn_limit(machine) == 32
    assert Compiler(sram_reserve=0.125).ppn_limit(machine) == 28
    ppn_bytes = 16 << 20
    assert ppn_subunits(0, ppn_bytes, 2) == 0
    assert ppn_subunits(16 << 10, ppn_bytes, 2) == 1
    assert ppn_subunits(2 << 20, ppn_bytes, 2) == 1
    assert ppn_subunits(8 << 20, ppn_bytes, 2) == 1
    assert ppn_subunits((8 << 20) + 1, ppn_bytes, 2) == 2
    assert ppn_subunits(16 << 20, ppn_bytes, 2) == 2
    assert ppn_subunits(32 << 20, ppn_bytes, 2) == 4

    visa_path = tmp_path / "ppn_meta.visa.json"
    visa_path.write_text(
        json.dumps(
            {
                "functions": {"ppn_meta": {"body": ()}},
                "origin_peak_ppns": {"heavy_stage": 28},
                "pinned_outer_ppns": 1,
            }
        ),
        encoding="utf-8",
    )
    parsed_visa = visa.load(visa_path)
    assert isinstance(parsed_visa, Ok)
    assert parsed_visa.value.origin_peak_ppns == {"heavy_stage": 28}
    assert parsed_visa.value.pinned_outer_ppns == 1

    one = Broadcast(size=1)

    def make_dm_tensor(name: str, byte_count: int) -> DmTensor:
        return DmTensor(
            name=name,
            scalar=Scalar.U8,
            chip=one,
            cluster=one,
            slice=one,
            element=Broadcast(size=byte_count),
        )

    read_dir = work.HbmDirection.READ
    pos = (At(step=0),)
    load_table = Run(
        bind="table_dm", op="LoadTable", named="load_table", position=pos, operands=(),
        output="table_dm", dma=Dma.TENSOR,
    )  # fmt: skip
    load_weight = Run(
        bind="weight_dm", op="LoadWeight", named="load_weight", position=pos, operands=(),
        output="weight_dm", dma=Dma.TENSOR,
    )  # fmt: skip
    heavy_sat = Run(
        bind="heavy_out", op="HeavyStage", named="heavy_stage", position=pos,
        operands=(Operand(name="table_dm"), Operand(name="weight_dm")),
        output="heavy_out", tu=Tu.MAIN,
    )  # fmt: skip
    sat_schedule = ScheduleIr(
        family="unit::ppn_sat",
        chips=1,
        counts=(),
        tensors=(make_dm_tensor("table_dm", 8 << 20), make_dm_tensor("weight_dm", 16 << 20)),
        body=(load_table, load_weight, heavy_sat),
    )
    sat_visa = visa.VisaIr(
        function="ppn_sat",
        chips=1,
        graph=work.Graph(
            (
                work.Hbm("load_table", 8 << 20, 256, read_dir, work.Engine.TDMA),
                work.Hbm("load_weight", 16 << 20, 256, read_dir, work.Engine.TDMA),
                work.Dpe("heavy_stage", 4 * 10**10, Scalar.F8E4M3, work.ComputeUnit.MAIN),
            ),
            (),
        ),
        origin_peak_dm={"heavy_stage": 224 << 20, "load_table": 8 << 20, "load_weight": 16 << 20},
        origin_output_dm={"load_table": 8 << 20, "load_weight": 16 << 20},
        origin_peak_ppns={"heavy_stage": 28},
        pinned_outer_ppns=1,
    )
    envelope = Envelope(())
    sat_outcome = search.solve(sat_schedule, sat_visa, envelope, machine, Duration.parse("5s"))
    assert isinstance(sat_outcome, search.Optimal | search.Bounded)
    assert isinstance(search.verify(sat_outcome, sat_schedule, sat_visa, envelope, machine), Ok)

    load_extra = Run(
        bind="extra_dm", op="LoadExtra", named="load_extra", position=pos, operands=(),
        output="extra_dm", dma=Dma.TENSOR,
    )  # fmt: skip
    heavy_overflow = heavy_sat.model_copy(
        update={
            "operands": (
                Operand(name="table_dm"),
                Operand(name="weight_dm"),
                Operand(name="extra_dm"),
            )
        }
    )
    overflow_schedule = ScheduleIr(
        family="unit::ppn_overflow",
        chips=1,
        counts=(),
        tensors=(
            make_dm_tensor("table_dm", 8 << 20),
            make_dm_tensor("weight_dm", 16 << 20),
            make_dm_tensor("extra_dm", 2 << 20),
        ),
        body=(load_table, load_weight, load_extra, heavy_overflow),
    )
    overflow_items = (
        *sat_visa.graph.items,
        work.Hbm("load_extra", 2 << 20, 256, read_dir, work.Engine.TDMA),
    )
    overflow_visa = visa.VisaIr(
        function="ppn_overflow",
        chips=1,
        graph=work.Graph(overflow_items, ()),
        origin_peak_dm={
            "heavy_stage": 224 << 20,
            "load_table": 8 << 20,
            "load_weight": 16 << 20,
            "load_extra": 2 << 20,
        },
        origin_output_dm={"load_table": 8 << 20, "load_weight": 16 << 20, "load_extra": 2 << 20},
        origin_peak_ppns={"heavy_stage": 28},
        pinned_outer_ppns=1,
    )
    overflow_program = build(overflow_schedule, overflow_visa, envelope, machine)
    ppn_laws = [
        entry
        for entry in overflow_program.laws
        if isinstance(entry, search.program.law.Capacity) and entry.resource == ResourceId.DM_PPN
    ]
    assert len(ppn_laws) == 1 and ppn_laws[0].limit == 32
    overflow_region = search.solve_region(overflow_program, Duration.parse("5s"))
    assert isinstance(overflow_region, search.ProvenInfeasible)
    assert "cap_dm_ppn_s0" in overflow_region.constraints

    bytes_only_visa = replace(overflow_visa, origin_peak_ppns={}, pinned_outer_ppns=0)
    bytes_only_region = search.solve_region(
        build(overflow_schedule, bytes_only_visa, envelope, machine), Duration.parse("5s")
    )
    assert isinstance(bytes_only_region, search.RegionSolution)

    def make_hbm_tensor(name: str, byte_count: int) -> HbmTensor:
        return HbmTensor(
            name=name,
            scalar=Scalar.U8,
            chip=one,
            element=Broadcast(size=byte_count),
        )

    loop_pos = (Index(var="l"),)
    loop_table = load_table.model_copy(update={"position": loop_pos})
    loop_weight = load_weight.model_copy(update={"position": loop_pos})
    loop_heavy = Run(
        bind="heavy_out", op="HeavyStage", named="heavy_stage", position=loop_pos,
        operands=(Operand(name="state"), Operand(name="table_dm"), Operand(name="weight_dm")),
        output="heavy_out", tu=Tu.MAIN,
    )  # fmt: skip
    loop_extra = load_extra.model_copy(update={"position": loop_pos})
    loop_tail = Run(
        bind="state_next", op="TailStage", named="tail_stage", position=loop_pos,
        operands=(Operand(name="heavy_out"), Operand(name="extra_dm")),
        output="state_next", tu=Tu.MAIN,
    )  # fmt: skip
    loop_schedule = ScheduleIr(
        family="unit::ppn_route",
        chips=1,
        counts=(("Layer", "layers", 4),),
        tensors=(
            make_hbm_tensor("state", 4096),
            make_hbm_tensor("heavy_out", 4096),
            make_hbm_tensor("state_next", 4096),
            make_dm_tensor("table_dm", 8 << 20),
            make_dm_tensor("weight_dm", 16 << 20),
            make_dm_tensor("extra_dm", 2 << 20),
        ),
        body=(
            Each(
                axis="Layer",
                tile=None,
                count="layers",
                var="l",
                carry="state",
                init="state",
                bind="layer_out",
                result="state_next",
                body=(loop_table, loop_weight, loop_heavy, loop_extra, loop_tail),
            ),
        ),
    )
    loop_items = (
        work.Hbm("load_table", 8 << 20, 256, read_dir, work.Engine.TDMA),
        work.Hbm("load_weight", 16 << 20, 256, read_dir, work.Engine.TDMA),
        work.Dpe("heavy_stage", 2 * 10**10, Scalar.F8E4M3, work.ComputeUnit.MAIN),
        work.Hbm("load_extra", 2 << 20, 256, read_dir, work.Engine.TDMA),
        work.Dpe("tail_stage", 2 * 10**10, Scalar.F8E4M3, work.ComputeUnit.MAIN),
    )
    loop_visa = visa.VisaIr(
        function="ppn_route",
        chips=1,
        graph=work.Graph(loop_items, ()),
        origin_peak_dm=overflow_visa.origin_peak_dm,
        origin_output_dm=overflow_visa.origin_output_dm,
        origin_peak_ppns={"heavy_stage": 28},
        pinned_outer_ppns=1,
    )
    loop_outcome = search.solve(loop_schedule, loop_visa, envelope, machine, Duration.parse("5s"))
    assert isinstance(loop_outcome, search.Optimal | search.Bounded)
    assert isinstance(search.verify(loop_outcome, loop_schedule, loop_visa, envelope, machine), Ok)
    loop_program = build(loop_schedule, loop_visa, envelope, machine)
    loop_assign = loop_outcome.certificate.regimes[0].assignment
    op_index = {op.named: int(op.id) for op in loop_program.parameters.operations}
    extra_idx, heavy_idx = op_index["load_extra"], op_index["heavy_stage"]
    extra_decision = next(d for d in loop_assign.operations if d.operation == extra_idx)
    timing = loop_assign.shapes[0]
    assert extra_decision.shift == 0
    assert timing.starts[extra_idx].to_ticks() >= timing.ends[heavy_idx].to_ticks()


def test_inter_slice_ve_switch_contention(tmp_path: Path) -> None:
    """Main inter-slice `work.Ve` contends with Sub `Broadcast1` on `ResourceId.SWITCH`."""
    doc = {
        "functions": {
            "f": {
                "body": [
                    {
                        "metadata": {"origin": "ve_red"},
                        "kind": {
                            "TensorOp": {
                                "Tu": {
                                    "args": {
                                        "is_main_context": True,
                                        "output_shape": {
                                            "region": "Dm",
                                            "mappings": {
                                                "Element": {"kind": "Broadcast", "size": 65536}
                                            },
                                        },
                                        "ve_args": {
                                            "vru": {
                                                "nodes": [
                                                    {
                                                        "operands_per_branch": [
                                                            {"rhs": "AdjacentSlice"}
                                                        ]
                                                    }
                                                ]
                                            }
                                        },
                                    }
                                }
                            }
                        },
                    }
                ]
            }
        }
    }
    vp = tmp_path / "ve_inter.json"
    vp.write_text(json.dumps(doc))
    loaded = visa.VisaIr.load(vp)
    assert isinstance(loaded, Ok)
    ve_item = next(it for it in loaded.value.by_origin("ve_red") if isinstance(it, work.Ve))
    assert ve_item.inter_slice is True

    m, one = Machine(), Broadcast(size=1)
    dm_v = DmTensor(
        name="v", scalar=Scalar.BF16, chip=one, cluster=one, slice=one, element=Broadcast(size=1024)
    )
    dm_s = dm_v.model_copy(update={"name": "s"})
    r_ve = Run(
        bind="v",
        op="Reduce",
        named="ve_red",
        position=(At(step=0),),
        operands=(),
        output="v",
        tu=Tu.MAIN,
    )
    r_sw = Run(
        bind="s",
        op="Bcast",
        named="sub_sw",
        position=(At(step=0),),
        operands=(),
        output="s",
        tu=Tu.SUB,
    )
    sched = ScheduleIr(
        family="unit::sw_ve", chips=1, counts=(), tensors=(dm_v, dm_s), body=(r_ve, r_sw)
    )
    ve_w = work.Ve("ve_red", 10**8, 2, work.ComputeUnit.MAIN, inter_slice=True)
    sw_w = work.Switch("sub_sw", 65536, 64, "Broadcast1", slice0=64, slice_bytes=128)
    vir = visa.VisaIr("sw_ve", 1, work.Graph((ve_w, sw_w), ()))
    prog = build(sched, vir, Envelope(()), m)
    sw_cap = next(
        e
        for e in prog.laws
        if isinstance(e, search.program.law.Capacity)
        and e.resource == search.program.law.ResourceId.SWITCH
    )
    assert len({d.owner for d in sw_cap.demands}) == 2

    solo_ve = cost.estimate(visa.VisaIr("v", 1, work.Graph((ve_w,), ())), cost.Shape(()), m)
    solo_sw = cost.estimate(visa.VisaIr("s", 1, work.Graph((sw_w,), ())), cost.Shape(()), m)
    both = cost.estimate(vir, cost.Shape(()), m)
    assert both.total.midpoint.microseconds >= (
        solo_ve.total.midpoint.microseconds + solo_sw.total.midpoint.microseconds - 1e-6
    )


def test_hbm_sub256_rw_asymmetry_and_single_slice_dm_fanout() -> None:
    """Sub-256B HBM writes hit ~19 GB/s RMW vs ~450 GB/s reads; 1-slice fanout caps at 70 GB/s."""
    m, uncont = Machine(), MemoryContention.UNCONTENDED
    rd_160 = cost.duration(
        work.Hbm("r", 512 * 1024, 160, work.HbmDirection.READ, work.Engine.TDMA), uncont, m
    )
    wr_160 = cost.duration(
        work.Hbm("w", 512 * 1024, 160, work.HbmDirection.WRITE, work.Engine.TDMA), uncont, m
    )
    wr_256 = cost.duration(
        work.Hbm("a", 512 * 1024, 256, work.HbmDirection.WRITE, work.Engine.TDMA), uncont, m
    )
    assert wr_160.midpoint.microseconds > 10.0 * rd_160.midpoint.microseconds
    assert wr_160.midpoint.microseconds > 10.0 * wr_256.midpoint.microseconds
    assert 20.0 < wr_160.midpoint.microseconds < 80.0
    assert rd_160.midpoint.microseconds < 4.0

    fanout = cost.duration(
        work.Sram(
            "fan",
            256 * 1024,
            1,
            False,
            active_slices=1,
            burst=256,
            slice_bytes=2048,
            cross_pe=True,
        ),
        uncont,
        m,
    )
    local_fill = cost.duration(
        work.Sram("loc", 256 * 1024, 2, False, active_slices=128, slice_bytes=2048), uncont, m
    )
    assert fanout.midpoint.microseconds > 5.0 * local_fill.midpoint.microseconds
    assert 3.0 < fanout.midpoint.microseconds < 6.5


def test_balanced_branch_tree_depth_and_dispatch_cost() -> None:
    """Six regimes compose into a balanced binary tree (`depth <= 3`) with ~1.75 us/level tax."""
    one = Broadcast(size=1)
    spans = [(1, 4), (5, 8), (9, 16), (17, 64), (65, 128), (129, 512)]
    dummy_assign = search.program.Assignment((), (), (), (), ())
    regimes: list[Regime] = []
    for idx, (lo, hi) in enumerate(spans):
        run = Run(
            bind=f"r{idx}",
            op="Op",
            named=f"op{idx}",
            position=(At(step=0),),
            operands=(),
            output=f"r{idx}",
            tu=Tu.MAIN,
        )
        t_dm = DmTensor(
            name=f"r{idx}",
            scalar=Scalar.BF16,
            chip=one,
            cluster=one,
            slice=one,
            element=Broadcast(size=64),
        )
        sc = ScheduleIr(
            family="unit::bal",
            chips=1,
            counts=(("Row", "rows", 512),),
            tensors=(t_dm,),
            body=(run,),
        )
        bnd = CrossoverReason(low_label=f"Row<={hi}", high_label=f"Row>{hi}")
        bnds = (("Row", hi, bnd),) if idx < len(spans) - 1 else ()
        regimes.append(
            Regime(
                Envelope((AxisRange("Row", range(lo, hi + 1)),)),
                sc,
                dummy_assign,
                bnd,
                boundaries=bnds,
            )
        )

    body = compose_regimes(tuple(regimes))

    def max_depth(steps: tuple[schedule.Step, ...]) -> int:
        if len(steps) == 1 and isinstance(steps[0], Branch):
            return 1 + max(max_depth(steps[0].then_body), max_depth(steps[0].else_body))
        return 0

    assert max_depth(body) <= 3

    leaf = (
        Run(
            bind="x",
            op="Op",
            named="op",
            position=(At(step=0),),
            operands=(),
            output="x",
            tu=Tu.MAIN,
        ),
    )
    lin: tuple[schedule.Step, ...] = leaf
    for th in (128, 64, 32, 16, 8, 4):
        lin = (
            Branch(
                axis="Row",
                threshold=th,
                reason=CrossoverReason(low_label=f"Row<={th}", high_label=f"Row>{th}"),
                then_body=leaf,
                else_body=lin,
            ),
        )
    bal = (
        Branch(
            axis="Row",
            threshold=32,
            reason=CrossoverReason(low_label="Row<=32", high_label="Row>32"),
            then_body=leaf,
            else_body=(
                Branch(
                    axis="Row",
                    threshold=64,
                    reason=CrossoverReason(low_label="Row<=64", high_label="Row>64"),
                    then_body=leaf,
                    else_body=(
                        Branch(
                            axis="Row",
                            threshold=128,
                            reason=CrossoverReason(low_label="Row<=128", high_label="Row>128"),
                            then_body=leaf,
                            else_body=leaf,
                        ),
                    ),
                ),
            ),
        ),
    )
    vir = visa.VisaIr(
        "br_tax", 1, work.Graph((work.Dpe("op", 10**9, Scalar.F8E4M3, work.ComputeUnit.MAIN),), ())
    )
    dm_x = DmTensor(
        name="x", scalar=Scalar.BF16, chip=one, cluster=one, slice=one, element=Broadcast(size=64)
    )
    s_lin = ScheduleIr(
        family="unit::lin", chips=1, counts=(("Row", "rows", 512),), tensors=(dm_x,), body=lin
    )
    s_bal = s_lin.model_copy(update={"body": bal})
    m = Machine()
    tl_lin = cost.estimate(s_lin, cost.Shape((("Row", 256),)), m, visa=vir)
    tl_bal = cost.estimate(s_bal, cost.Shape((("Row", 256),)), m, visa=vir)
    delta_us = tl_lin.total.midpoint.microseconds - tl_bal.total.midpoint.microseconds
    assert 4.5 <= delta_us <= 6.0


def test_same_chip_dram_copy_lowers_to_hbm_and_cross_chip_redist_to_link(tmp_path: Path) -> None:
    """Same-chip `Dram->Dram` lowers to `work.Hbm`; cross-chip redist lowers to `work.Link`."""
    dram_shape = {
        "region": "Dram",
        "mappings": {
            "Chip": {"Symbol": {"symbol": "ChipAxis", "size": 2}},
            "InSlice": {"Broadcast": {"size": 2_621_440}},
        },
    }
    sram_shape = {
        "region": "Sram",
        "mappings": {
            "Chip": {"Symbol": {"symbol": "ChipAxis", "size": 2}},
            "Cluster": {"Broadcast": {"size": 2}},
            "Partitioning": {"Broadcast": {"size": 160}},
            "InSlice": {"Broadcast": {"size": 256}},
        },
    }
    doc = {
        "launches": [["step", {"chip": 2}]],
        "functions": {
            "step": {
                "body": [
                    {
                        "metadata": {"origin": "store_row"},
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
                                    "output": {"Fresh": 1},
                                }
                            }
                        },
                    },
                    {
                        "metadata": {"origin": "tp_allreduce"},
                        "kind": {
                            "TensorOp": {
                                "TensorDmaSramRedistribute": {
                                    "args": {
                                        "sources": [
                                            {"placement": {"chip": 1, "cluster": 0}},
                                            {"placement": {"chip": 1, "cluster": 1}},
                                            {"placement": {"chip": 0, "cluster": 0}},
                                            {"placement": {"chip": 0, "cluster": 1}},
                                        ],
                                        "output_element_type": "Bfloat16",
                                        "output_shape": sram_shape,
                                    },
                                    "output": {"Fresh": 2},
                                }
                            }
                        },
                    },
                    {
                        "metadata": {"origin": "cl_swap"},
                        "kind": {
                            "TensorOp": {
                                "TensorDmaSramRedistribute": {
                                    "args": {
                                        "sources": [
                                            {"placement": {"chip": 0, "cluster": 1}},
                                            {"placement": {"chip": 0, "cluster": 0}},
                                            {"placement": {"chip": 1, "cluster": 1}},
                                            {"placement": {"chip": 1, "cluster": 0}},
                                        ],
                                        "output_element_type": "Bfloat16",
                                        "output_shape": sram_shape,
                                    },
                                    "output": {"Fresh": 3},
                                }
                            }
                        },
                    },
                ]
            }
        },
    }
    path = tmp_path / "dram_redist.visa.json"
    path.write_text(json.dumps(doc), encoding="utf-8")
    loaded = visa.load(path)
    assert isinstance(loaded, Ok)
    vir = loaded.value
    m = Machine(chips=2)

    store_items = vir.by_origin("store_row")
    assert len(store_items) == 1 and isinstance(store_items[0], work.Hbm)
    assert store_items[0].engine is work.Engine.TDMA
    assert store_items[0].direction is work.HbmDirection.RW
    store_us = cost.duration(store_items[0], MemoryContention.CONTENDED, m).midpoint.microseconds
    assert 12.0 <= store_us <= 25.0

    ar_items = vir.by_origin("tp_allreduce")
    assert len(ar_items) == 1 and isinstance(ar_items[0], work.Link)
    assert ar_items[0].kind is work.LinkKind.CHIP_SYNC

    swap_items = vir.by_origin("cl_swap")
    assert len(swap_items) == 1 and isinstance(swap_items[0], work.Sram)
    assert swap_items[0].cross_cluster is True


def test_sub_sram_fill_bank_contention_with_heavy_dm_copy() -> None:
    """`Sub` `StoTrf`/`StoVrf` runs on `Engine.SUB` and locks to concurrent heavy DM->DM copies."""
    m = Machine()
    trf_fill = work.Sram("trf_fill", 512 * 24 * 1024, 8, False, slice_bytes=24 * 1024)
    assert trf_fill.engine is work.Engine.SUB
    trf_us = cost.duration(trf_fill, MemoryContention.UNCONTENDED, m).midpoint.microseconds
    assert 1.5 <= trf_us <= 2.0

    vrf_fill = work.Sram("vrf_scales", 1_392_640, 8, False, slice_bytes=4352)
    dm_copy = work.Sram("wt_copy", 44_564_480, 6, False, active_slices=320)
    assert vrf_fill.engine is work.Engine.SUB
    assert dm_copy.engine is work.Engine.TDMA

    solo_vrf = cost.duration(vrf_fill, MemoryContention.UNCONTENDED, m).midpoint.microseconds
    solo_dm = cost.duration(dm_copy, MemoryContention.UNCONTENDED, m).midpoint.microseconds
    assert solo_vrf < 1.0 and solo_dm > 70.0

    spans, _, conv = cost.simulate(work.Graph((vrf_fill, dm_copy), ()), m, Interval.ZERO)
    assert conv is cost.Convergence.CONVERGED
    vrf_span = next(sp for sp in spans if sp.origin == "vrf_scales")
    assert vrf_span.engine is work.Engine.SUB
    vrf_dur = vrf_span.end.midpoint.microseconds - vrf_span.start.midpoint.microseconds
    assert vrf_dur >= solo_dm * 0.95


def test_ve_sfu_inter_slice_and_te_commit_pricing(tmp_path: Path) -> None:
    """FP32 SFU ops, local/inter-slice reductions, and `commit_transposed` outprice linear VE."""
    m = Machine()
    uncont = MemoryContention.UNCONTENDED
    vau_shape = {
        "shape": [
            ["Chip", [{"Axis": {"axis": {"size": 2}}}]],
            ["Cluster", [{"Axis": {"axis": {"size": 2}}}]],
            ["Partitioning", [{"Axis": {"axis": {"size": 160}}}]],
            ["InSlice", [{"Axis": {"axis": {"size": 1024}}}]],
        ]
    }
    te_shape = {
        "region": "Sram",
        "mappings": {
            "Chip": {"Symbol": {"symbol": "ChipAxis", "size": 2}},
            "Cluster": {"Broadcast": {"size": 2}},
            "Partitioning": {"Broadcast": {"size": 160}},
            "InSlice": {"Broadcast": {"size": 1024}},
        },
    }
    doc = {
        "launches": [["step", {"chip": 2}]],
        "functions": {
            "step": {
                "body": [
                    {
                        "metadata": {"origin": "ve_linear"},
                        "kind": {
                            "TensorOp": {
                                "Tu": {
                                    "args": {
                                        "output_shape": te_shape,
                                        "output_element_type": "Float32",
                                        "ve_args": {
                                            "vau": {
                                                "input_shape": vau_shape,
                                                "float_cluster": [{"op": {"MulF": ["Mode01"]}}],
                                            }
                                        },
                                    },
                                    "output": {"Fresh": 1},
                                }
                            }
                        },
                    },
                    {
                        "metadata": {"origin": "ve_sfu_red"},
                        "kind": {
                            "TensorOp": {
                                "Tu": {
                                    "args": {
                                        "output_shape": te_shape,
                                        "output_element_type": "Float32",
                                        "ve_args": {
                                            "vau": {
                                                "input_shape": vau_shape,
                                                "fp_div": {"op": {"DivF": "Mode01"}},
                                                "float_cluster": [{"op": {"Exp": "Mode01"}}],
                                                "local_reduce": {"op": "LocalReduceAddF"},
                                            },
                                            "vru": {
                                                "nodes": [
                                                    {
                                                        "operands_per_branch": [
                                                            {"rhs": "AdjacentSlice"}
                                                        ]
                                                    }
                                                ]
                                            },
                                        },
                                        "transpose_args": {
                                            "te_input_shape": te_shape,
                                            "element_type": "Bfloat16",
                                        },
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
    path = tmp_path / "ve_sfu_te.visa.json"
    path.write_text(json.dumps(doc), encoding="utf-8")
    loaded = visa.load(path)
    assert isinstance(loaded, Ok)
    vir = loaded.value

    lin_us = sum(
        cost.duration(it, uncont, m).midpoint.microseconds for it in vir.by_origin("ve_linear")
    )
    sfu_items = vir.by_origin("ve_sfu_red")
    ve_sfu = next(it for it in sfu_items if isinstance(it, work.Ve))
    te_commit = next(it for it in sfu_items if isinstance(it, work.Te))
    assert ve_sfu.sfu_ops == 2 and ve_sfu.reduce_stages == 1 and ve_sfu.inter_slice is True
    assert te_commit.slice_bytes == 2048

    sfu_us = sum(cost.duration(it, uncont, m).midpoint.microseconds for it in sfu_items)
    assert sfu_us > lin_us * 5.0
    assert cost.duration(te_commit, uncont, m).midpoint.microseconds >= 2.0


def test_dm_tensor_chip_size_counts_active_padded_slices() -> None:
    """Padded-out slice indices allocate 0 DM bytes; chip_size sums active slices only."""
    hidden = Symbol(symbol="Hidden", size=5120)
    inter = Symbol(symbol="InterPerCl", size=4352)
    weight = schedule.layout.DmTensor(
        name="w_down",
        scalar=Scalar.F8E4M3,
        chip=Symbol(symbol="ChipAxis", size=2),
        cluster=Symbol(symbol="InterCl", size=2),
        slice=Pair(
            left=Stride(inner=hidden, stride=1280),
            right=Padding(
                inner=Stride(inner=inter, stride=128),
                padding=64,
                padding_kind=PaddingKind.TOP,
            ),
        ),
        element=Pair(
            left=Modulo(inner=hidden, modulo=1280),
            right=Modulo(inner=inter, modulo=128),
        ),
    )
    assert weight.chip_size() == 2 * (4 * 34) * (1280 * 128)
    assert weight.chip_size() == 44_564_480


def test_inner_group_weight_load_keeps_full_scale_at_narrow_tile() -> None:
    """Group-indexed weight load (`HoistKind.NONE`, no `Row`) keeps 1x DM/work at `Row=8`."""
    ch, cl, sl = Symbol(symbol="ChipAxis", size=1), Broadcast(size=2), Broadcast(size=64)
    x_t = HbmTensor(
        name="x",
        scalar=Scalar.BF16,
        chip=ch,
        element=Pair(left=Symbol(symbol="Row", size=512), right=Broadcast(size=256)),
    )
    w_t = DmTensor(
        name="w_grp",
        scalar=Scalar.F8E4M3,
        chip=ch,
        cluster=cl,
        slice=sl,
        element=Pair(left=Symbol(symbol="Hidden", size=64), right=Symbol(symbol="Inter", size=64)),
    )
    act_t = DmTensor(
        name="act",
        scalar=Scalar.BF16,
        chip=ch,
        cluster=cl,
        slice=sl,
        element=Pair(left=Symbol(symbol="Tile64", size=64), right=Broadcast(size=64)),
    )
    ar = (("Row", IteratorKind.PARALLEL),)
    r_ld = Run(
        bind="w_grp",
        op="LoadW",
        named="w_grp",
        position=(Index(var="g"),),
        operands=(),
        output="w_grp",
        dma=Dma.TENSOR,
    )
    r_mm = Run(
        bind="act",
        op="Proj::<Tile64>",
        named="proj",
        position=(Index(var="t"), Index(var="g")),
        operands=(Operand(name="x"), Operand(name="w_grp")),
        output="act",
        axes=ar,
        tu=Tu.MAIN,
    )
    grp_loop = Each(
        axis="Group",
        tile=None,
        count="groups",
        var="g",
        carry="x",
        result="act",
        bind="g_out",
        init="x",
        body=(r_ld, r_mm),
    )
    row_loop = Each(
        axis="Row",
        tile=64,
        count="rows",
        var="t",
        carry="x",
        result="g_out",
        bind="t_out",
        init="x",
        body=(grp_loop,),
    )
    sched = ScheduleIr(
        family="unit::inner_group_weight",
        chips=1,
        counts=(("Row", "rows", 512), ("Group", "groups", 4)),
        tensors=(x_t, w_t, act_t),
        body=(row_loop,),
    )
    v_ir = visa.VisaIr(
        "inner_grp",
        1,
        work.Graph(
            (
                work.Hbm("w_grp", 4 * 1024 * 1024, 256, work.HbmDirection.READ, work.Engine.TDMA),
                work.Dpe("proj", 10**7, Scalar.F8E4M3, work.ComputeUnit.MAIN),
            ),
            (),
        ),
    )
    m = Machine(chips=1)
    env8 = Envelope((AxisRange("Row", range(8, 9)),))
    env64 = Envelope((AxisRange("Row", range(64, 65)),))
    p8 = build(sched, v_ir, env8, m)
    p64 = build(sched, v_ir, env64, m)
    w_idx = next(i for i, op in enumerate(p8.parameters.operations) if op.named == "w_grp")
    c8 = next(c for c in p8.parameters.choices[w_idx] if c.tile == 8)
    c64 = next(c for c in p64.parameters.choices[w_idx] if c.tile == 64)
    assert c8.costs[0].out_dm == c64.costs[0].out_dm
    assert c8.costs[0].duration.lower.microseconds == pytest.approx(
        c64.costs[0].duration.lower.microseconds
    )
    hier = search.hierarchy(sched, v_ir, cost.Shape((("Row", 8),)), m, Duration.parse("3s"))
    assert isinstance(hier, Ok)
    env_full = Envelope((AxisRange("Row", range(1, 513)),))
    out = search.solve(sched, v_ir, env_full, m, Duration.parse("5s"))
    assert isinstance(out, search.Optimal | search.Bounded)
    assert isinstance(search.verify(out, sched, v_ir, env_full, m), Ok)


def test_outer_shift_rewrites_nested_each_init_when_carry_equals_init() -> None:
    """Outer `shift=1` rewrites nested `Each.init` before stripping `Each.carry`."""
    r_prep = Run(
        bind="prep",
        op="Prep",
        named="prep",
        position=(Index(var="l"),),
        operands=(Operand(name="x"),),
        output="prep",
        tu=Tu.MAIN,
    )
    r_body = Run(
        bind="acc",
        op="Accum",
        named="accum",
        position=(Index(var="l"), Index(var="g")),
        operands=(Operand(name="prep"),),
        output="acc",
        tu=Tu.MAIN,
    )
    inner = Each(
        axis="Group",
        tile=None,
        count="groups",
        var="g",
        carry="prep",
        result="acc",
        bind="g_out",
        init="prep",
        body=(r_body,),
    )
    r_tail = Run(
        bind="tail",
        op="Tail",
        named="tail",
        position=(Index(var="l"),),
        operands=(Operand(name="g_out"),),
        output="tail",
        tu=Tu.MAIN,
    )
    outer = Each(
        axis="Layer",
        tile=None,
        count="layers",
        var="l",
        carry="x",
        result="tail",
        bind="l_out",
        init="x",
        body=(r_prep, inner, r_tail),
    )
    sched = ScheduleIr(
        family="unit::nested_init_carry",
        chips=1,
        counts=(("Layer", "layers", 4), ("Group", "groups", 2)),
        tensors=(),
        body=(outer,),
    )
    v_ir = visa.VisaIr("nested_init", 1, work.Graph((), ()))
    env = Envelope((AxisRange("Layer", range(4, 5)),))
    m = Machine(chips=1)
    prog = build(sched, v_ir, env, m)
    sol = solve_region(prog, Duration.parse("2s"))
    assert isinstance(sol, search.RegionSolution)
    by_n = {op.named: i for i, op in enumerate(prog.parameters.operations)}
    forced = tuple(
        OperationChoice(dec.operation, dec.choice, 1)
        if dec.operation in (by_n["prep"], by_n["accum"])
        else dec
        for dec in sol.assignment.operations
    )
    synthesized = apply_assignment(sched, prog, replace(sol.assignment, operations=forced))
    assert check_scope(synthesized).items == ()
    rendered = schedule.render(synthesized)
    assert "prep_next" in rendered and "prep_init" in rendered


def test_outer_shift_closes_non_invariant_producer_dependencies() -> None:
    """Shifting a consumer without shifting its non-invariant producer never emits unbound init."""
    r_p = Run(
        bind="p",
        op="Prod",
        named="prod",
        position=(Index(var="l"),),
        operands=(Operand(name="x"),),
        output="p",
        tu=Tu.MAIN,
    )
    r_c = Run(
        bind="c",
        op="Cons",
        named="cons",
        position=(Index(var="l"),),
        operands=(Operand(name="p"),),
        output="c",
        tu=Tu.MAIN,
    )
    r_e = Run(
        bind="e",
        op="End",
        named="end",
        position=(Index(var="l"),),
        operands=(Operand(name="c"),),
        output="e",
        tu=Tu.MAIN,
    )
    outer = Each(
        axis="Layer",
        tile=None,
        count="layers",
        var="l",
        carry="x",
        result="e",
        bind="l_out",
        init="x",
        body=(r_p, r_c, r_e),
    )
    sched = ScheduleIr(
        family="unit::shift_closure",
        chips=1,
        counts=(("Layer", "layers", 4),),
        tensors=(),
        body=(outer,),
    )
    v_ir = visa.VisaIr("shift_closure", 1, work.Graph((), ()))
    env = Envelope((AxisRange("Layer", range(4, 5)),))
    prog = build(sched, v_ir, env, Machine(chips=1))
    sol = solve_region(prog, Duration.parse("2s"))
    assert isinstance(sol, search.RegionSolution)
    by_n = {op.named: i for i, op in enumerate(prog.parameters.operations)}
    unclosed = tuple(
        OperationChoice(dec.operation, dec.choice, 1 if dec.operation == by_n["cons"] else 0)
        for dec in sol.assignment.operations
    )
    synthesized = apply_assignment(sched, prog, replace(sol.assignment, operations=unclosed))
    assert check_scope(synthesized).items == ()


def test_wrap_cumulative_scales_on_hundred_op_cyclic_pipeline() -> None:
    """100-op cyclic pipeline with `wrap=True` DM cumulative capacity solves within 5 seconds."""
    n = 100
    durs = tuple(optimization.CspDuration(f"d{i}", i, 0, ((0, 10),)) for i in range(n))
    precs = tuple(
        optimization.CspPrecedence(f"p{i}", i, i + 1, 0, distance=0) for i in range(n - 1)
    )
    dems = tuple(
        optimization.CspDemand(i, (i, i + 1), 8, wrap=True, operation=i) for i in range(n - 1)
    )
    spec = optimization.CspSpec(
        num_ops=n,
        num_shapes=1,
        choice_shift_max=tuple((1,) if i < n - 1 else (0,) for i in range(n)),
        shape_floors=(1000,),
        durations=durs,
        precedences=precs,
        capacities=(optimization.CspCapacity("dm", 0, 64, dems),),
        budget_seconds=5.0,
        hint_choices=(0,) * n,
    )
    outcome = optimization.solve_csp(spec)
    assert isinstance(outcome, optimization.CspOptimal | optimization.CspFeasible)


def test_cyclic_visa_edges_and_warmstart_terminate_without_recursion_error(
    tmp_path: Path,
) -> None:
    """Cyclic VISA edges sanitize to a DAG and cyclic warmstart inputs never hit RecursionError."""
    dm_sh = {"region": "Dm", "mappings": {"Element": {"Broadcast": {"size": 256}}}}
    doc = {
        "functions": {
            "cyc": {
                "body": [
                    {
                        "metadata": {"origin": "leaf.rs:10"},
                        "kind": {
                            "TensorOp": {
                                "Dma": {
                                    "args": {
                                        "input_buffer_type": "Dram",
                                        "output_buffer_type": "Dm",
                                        "input_shape": dm_sh,
                                        "output_shape": dm_sh,
                                        "input_element_type": "Int8",
                                    },
                                    "output": {"Fresh": 1},
                                }
                            }
                        },
                    },
                    {
                        "metadata": {"origin": "leaf.rs:20"},
                        "kind": {
                            "TensorOp": {
                                "Dma": {
                                    "args": {
                                        "input_buffer_type": "Dm",
                                        "output_buffer_type": "Dm",
                                        "input_shape": dm_sh,
                                        "output_shape": dm_sh,
                                        "input_element_type": "Int8",
                                    },
                                    "input": 1,
                                    "output": {"Fresh": 2},
                                }
                            }
                        },
                    },
                    {
                        "metadata": {"origin": "leaf.rs:10"},
                        "kind": {
                            "TensorOp": {
                                "Dma": {
                                    "args": {
                                        "input_buffer_type": "Dm",
                                        "output_buffer_type": "Dram",
                                        "input_shape": dm_sh,
                                        "output_shape": dm_sh,
                                        "input_element_type": "Int8",
                                    },
                                    "input": 2,
                                    "output": {"Fresh": 3},
                                }
                            }
                        },
                    },
                ]
            }
        }
    }
    path = tmp_path / "cyclic.visa.json"
    path.write_text(json.dumps(doc), encoding="utf-8")
    loaded = visa.load(path)
    assert isinstance(loaded, Ok)
    edges = loaded.value.graph.edges
    assert all(e.source != e.target for e in edges)
    assert not (
        any(e.source == "leaf.rs:10" and e.target == "leaf.rs:20" for e in edges)
        and any(e.source == "leaf.rs:20" and e.target == "leaf.rs:10" for e in edges)
    )
    cyc_spec = optimization.CspSpec(
        num_ops=8,
        num_shapes=1,
        choice_shift_max=tuple((0,) for _ in range(8)),
        shape_floors=(10,),
        durations=tuple(optimization.CspDuration(f"d{i}", i, 0, ((0, 1),)) for i in range(8)),
        precedences=(
            optimization.CspPrecedence("c01", 0, 1, 0),
            optimization.CspPrecedence("c10", 1, 0, 0),
            optimization.CspPrecedence("c12", 1, 2, 0),
        ),
        budget_seconds=1.0,
        hint_choices=(0,) * 8,
        deferred_ops=frozenset({0, 1}),
    )
    outcome = optimization.solve_csp(cyc_spec)
    assert isinstance(
        outcome,
        optimization.CspOptimal | optimization.CspFeasible | optimization.CspProvenInfeasible,
    )


def test_visa_for_loop_scales_static_trip_count_work(tmp_path: Path) -> None:
    """VISA `For` loop with static trip count `T=8` scales lowered work 8x vs 1x."""
    sh = {"region": "Dm", "mappings": {"Element": {"Broadcast": {"size": 1024}}}}
    dpe_sh = {"region": "Dm", "mappings": {"Element": {"Broadcast": {"size": 2048}}}}
    trf_sh = {"region": "Trf", "mappings": {"TrfMacRows": {"Broadcast": {"size": 16}}}}
    inner_body = [
        {
            "metadata": {"origin": "op.rs:1"},
            "kind": {
                "TensorOp": {
                    "Dma": {
                        "args": {
                            "input_buffer_type": "Dram",
                            "output_buffer_type": "Dm",
                            "input_shape": sh,
                            "output_shape": sh,
                            "input_element_type": "Int8",
                        },
                        "output": {"Fresh": 1},
                    }
                }
            },
        },
        {
            "metadata": {"origin": "op.rs:1"},
            "kind": {
                "TensorOp": {
                    "Tu": {
                        "args": {
                            "contraction_args": {
                                "computation_shape": dpe_sh,
                                "trf_shape": trf_sh,
                                "input_element_type": "Int8",
                            },
                            "output_shape": sh,
                            "output_element_type": "Bfloat16",
                        },
                        "input": 1,
                        "output": {"Fresh": 2},
                    }
                }
            },
        },
    ]

    def load_with_trips(trips: int) -> visa.VisaIr:
        doc = {
            "functions": {
                "f": {
                    "body": [
                        {
                            "kind": {
                                "For": {
                                    "begin": {"Const": {"Int": {"U64": 0}}},
                                    "end": {"Const": {"Int": {"U64": trips}}},
                                    "extent": None,
                                    "inner": inner_body,
                                }
                            }
                        }
                    ]
                }
            }
        }
        p = tmp_path / f"for_{trips}.visa.json"
        p.write_text(json.dumps(doc), encoding="utf-8")
        res = visa.load(p)
        assert isinstance(res, Ok)
        return res.value

    v1, v8 = load_with_trips(1), load_with_trips(8)
    hbm1 = sum(it.bytes_count for it in v1.graph.items if isinstance(it, work.Hbm))
    hbm8 = sum(it.bytes_count for it in v8.graph.items if isinstance(it, work.Hbm))
    dpe1 = next(it for it in v1.graph.items if isinstance(it, work.Dpe))
    dpe8 = next(it for it in v8.graph.items if isinstance(it, work.Dpe))
    assert hbm8 == 8 * hbm1
    assert dpe8.macs == 8 * dpe1.macs
    assert dpe8.rows == dpe1.rows == 16
