"""Regression tests for multi-output runs, sound pipelining, strict fit, and relaxation."""

from __future__ import annotations

import json
import time
from dataclasses import replace
from pathlib import Path

import pytest

from furiosa_opt_scheduler import cli
from furiosa_opt_scheduler.cost import Shape
from furiosa_opt_scheduler.ir import RlIr, ScheduleIr, VisaIr, rl, schedule, visa, work
from furiosa_opt_scheduler.ir.mapping import (
    Broadcast,
    Modulo,
    Padding,
    PaddingKind,
    Pair,
    Scalar,
    Stride,
    Symbol,
)
from furiosa_opt_scheduler.ir.rl import SingleLoop, UnsupportedLoop
from furiosa_opt_scheduler.ir.rl.schema import RlSchema
from furiosa_opt_scheduler.ir.schedule import (
    Access,
    At,
    Branch,
    CapacityReason,
    ClusterSwapMethod,
    CrossoverReason,
    Dma,
    Each,
    Index,
    IteratorKind,
    Operand,
    OpRole,
    Run,
    SwitchMethod,
    Tu,
)
from furiosa_opt_scheduler.ir.schedule.layout import DmTensor, Forwarding, HbmTensor, TrfTensor
from furiosa_opt_scheduler.ir.visa.liveness import DmLive
from furiosa_opt_scheduler.ir.visa.span import CallerSpan, pick_callsite
from furiosa_opt_scheduler.machine import Compiler, Duration, Interval, Machine, MemoryContention
from furiosa_opt_scheduler.refine import fit, measure
from furiosa_opt_scheduler.result import Err, Ok
from furiosa_opt_scheduler.search import (
    AxisRange,
    Bounded,
    Envelope,
    Optimal,
    ProvenInfeasible,
    RegionSolution,
    RelaxSpec,
    Target,
    hierarchy,
    relax,
    solve,
    solve_region,
    verify,
)
from furiosa_opt_scheduler.search.program import (
    BuildOptions,
    Choice,
    ChoiceId,
    ShapeCost,
    build,
    fission,
    law,
    loops,
    spacetime,
)
from furiosa_opt_scheduler.search.program.assignment import (
    OperationChoice,
    ShapeTiming,
    modulo_bounds,
)
from furiosa_opt_scheduler.search.program.loops import tile_candidates, tile_scale
from furiosa_opt_scheduler.search.solver.synthesize import apply_assignment
from furiosa_opt_scheduler.search.solver.synthesize.order import RunPlan, order_bundles
from furiosa_opt_scheduler.search.solver.synthesize.pipeline import ShiftedRun, pipeline_each
from furiosa_opt_scheduler.search.solver.synthesize.shift import collect_shifted, is_shifted_each
from furiosa_opt_scheduler.search.verify import check_assignment, check_scope

ONE = Broadcast(size=1)
READ = work.HbmDirection.READ


def dm_tensor(name: str, elems: int, axis: str | None = None, size: int = 1) -> DmTensor:
    el = (
        Pair(left=Symbol(symbol=axis, size=size), right=Broadcast(size=elems))
        if axis is not None
        else Broadcast(size=elems)
    )
    return DmTensor(name=name, scalar=Scalar.BF16, chip=ONE, cluster=ONE, slice=ONE, element=el)


def test_multi_output_render() -> None:
    """`Run.outputs` emits tuple destructuring and resolves downstream consumers in `build`."""
    pos = (At(step=0),)
    runs = (
        Run(
            bind="pair_out",
            op="SplitPair",
            named="split_pair",
            position=pos,
            operands=(),
            output="pair_out",
            outputs=("first_out", "second_out"),
            tu=Tu.MAIN,
        ),
        Run(
            bind="use_a",
            op="ConsumeA",
            named="use_a",
            position=pos,
            operands=(Operand(name="first_out"),),
            output="use_a",
            tu=Tu.MAIN,
        ),
        Run(
            bind="use_b",
            op="ConsumeB",
            named="use_b",
            position=pos,
            operands=(Operand(name="second_out"),),
            output="use_b",
            tu=Tu.MAIN,
        ),
    )
    names = ("pair_out", "first_out", "second_out", "use_a", "use_b")
    sched = ScheduleIr(
        family="unit::multi",
        chips=1,
        counts=(),
        tensors=tuple(dm_tensor(nm, 1024) for nm in names),
        body=runs,
    )
    src = schedule.render(sched)
    assert "let (first_out, second_out) = scope.run::<SplitPair, _, _>((First,), ());" in src

    v_ir = VisaIr(
        "unit",
        1,
        work.Graph(
            (
                work.Ve("split_pair", 10**6, 1, work.ComputeUnit.MAIN),
                work.Ve("use_a", 10**6, 1, work.ComputeUnit.MAIN),
                work.Ve("use_b", 10**6, 1, work.ComputeUnit.MAIN),
            ),
            (),
        ),
    )
    prog = build(sched, v_ir, Envelope(()), Machine())
    ops = {op.named: int(op.id) for op in prog.parameters.operations}
    tensors = {t.name: t for t in prog.parameters.tensors}
    assert int(tensors["first_out"].producer) == ops["split_pair"]
    assert int(tensors["second_out"].producer) == ops["split_pair"]
    dep_edges = {
        (entry.producer, entry.consumer) for entry in prog.laws if isinstance(entry, law.Precedence)
    }
    assert (ops["split_pair"], ops["use_a"]) in dep_edges
    assert (ops["split_pair"], ops["use_b"]) in dep_edges


def test_shift_no_unbound_vars() -> None:
    """`shift=1` prefetch emits no epilogue; `shift>1` refuses epilogues with unbound locals."""
    pos = (Index(var="l"),)
    r_w = Run(
        bind="w", op="LoadWt", named="lw", position=pos, operands=(), output="w", dma=Dma.TENSOR
    )
    r_act = Run(
        bind="act",
        op="Norm",
        named="norm",
        position=pos,
        operands=(Operand(name="acc"),),
        output="act",
        tu=Tu.MAIN,
    )
    r_mm = Run(
        bind="y",
        op="MM",
        named="mm",
        position=pos,
        operands=(Operand(name="act"), Operand(name="w")),
        output="y",
        tu=Tu.MAIN,
    )
    loop = Each(
        axis="Stage",
        tile=None,
        count="stages",
        var="l",
        carry="acc",
        bind="out",
        init="acc",
        result="y",
        body=(r_w, r_act, r_mm),
    )
    sched = ScheduleIr(
        family="unit::pipe",
        chips=1,
        counts=(("Stage", "stages", 4),),
        tensors=(
            dm_tensor("acc", 4096),
            dm_tensor("w", 2 * 1024 * 1024),
            dm_tensor("act", 4096),
            dm_tensor("y", 4096),
        ),
        body=(loop,),
    )
    v_ir = VisaIr(
        "pipe",
        1,
        work.Graph(
            (
                work.Hbm("lw", 4 * 1024 * 1024, 256, READ, work.Engine.TDMA),
                work.Ve("norm", 10**6, 1, work.ComputeUnit.MAIN),
                work.Dpe("mm", 2 * 10**10, Scalar.F8E4M3, work.ComputeUnit.MAIN),
            ),
            (),
        ),
    )
    out = solve(sched, v_ir, Envelope(()), Machine(), Duration.parse("3s"))
    assert isinstance(out, Optimal | Bounded)
    assert isinstance(verify(out, sched, v_ir, Envelope(()), Machine()), Ok)
    src = schedule.render(out.schedule)
    assert "_last" not in src
    if "Shift::<1>" in src:
        assert "w_init" in src and "(out, _)" in src

    w_next = r_w.model_copy(
        update={"bind": "w_next", "output": "w_next", "position": (Index(var="l", shift=2),)}
    )
    bad_loop = loop.model_copy(update={"body": (w_next, r_act, r_mm)})
    _, _, bad_epi, _ = pipeline_each(bad_loop, (ShiftedRun(w_next, 2),))
    assert not bad_epi

    r_mm_pure = r_mm.model_copy(update={"operands": (Operand(name="acc"), Operand(name="w"))})
    good_loop = loop.model_copy(update={"body": (w_next, r_mm_pure)})
    _, pro, good_epi, final_b = pipeline_each(good_loop, (ShiftedRun(w_next, 2),))
    assert len(pro) == 2 and len(good_epi) == 2 and final_b == "y_last_1"

    reg = out.certificate.regimes[0]
    syn = apply_assignment(sched, build(sched, v_ir, Envelope(()), Machine()), reg.assignment)
    assert "_last" not in schedule.render(syn)


def test_fit_scales_rolled_loop(tmp_path: Path) -> None:
    """`refine.fit` scales rolled loops only via explicit trips/`loop_axis`/`RlIr.loop_trips`."""
    m = Machine()
    graph = work.Graph((work.Hbm("lw", 140_000_000, 256, READ, work.Engine.TDMA),), ())
    rlir_single = RlIr(RlSchema.V2, "step", 1, graph, (1024,), 1, loop_structure=SingleLoop(1))
    rlir_rolled = RlIr(RlSchema.V2, "step", 1, graph, (1024,), 1, loop_structure=SingleLoop(5))
    cond = measure.Condition(2.0e9, 1, 2, 10, 1, "sha1")
    meas5 = measure.Measurement(
        Shape((("Stage", 5), ("Tile", 64))),
        Duration(704.5),
        Duration(5.0),
        Duration(0.2),
        Duration(0.1),
        cond,
        windows=(measure.WindowSample("lw", Duration(700.0)),),
    )

    assert fit.rolled_trips(rlir_single, meas5) == 1
    assert fit.rolled_trips(rlir_rolled, meas5) == 5
    assert fit.rolled_trips(rlir_single, meas5, trips=5) == 5
    assert fit.rolled_trips(rlir_single, meas5, loop_axis="Stage") == 5
    with pytest.raises(ValueError, match="trips"):
        fit.rolled_trips(rlir_single, meas5, trips=0)

    res_rlir = fit.fit(((rlir_rolled, meas5),), m)
    assert res_rlir.explained
    assert res_rlir.machine.chip.hbm.sequential.nominal > 0.8e12
    assert res_rlir.machine.chip.hbm.sequential.nominal <= m.chip.hbm.peak

    res_explicit = fit.fit(((rlir_single, meas5),), m, trips=5)
    assert res_explicit.explained
    assert res_explicit.machine.chip.hbm.sequential.nominal > 0.8e12

    res_no_guess = fit.fit(((rlir_single, meas5),), m)
    assert res_no_guess.machine.chip.hbm.sequential.nominal < 0.3e12

    rl_doc = tmp_path / "rolled.rlir.json"
    rl_doc.write_text(
        json.dumps(
            {
                "schema": "rlir-structure/v2",
                "chips": 1,
                "commands": [
                    {
                        "path": "root/1",
                        "context": "control",
                        "kind": "loop",
                        "loop_info": {"limit": 5, "dynamic": False},
                    }
                ],
            }
        )
    )
    loaded = rl.load(rl_doc)
    assert isinstance(loaded, Ok) and loaded.value.loop_trips == 5


def test_relax_rejects_restriction() -> None:
    """`relax()` and `cli.analyze` reject `dm_scale < 1.0` instead of disguising restrictions."""
    run = Run(
        bind="x",
        op="Work",
        named="w0",
        position=(At(step=0),),
        operands=(),
        output="x",
        dma=Dma.TENSOR,
    )
    sched = ScheduleIr(
        family="unit::relax",
        chips=1,
        counts=(),
        tensors=(dm_tensor("x", 1024),),
        body=(run,),
    )
    v_ir = VisaIr("relax", 1, work.Graph((work.Hbm("w0", 2048, 256, READ, work.Engine.TDMA),), ()))
    for bad in (0.5, 0.0, -1.0):
        with pytest.raises(ValueError, match="dm_scale"):
            relax(sched, v_ir, Envelope(()), Machine(), RelaxSpec("shrink", dm_scale=bad))
        cli_res = cli.analyze(sched, visa=v_ir, budget=Duration.parse("1s"), dm_scale=bad)
        assert isinstance(cli_res, Err) and cli_res.error.code == cli.ExitCode.INPUT_ERROR


def test_analyze_dm_scale_infeasible() -> None:
    """DM-infeasible schedules report `ProvenInfeasible` (`cap_dm`) and relax cleanly at 2x."""
    big_bytes = 300 * 1024 * 1024
    run = Run(
        bind="x",
        op="Work",
        named="w0",
        position=(At(step=0),),
        operands=(),
        output="x",
        dma=Dma.TENSOR,
    )
    big_sched = ScheduleIr(
        family="unit::cf",
        chips=1,
        counts=(),
        tensors=(dm_tensor("x", big_bytes // 2),),
        body=(run,),
    )
    big_visa = VisaIr(
        "cf",
        1,
        work.Graph(
            (work.Hbm("w0", big_bytes, 256, READ, work.Engine.TDMA),),
            (),
            (work.Allocation("w0", work.MemorySpace.DM, big_bytes, big_bytes),),
        ),
    )
    out_1x = solve(big_sched, big_visa, Envelope(()), Machine(), Duration.parse("2s"))
    assert isinstance(out_1x, ProvenInfeasible)
    assert any(c.startswith("cap_dm") for c in out_1x.constraints)

    err_1x = cli.analyze(big_sched, visa=big_visa, budget=Duration.parse("2s"), dm_scale=1.0)
    assert isinstance(err_1x, Err) and err_1x.error.code == cli.ExitCode.INFEASIBLE

    ok_2x = cli.analyze(big_sched, visa=big_visa, budget=Duration.parse("2s"), dm_scale=2.0)
    assert isinstance(ok_2x, Ok) and isinstance(ok_2x.value, cli.AnalysisOutcome)
    cf = ok_2x.value.counterfactual
    assert cf is not None and cf.baseline.upper is None and cf.relaxed.upper is not None


def test_rl_typed_work_and_loop_info_bypass_detail(tmp_path: Path) -> None:
    """`rl.load` consumes typed `work` (all 8 variants) and `loop_info` without reading `detail`."""
    doc = {
        "schema": "rlir-structure/v2",
        "function": "typed_all",
        "chips": 2,
        "tasks": 1,
        "commands": [
            {
                "path": "root/0",
                "context": "control",
                "kind": "loop",
                "detail": "limit: 999, dynamic_limit: None",
                "loop_info": {"limit": 9, "dynamic": True},
            },
            {
                "path": "root/1",
                "context": "control",
                "kind": "loop",
                "detail": "garbage_unparseable_detail",
                "loop_info": {"limit": 6, "dynamic": False},
            },
            {
                "path": "root/1/0",
                "context": "dma",
                "kind": "DmaCommand",
                "name": "w_hbm",
                "detail": "sram -> sram bogus",
                "begin": 0,
                "end": 17,
                "work": {
                    "kind": "hbm",
                    "bytes": 8192,
                    "burst": 128,
                    "direction": "read",
                    "channel": "pdma",
                },
            },
            {
                "path": "root/1/1",
                "context": "dma",
                "kind": "SyncTensorDmaData",
                "name": "w_sram",
                "detail": "bogus",
                "begin": 17,
                "end": 30,
                "work": {
                    "kind": "sram",
                    "bytes": 4096,
                    "active_pes": 4,
                    "cross_cluster": True,
                    "burst": 256,
                },
            },
            {
                "path": "root/1/2",
                "context": "main",
                "kind": "ComputeCommand",
                "name": "w_dpe",
                "detail": "Bfloat16 bogus",
                "begin": 30,
                "end": 55,
                "work": {"kind": "dpe", "macs": 65536, "dtype": "f8e5m2", "unit": "sub"},
            },
            {
                "path": "root/1/3",
                "context": "sub",
                "kind": "ComputeCommand",
                "name": "w_ve",
                "detail": "bogus",
                "begin": 55,
                "end": 70,
                "work": {"kind": "ve", "ops": 16384, "vrf_slots": 4, "unit": "sub"},
            },
            {
                "path": "root/1/4",
                "context": "main",
                "kind": "ComputeCommand",
                "name": "w_te",
                "detail": "bogus",
                "begin": 70,
                "end": 90,
                "work": {"kind": "te", "bytes": 2048, "in_rows": 8, "dtype": "bf16"},
            },
            {
                "path": "root/1/5",
                "context": "main",
                "kind": "ComputeCommand",
                "name": "w_sram_tu",
                "detail": "bogus",
                "begin": 90,
                "end": 100,
                "work": {"kind": "sram_tu", "bytes": 1024, "unit": "main"},
            },
            {
                "path": "root/1/6",
                "context": "core",
                "kind": "ClusterSync",
                "name": "w_sw",
                "detail": "bogus",
                "begin": 100,
                "end": 105,
                "work": {"kind": "switch", "bytes": 512, "ring_size": 2, "config": "ring"},
            },
            {
                "path": "root/1/7",
                "context": "pcie",
                "kind": "PcieDma",
                "name": "w_link",
                "detail": "bogus",
                "begin": 105,
                "end": 140,
                "work": {"kind": "link", "bytes": 32768, "kind_name": "pcie"},
            },
        ],
    }
    path = tmp_path / "typed.rlir.json"
    path.write_text(json.dumps(doc))
    loaded = rl.load(path)
    assert isinstance(loaded, Ok)
    rlir = loaded.value
    assert not rlir.unsupported
    assert rlir.loop_structure == SingleLoop(6) and rlir.loop_trips == 6
    by_name = {item.origin: item for item in rlir.graph.items}
    assert by_name["w_hbm"] == work.Hbm("w_hbm", 8192, 128, READ, work.Engine.PDMA)
    assert by_name["w_sram"] == work.Sram("w_sram", 4096, 4, True, burst=256)
    assert by_name["w_dpe"] == work.Dpe("w_dpe", 65536, Scalar.F8E5M2, work.ComputeUnit.SUB)
    assert by_name["w_ve"] == work.Ve("w_ve", 16384, 4, work.ComputeUnit.SUB)
    assert by_name["w_te"] == work.Te("w_te", 2048, 8, Scalar.BF16)
    assert by_name["w_sram_tu"] == work.Sram("w_sram_tu", 1024, 8, False)
    assert by_name["w_sw"] == work.Switch("w_sw", 512, 2, "ring")
    assert by_name["w_link"] == work.Link("w_link", 32768, 2, work.LinkKind.PCIE)


def test_rl_unknown_dtype_fails_closed(tmp_path: Path) -> None:
    """Unknown dtypes in typed `work` or missing `work` on a `detail`-only op flag `unsupported`."""
    doc = {
        "schema": "rlir-structure/v2",
        "function": "bad_dtype",
        "chips": 1,
        "commands": [
            {
                "context": "main",
                "kind": "ComputeCommand",
                "name": "typed_bad_dpe",
                "begin": 0,
                "end": 42,
                "work": {"kind": "dpe", "macs": 1024, "dtype": "fp7_mystery", "unit": "main"},
            },
            {
                "context": "main",
                "kind": "ComputeCommand",
                "name": "typed_bad_te",
                "begin": 42,
                "end": 90,
                "work": {"kind": "te", "bytes": 512, "in_rows": 4, "dtype": "custom_x"},
            },
            {
                "context": "main",
                "kind": "ComputeCommand",
                "name": "legacy_bad_dpe",
                "detail": "compute_op",
                "begin": 90,
                "end": 150,
            },
        ],
    }
    path = tmp_path / "bad_dtype.rlir.json"
    path.write_text(json.dumps(doc))
    loaded = rl.load(path)
    assert isinstance(loaded, Ok)
    rlir = loaded.value
    assert not rlir.graph.items
    assert len(rlir.unsupported) == 3
    assert {u.origin: u.cycles for u in rlir.unsupported} == {
        "typed_bad_dpe": 42,
        "typed_bad_te": 48,
        "legacy_bad_dpe": 60,
    }


def test_rl_missing_work_and_admission_gate(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Missing work records `unsupported` (never `cycles` as bytes) and fails `refiner fit`."""
    doc = {
        "schema": "rlir-structure/v2",
        "function": "missing_work",
        "chips": 1,
        "commands": [
            {
                "context": "dma",
                "kind": "DmaCommand",
                "name": "raw_dma",
                "detail": "dram -> sram",
                "begin": 10,
                "end": 500,
            },
            {
                "context": "dma",
                "kind": "SyncTensorDmaData",
                "name": "sync_dma",
                "detail": "",
                "begin": 500,
                "end": 620,
            },
            {
                "context": "main",
                "kind": "ComputeCommand",
                "name": "raw_mm",
                "detail": "contraction_unit: Some",
                "begin": 620,
                "end": 999,
            },
            {
                "context": "core",
                "kind": "ClusterSync",
                "name": "csync",
                "begin": 999,
                "end": 1050,
            },
        ],
    }
    rl_path = tmp_path / "missing.rlir.json"
    rl_path.write_text(json.dumps(doc))
    loaded = rl.load(rl_path)
    assert isinstance(loaded, Ok)
    rlir = loaded.value
    assert not rlir.graph.items
    assert {u.origin: u.cycles for u in rlir.unsupported} == {
        "raw_dma": 490,
        "sync_dma": 120,
        "raw_mm": 379,
        "csync": 51,
    }

    machine = Machine()
    cond = measure.Condition(2.0e9, 1, 2, 10, 1, "sha_missing")
    meas = measure.Measurement(
        Shape((("Row", 64),)),
        Duration(50.0),
        Duration(1.0),
        Duration(0.2),
        Duration(0.1),
        cond,
    )
    res = fit.fit(((rlir, meas),), machine)
    assert not res.explained
    assert res.machine == machine
    assert len(res.rejected_reasons) == 4

    prof_path = tmp_path / "prof.json"
    prof_path.write_text(
        json.dumps(
            {
                "lost_hits": 0,
                "shape": {"Row": 64},
                "device": 50.0,
                "noise": 1.0,
                "probe_overhead": 0.2,
                "blind_spot": 0.1,
                "condition": {
                    "clock_hz": 2.0e9,
                    "chips": 1,
                    "warmup": 2,
                    "iters": 10,
                    "tasks": 1,
                    "binary_sha": "sha_missing",
                },
            }
        )
    )
    rc = cli.main(["refiner", "fit", "--rlir", str(rl_path), "--profile", str(prof_path)])
    assert rc == cli.ExitCode.INPUT_ERROR
    payload = json.loads(capsys.readouterr().out)
    assert payload["explained"] is False
    assert len(payload["rejected_reasons"]) == 4


def test_rl_ambiguous_outer_loops_refused_by_fit(tmp_path: Path) -> None:
    """Multiple independent top-level static loops or dynamic-only outer loops fail admission."""
    multi_doc = {
        "schema": "rlir-structure/v2",
        "function": "multi_loop",
        "chips": 1,
        "commands": [
            {
                "path": "root/0",
                "context": "control",
                "kind": "loop",
                "loop_info": {"limit": 4, "dynamic": False},
            },
            {
                "path": "root/0/0",
                "context": "dma",
                "kind": "DmaCommand",
                "name": "a_load",
                "work": {
                    "kind": "hbm",
                    "bytes": 65536,
                    "burst": 256,
                    "direction": "read",
                    "channel": "tdma",
                },
            },
            {
                "path": "root/1",
                "context": "control",
                "kind": "loop",
                "loop_info": {"limit": 8, "dynamic": False},
            },
            {
                "path": "root/1/0",
                "context": "dma",
                "kind": "DmaCommand",
                "name": "b_load",
                "work": {
                    "kind": "hbm",
                    "bytes": 65536,
                    "burst": 256,
                    "direction": "read",
                    "channel": "tdma",
                },
            },
        ],
    }
    multi_path = tmp_path / "multi.rlir.json"
    multi_path.write_text(json.dumps(multi_doc))
    loaded = rl.load(multi_path)
    assert isinstance(loaded, Ok)
    rlir = loaded.value
    assert not rlir.unsupported
    assert isinstance(rlir.loop_structure, UnsupportedLoop)
    assert rlir.loop_trips is None and isinstance(rlir.require_complete(), Err)
    assert "root/0" in rlir.loop_structure.reason and "root/1" in rlir.loop_structure.reason
    assert all(isinstance(it, work.Hbm) and it.bytes_count == 65536 for it in rlir.graph.items)

    machine = Machine()
    cond = measure.Condition(2.0e9, 1, 2, 10, 1, "sha_multi")
    meas = measure.Measurement(
        Shape((("Row", 64),)),
        Duration(50.0),
        Duration(1.0),
        Duration(0.2),
        Duration(0.1),
        cond,
    )
    res = fit.fit(((rlir, meas),), machine)
    assert not res.explained
    assert res.machine == machine
    assert len(res.rejected_reasons) == 1
    assert "multiple independent top-level static loops" in res.rejected_reasons[0]

    dyn_doc = {
        "schema": "rlir-structure/v2",
        "function": "dyn_only",
        "chips": 1,
        "commands": [
            {
                "path": "root/0",
                "context": "control",
                "kind": "loop",
                "loop_info": {"limit": 9, "dynamic": True},
            },
        ],
    }
    dyn_path = tmp_path / "dyn.rlir.json"
    dyn_path.write_text(json.dumps(dyn_doc))
    dyn_loaded = rl.load(dyn_path)
    assert isinstance(dyn_loaded, Ok)
    assert isinstance(dyn_loaded.value.loop_structure, UnsupportedLoop)
    dyn_res = fit.fit(((dyn_loaded.value, meas),), machine)
    assert not dyn_res.explained and dyn_res.machine == machine and dyn_res.rejected_reasons

    detail_only_doc = {
        "schema": "rlir-structure/v2",
        "function": "detail_only",
        "chips": 1,
        "commands": [
            {
                "path": "root/1",
                "context": "control",
                "kind": "loop",
                "detail": "LoopInterface { loop_index: T1, limit: 5, dynamic_limit: None }",
            },
            {
                "path": "root/1/0",
                "context": "dma",
                "kind": "DmaCommand",
                "name": "dma_str",
                "detail": "DmaCommand: dram -> sram\nsrc0: [Tile=8:256], Dram()",
                "begin": 0,
                "end": 100,
            },
            {
                "path": "root/1/1",
                "context": "main",
                "kind": "ComputeCommand",
                "name": "dpe_str",
                "detail": "compute_op",
                "begin": 100,
                "end": 220,
            },
            {"path": "root/1/2", "context": "dma", "kind": "Scratchpad", "name": "sp"},
        ],
    }
    detail_path = tmp_path / "detail_only.rlir.json"
    detail_path.write_text(json.dumps(detail_only_doc))
    detail_loaded = rl.load(detail_path)
    assert isinstance(detail_loaded, Ok)
    detail_rlir = detail_loaded.value
    assert not detail_rlir.graph.items
    assert isinstance(detail_rlir.loop_structure, UnsupportedLoop)
    assert "missing typed loop_info" in detail_rlir.loop_structure.reason
    assert {u.origin: (u.reason, u.cycles) for u in detail_rlir.unsupported} == {
        "dma_str": ("missing typed work metadata", 100),
        "dpe_str": ("missing typed work metadata", 120),
    }
    assert isinstance(detail_rlir.require_complete(), Err)

    zero_loop_doc = {
        "schema": "rlir-structure/v2",
        "function": "zero_loop",
        "chips": 1,
        "commands": [
            {
                "path": "root/0",
                "context": "control",
                "kind": "loop",
                "loop_info": {"limit": 0, "dynamic": False},
            },
        ],
    }
    zero_path = tmp_path / "zero_loop.rlir.json"
    zero_path.write_text(json.dumps(zero_loop_doc))
    zero_loaded = rl.load(zero_path)
    assert isinstance(zero_loaded, Ok)
    assert isinstance(zero_loaded.value.loop_structure, UnsupportedLoop)
    assert "non-positive static loop limit" in zero_loaded.value.loop_structure.reason


def test_nested_callsite_origins() -> None:
    """`pick_callsite` preserves nested call chains and ignores internal `sequencer.rs` loops."""
    base_a = (
        CallerSpan("entry.rs", 10),
        CallerSpan("sequencer.rs", 298),
        CallerSpan("recipe.rs", 40),
        CallerSpan("sequencer.rs", 298),
        CallerSpan("recipe.rs", 70),
        CallerSpan("helper.rs", 20),
        CallerSpan("sequencer.rs", 298),
        CallerSpan("helper.rs", 25),
        CallerSpan("sequencer.rs", 161),
    )
    base_b = (
        CallerSpan("entry.rs", 10),
        CallerSpan("sequencer.rs", 298),
        CallerSpan("recipe.rs", 40),
        CallerSpan("sequencer.rs", 298),
        CallerSpan("recipe.rs", 80),
        CallerSpan("helper.rs", 20),
        CallerSpan("sequencer.rs", 298),
        CallerSpan("helper.rs", 25),
        CallerSpan("sequencer.rs", 161),
    )
    with_inner_loop = (*base_a, CallerSpan("eval.rs", 90), CallerSpan("sequencer.rs", 298))
    pa, pb, pi = pick_callsite(base_a), pick_callsite(base_b), pick_callsite(with_inner_loop)
    assert pa is not None and pb is not None and pi is not None
    assert pa.via_sequencer and pb.via_sequencer and pi.via_sequencer
    assert pa.label != pb.label
    assert pi.label == pa.label


def test_multitrip_forbids_carry_hoist() -> None:
    """Multi-trip tiled `Each` (`max_extent > tile`) forbids carry-hoist of HBM<->DM transfers."""
    pos = (Index(var="l"), Index(var="t"))
    ar = (("Row", IteratorKind.PARALLEL),)
    hbm_el = Pair(left=Symbol(symbol="RowCap", size=1024), right=Broadcast(size=1024))
    runs = (
        Run(
            bind="x", op="LoadAct", named="lx", role=OpRole.LOAD, dma=Dma.TENSOR,
            position=pos, operands=(Operand(name="inp"),), output="x", axes=ar,
        ),
        Run(
            bind="y", op="ActOp", named="op", position=pos,
            operands=(Operand(name="x"),), output="y", axes=ar, tu=Tu.MAIN,
        ),
        Run(
            bind="out_h", op="StoreAct", named="sy", role=OpRole.STORE, dma=Dma.TENSOR,
            position=pos, operands=(Operand(name="y"), Operand(name="inp")),
            output="out_h", axes=ar,
        ),
    )  # fmt: skip
    row_l = Each(
        axis="Row", tile=64, count="rows", var="t",
        carry="inp", bind="ro", init="inp", result="out_h", body=runs,
    )  # fmt: skip
    lay = Each(
        axis="Layer", tile=None, count="layers", var="l",
        carry="inp", bind="lo", init="inp", result="ro", body=(row_l,),
    )  # fmt: skip
    sched = ScheduleIr(
        family="unit::carry",
        chips=1,
        counts=(("Layer", "layers", 4), ("Row", "rows", 1024)),
        tensors=(
            HbmTensor(name="inp", scalar=Scalar.BF16, chip=ONE, element=hbm_el),
            dm_tensor("x", 32768),
            dm_tensor("y", 32768),
            HbmTensor(name="out_h", scalar=Scalar.BF16, chip=ONE, element=hbm_el),
        ),
        body=(lay,),
    )
    v_ir = VisaIr(
        "carry",
        1,
        work.Graph(
            (
                work.Hbm("lx", 65536, 256, READ, work.Engine.TDMA),
                work.Ve("op", 10**6, 1, work.ComputeUnit.MAIN),
                work.Hbm("sy", 65536, 256, work.HbmDirection.WRITE, work.Engine.TDMA),
            ),
            (),
        ),
    )
    for env in (Envelope(()), Envelope((AxisRange("Row", range(1, 1025)),))):
        prog = build(sched, v_ir, env, Machine())
        for op in prog.parameters.operations:
            if op.named in ("lx", "sy"):
                assert not any(c.hoisted for c in prog.parameters.choices[int(op.id)])
    out = solve(sched, v_ir, Envelope(()), Machine(), Duration.parse("2s"))
    assert isinstance(out, Optimal | Bounded)
    assert "(First,)" not in schedule.render(out.schedule)
    prog_one = build(sched, v_ir, Envelope((AxisRange("Row", range(1, 65)),)), Machine())
    for op in prog_one.parameters.operations:
        if op.named in ("lx", "sy"):
            assert any(c.hoisted for c in prog_one.parameters.choices[int(op.id)])


def test_invariant_weight_hoists_out() -> None:
    """Loop-invariant weight load inside tiled `Each` hoists into outer `Each` when DM fits."""
    pos_r = (Index(var="l"), Index(var="t"))
    ar = (("Row", IteratorKind.PARALLEL),)
    hbm_el = Pair(left=Symbol(symbol="RowCap", size=512), right=Broadcast(size=1024))
    runs = (
        Run(
            bind="x", op="LoadAct", named="lx", role=OpRole.LOAD, dma=Dma.TENSOR,
            position=pos_r, operands=(Operand(name="inp"),), output="x", axes=ar,
        ),
        Run(
            bind="w", op="LoadWt", named="lw", role=OpRole.STAGE, dma=Dma.TENSOR,
            position=(Index(var="l"),), operands=(), output="w",
            axes=(("Out", IteratorKind.PARALLEL),),
        ),
        Run(
            bind="y", op="Matmul", named="mm", position=pos_r,
            operands=(Operand(name="x"), Operand(name="w")), output="y", axes=ar, tu=Tu.MAIN,
        ),
        Run(
            bind="out_h", op="StoreAct", named="sy", role=OpRole.STORE, dma=Dma.TENSOR,
            position=pos_r, operands=(Operand(name="y"), Operand(name="inp")),
            output="out_h", axes=ar,
        ),
    )  # fmt: skip
    row_l = Each(
        axis="Row", tile=64, count="rows", var="t",
        carry="inp", bind="ro", init="inp", result="out_h", body=runs,
    )  # fmt: skip
    lay = Each(
        axis="Layer", tile=None, count="layers", var="l",
        carry="inp", bind="lo", init="inp", result="ro", body=(row_l,),
    )  # fmt: skip
    sched = ScheduleIr(
        family="unit::hoist",
        chips=1,
        counts=(("Layer", "layers", 4), ("Row", "rows", 512)),
        tensors=(
            HbmTensor(name="inp", scalar=Scalar.BF16, chip=ONE, element=hbm_el),
            dm_tensor("x", 32768),
            dm_tensor("w", 4 * 1024 * 1024),
            dm_tensor("y", 32768),
            HbmTensor(name="out_h", scalar=Scalar.BF16, chip=ONE, element=hbm_el),
        ),
        body=(lay,),
    )
    v_ir = VisaIr(
        "hoist",
        1,
        work.Graph(
            (
                work.Hbm("lx", 65536, 256, READ, work.Engine.TDMA),
                work.Hbm("lw", 16 * 1024 * 1024, 256, READ, work.Engine.TDMA),
                work.Dpe("mm", 2 * 10**9, Scalar.F8E4M3, work.ComputeUnit.MAIN),
                work.Hbm("sy", 65536, 256, work.HbmDirection.WRITE, work.Engine.TDMA),
            ),
            (),
        ),
    )
    env = Envelope((AxisRange("Row", range(512, 513)),))
    out = solve(sched, v_ir, env, Machine(), Duration.parse("3s"))
    assert isinstance(out, Optimal | Bounded)
    assert isinstance(verify(out, sched, v_ir, env, Machine()), Ok)
    src = schedule.render(out.schedule)
    assert "row_scope.run::<LoadWt" not in src
    assert "LoadWt" in src


def test_render_carry_zero_and_bound() -> None:
    """`schedule.render` emits `Carry::zero()` for default carries and `Sequencer` bounds."""
    hbm_el = Pair(left=Symbol(symbol="RowCap", size=1024), right=Broadcast(size=1024))
    inner = Each(
        axis="OutTile", tile=None, count="tiles", var="ot",
        carry="acc", bind="tile_out", init="Default::default()", result="part",
        body=(
            Run(
                bind="part", op="Part", named="part", position=(Index(var="ot"),),
                operands=(Operand(name="acc"),), output="part", tu=Tu.MAIN,
            ),
        ),
    )  # fmt: skip
    with_hbm = ScheduleIr(
        family="unit::zero",
        chips=1,
        counts=(("OutTile", "tiles", 4),),
        tensors=(
            HbmTensor(name="inp", scalar=Scalar.BF16, chip=ONE, element=hbm_el),
            dm_tensor("part", 1024),
        ),
        body=(inner,),
    )
    src_hbm = schedule.render(with_hbm)
    assert "Carry::zero()" in src_hbm
    assert "Default::default()" not in src_hbm
    assert "pub fn forward<S: Sequencer>(" in src_hbm

    no_hbm = with_hbm.model_copy(update={"tensors": (dm_tensor("part", 1024),)})
    src_plain = schedule.render(no_hbm)
    assert "Carry::zero()" in src_plain
    assert "pub fn forward<S: Sequencer>(" in src_plain


def test_fixed_width_tile_never_widens() -> None:
    """`Row=1..1024` over fixed-width `Tile<Row, 64>` ops never emits `Tile<Row, 128>`."""
    el = Pair(left=Symbol(symbol="RowCap", size=1024), right=Broadcast(size=64))
    hbm_in = HbmTensor(name="inp", scalar=Scalar.BF16, chip=ONE, element=el)
    load_r = Run(
        bind="x",
        op="Transfer",
        named="load_x",
        position=(Index(var="l"), Index(var="t")),
        operands=(Operand(name="inp"),),
        output="x",
        type_args=("Spread<Tile64>",),
        axes=(("Row", IteratorKind.PARALLEL),),
        dma=Dma.TENSOR,
    )
    comp_r = Run(
        bind="y",
        op="Compute",
        named="comp",
        position=(Index(var="l"), Index(var="t")),
        operands=(Operand(name="x"),),
        output="y",
        type_args=("Spread<Tile64>",),
        axes=(("Row", IteratorKind.PARALLEL),),
        tu=Tu.MAIN,
    )
    store_r = Run(
        bind="out",
        op="Transfer",
        named="store_y",
        position=(Index(var="l"), Index(var="t")),
        operands=(Operand(name="y"), Operand(name="inp")),
        output="out",
        type_args=("OutputHbm",),
        axes=(("Row", IteratorKind.PARALLEL),),
        dma=Dma.TENSOR,
    )
    row_loop = Each(
        axis="Row", tile=64, count="rows", var="t",
        carry="inp", bind="row_out", init="inp", result="out", body=(load_r, comp_r, store_r),
    )  # fmt: skip
    layer_loop = Each(
        axis="Layer", tile=None, count="layers", var="l",
        carry="inp", bind="layer_out", init="inp", result="row_out", body=(row_loop,),
    )  # fmt: skip
    sched = ScheduleIr(
        family="unit::fixed_tile",
        chips=1,
        counts=(("Layer", "layers", 4), ("Row", "rows", 1024)),
        tensors=(
            hbm_in,
            dm_tensor("x", 4096),
            dm_tensor("y", 4096),
            hbm_in.model_copy(update={"name": "out"}),
        ),
        body=(layer_loop,),
    )
    v_ir = VisaIr(
        "fixed_tile",
        1,
        work.Graph(
            (
                work.Hbm("load_x", 16 * 1024, 256, READ, work.Engine.TDMA),
                work.Dpe("comp", 16 * 10**6, Scalar.F8E4M3, work.ComputeUnit.MAIN),
                work.Hbm("store_y", 16 * 1024, 256, work.HbmDirection.WRITE, work.Engine.TDMA),
            ),
            (),
        ),
    )
    env = Envelope((AxisRange("Row", range(1, 1025)),))
    assert tile_candidates(row_loop, env, 1) == (64,)
    out = solve(sched, v_ir, env, Machine(), Duration.parse("3s"))
    assert isinstance(out, Optimal | Bounded)
    assert isinstance(verify(out, sched, v_ir, env, Machine()), Ok)
    src = schedule.render(out.schedule)
    assert "Tile<Row, 64>" in src
    assert "Tile<Row, 128>" not in src
    assert "Tile<Row, 256>" not in src


def test_weight_load_hoists_across_sibling_each() -> None:
    """`build` links `Each.bind` SSA deps, keeps `Sub` off TDMA, and hoists loads across `Each`."""
    w0 = Run(
        bind="w0", op="LoadW0", named="load_w0", position=(Index(var="l"),),
        operands=(), output="w0", dma=Dma.TENSOR,
    )  # fmt: skip
    trf0 = Run(
        bind="t0", op="TrfW0", named="trf_w0", position=(Index(var="l"), Index(var="ot0")),
        operands=(Operand(name="w0"),), output="t0", tu=Tu.SUB,
    )  # fmt: skip
    p0 = Run(
        bind="p0", op="Contract0", named="part_0", position=(Index(var="l"), Index(var="ot0")),
        operands=(Operand(name="t0"), Operand(name="w0"), Operand(name="acc0")),
        output="p0", tu=Tu.MAIN,
    )  # fmt: skip
    e0 = Each(
        axis="OutTile", tile=None, count="ot_a", var="ot0",
        carry="acc0", bind="out0", init="Default::default()", result="p0", body=(trf0, p0),
    )  # fmt: skip
    r0 = Run(
        bind="y0", op="Reduce0", named="red_0", position=(Index(var="l"),),
        operands=(Operand(name="out0"),), output="y0", tu=Tu.MAIN,
    )  # fmt: skip
    w1 = Run(
        bind="w1", op="LoadW1", named="load_w1", position=(Index(var="l"),),
        operands=(), output="w1", dma=Dma.TENSOR,
    )  # fmt: skip
    trf1 = Run(
        bind="t1", op="TrfW1", named="trf_w1", position=(Index(var="l"), Index(var="ot1")),
        operands=(Operand(name="w1"),), output="t1", tu=Tu.SUB,
    )  # fmt: skip
    p1 = Run(
        bind="p1", op="Contract1", named="part_1", position=(Index(var="l"), Index(var="ot1")),
        operands=(Operand(name="y0"), Operand(name="t1"), Operand(name="w1"), Operand(name="acc1")),
        output="p1", tu=Tu.MAIN,
    )  # fmt: skip
    e1 = Each(
        axis="OutTile", tile=None, count="ot_b", var="ot1",
        carry="acc1", bind="out1", init="Default::default()", result="p1", body=(trf1, p1),
    )  # fmt: skip
    r1 = Run(
        bind="y1", op="Reduce1", named="red_1", position=(Index(var="l"),),
        operands=(Operand(name="out1"),), output="y1", tu=Tu.MAIN,
    )  # fmt: skip
    layer = Each(
        axis="Layer", tile=None, count="layers", var="l",
        carry="()", bind="done", init="()", result="y1", body=(w0, e0, r0, w1, e1, r1),
    )  # fmt: skip
    sched = ScheduleIr(
        family="unit::hoist_each",
        chips=1,
        counts=(("Layer", "layers", 4), ("OutTile", "ot_a", 4), ("OutTile", "ot_b", 4)),
        tensors=(
            dm_tensor("w0", 4096),
            dm_tensor("t0", 1024),
            dm_tensor("p0", 4096),
            dm_tensor("y0", 4096),
            dm_tensor("w1", 4096),
            dm_tensor("t1", 1024),
            dm_tensor("p1", 4096),
            dm_tensor("y1", 4096),
        ),
        body=(layer,),
    )
    v_ir = VisaIr(
        "hoist_each",
        1,
        work.Graph(
            (
                work.Hbm("load_w0", 8 * 1024 * 1024, 256, READ, work.Engine.TDMA),
                work.Sram("trf_w0", 0, 8, False),
                work.Dpe("part_0", 4 * 10**9, Scalar.F8E4M3, work.ComputeUnit.MAIN),
                work.Ve("red_0", 4 * 10**7, 2, work.ComputeUnit.MAIN),
                work.Hbm("load_w1", 8 * 1024 * 1024, 256, READ, work.Engine.TDMA),
                work.Sram("trf_w1", 0, 8, False),
                work.Dpe("part_1", 4 * 10**9, Scalar.F8E4M3, work.ComputeUnit.MAIN),
                work.Ve("red_1", 4 * 10**7, 2, work.ComputeUnit.MAIN),
            ),
            (),
        ),
    )
    env = Envelope(())
    prog = build(sched, v_ir, env, Machine())
    by_name = {op.named: i for i, op in enumerate(prog.parameters.operations)}
    precs = {(e.producer, e.consumer) for e in prog.laws if isinstance(e, law.Precedence)}
    assert (by_name["part_0"], by_name["red_0"]) in precs
    assert (by_name["part_1"], by_name["red_1"]) in precs
    assert prog.parameters.operations[by_name["trf_w0"]].legal_units == (Tu.SUB,)
    assert prog.parameters.choices[by_name["trf_w0"]][0].fixed_engine is None

    out = solve(sched, v_ir, env, Machine(), Duration.parse("3s"))
    assert isinstance(out, Optimal | Bounded)
    assert isinstance(verify(out, sched, v_ir, env, Machine()), Ok)
    src = schedule.render(out.schedule)
    assert src.index("LoadW1") < src.index("each::<OutTile")


def test_partition_enforces_wall_clock_budget() -> None:
    """Multi-regime `partition` respects the wall-clock budget without multiplying it."""
    el = Pair(left=Symbol(symbol="RowCap", size=1024), right=Broadcast(size=64))
    hbm_in = HbmTensor(name="inp", scalar=Scalar.BF16, chip=ONE, element=el)
    r = Run(
        bind="x", op="Load", named="lx", position=(Index(var="t"),),
        operands=(Operand(name="inp"),), output="x", type_args=("Tile{tile}",),
        axes=(("Row", IteratorKind.PARALLEL),), dma=Dma.TENSOR,
    )  # fmt: skip
    loop = Each(
        axis="Row", tile=16, count="rows", var="t",
        carry="inp", bind="out", init="inp", result="x", body=(r,),
    )  # fmt: skip
    sched = ScheduleIr(
        family="unit::budget",
        chips=1,
        counts=(("Row", "rows", 1024),),
        tensors=(hbm_in, dm_tensor("x", 1024)),
        body=(loop,),
    )
    v_ir = VisaIr(
        "budget", 1, work.Graph((work.Hbm("lx", 1_400_000, 256, READ, work.Engine.TDMA),), ())
    )
    env = Envelope((AxisRange("Row", range(1, 1025)),))
    t0 = time.monotonic()
    out = solve(sched, v_ir, env, Machine(), Duration.parse("1s"))
    elapsed = time.monotonic() - t0
    assert isinstance(out, Optimal | Bounded)
    assert isinstance(verify(out, sched, v_ir, env, Machine()), Ok)
    assert elapsed < 3.0


def test_inner_each_modulo_pipelining() -> None:
    """Inner `Each<OutTile>` pipelines loop-invariant `Sub` producer with `1+n+1` and TCB proof."""

    def make_sched(trf_elems: int, out_tiles: int = 8) -> ScheduleIr:
        w = Run(
            bind="w", op="LoadW", named="load_w", position=(Index(var="l"),),
            operands=(), output="w", dma=Dma.TENSOR,
        )  # fmt: skip
        w_trf = Run(
            bind="w_trf", op="LoadTrf", named="trf_w",
            position=(Index(var="l"), Index(var="ot")),
            operands=(Operand(name="w"),), output="w_trf", tu=Tu.SUB,
        )  # fmt: skip
        part = Run(
            bind="part", op="Contract", named="contract_w",
            position=(Index(var="l"), Index(var="ot")),
            operands=(Operand(name="w_trf"), Operand(name="w"), Operand(name="acc")),
            output="part", move_operands=("acc",), tu=Tu.MAIN,
        )  # fmt: skip
        inner = Each(
            axis="OutTile", tile=None, count="out_tiles", var="ot",
            carry="acc", bind="tile_out", init="Default::default()", result="part",
            body=(w_trf, part),
        )  # fmt: skip
        red = Run(
            bind="y", op="Reduce", named="red_w", position=(Index(var="l"),),
            operands=(Operand(name="tile_out"),), output="y", tu=Tu.MAIN,
        )  # fmt: skip
        layer = Each(
            axis="Layer", tile=None, count="layers", var="l",
            carry="()", bind="done", init="()", result="y", body=(w, inner, red),
        )  # fmt: skip
        trf_t = TrfTensor(
            name="w_trf", scalar=Scalar.F8E4M3,
            chip=ONE, cluster=ONE, slice=ONE, lane=ONE, element=Broadcast(size=trf_elems),
        )  # fmt: skip
        return ScheduleIr(
            family="unit::inner_shift",
            chips=1,
            counts=(("Layer", "layers", 4), ("OutTile", "out_tiles", out_tiles)),
            tensors=(dm_tensor("w", 4096), trf_t, dm_tensor("part", 4096), dm_tensor("y", 4096)),
            body=(layer,),
        )

    v_ir = VisaIr(
        "inner_shift",
        1,
        work.Graph(
            (
                work.Hbm("load_w", 4 * 1024 * 1024, 256, READ, work.Engine.TDMA),
                work.Sram("trf_w", 2 * 1024 * 1024, 8, False),
                work.Dpe("contract_w", 2 * 10**7, Scalar.F8E4M3, work.ComputeUnit.MAIN),
                work.Ve("red_w", 10**6, 2, work.ComputeUnit.MAIN),
            ),
            (),
        ),
    )
    env = Envelope(())
    sched_ok = make_sched(4096)
    out = solve(sched_ok, v_ir, env, Machine(), Duration.parse("3s"))
    assert isinstance(out, Optimal | Bounded)
    assert isinstance(verify(out, sched_ok, v_ir, env, Machine()), Ok)
    assert ScheduleIr.model_validate_json(out.schedule.model_dump_json()) == out.schedule

    prog_ok = build(sched_ok, v_ir, env, Machine())
    by_name = {op.named: i for i, op in enumerate(prog_ok.parameters.operations)}
    trf_idx = by_name["trf_w"]
    assert prog_ok.parameters.operations[trf_idx].inner_shift
    reg = out.certificate.regimes[0]
    assert reg.assignment.operations[trf_idx].shift == 1

    src = schedule.render(out.schedule)
    assert "let w_trf_init = layer_scope.run::<LoadTrf, _, _>((l, First), &w);" in src
    assert "let (tile_out, _) = layer_scope.each::<Tile<OutTile, 2>, _, _>(" in src
    assert "(Carry::zero(), w_trf_init)" in src
    assert "|outtile_scope, ot, (acc, w_trf)|" in src
    assert "let part_a = outtile_scope.run::<Contract, _, _>((l, ot), (&w_trf, &w, acc));" in src
    assert "let w_trf_b = outtile_scope.run::<LoadTrf, _, _>((l, ot + Shift::<1>), &w);" in src
    part_b_line = (
        "let part_b = outtile_scope.run::<Contract, _, _>"
        "((l, ot + Shift::<1>), (&w_trf_b, &w, part_a));"
    )
    assert part_b_line in src
    assert "let w_trf_next = outtile_scope.run::<LoadTrf, _, _>((l, ot + Shift::<2>), &w);" in src
    assert "(part_b, w_trf_next)" in src
    assert (
        src.index("let part_a")
        < src.index("let w_trf_b")
        < src.index("let part_b")
        < src.index("let w_trf_next")
    )
    assert "Default::default()" not in src

    sched_odd = make_sched(4096, out_tiles=3)
    prog_odd = build(sched_odd, v_ir, env, Machine())
    odd_trf = next(i for i, op in enumerate(prog_odd.parameters.operations) if op.named == "trf_w")
    assert all(ch.shift_max == 0 for ch in prog_odd.parameters.choices[odd_trf])

    bad_st = reg.assignment.shapes[0]
    trf_dur = bad_st.ends[trf_idx] - bad_st.starts[trf_idx]
    bad_starts = list(bad_st.starts)
    bad_ends = list(bad_st.ends)
    bad_starts[trf_idx] = bad_st.period - trf_dur
    bad_ends[trf_idx] = bad_st.period
    tampered_exit = replace(
        reg.assignment,
        shapes=(replace(bad_st, starts=tuple(bad_starts), ends=tuple(bad_ends)),),
    )
    assert check_assignment(prog_ok, tampered_exit) is not None

    load_idx = by_name["load_w"]
    ops_no_outer = tuple(
        replace(oc, shift=0) if oc.operation == load_idx else oc for oc in reg.assignment.operations
    )
    bad_entry_starts = list(bad_st.starts)
    bad_entry_ends = list(bad_st.ends)
    bad_entry_starts[trf_idx] = Duration.ZERO
    bad_entry_ends[trf_idx] = trf_dur
    tampered_entry = replace(
        reg.assignment,
        operations=ops_no_outer,
        shapes=(
            replace(
                bad_st,
                starts=tuple(bad_entry_starts),
                ends=tuple(bad_entry_ends),
                prologue=Duration.ZERO,
                epilogue=Duration.ZERO,
            ),
        ),
    )
    assert check_assignment(prog_ok, tampered_entry) is not None

    sched_big = make_sched(40 * 1024)
    prog_big = build(sched_big, v_ir, env, Machine())
    big_trf = next(i for i, op in enumerate(prog_big.parameters.operations) if op.named == "trf_w")
    assert all(ch.shift_max == 0 for ch in prog_big.parameters.choices[big_trf])


def test_inner_nontiled_each_trip_scaling() -> None:
    """Non-tiled inner `Each` loops scale body durations by their `CountDecl` bound."""

    def make_loop(tag: str, count_name: str, prev: str | None) -> Each:
        ops = (
            (Operand(name=prev), Operand(name=f"acc_{tag}"))
            if prev
            else (Operand(name=f"acc_{tag}"),)
        )
        run = Run(
            bind=f"p_{tag}", op="Contract", named=f"comp_{tag}",
            position=(Index(var="l"), Index(var=f"ot_{tag}")),
            operands=ops, output=f"p_{tag}", move_operands=(f"acc_{tag}",), tu=Tu.MAIN,
        )  # fmt: skip
        return Each(
            axis="OutTile", tile=None, count=count_name, var=f"ot_{tag}",
            carry=f"acc_{tag}", bind=f"out_{tag}", init="Default::default()",
            result=f"p_{tag}", body=(run,),
        )  # fmt: skip

    e_small = make_loop("s", "out_tiles_small", None)
    e_big = make_loop("b", "out_tiles_big", "out_s")
    layer = Each(
        axis="Layer", tile=None, count="layers", var="l",
        carry="()", bind="done", init="()", result="out_b", body=(e_small, e_big),
    )  # fmt: skip
    sched = ScheduleIr(
        family="unit::inner_scale",
        chips=1,
        counts=(
            ("Layer", "layers", 36),
            ("OutTile", "out_tiles_small", 2),
            ("OutTile", "out_tiles_big", 16),
        ),
        tensors=(dm_tensor("p_s", 1024), dm_tensor("p_b", 1024)),
        body=(layer,),
    )
    v_ir = VisaIr(
        "inner_scale",
        1,
        work.Graph(
            (
                work.Dpe("comp_s", 16 * 10**6, Scalar.F8E4M3, work.ComputeUnit.MAIN),
                work.Dpe("comp_b", 16 * 10**6, Scalar.F8E4M3, work.ComputeUnit.MAIN),
            ),
            (),
        ),
    )
    prog = build(sched, v_ir, Envelope(()), Machine())
    by_name = {op.named: i for i, op in enumerate(prog.parameters.operations)}
    d_small = prog.parameters.choices[by_name["comp_s"]][0].costs[0].duration.upper.microseconds
    d_big = prog.parameters.choices[by_name["comp_b"]][0].costs[0].duration.upper.microseconds
    assert d_small > 0.0
    assert abs((d_big / d_small) - 8.0) < 1e-6


def test_elides_single_trip_tiled_each() -> None:
    """`Each<Tile<Row, 64>>` is elided when `hi <= 64`, while `else_scope` (`Row > 64`) keeps it."""
    el = Pair(left=Symbol(symbol="RowCap", size=1024), right=Broadcast(size=64))
    hbm_in = HbmTensor(name="inp", scalar=Scalar.BF16, chip=ONE, element=el)
    load_r = Run(
        bind="x", op="Transfer", named="load_x", position=(Index(var="l"), Index(var="t")),
        operands=(Operand(name="inp"),), output="x", type_args=("Tile{tile}",),
        axes=(("Row", IteratorKind.PARALLEL),), dma=Dma.TENSOR,
    )  # fmt: skip
    part_r = Run(
        bind="p", op="Contract", named="part_x",
        position=(Index(var="l"), Index(var="t"), Index(var="ot")),
        operands=(Operand(name="x"), Operand(name="acc")), output="p",
        move_operands=("acc",), axes=(("Row", IteratorKind.PARALLEL),), tu=Tu.MAIN,
    )  # fmt: skip
    inner = Each(
        axis="OutTile", tile=None, count="out_tiles", var="ot",
        carry="acc", bind="y", init="Default::default()", result="p", body=(part_r,),
    )  # fmt: skip
    store_r = Run(
        bind="out", op="Transfer", named="store_y", position=(Index(var="l"), Index(var="t")),
        operands=(Operand(name="y"), Operand(name="inp")), output="out",
        type_args=("OutputHbm",), axes=(("Row", IteratorKind.PARALLEL),), dma=Dma.TENSOR,
    )  # fmt: skip
    row_loop = Each(
        axis="Row", tile=64, count="rows", var="t",
        carry="inp", bind="row_out", init="inp", result="out", body=(load_r, inner, store_r),
    )  # fmt: skip
    layer_loop = Each(
        axis="Layer", tile=None, count="layers", var="l",
        carry="inp", bind="layer_out", init="inp", result="row_out", body=(row_loop,),
    )  # fmt: skip
    sched = ScheduleIr(
        family="unit::elide_tile",
        chips=1,
        counts=(("Layer", "layers", 4), ("Row", "rows", 1024), ("OutTile", "out_tiles", 4)),
        tensors=(
            hbm_in,
            dm_tensor("x", 4096),
            dm_tensor("p", 4096),
            hbm_in.model_copy(update={"name": "out"}),
        ),
        body=(layer_loop,),
    )
    v_ir = VisaIr(
        "elide_tile",
        1,
        work.Graph(
            (
                work.Hbm("load_x", 16 * 1024, 256, READ, work.Engine.TDMA),
                work.Dpe("part_x", 16 * 10**6, Scalar.F8E4M3, work.ComputeUnit.MAIN),
                work.Hbm("store_y", 16 * 1024, 256, work.HbmDirection.WRITE, work.Engine.TDMA),
            ),
            (),
        ),
    )
    env_small = Envelope((AxisRange("Row", range(1, 65)),))
    out_small = solve(sched, v_ir, env_small, Machine(), Duration.parse("3s"))
    assert isinstance(out_small, Optimal | Bounded)
    assert isinstance(verify(out_small, sched, v_ir, env_small, Machine()), Ok)
    src_small = schedule.render(out_small.schedule)
    assert "Tile<Row, 64>" not in src_small
    assert "{tile}" not in src_small
    assert "Tile64" in src_small
    assert "(l, ot)" in src_small
    assert "(l, First, ot)" not in src_small
    assert "row_out" not in src_small

    env_full = Envelope((AxisRange("Row", range(1, 1025)),))
    out_full = solve(sched, v_ir, env_full, Machine(), Duration.parse("4s"))
    assert isinstance(out_full, Optimal | Bounded)
    assert isinstance(verify(out_full, sched, v_ir, env_full, Machine()), Ok)
    src_full = schedule.render(out_full.schedule)
    if "|else_scope" in src_full:
        then_src, else_src = src_full.split("|else_scope", 1)
        assert "Tile<Row, 64>" not in then_src
        assert "Tile<Row, 64>" in else_src


def test_layer_shift_emits_before_downstream_compute() -> None:
    """`Layer` `shift=1` weight prefetch emits after its consumer and before downstream compute."""
    el = Pair(left=Symbol(symbol="Tile64", size=64), right=Broadcast(size=64))
    hbm_in = HbmTensor(name="inp", scalar=Scalar.BF16, chip=ONE, element=el)
    l_pos, lt_pos = (Index(var="l"),), (Index(var="l"), Index(var="t"))
    ot_pos = (Index(var="l"), Index(var="t"), Index(var="ot"))
    r_in = Run(
        bind="x", op="Transfer", named="load_x", position=lt_pos, operands=(Operand(name="inp"),),
        output="x", axes=(("Row", IteratorKind.PARALLEL),), dma=Dma.TENSOR,
    )  # fmt: skip
    r_w1 = Run(
        bind="w1", op="Transfer", named="load_w1", position=l_pos, operands=(), output="w1",
        dma=Dma.TENSOR,
    )  # fmt: skip
    r_p1 = Run(
        bind="p1", op="Contract", named="mm1", position=ot_pos,
        operands=(Operand(name="x"), Operand(name="w1"), Operand(name="acc1")),
        output="p1", move_operands=("acc1",), axes=(("Row", IteratorKind.PARALLEL),), tu=Tu.MAIN,
    )  # fmt: skip
    e1 = Each(
        axis="OutTile", tile=None, count="out_tiles", var="ot",
        carry="acc1", bind="y1", init="Default::default()", result="p1", body=(r_p1,),
    )  # fmt: skip
    r_w2 = Run(
        bind="w2", op="Transfer", named="load_w2", position=l_pos, operands=(), output="w2",
        dma=Dma.TENSOR,
    )  # fmt: skip
    r_p2 = Run(
        bind="p2", op="Contract", named="mm2", position=ot_pos,
        operands=(Operand(name="y1"), Operand(name="w2"), Operand(name="acc2")),
        output="p2", move_operands=("acc2",), axes=(("Row", IteratorKind.PARALLEL),), tu=Tu.MAIN,
    )  # fmt: skip
    e2 = Each(
        axis="OutTile", tile=None, count="out_tiles", var="ot",
        carry="acc2", bind="y2", init="Default::default()", result="p2", body=(r_p2,),
    )  # fmt: skip
    r_tail = Run(
        bind="tail", op="ResidualAdd", named="add_tail", position=lt_pos,
        operands=(Operand(name="x"), Operand(name="y2")), output="tail",
        axes=(("Row", IteratorKind.PARALLEL),), tu=Tu.MAIN,
    )  # fmt: skip
    r_out = Run(
        bind="out", op="Transfer", named="store_y", position=lt_pos,
        operands=(Operand(name="tail"), Operand(name="inp")), output="out",
        move_operands=("inp",), axes=(("Row", IteratorKind.PARALLEL),), dma=Dma.TENSOR,
    )  # fmt: skip
    row_loop = Each(
        axis="Row", tile=64, count="rows", var="t", carry="inp", bind="row_out", init="inp",
        result="out", body=(r_in, r_w1, e1, r_w2, e2, r_tail, r_out),
    )  # fmt: skip
    layer_loop = Each(
        axis="Layer", tile=None, count="layers", var="l", carry="inp", bind="layer_out",
        init="inp", result="row_out", body=(row_loop,),
    )  # fmt: skip
    sched = ScheduleIr(
        family="unit::early_shift",
        chips=1,
        counts=(("Layer", "layers", 6), ("Row", "rows", 64), ("OutTile", "out_tiles", 4)),
        tensors=(
            hbm_in,
            dm_tensor("x", 4096),
            dm_tensor("w1", 8 * 1024 * 1024),
            dm_tensor("p1", 4096),
            dm_tensor("w2", 8 * 1024 * 1024),
            dm_tensor("p2", 4096),
            dm_tensor("tail", 4096),
            hbm_in.model_copy(update={"name": "out"}),
        ),
        body=(layer_loop,),
    )
    v_ir = VisaIr(
        "early_shift",
        1,
        work.Graph(
            (
                work.Hbm("load_x", 16 * 1024, 256, READ, work.Engine.TDMA),
                work.Hbm("load_w1", 32 * 1024 * 1024, 256, READ, work.Engine.TDMA),
                work.Dpe("mm1", 3 * 10**10, Scalar.F8E4M3, work.ComputeUnit.MAIN),
                work.Hbm("load_w2", 32 * 1024 * 1024, 256, READ, work.Engine.TDMA),
                work.Dpe("mm2", 8 * 10**10, Scalar.F8E4M3, work.ComputeUnit.MAIN),
                work.Ve("add_tail", 10**6, 1, work.ComputeUnit.MAIN),
                work.Hbm("store_y", 16 * 1024, 256, work.HbmDirection.WRITE, work.Engine.TDMA),
            ),
            (),
        ),
    )
    env = Envelope((AxisRange("Row", range(1, 65)),))
    out = solve(sched, v_ir, env, Machine(), Duration.parse("5s"))
    assert isinstance(out, Optimal | Bounded)
    assert isinstance(verify(out, sched, v_ir, env, Machine()), Ok)
    src = schedule.render(out.schedule)
    assert "let w1_next =" in src
    assert src.index("let y1 =") < src.index("let w1_next =")
    assert src.index("let w1_next =") < src.index("let y2 =")
    assert src.index("let w1_next =") < src.index("let tail =")


def test_fission_handles_nested_each_inside_tiled_loop() -> None:
    """`find_cuts` and `apply_fission` split a tiled loop containing nested `Each` steps."""
    el = Pair(left=Symbol(symbol="RowCap", size=1024), right=Broadcast(size=64))
    hbm_in = HbmTensor(name="inp", scalar=Scalar.BF16, chip=ONE, element=el)
    l_pos, lt_pos = (Index(var="l"),), (Index(var="l"), Index(var="t"))
    ot_pos = (Index(var="l"), Index(var="t"), Index(var="ot"))
    r_in = Run(
        bind="x", op="Transfer", named="load_x", position=lt_pos, operands=(Operand(name="inp"),),
        output="x", axes=(("Row", IteratorKind.PARALLEL),), dma=Dma.TENSOR,
    )  # fmt: skip
    r_w1 = Run(
        bind="w1", op="Transfer", named="load_w1", position=l_pos, operands=(), output="w1",
        dma=Dma.TENSOR,
    )  # fmt: skip
    r_p1 = Run(
        bind="p1", op="Contract", named="mm1", position=ot_pos,
        operands=(Operand(name="x"), Operand(name="w1"), Operand(name="acc1")),
        output="p1", move_operands=("acc1",), axes=(("Row", IteratorKind.PARALLEL),), tu=Tu.MAIN,
    )  # fmt: skip
    e1 = Each(
        axis="OutTile", tile=None, count="out_tiles", var="ot",
        carry="acc1", bind="y1", init="Default::default()", result="p1", body=(r_p1,),
    )  # fmt: skip
    r_mid = Run(
        bind="mid", op="ResidualAdd", named="add_mid", position=lt_pos,
        operands=(Operand(name="x"), Operand(name="y1")), output="mid",
        axes=(("Row", IteratorKind.PARALLEL),), tu=Tu.MAIN,
    )  # fmt: skip
    r_w2 = Run(
        bind="w2", op="Transfer", named="load_w2", position=l_pos, operands=(), output="w2",
        dma=Dma.TENSOR,
    )  # fmt: skip
    r_p2 = Run(
        bind="p2", op="Contract", named="mm2", position=ot_pos,
        operands=(Operand(name="mid"), Operand(name="w2"), Operand(name="acc2")),
        output="p2", move_operands=("acc2",), axes=(("Row", IteratorKind.PARALLEL),), tu=Tu.MAIN,
    )  # fmt: skip
    e2 = Each(
        axis="OutTile", tile=None, count="out_tiles", var="ot",
        carry="acc2", bind="y2", init="Default::default()", result="p2", body=(r_p2,),
    )  # fmt: skip
    r_out = Run(
        bind="out", op="Transfer", named="store_y", position=lt_pos,
        operands=(Operand(name="y2"), Operand(name="inp")), output="out",
        move_operands=("inp",), axes=(("Row", IteratorKind.PARALLEL),), dma=Dma.TENSOR,
    )  # fmt: skip
    row_loop = Each(
        axis="Row", tile=64, count="rows", var="t", carry="inp", bind="row_out", init="inp",
        result="out", body=(r_in, r_w1, e1, r_mid, r_w2, e2, r_out),
    )  # fmt: skip
    layer_loop = Each(
        axis="Layer", tile=None, count="layers", var="l", carry="inp", bind="layer_out",
        init="inp", result="row_out", body=(row_loop,),
    )  # fmt: skip
    sched = ScheduleIr(
        family="unit::nested_fission",
        chips=1,
        counts=(("Layer", "layers", 4), ("Row", "rows", 1024), ("OutTile", "out_tiles", 4)),
        tensors=(
            hbm_in,
            dm_tensor("x", 4096),
            dm_tensor("w1", 80 * 1024 * 1024),
            dm_tensor("p1", 4096),
            dm_tensor("y1", 4096),
            dm_tensor("mid", 4096),
            dm_tensor("w2", 80 * 1024 * 1024),
            dm_tensor("p2", 4096),
            dm_tensor("y2", 4096),
            hbm_in.model_copy(update={"name": "out"}),
        ),
        body=(layer_loop,),
    )
    v_ir = VisaIr(
        "nested_fission",
        1,
        work.Graph(
            (
                work.Hbm("load_x", 16 * 1024, 256, READ, work.Engine.TDMA),
                work.Hbm("load_w1", 160 * 1024 * 1024, 256, READ, work.Engine.TDMA),
                work.Dpe("mm1", 2 * 10**10, Scalar.F8E4M3, work.ComputeUnit.MAIN),
                work.Ve("add_mid", 10**6, 1, work.ComputeUnit.MAIN),
                work.Hbm("load_w2", 160 * 1024 * 1024, 256, READ, work.Engine.TDMA),
                work.Dpe("mm2", 2 * 10**10, Scalar.F8E4M3, work.ComputeUnit.MAIN),
                work.Hbm("store_y", 16 * 1024, 256, work.HbmDirection.WRITE, work.Engine.TDMA),
            ),
            (),
        ),
    )
    env = Envelope((AxisRange("Row", range(256, 257)),))
    cuts = fission.find_cuts(sched, v_ir, env, Machine())
    assert cuts == ("mid",)
    f_sched = fission.apply_fission(sched, cuts)
    assert f_sched is not None
    prog = build(f_sched, v_ir, env, Machine(), BuildOptions(floor_schedule=sched))
    assert any(op.named == "mm2" for op in prog.parameters.operations)
    out = solve(sched, v_ir, env, Machine(), Duration.parse("5s"))
    assert isinstance(out, Optimal | Bounded)
    assert out.certificate.regimes[0].fission == ("mid",)
    assert isinstance(verify(out, sched, v_ir, env, Machine()), Ok)
    src = schedule.render(out.schedule)
    assert src.count("Tile<Row, 64>") == 2
    assert "mid_p2" in src and "mid_hbm" in src


def test_single_group_crossover_branch() -> None:
    """Hardware row-group width splits `Row=1..64` at `8` and `Row=1..256` into 3 regimes."""
    m = Machine()
    narrow = m.chip.cluster.pe.tu.te.narrow_rows
    el = Pair(left=Symbol(symbol="RowCap", size=256), right=Broadcast(size=64))
    hbm_in = HbmTensor(name="inp", scalar=Scalar.BF16, chip=ONE, element=el)
    l_pos, lt_pos = (Index(var="l"),), (Index(var="l"), Index(var="t"))
    r_in = Run(
        bind="x", op="Transfer", named="load_x", position=lt_pos, operands=(Operand(name="inp"),),
        output="x", axes=(("Row", IteratorKind.PARALLEL),), dma=Dma.TENSOR,
    )  # fmt: skip
    r_w = Run(
        bind="w", op="Transfer", named="load_w", position=l_pos, operands=(), output="w",
        dma=Dma.TENSOR,
    )  # fmt: skip
    r_mm = Run(
        bind="y", op="Contract", named="mm", position=lt_pos,
        operands=(Operand(name="x"), Operand(name="w")), output="y",
        axes=(("Row", IteratorKind.PARALLEL),), tu=Tu.MAIN,
    )  # fmt: skip
    r_out = Run(
        bind="out", op="Transfer", named="store_y", position=lt_pos,
        operands=(Operand(name="y"), Operand(name="inp")), output="out",
        move_operands=("inp",), axes=(("Row", IteratorKind.PARALLEL),), dma=Dma.TENSOR,
    )  # fmt: skip
    row_loop = Each(
        axis="Row", tile=64, count="rows", var="t", carry="inp", bind="row_out", init="inp",
        result="out", body=(r_in, r_w, r_mm, r_out),
    )  # fmt: skip
    layer_loop = Each(
        axis="Layer", tile=None, count="layers", var="l", carry="inp", bind="layer_out",
        init="inp", result="row_out", body=(row_loop,),
    )  # fmt: skip
    sched = ScheduleIr(
        family="unit::group_crossover",
        chips=1,
        counts=(("Layer", "layers", 4), ("Row", "rows", 256)),
        tensors=(
            hbm_in,
            dm_tensor("x", 4096),
            dm_tensor("w", 4 * 1024 * 1024),
            dm_tensor("y", 4096),
            hbm_in.model_copy(update={"name": "out"}),
        ),
        body=(layer_loop,),
    )
    v_ir = VisaIr(
        "group_crossover",
        1,
        work.Graph(
            (
                work.Hbm("load_x", 64 * 1024, 256, READ, work.Engine.TDMA),
                work.Hbm("load_w", 8 * 1024 * 1024, 256, READ, work.Engine.TDMA),
                work.Dpe("mm", 8 * 10**10, Scalar.F8E4M3, work.ComputeUnit.MAIN),
                work.Hbm("store_y", 64 * 1024, 256, work.HbmDirection.WRITE, work.Engine.TDMA),
            ),
            (),
        ),
    )

    env64 = Envelope((AxisRange("Row", range(1, 65)),))
    out64 = solve(sched, v_ir, env64, m, Duration.parse("5s"))
    assert isinstance(out64, Optimal | Bounded)
    assert isinstance(verify(out64, sched, v_ir, env64, m), Ok)
    spans64 = [reg.envelope.axes[0].span for reg in out64.certificate.regimes]
    assert spans64 == [range(1, narrow + 1), range(narrow + 1, 65)]
    src64 = schedule.render(out64.schedule)
    assert f'low_label: "Row<={narrow}", high_label: "Row>{narrow}"' in src64
    assert "Tile<Row, 64>" not in src64

    env256 = Envelope((AxisRange("Row", range(1, 257)),))
    out256 = solve(sched, v_ir, env256, m, Duration.parse("6s"))
    assert isinstance(out256, Optimal | Bounded)
    assert isinstance(verify(out256, sched, v_ir, env256, m), Ok)
    spans256 = [reg.envelope.axes[0].span for reg in out256.certificate.regimes]
    assert spans256 == [range(1, narrow + 1), range(narrow + 1, 65), range(65, 257)]
    src256 = schedule.render(out256.schedule)
    assert f'low_label: "Row<={narrow}", high_label: "Row>{narrow}"' in src256
    assert 'low_label: "Row<=64", high_label: "Row>64"' in src256
    assert src256.count("Tile<Row, 64>") == 1


def test_order_bundles_interleaves_dma_per_each() -> None:
    """`order_bundles` interleaves independent DMAs 1-per-`Each` instead of stacking them."""
    pos = (Index(var="l"),)
    ot_pos = (Index(var="l"), Index(var="ot"))
    ch = Choice(
        ChoiceId(0), work.ComputeUnit.MAIN, MemoryContention.UNCONTENDED, work.MemorySpace.DM
    )
    w_a = Run(
        bind="w_a", op="Load", named="lw_a", position=pos, operands=(), output="w_a", dma=Dma.TENSOR
    )
    w_b = Run(
        bind="w_b", op="Load", named="lw_b", position=pos, operands=(), output="w_b", dma=Dma.TENSOR
    )
    w_c = Run(
        bind="w_c", op="Load", named="lw_c", position=pos, operands=(), output="w_c", dma=Dma.TENSOR
    )

    def make_each(idx: int, dep: str | None) -> Each:
        acc = Operand(name=f"acc_{idx}")
        ops = (Operand(name=dep), acc) if dep else (acc,)
        body_r = Run(
            bind=f"p_{idx}",
            op="Contract",
            named=f"mm_{idx}",
            position=ot_pos,
            operands=ops,
            output=f"p_{idx}",
            move_operands=(f"acc_{idx}",),
            tu=Tu.MAIN,
        )
        return Each(
            axis="OutTile",
            tile=2,
            count="ots",
            var="ot",
            carry=f"acc_{idx}",
            bind=f"e_{idx}",
            init="Carry::zero()",
            result=f"p_{idx}",
            body=(body_r,),
        )

    e1, e2, e3 = make_each(1, None), make_each(2, "w_a"), make_each(3, "w_b")
    plans = {
        ("lw_a", "w_a"): RunPlan(ch, shift=0, start=10, dual_unit=False, end=50),
        ("lw_b", "w_b"): RunPlan(ch, shift=0, start=50, dual_unit=False, end=90),
        ("lw_c", "w_c"): RunPlan(ch, shift=1, start=90, dual_unit=False, end=105),
        ("mm_1", "p_1"): RunPlan(ch, shift=0, start=10, dual_unit=True, end=100),
        ("mm_2", "p_2"): RunPlan(ch, shift=0, start=100, dual_unit=True, end=190),
        ("mm_3", "p_3"): RunPlan(ch, shift=0, start=190, dual_unit=True, end=270),
    }
    ordered = order_bundles(((w_a,), (w_b,), (w_c,), (e1,), (e2,), (e3,)), plans)
    binds = [st.bind for st in ordered if isinstance(st, Run | Each)]
    assert binds == ["w_a", "e_1", "w_b", "e_2", "w_c", "e_3"]

    e1_dep, e2_dep, e3_dep = make_each(1, "w_a"), make_each(2, "w_b"), make_each(3, "w_c")
    dep_ordered = order_bundles(((w_a,), (w_b,), (w_c,), (e1_dep,), (e2_dep,), (e3_dep,)), plans)
    dep_binds = [st.bind for st in dep_ordered if isinstance(st, Run | Each)]
    assert dep_binds == ["w_a", "w_b", "e_1", "w_c", "e_2", "e_3"]

    tail_plans = {
        ("lw_a", "w_a"): RunPlan(ch, shift=0, start=10, dual_unit=False, end=40),
        ("lw_c", "w_c"): RunPlan(ch, shift=1, start=40, dual_unit=False, end=70),
        ("mm_1", "p_1"): RunPlan(ch, shift=0, start=10, dual_unit=True, end=100),
    }
    ordered_tail = order_bundles(((w_a,), (w_c,), (e1,)), tail_plans)
    tail_binds = [st.bind for st in ordered_tail if isinstance(st, Run | Each)]
    assert tail_binds[-1] == "e_1"


def test_order_bundles_never_pulls_dma_past_solved_start() -> None:
    """`order_bundles` never pulls a ready DMA ahead of an `Each` when `d.start > e.end`."""
    pos = (Index(var="l"),)
    ot_pos = (Index(var="l"), Index(var="ot"))
    ch = Choice(
        ChoiceId(0), work.ComputeUnit.MAIN, MemoryContention.UNCONTENDED, work.MemorySpace.DM
    )
    w_next = Run(
        bind="w_next",
        op="Load",
        named="lw_next",
        position=pos,
        operands=(),
        output="w_next",
        dma=Dma.TENSOR,
    )
    w_late = Run(
        bind="w_late",
        op="Load",
        named="lw_late",
        position=pos,
        operands=(),
        output="w_late",
        dma=Dma.TENSOR,
    )
    e1 = Each(
        axis="OutTile",
        tile=2,
        count="ots",
        var="ot",
        carry="acc_1",
        bind="e_1",
        init="Carry::zero()",
        result="p_1",
        body=(
            Run(
                bind="p_1",
                op="Contract",
                named="mm_1",
                position=ot_pos,
                operands=(Operand(name="acc_1"),),
                output="p_1",
                move_operands=("acc_1",),
                tu=Tu.MAIN,
            ),
        ),
    )
    mid = Run(
        bind="mid",
        op="Attention",
        named="mid_peak",
        position=pos,
        operands=(Operand(name="e_1"),),
        output="mid",
        tu=Tu.MAIN,
    )
    e2 = Each(
        axis="OutTile",
        tile=2,
        count="ots",
        var="ot",
        carry="acc_2",
        bind="e_2",
        init="Carry::zero()",
        result="p_2",
        body=(
            Run(
                bind="p_2",
                op="Contract",
                named="mm_2",
                position=ot_pos,
                operands=(Operand(name="mid"), Operand(name="w_late"), Operand(name="acc_2")),
                output="p_2",
                move_operands=("acc_2",),
                tu=Tu.MAIN,
            ),
        ),
    )
    plans = {
        ("mm_1", "p_1"): RunPlan(ch, shift=0, start=10, dual_unit=True, end=100),
        ("mid_peak", "mid"): RunPlan(ch, shift=0, start=110, dual_unit=False, end=500),
        ("lw_late", "w_late"): RunPlan(ch, shift=0, start=510, dual_unit=False, end=540),
        ("lw_next", "w"): RunPlan(ch, shift=1, start=520, dual_unit=False, end=550),
        ("mm_2", "p_2"): RunPlan(ch, shift=0, start=510, dual_unit=True, end=600),
    }
    ordered = order_bundles(((e1,), (mid,), (w_late,), (w_next,), (e2,)), plans)
    binds = [st.bind for st in ordered if isinstance(st, Run | Each)]
    assert binds.index("e_1") < binds.index("mid") < binds.index("w_late") < binds.index("e_2")
    assert binds.index("mid") < binds.index("w_next") < binds.index("e_2")

    ordered_unshifted = order_bundles(((e1,), (mid,), (w_late,), (e2,)), plans)
    u_binds = [st.bind for st in ordered_unshifted if isinstance(st, Run | Each)]
    assert u_binds == ["e_1", "mid", "w_late", "e_2"]


def test_order_bundles_spaces_consecutive_dmas_around_ready_run() -> None:
    """`order_bundles` interleaves ready non-DMA `Run`s between consecutive DMAs without tails."""
    pos = (Index(var="l"),)
    ot_pos = (Index(var="l"), Index(var="ot"))
    ch = Choice(
        ChoiceId(0), work.ComputeUnit.MAIN, MemoryContention.UNCONTENDED, work.MemorySpace.DM
    )
    w_5 = Run(
        bind="w_5", op="Load", named="lw_5", position=pos, operands=(), output="w_5", dma=Dma.TENSOR
    )
    w_6 = Run(
        bind="w_6", op="Load", named="lw_6", position=pos, operands=(), output="w_6", dma=Dma.TENSOR
    )
    swap = Run(
        bind="swap", op="Swap", named="sw_4", position=pos, operands=(), output="swap", tu=Tu.MAIN
    )

    def make_each(idx: int, dep: str | None) -> Each:
        acc = Operand(name=f"acc_{idx}")
        ops = (Operand(name=dep), acc) if dep else (acc,)
        body_r = Run(
            bind=f"p_{idx}",
            op="Contract",
            named=f"mm_{idx}",
            position=ot_pos,
            operands=ops,
            output=f"p_{idx}",
            move_operands=(f"acc_{idx}",),
            tu=Tu.MAIN,
        )
        return Each(
            axis="OutTile",
            tile=2,
            count="ots",
            var="ot",
            carry=f"acc_{idx}",
            bind=f"e_{idx}",
            init="Carry::zero()",
            result=f"p_{idx}",
            body=(body_r,),
        )

    e_5, e_6 = make_each(5, "w_5"), make_each(6, "w_6")
    plans = {
        ("lw_5", "w_5"): RunPlan(ch, shift=0, start=10, dual_unit=False, end=50),
        ("lw_6", "w_6"): RunPlan(ch, shift=0, start=50, dual_unit=False, end=90),
        ("sw_4", "swap"): RunPlan(ch, shift=0, start=120, dual_unit=False, end=125),
        ("mm_5", "p_5"): RunPlan(ch, shift=0, start=100, dual_unit=True, end=190),
        ("mm_6", "p_6"): RunPlan(ch, shift=0, start=200, dual_unit=True, end=290),
    }
    ordered = order_bundles(((w_5,), (w_6,), (swap,), (e_5,), (e_6,)), plans)
    binds = [st.bind for st in ordered if isinstance(st, Run | Each)]
    assert binds == ["w_5", "swap", "w_6", "e_5", "e_6"]

    dmas = tuple(
        Run(
            bind=f"d_{k}",
            op="Load",
            named=f"ld_{k}",
            position=pos,
            operands=(),
            output=f"d_{k}",
            dma=Dma.TENSOR,
        )
        for k in range(1, 6)
    )
    eaches = tuple(make_each(k, None) for k in range(1, 4))
    spread_plans = {
        **{
            (f"ld_{k}", f"d_{k}"): RunPlan(
                ch, shift=0, start=10 * k, dual_unit=False, end=10 * k + 5
            )
            for k in range(1, 6)
        },
        **{
            (f"mm_{k}", f"p_{k}"): RunPlan(
                ch, shift=0, start=100 * k - 90, dual_unit=True, end=100 * k
            )
            for k in range(1, 4)
        },
    }
    spread = order_bundles((*((d,) for d in dmas), *((e,) for e in eaches)), spread_plans)
    s_binds = [st.bind for st in spread if isinstance(st, Run | Each)]
    assert s_binds[-1] == "e_3"
    max_run = 0
    cur_run = 0
    for nm in s_binds:
        cur_run = cur_run + 1 if nm is not None and nm.startswith("d_") else 0
        max_run = max(max_run, cur_run)
    assert max_run <= 2


def test_cli_sram_reserve_tightens_dm_without_altering_floor(
    fixtures_dir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """`--sram-reserve 0.125` enforces `224 MiB` DM while keeping physics `cost.floor` fixed."""
    dm_240m = 240 * 1024 * 1024
    dm_200m = 200 * 1024 * 1024

    def make_case(nbytes: int) -> tuple[ScheduleIr, VisaIr]:
        run = Run(
            bind="x",
            op="Work",
            named="w0",
            position=(At(step=0),),
            operands=(),
            output="x",
            dma=Dma.TENSOR,
        )
        sched = ScheduleIr(
            family="unit::reserve",
            chips=1,
            counts=(),
            tensors=(dm_tensor("x", nbytes // 2),),
            body=(run,),
        )
        v_ir = VisaIr(
            "reserve",
            1,
            work.Graph(
                (work.Hbm("w0", nbytes, 256, READ, work.Engine.TDMA),),
                (),
                (work.Allocation("w0", work.MemorySpace.DM, nbytes, nbytes),),
            ),
        )
        return sched, v_ir

    sched_240, visa_240 = make_case(dm_240m)
    ok_0 = cli.solve(sched_240, visa=visa_240, budget=Duration.parse("2s"), sram_reserve=0.0)
    assert isinstance(ok_0, Ok)
    err_125 = cli.solve(sched_240, visa=visa_240, budget=Duration.parse("2s"), sram_reserve=0.125)
    assert isinstance(err_125, Err) and err_125.error.code == cli.ExitCode.INFEASIBLE

    scope_125 = cli.inputs.RunScope(sram_reserve=0.125)
    an_infeas = cli.analyze(sched_240, visa=visa_240, budget=Duration.parse("2s"), scope=scope_125)
    assert isinstance(an_infeas, Err) and an_infeas.error.code == cli.ExitCode.INFEASIBLE
    an_relax = cli.analyze(
        sched_240, visa=visa_240, budget=Duration.parse("2s"), dm_scale=2.0, scope=scope_125
    )
    assert isinstance(an_relax, Ok) and isinstance(an_relax.value, cli.AnalysisOutcome)
    cf = an_relax.value.counterfactual
    assert cf is not None and cf.baseline.upper is None and cf.relaxed.upper is not None

    sched_200, visa_200 = make_case(dm_200m)
    an_0 = cli.analyze(sched_200, visa=visa_200, budget=Duration.parse("2s"))
    an_res = cli.analyze(sched_200, visa=visa_200, budget=Duration.parse("2s"), scope=scope_125)
    assert isinstance(an_0, Ok) and isinstance(an_0.value, cli.AnalysisOutcome)
    assert isinstance(an_res, Ok) and isinstance(an_res.value, cli.AnalysisOutcome)
    assert an_0.value.hierarchy is not None and an_res.value.hierarchy is not None
    assert an_0.value.hierarchy.stages[0].lower == an_res.value.hierarchy.stages[0].lower

    for bad in (-0.1, 1.0, 1.5, float("nan")):
        bad_s = cli.solve(sched_200, visa=visa_200, budget=Duration.parse("1s"), sram_reserve=bad)
        assert isinstance(bad_s, Err) and bad_s.error.code == cli.ExitCode.INPUT_ERROR
        bad_a = cli.analyze(
            sched_200,
            visa=visa_200,
            budget=Duration.parse("1s"),
            scope=cli.inputs.RunScope(sram_reserve=bad),
        )
        assert isinstance(bad_a, Err) and bad_a.error.code == cli.ExitCode.INPUT_ERROR

    sched_f, visa_f = fixtures_dir / "schedule.json", fixtures_dir / "visa.json"
    rc_s = cli.main(
        [
            "scheduler",
            "solve",
            str(sched_f),
            "--visa",
            str(visa_f),
            "--budget",
            "2s",
            "--sram-reserve",
            "0.125",
        ]
    )
    assert rc_s == cli.ExitCode.OK
    assert "pub fn forward<S: Sequencer>" in capsys.readouterr().out
    rc_a = cli.main(
        [
            "scheduler",
            "analyze",
            str(sched_f),
            "--visa",
            str(visa_f),
            "--budget",
            "2s",
            "--sram-reserve",
            "0.125",
        ]
    )
    assert rc_a == cli.ExitCode.OK
    assert "hierarchy" in json.loads(capsys.readouterr().out)


def test_shift_carry_dm_wrap_enforces_peak_with_origin_dm() -> None:
    """`shift=1` DM carries wrap across `origin_peak_dm` even without explicit `DmTensor` decls."""
    l_pos = (Index(var="l"),)
    ot0 = (Index(var="l"), Index(var="ot"))
    ot1 = (Index(var="l"), Index(var="ot1"))
    r_w0 = Run(
        bind="w_a",
        op="LoadA",
        named="w_a",
        position=l_pos,
        operands=(),
        output="w_a",
        dma=Dma.TENSOR,
    )
    r_p0 = Run(
        bind="p0",
        op="PartA",
        named="p0",
        position=ot0,
        operands=(Operand(name="x"), Operand(name="w_a"), Operand(name="acc0")),
        output="p0",
        tu=Tu.MAIN,
    )
    e0 = Each(
        axis="OutTile",
        tile=None,
        count="out_tiles",
        var="ot",
        carry="acc0",
        bind="q0",
        init="Carry::zero()",
        result="p0",
        body=(r_p0,),
    )
    r_m0 = Run(
        bind="m0",
        op="MidA",
        named="m0",
        position=l_pos,
        operands=(Operand(name="q0"),),
        output="m0",
        tu=Tu.MAIN,
    )
    r_w1 = Run(
        bind="w_b",
        op="LoadB",
        named="w_b",
        position=l_pos,
        operands=(),
        output="w_b",
        dma=Dma.TENSOR,
    )
    r_p1 = Run(
        bind="p1",
        op="PartB",
        named="p1",
        position=ot1,
        operands=(Operand(name="m0"), Operand(name="w_b"), Operand(name="acc1")),
        output="p1",
        tu=Tu.MAIN,
    )
    e1 = Each(
        axis="OutTile",
        tile=None,
        count="out_tiles",
        var="ot1",
        carry="acc1",
        bind="q1",
        init="Carry::zero()",
        result="p1",
        body=(r_p1,),
    )
    r_attn = Run(
        bind="attn",
        op="HeavyAttn",
        named="attn",
        position=l_pos,
        operands=(Operand(name="q1"),),
        output="attn",
        tu=Tu.MAIN,
    )
    r_m1 = Run(
        bind="m1",
        op="Tail",
        named="m1",
        position=l_pos,
        operands=(Operand(name="attn"),),
        output="m1",
        tu=Tu.MAIN,
    )
    layer = Each(
        axis="Layer",
        tile=None,
        count="layers",
        var="l",
        carry="x",
        bind="layer_out",
        init="x",
        result="m1",
        body=(r_w0, e0, r_m0, r_w1, e1, r_attn, r_m1),
    )
    hbm_in = HbmTensor(
        name="x",
        scalar=Scalar.BF16,
        chip=Broadcast(size=4),
        element=Pair(left=Symbol(symbol="Row"), right=Broadcast(size=64)),
    )
    sched = ScheduleIr(
        family="unit::carry_dm_wrap",
        chips=4,
        counts=(("Layer", "layers", 4), ("OutTile", "out_tiles", 4)),
        tensors=(hbm_in,),
        body=(layer,),
    )
    items = (
        work.Hbm("w_a", 128_000_000, 256, READ, work.Engine.TDMA),
        work.Dpe("p0", 4 * 10**10, Scalar.F8E4M3, work.ComputeUnit.MAIN),
        work.Dpe("m0", 8 * 10**10, Scalar.F8E4M3, work.ComputeUnit.MAIN),
        work.Hbm("w_b", 128_000_000, 256, READ, work.Engine.TDMA),
        work.Dpe("p1", 4 * 10**10, Scalar.F8E4M3, work.ComputeUnit.MAIN),
        work.Dpe("attn", 20 * 10**10, Scalar.F8E4M3, work.ComputeUnit.MAIN),
        work.Dpe("m1", 8 * 10**10, Scalar.F8E4M3, work.ComputeUnit.MAIN),
    )
    w_dm = 33_554_432
    v_ir = VisaIr(
        "carry_dm",
        4,
        work.Graph(items, ()),
        origin_peak_dm={"attn": 215_000_000, "w_a": w_dm, "w_b": w_dm},
        origin_output_dm={"w_a": w_dm, "w_b": w_dm},
    )
    m = Machine(chips=4)
    out = solve(sched, v_ir, Envelope(()), m, Duration.parse("3s"))
    assert isinstance(out, Optimal | Bounded)
    assert isinstance(verify(out, sched, v_ir, Envelope(()), m), Ok)

    reg = out.certificate.regimes[0]
    prog = build(sched, v_ir, reg.envelope, m)
    by_name = {op.named: i for i, op in enumerate(prog.parameters.operations)}
    i0, i1, i_att = by_name["w_a"], by_name["w_b"], by_name["attn"]
    st = reg.assignment.shapes[0]
    for w_idx in (i0, i1):
        ch = prog.parameters.choices[w_idx][int(reg.assignment.operations[w_idx].choice)]
        assert ch.memory is work.MemorySpace.DM and ch.costs[0].out_dm == w_dm

    dm_cap = next(
        e for e in prog.laws if isinstance(e, law.Capacity) and e.resource == law.ResourceId.DM
    )
    assert any(d.owner == i0 and d.wrap and d.amount == w_dm for d in dm_cap.demands)
    assert any(d.owner == i1 and d.wrap and d.amount == w_dm for d in dm_cap.demands)

    bad_ops = tuple(
        replace(dec, shift=1 if dec.operation in (i0, i1) else 0)
        for dec in reg.assignment.operations
    )
    durs = [
        st.ends[k].to_ticks() - st.starts[k].to_ticks()
        for k in range(len(prog.parameters.operations))
    ]
    starts_t, ends_t = [0] * len(durs), [0] * len(durs)
    starts_t[i0], ends_t[i0] = 0, durs[i0]
    starts_t[i1], ends_t[i1] = durs[i0], durs[i0] + durs[i1]
    cursor = ends_t[i1]
    for nm in ("p0", "m0", "p1", "attn", "m1"):
        idx = by_name[nm]
        starts_t[idx], ends_t[idx] = cursor, cursor + durs[idx]
        cursor += durs[idx]
    assert ends_t[i1] <= starts_t[i_att]
    outer_sh = [
        0 if prog.parameters.operations[i].inner_shift else bad_ops[i].shift
        for i in range(len(bad_ops))
    ]
    pro, epi = modulo_bounds(cursor, starts_t, ends_t, outer_sh)
    bad_st = replace(
        st,
        period=Duration.from_ticks(cursor),
        starts=tuple(Duration.from_ticks(v) for v in starts_t),
        ends=tuple(Duration.from_ticks(v) for v in ends_t),
        prologue=Duration.from_ticks(pro),
        epilogue=Duration.from_ticks(epi),
    )
    bad_assign = replace(reg.assignment, operations=bad_ops, shapes=(bad_st,))
    viol = check_assignment(prog, bad_assign)
    assert viol is not None and viol.site == "cap_dm_s0"
    bad_out = replace(
        out, certificate=replace(out.certificate, regimes=(replace(reg, assignment=bad_assign),))
    )
    assert isinstance(verify(bad_out, sched, v_ir, Envelope(()), m), Err)


def test_order_bundles_spaces_tensor_dmas_around_non_each_runs_and_post_each() -> None:
    """`order_bundles` spaces tensor DMAs around ready runs and keeps post-`Each` DMAs after it."""
    ch = Choice(
        ChoiceId(0),
        work.ComputeUnit.MAIN,
        MemoryContention.UNCONTENDED,
        work.MemorySpace.DM,
        1,
        False,
        1,
        (ShapeCost(Interval.ZERO),),
    )
    pos = (Index(var="l"),)
    inter = Run(
        bind="inter",
        op="Inter",
        named="inter",
        position=pos,
        operands=(),
        output="inter",
        dma=Dma.PCIE,
    )
    w0_next = Run(
        bind="w0_next",
        op="Load0",
        named="w0",
        position=(Index(var="l", shift=1),),
        operands=(),
        output="w0_next",
        dma=Dma.TENSOR,
    )
    w1_dep = Run(
        bind="w1",
        op="Load1",
        named="w1",
        position=pos,
        operands=(Operand(name="inter"),),
        output="w1",
        dma=Dma.TENSOR,
    )
    pre = Run(
        bind="pre",
        op="Pre",
        named="pre",
        position=pos,
        operands=(Operand(name="inter"),),
        output="pre",
        tu=Tu.MAIN,
    )
    plans_dep = {
        ("inter", "inter"): RunPlan(ch, shift=0, start=10, dual_unit=False, end=100),
        ("w0", "w0"): RunPlan(ch, shift=1, start=100, dual_unit=False, end=120),
        ("w1", "w1"): RunPlan(ch, shift=0, start=100, dual_unit=False, end=120),
        ("pre", "pre"): RunPlan(ch, shift=0, start=100, dual_unit=False, end=150),
    }
    ordered_dep = order_bundles(((inter,), (w0_next,), (w1_dep,), (pre,)), plans_dep)
    assert [st.bind for st in ordered_dep if isinstance(st, Run)] == [
        "inter",
        "w0_next",
        "pre",
        "w1",
    ]

    w1_indep = w1_dep.model_copy(update={"operands": ()})
    plans_pcie = {
        ("w0", "w0"): RunPlan(ch, shift=1, start=10, dual_unit=False, end=30),
        ("w1", "w1"): RunPlan(ch, shift=0, start=15, dual_unit=False, end=35),
        ("inter", "inter"): RunPlan(ch, shift=0, start=20, dual_unit=False, end=100),
        ("pre", "pre"): RunPlan(ch, shift=0, start=100, dual_unit=False, end=150),
    }
    ordered_pcie = order_bundles(((w0_next,), (w1_indep,), (inter,), (pre,)), plans_pcie)
    assert [st.bind for st in ordered_pcie if isinstance(st, Run)] == [
        "w0_next",
        "inter",
        "w1",
        "pre",
    ]

    att = Run(
        bind="att",
        op="Attn",
        named="att",
        position=(Index(var="l"), Index(var="h")),
        operands=(),
        output="att",
        tu=Tu.MAIN,
    )
    e_att = Each(
        axis="Head",
        tile=None,
        count="heads",
        var="h",
        carry="acc",
        bind="att_out",
        init="Carry::zero()",
        result="att",
        body=(att,),
    )
    plans_post = {
        ("att", "att"): RunPlan(ch, shift=0, start=0, dual_unit=False, end=100),
        ("w0", "w0"): RunPlan(ch, shift=1, start=100, dual_unit=False, end=120),
    }
    ordered_post = order_bundles(((e_att,), (w0_next,)), plans_post)
    assert [st.bind for st in ordered_post if isinstance(st, Run | Each)] == ["att_out", "w0_next"]


def test_order_bundles_pairs_async_dma_with_ready_each_before_swap() -> None:
    """`order_bundles` pairs an async DMA with a ready independent `Each` ahead of a `Run`."""
    pos = (Index(var="l"),)
    ot_pos = (Index(var="l"), Index(var="ot"))
    ch = Choice(
        ChoiceId(0), work.ComputeUnit.MAIN, MemoryContention.UNCONTENDED, work.MemorySpace.DM
    )
    w_6 = Run(
        bind="w_6", op="Load", named="lw_6", position=pos, operands=(), output="w_6", dma=Dma.TENSOR
    )
    w_next = Run(
        bind="w_next",
        op="Load",
        named="lw_next",
        position=(Index(var="l", shift=1),),
        operands=(),
        output="w_next",
        dma=Dma.TENSOR,
    )
    swap = Run(
        bind="gate_swap",
        op="Swap",
        named="sw_gate",
        position=pos,
        operands=(),
        output="gate_swap",
        tu=Tu.MAIN,
    )

    def make_each(idx: int, deps: tuple[str, ...]) -> Each:
        acc = Operand(name=f"acc_{idx}")
        ops = (*(Operand(name=d) for d in deps), acc)
        body_r = Run(
            bind=f"p_{idx}",
            op="Contract",
            named=f"mm_{idx}",
            position=ot_pos,
            operands=ops,
            output=f"p_{idx}",
            move_operands=(f"acc_{idx}",),
            tu=Tu.MAIN,
        )
        return Each(
            axis="OutTile",
            tile=2,
            count="ots",
            var="ot",
            carry=f"acc_{idx}",
            bind=f"e_{idx}",
            init="Carry::zero()",
            result=f"p_{idx}",
            body=(body_r,),
        )

    e_up = make_each(5, ())
    e_down = make_each(6, ("gate_swap", "w_6"))
    plans = {
        ("lw_next", "w"): RunPlan(ch, shift=1, start=48, dual_unit=False, end=63),
        ("lw_6", "w_6"): RunPlan(ch, shift=0, start=1168, dual_unit=False, end=1208),
        ("sw_gate", "gate_swap"): RunPlan(ch, shift=0, start=1297, dual_unit=False, end=1301),
        ("mm_5", "p_5"): RunPlan(ch, shift=0, start=1301, dual_unit=True, end=1430),
        ("mm_6", "p_6"): RunPlan(ch, shift=0, start=1500, dual_unit=True, end=1620),
    }
    ordered = order_bundles(((w_6,), (swap,), (e_up,), (e_down,)), plans)
    binds = [st.bind for st in ordered if isinstance(st, Run | Each)]
    assert binds == ["w_6", "e_5", "gate_swap", "e_6"]

    ordered_sh = order_bundles(((w_next,), (w_6,), (swap,), (e_up,), (e_down,)), plans)
    sh_binds = [st.bind for st in ordered_sh if isinstance(st, Run | Each)]
    assert sh_binds == ["w_6", "e_5", "gate_swap", "w_next", "e_6"]


def test_order_bundles_defers_shifted_dma_past_tdma_run_to_overlap_each() -> None:
    """`order_bundles` defers `shift>0` DMAs off TDMA `Run`s and onto an unshared `Each`."""
    pos = (Index(var="l"),)
    ot_pos = (Index(var="l"), Index(var="ot"))
    ch = Choice(
        ChoiceId(0), work.ComputeUnit.MAIN, MemoryContention.UNCONTENDED, work.MemorySpace.DM
    )
    w_next = Run(
        bind="w_next",
        op="Load",
        named="lw_q",
        position=(Index(var="l", shift=1),),
        operands=(),
        output="w_next",
        dma=Dma.TENSOR,
    )
    kv = Run(
        bind="kv",
        op="KvWrite",
        named="kv_wr",
        position=pos,
        operands=(Operand(name="k_in"),),
        output="kv",
        dma=Dma.TENSOR,
    )
    attn = Run(
        bind="attn",
        op="Attn",
        named="attn",
        position=pos,
        operands=(Operand(name="kv"),),
        output="attn",
        tu=Tu.MAIN,
    )
    w_4 = Run(
        bind="w_4", op="Load", named="lw_4", position=pos, operands=(), output="w_4", dma=Dma.TENSOR
    )

    def make_each(idx: int, deps: tuple[str, ...]) -> Each:
        acc = Operand(name=f"acc_{idx}")
        ops = (*(Operand(name=d) for d in deps), acc)
        body_r = Run(
            bind=f"p_{idx}",
            op="Contract",
            named=f"mm_{idx}",
            position=ot_pos,
            operands=ops,
            output=f"p_{idx}",
            move_operands=(f"acc_{idx}",),
            tu=Tu.MAIN,
        )
        return Each(
            axis="OutTile",
            tile=2,
            count="ots",
            var="ot",
            carry=f"acc_{idx}",
            bind=f"e_{idx}",
            init="Carry::zero()",
            result=f"p_{idx}",
            body=(body_r,),
        )

    e_o = make_each(3, ("attn",))
    e_g = make_each(4, ("e_3", "w_4"))
    plans = {
        ("lw_q", "w"): RunPlan(ch, shift=1, start=15, dual_unit=False, end=30),
        ("kv_wr", "kv"): RunPlan(ch, shift=0, start=196, dual_unit=False, end=201),
        ("attn", "attn"): RunPlan(ch, shift=0, start=201, dual_unit=False, end=1032),
        ("lw_4", "w_4"): RunPlan(ch, shift=0, start=1041, dual_unit=False, end=1081),
        ("mm_3", "p_3"): RunPlan(ch, shift=0, start=1071, dual_unit=True, end=1114),
        ("mm_4", "p_4"): RunPlan(ch, shift=0, start=1150, dual_unit=True, end=1280),
    }
    ordered = order_bundles(((w_next,), (kv,), (attn,), (w_4,), (e_o,), (e_g,)), plans)
    binds = [st.bind for st in ordered if isinstance(st, Run | Each)]
    assert binds == ["kv", "attn", "w_4", "e_3", "w_next", "e_4"]

    ordered_no_each = order_bundles(((w_next,), (kv,), (attn,)), plans)
    ne_binds = [st.bind for st in ordered_no_each if isinstance(st, Run | Each)]
    assert ne_binds == ["kv", "attn", "w_next"]


def test_solve_discovers_parallel_and_reduction_axis_splits() -> None:
    """`solve_best` discovers `split_axis` for parallel pipelining and reduction carry panels."""
    m = Machine()
    env = Envelope(())
    x_t = dm_tensor("x", 4096)
    w_par = DmTensor(
        name="w",
        scalar=Scalar.I8,
        chip=ONE,
        cluster=ONE,
        slice=ONE,
        element=Pair(left=Symbol(symbol="Cols", size=4096), right=Broadcast(size=40 * 1024)),
    )
    y_par = DmTensor(
        name="y",
        scalar=Scalar.BF16,
        chip=ONE,
        cluster=ONE,
        slice=ONE,
        element=Pair(left=Symbol(symbol="Cols", size=4096), right=Broadcast(size=16)),
    )
    l_pos = (Index(var="l"),)
    r_w = Run(
        bind="w", op="LoadWt", named="lw", position=l_pos, operands=(), output="w",
        axes=(("Cols", IteratorKind.PARALLEL),), dma=Dma.TENSOR,
    )  # fmt: skip
    r_mm = Run(
        bind="y", op="Matmul", named="mm", position=l_pos,
        operands=(Operand(name="x"), Operand(name="w")), output="y",
        axes=(("Cols", IteratorKind.PARALLEL),), tu=Tu.MAIN,
    )  # fmt: skip
    lay = Each(
        axis="Layer", tile=None, count="layers", var="l", carry="x", bind="out",
        init="x", result="y", body=(r_w, r_mm),
    )  # fmt: skip
    sched_par = ScheduleIr(
        family="unit::par_split",
        chips=1,
        counts=(("Layer", "layers", 4), ("Cols", "cols", 4096)),
        tensors=(x_t, w_par, y_par),
        body=(lay,),
    )
    v_par = VisaIr(
        "par_split",
        1,
        work.Graph(
            (
                work.Hbm("lw", 160 * 1024 * 1024, 256, READ, work.Engine.TDMA),
                work.Dpe("mm", 3 * 10**10, Scalar.F8E4M3, work.ComputeUnit.MAIN),
            ),
            (),
        ),
    )
    unsplit = solve_region(build(sched_par, v_par, env, m), Duration.parse("3s"))
    assert isinstance(unsplit, RegionSolution)
    out_par = solve(sched_par, v_par, env, m, Duration.parse("5s"))
    assert isinstance(out_par, Optimal | Bounded)
    assert out_par.certificate.regimes[0].splits
    assert out_par.certificate.primal_upper < unsplit.primal_upper
    assert isinstance(verify(out_par, sched_par, v_par, env, m), Ok)
    assert ScheduleIr.model_validate_json(out_par.schedule.model_dump_json()) == out_par.schedule
    src_par = schedule.render(out_par.schedule)
    assert "Tile<Cols," in src_par and "Shift::<1>" in src_par

    w_red = DmTensor(
        name="w",
        scalar=Scalar.I8,
        chip=ONE,
        cluster=ONE,
        slice=ONE,
        element=Pair(left=Symbol(symbol="K", size=4096), right=Broadcast(size=70 * 1024)),
    )
    r_wk = Run(
        bind="w", op="LoadWt", named="lw", position=l_pos, operands=(), output="w",
        axes=(("K", IteratorKind.PARALLEL),), dma=Dma.TENSOR,
    )  # fmt: skip
    r_mmk = Run(
        bind="y", op="Matmul", named="mm", position=l_pos,
        operands=(Operand(name="x"), Operand(name="w")), output="y",
        axes=(("K", IteratorKind.REDUCTION),), tu=Tu.MAIN,
    )  # fmt: skip
    lay_k = Each(
        axis="Layer", tile=None, count="layers", var="l", carry="x", bind="out",
        init="x", result="y", body=(r_wk, r_mmk),
    )  # fmt: skip
    sched_red = ScheduleIr(
        family="unit::red_split",
        chips=1,
        counts=(("Layer", "layers", 4), ("K", "ks", 4096)),
        tensors=(x_t, w_red, dm_tensor("y", 4096)),
        body=(lay_k,),
    )
    v_red = VisaIr(
        "red_split",
        1,
        work.Graph(
            (
                work.Hbm("lw", 280 * 1024 * 1024, 256, READ, work.Engine.TDMA),
                work.Dpe("mm", 5 * 10**10, Scalar.F8E4M3, work.ComputeUnit.MAIN),
            ),
            (),
        ),
    )
    out_red = solve(sched_red, v_red, env, m, Duration.parse("5s"))
    assert isinstance(out_red, Optimal | Bounded)
    assert out_red.certificate.regimes[0].splits
    assert isinstance(verify(out_red, sched_red, v_red, env, m), Ok)
    assert ScheduleIr.model_validate_json(out_red.schedule.model_dump_json()) == out_red.schedule
    src_red = schedule.render(out_red.schedule)
    assert "Tile<K," in src_red and "Carry::zero()" in src_red and "&y_acc" in src_red


def test_multiphase_and_untiled_barrier_fission() -> None:
    """Fission supports N-phase multi-cut DM splitting and 3-phase untiled-barrier extraction."""
    m = Machine()
    el = Pair(left=Symbol(symbol="RowCap", size=1024), right=Broadcast(size=64))
    hbm_in = HbmTensor(name="inp", scalar=Scalar.BF16, chip=ONE, element=el)
    l_pos, lt_pos = (Index(var="l"),), (Index(var="l"), Index(var="t"))
    ar = (("Row", IteratorKind.PARALLEL),)
    r_in = Run(
        bind="x", op="Load", named="lx", position=lt_pos, operands=(Operand(name="inp"),),
        output="x", axes=ar, dma=Dma.TENSOR,
    )  # fmt: skip
    r_w1 = Run(
        bind="w1",
        op="LoadW1",
        named="lw1",
        position=l_pos,
        operands=(),
        output="w1",
        dma=Dma.TENSOR,
    )
    r_m1 = Run(
        bind="m1", op="Proj1", named="p1", position=lt_pos,
        operands=(Operand(name="x"), Operand(name="w1")), output="m1", axes=ar, tu=Tu.MAIN,
    )  # fmt: skip
    r_w2 = Run(
        bind="w2",
        op="LoadW2",
        named="lw2",
        position=l_pos,
        operands=(),
        output="w2",
        dma=Dma.TENSOR,
    )
    r_m2 = Run(
        bind="m2", op="Proj2", named="p2", position=lt_pos,
        operands=(Operand(name="m1"), Operand(name="w2")), output="m2", axes=ar, tu=Tu.MAIN,
    )  # fmt: skip
    r_w3 = Run(
        bind="w3",
        op="LoadW3",
        named="lw3",
        position=l_pos,
        operands=(),
        output="w3",
        dma=Dma.TENSOR,
    )
    r_y3 = Run(
        bind="y", op="Proj3", named="p3", position=lt_pos,
        operands=(Operand(name="m2"), Operand(name="w3")), output="y", axes=ar, tu=Tu.MAIN,
    )  # fmt: skip
    r_out = Run(
        bind="out", op="Store", named="sy", position=lt_pos,
        operands=(Operand(name="y"), Operand(name="inp")), output="out",
        move_operands=("inp",), axes=ar, dma=Dma.TENSOR,
    )  # fmt: skip
    row3 = Each(
        axis="Row", tile=64, count="rows", var="t", carry="inp", bind="row_out",
        init="inp", result="out", body=(r_in, r_w1, r_m1, r_w2, r_m2, r_w3, r_y3, r_out),
    )  # fmt: skip
    lay3 = Each(
        axis="Layer", tile=None, count="layers", var="l", carry="inp", bind="layer_out",
        init="inp", result="row_out", body=(row3,),
    )  # fmt: skip
    sched3 = ScheduleIr(
        family="unit::three_phase",
        chips=1,
        counts=(("Layer", "layers", 4), ("Row", "rows", 1024)),
        tensors=(
            hbm_in,
            dm_tensor("x", 4096),
            dm_tensor("w1", 80 * 1024 * 1024),
            dm_tensor("m1", 4096),
            dm_tensor("w2", 80 * 1024 * 1024),
            dm_tensor("m2", 4096),
            dm_tensor("w3", 80 * 1024 * 1024),
            dm_tensor("y", 4096),
            hbm_in.model_copy(update={"name": "out"}),
        ),
        body=(lay3,),
    )
    v3 = VisaIr(
        "three_phase",
        1,
        work.Graph(
            (
                work.Hbm("lx", 16 * 1024, 256, READ, work.Engine.TDMA),
                work.Hbm("lw1", 160 * 1024 * 1024, 256, READ, work.Engine.TDMA),
                work.Dpe("p1", 2 * 10**10, Scalar.F8E4M3, work.ComputeUnit.MAIN),
                work.Hbm("lw2", 160 * 1024 * 1024, 256, READ, work.Engine.TDMA),
                work.Dpe("p2", 2 * 10**10, Scalar.F8E4M3, work.ComputeUnit.MAIN),
                work.Hbm("lw3", 160 * 1024 * 1024, 256, READ, work.Engine.TDMA),
                work.Dpe("p3", 2 * 10**10, Scalar.F8E4M3, work.ComputeUnit.MAIN),
                work.Hbm("sy", 16 * 1024, 256, work.HbmDirection.WRITE, work.Engine.TDMA),
            ),
            (),
        ),
    )
    env = Envelope((AxisRange("Row", range(256, 257)),))
    cuts3 = fission.find_cuts(sched3, v3, env, m)
    assert len(cuts3) == 2
    out3 = solve(sched3, v3, env, m, Duration.parse("5s"))
    assert isinstance(out3, Optimal | Bounded)
    assert len(out3.certificate.regimes[0].fission) == 2
    assert isinstance(verify(out3, sched3, v3, env, m), Ok)
    assert ScheduleIr.model_validate_json(out3.schedule.model_dump_json()) == out3.schedule
    src3 = schedule.render(out3.schedule)
    assert src3.count("Tile<Row, 64>") == 3
    assert "row_out_p1" in src3 and "row_out_p2" in src3

    kv_hbm = HbmTensor(name="kv", scalar=Scalar.BF16, chip=ONE, element=el)
    r_bar = Run(
        bind="att", op="CrossAttn", named="attn", position=lt_pos,
        operands=(Operand(name="m1"), Operand(name="kv", access=Access.INDIRECT)),
        output="att", axes=ar, tu=Tu.MAIN,
    )  # fmt: skip
    r_y2 = Run(
        bind="y", op="Proj2", named="p2", position=lt_pos,
        operands=(Operand(name="att"), Operand(name="w2")), output="y", axes=ar, tu=Tu.MAIN,
    )  # fmt: skip
    row_b = Each(
        axis="Row", tile=64, count="rows", var="t", carry="inp", bind="row_out",
        init="inp", result="out", body=(r_in, r_w1, r_m1, r_bar, r_w2, r_y2, r_out),
    )  # fmt: skip
    lay_b = Each(
        axis="Layer", tile=None, count="layers", var="l", carry="inp", bind="layer_out",
        init="inp", result="row_out", body=(row_b,),
    )  # fmt: skip
    sched_b = ScheduleIr(
        family="unit::barrier_fission",
        chips=1,
        counts=(("Layer", "layers", 4), ("Row", "rows", 1024)),
        tensors=(
            hbm_in,
            kv_hbm,
            dm_tensor("x", 4096),
            dm_tensor("w1", 80 * 1024 * 1024),
            dm_tensor("m1", 4096),
            dm_tensor("att", 4096),
            dm_tensor("w2", 80 * 1024 * 1024),
            dm_tensor("y", 4096),
            hbm_in.model_copy(update={"name": "out"}),
        ),
        body=(lay_b,),
    )
    v_b = VisaIr(
        "barrier_fission",
        1,
        work.Graph(
            (
                work.Hbm("lx", 16 * 1024, 256, READ, work.Engine.TDMA),
                work.Hbm("lw1", 160 * 1024 * 1024, 256, READ, work.Engine.TDMA),
                work.Dpe("p1", 2 * 10**10, Scalar.F8E4M3, work.ComputeUnit.MAIN),
                work.Dpe("attn", 1 * 10**10, Scalar.F8E4M3, work.ComputeUnit.MAIN),
                work.Hbm("lw2", 160 * 1024 * 1024, 256, READ, work.Engine.TDMA),
                work.Dpe("p2", 2 * 10**10, Scalar.F8E4M3, work.ComputeUnit.MAIN),
                work.Hbm("sy", 16 * 1024, 256, work.HbmDirection.WRITE, work.Engine.TDMA),
            ),
            (),
        ),
    )
    assert fission.find_cuts(sched_b, v_b, env, m) == ("att",)
    out_b = solve(sched_b, v_b, env, m, Duration.parse("5s"))
    assert isinstance(out_b, Optimal | Bounded)
    assert out_b.certificate.regimes[0].fission == ("att",)
    assert isinstance(verify(out_b, sched_b, v_b, env, m), Ok)
    assert ScheduleIr.model_validate_json(out_b.schedule.model_dump_json()) == out_b.schedule
    src_b = schedule.render(out_b.schedule)
    assert src_b.count("Tile<Row, 64>") == 2
    assert "let att_hbm = layer_scope.run::<CrossAttn, _, _>((l,), (&row_out_p1, &kv));" in src_b
    assert "att_p2" in src_b and "m1_hbm" in src_b


def test_bidirectional_tile_candidates_scaling_and_render() -> None:
    """Generic `Tile{N}` ops rescale bidirectionally (`8..256`) honoring `narrow_rows` floor."""
    el = Pair(left=Symbol(symbol="RowCap", size=256), right=Broadcast(size=64))
    hbm_in = HbmTensor(name="inp", scalar=Scalar.BF16, chip=ONE, element=el)
    pos = (Index(var="t"),)
    r_ld = Run(
        bind="x", op="Load<Spread<Tile64>>", named="lx", position=pos,
        operands=(Operand(name="inp"),), output="x",
        axes=(("Row", IteratorKind.PARALLEL),), dma=Dma.TENSOR,
    )  # fmt: skip
    r_mm = Run(
        bind="y", op="Linear<Tile64, Tile640>", named="mm", position=pos,
        operands=(Operand(name="x"),), output="y",
        axes=(("Row", IteratorKind.PARALLEL),), tu=Tu.MAIN,
    )  # fmt: skip
    r_st = Run(
        bind="out", op="Store<Tile64, OutputHbm>", named="sy", position=pos,
        operands=(Operand(name="y"), Operand(name="inp")), output="out",
        axes=(("Row", IteratorKind.PARALLEL),), dma=Dma.TENSOR,
    )  # fmt: skip
    row_loop = Each(
        axis="Row", tile=64, count="rows", var="t",
        carry="inp", bind="row_out", init="inp", result="out", body=(r_ld, r_mm, r_st),
    )  # fmt: skip
    sched = ScheduleIr(
        family="unit::bidir_tile",
        chips=1,
        counts=(("Row", "rows", 256),),
        tensors=(
            hbm_in,
            dm_tensor("x", 64 * 1024),
            dm_tensor("y", 64 * 1024),
            hbm_in.model_copy(update={"name": "out"}),
        ),
        body=(row_loop,),
    )
    v_ir = VisaIr(
        "bidir_tile",
        1,
        work.Graph(
            (
                work.Hbm("lx", 256 * 1024, 256, READ, work.Engine.TDMA),
                work.Dpe("mm", 64 * 4096 * 4096, Scalar.F8E4M3, work.ComputeUnit.MAIN, rows=64),
                work.Hbm("sy", 256 * 1024, 256, work.HbmDirection.WRITE, work.Engine.TDMA),
            ),
            (),
        ),
    )
    env_full = Envelope((AxisRange("Row", range(1, 257)),))
    env_small = Envelope((AxisRange("Row", range(1, 65)),))
    assert tile_candidates(row_loop, env_full, 1) == (8, 16, 32, 64, 128, 256)
    assert tile_candidates(row_loop, env_small, 1) == (8, 16, 32, 64)

    assert tile_scale(64, 8, False, 8) == pytest.approx(0.125)
    assert tile_scale(64, 4, False, 8) == pytest.approx(0.125)
    assert tile_scale(64, 32, False, 8) == pytest.approx(0.5)
    assert tile_scale(64, 128, False, 8) == pytest.approx(2.0)
    assert tile_scale(64, 8, True, 8) == pytest.approx(1.0)

    assert r_mm.format_op(32, 64) == "Linear<Tile32, Tile640>"
    assert r_ld.format_op(8, 64) == "Load<Spread<Tile8>>"

    m = Machine()
    prog = build(sched, v_ir, Envelope((AxisRange("Row", range(64, 65)),)), m)
    by_name = {op.named: i for i, op in enumerate(prog.parameters.operations)}
    lx_chs = {
        c.tile: c
        for c in prog.parameters.choices[by_name["lx"]]
        if c.memory is work.MemorySpace.DM and c.bus is MemoryContention.UNCONTENDED
    }
    assert set(lx_chs) == {8, 16, 32, 64}
    assert lx_chs[8].costs[0].out_dm * 4 == lx_chs[32].costs[0].out_dm
    assert lx_chs[32].costs[0].out_dm * 2 == lx_chs[64].costs[0].out_dm

    mm_chs = {
        c.tile: c
        for c in prog.parameters.choices[by_name["mm"]]
        if c.memory is work.MemorySpace.DM
        and c.bus is MemoryContention.UNCONTENDED
        and c.unit is Tu.MAIN
    }
    d8 = mm_chs[8].costs[0].duration.upper.microseconds / 8.0
    d16 = mm_chs[16].costs[0].duration.upper.microseconds / 4.0
    assert d8 >= d16 * 0.95

    for rows_pt, exp_tile in ((1, 8), (8, 8), (32, 32), (64, 64), (256, 256)):
        pt_env = Envelope((AxisRange("Row", range(rows_pt, rows_pt + 1)),))
        out = solve(sched, v_ir, pt_env, m, Duration.parse("3s"))
        assert isinstance(out, Optimal | Bounded)
        assert isinstance(verify(out, sched, v_ir, pt_env, m), Ok)
        assert dict(out.certificate.regimes[0].assignment.tiles)["Row"] == exp_tile
        src = schedule.render(out.schedule)
        assert f"Tile{exp_tile}" in src
        assert "Tile640" in src
        assert ScheduleIr.model_validate_json(out.schedule.model_dump_json()) == out.schedule


def test_bidirectional_tile_partition_discovers_subtiles_and_widened_tiles() -> None:
    """`partition()` discovers both downward (`< base`) and upward (`> base`) tile regimes."""
    el = Pair(left=Symbol(symbol="RowCap", size=256), right=Broadcast(size=64))
    hbm_in = HbmTensor(name="inp", scalar=Scalar.BF16, chip=ONE, element=el)
    r_ld = Run(
        bind="x", op="Load<Tile64>", named="lx", position=(Index(var="t"),),
        operands=(Operand(name="inp"),), output="x",
        axes=(("Row", IteratorKind.PARALLEL),), dma=Dma.TENSOR,
    )  # fmt: skip
    loop = Each(
        axis="Row", tile=64, count="rows", var="t",
        carry="inp", bind="out", init="inp", result="x", body=(r_ld,),
    )  # fmt: skip
    sched = ScheduleIr(
        family="unit::bidir_part",
        chips=1,
        counts=(("Row", "rows", 256),),
        tensors=(hbm_in, dm_tensor("x", 4096)),
        body=(loop,),
    )
    v_ir = VisaIr(
        "bidir_part", 1, work.Graph((work.Hbm("lx", 256 * 1024, 256, READ, work.Engine.TDMA),), ())
    )
    env = Envelope((AxisRange("Row", range(1, 257)),))
    m = Machine()
    out = solve(sched, v_ir, env, m, Duration.parse("6s"))
    assert isinstance(out, Optimal | Bounded)
    assert isinstance(verify(out, sched, v_ir, env, m), Ok)
    tiles = {dict(reg.assignment.tiles)["Row"] for reg in out.certificate.regimes}
    assert any(t < 64 for t in tiles) and 8 in tiles
    assert any(t > 64 for t in tiles)
    src = schedule.render(out.schedule)
    assert "Load<Tile8>" in src
    assert any(f"Load<Tile{t}>" in src for t in (128, 256))


def test_attention_to_attention_shift_cut_verify_solve_and_codegen() -> None:
    """Multi-op `shift=1` cut with operands passes TCB verify, CP-SAT, and `1+n+1` codegen."""
    l_pos = (Index(var="l"),)
    r_wq = Run(
        bind="wq", op="LoadWq", named="wq", position=l_pos, operands=(), output="wq", dma=Dma.TENSOR
    )
    r_ln = Run(
        bind="xn", op="RmsNorm", named="ln", position=l_pos,
        operands=(Operand(name="h"),), output="xn", tu=Tu.MAIN,
    )  # fmt: skip
    r_qkv = Run(
        bind="qkv", op="QkvProj", named="qkv", position=l_pos,
        operands=(Operand(name="xn"), Operand(name="wq")), output="qkv", tu=Tu.MAIN,
    )  # fmt: skip
    r_rot = Run(
        bind="q", op="Rotary", named="rot", position=l_pos,
        operands=(Operand(name="qkv"),), output="q", tu=Tu.MAIN,
    )  # fmt: skip
    r_attn = Run(
        bind="a", op="Attention", named="attn", position=l_pos,
        operands=(Operand(name="q"),), output="a", tu=Tu.MAIN,
    )  # fmt: skip
    r_wo = Run(
        bind="wo", op="LoadWo", named="wo", position=l_pos, operands=(), output="wo", dma=Dma.TENSOR
    )
    r_o = Run(
        bind="o", op="OProj", named="oproj", position=l_pos,
        operands=(Operand(name="a"), Operand(name="wo")), output="o", tu=Tu.MAIN,
    )  # fmt: skip
    r_wm = Run(
        bind="wm", op="LoadWm", named="wm", position=l_pos, operands=(), output="wm", dma=Dma.TENSOR
    )
    r_mlp = Run(
        bind="h_next", op="Mlp", named="mlp", position=l_pos,
        operands=(Operand(name="o"), Operand(name="wm"), Operand(name="h")),
        output="h_next", tu=Tu.MAIN,
    )  # fmt: skip
    r_kv = Run(
        bind="kv_out", op="KvWrite", named="kv_wr", position=l_pos,
        operands=(Operand(name="q"),), output="kv_out", dma=Dma.TENSOR,
    )  # fmt: skip
    layer = Each(
        axis="Layer", tile=None, count="layers", var="l",
        carry="h", bind="layer_out", init="h", result="h_next",
        body=(r_wq, r_ln, r_qkv, r_rot, r_attn, r_wo, r_o, r_wm, r_mlp, r_kv),
    )  # fmt: skip
    r_final = Run(
        bind="out_f", op="FinalNorm", named="fnorm", position=(At(step=0),),
        operands=(Operand(name="layer_out"),), output="out_f", tu=Tu.MAIN,
    )  # fmt: skip
    sched = ScheduleIr(
        family="unit::a2a_cut",
        chips=1,
        counts=(("Layer", "layers", 4),),
        tensors=(
            dm_tensor("h", 4096),
            dm_tensor("wq", 4096),
            dm_tensor("xn", 4096),
            dm_tensor("qkv", 4096),
            dm_tensor("q", 4096),
            dm_tensor("a", 4096),
            dm_tensor("wo", 4096),
            dm_tensor("o", 4096),
            dm_tensor("wm", 4096),
            dm_tensor("h_next", 4096),
            dm_tensor("kv_out", 4096),
            dm_tensor("out_f", 4096),
        ),
        body=(layer, r_final),
    )
    v_ir = VisaIr(
        "a2a_cut",
        1,
        work.Graph(
            (
                work.Hbm("wq", 2 * 1024 * 1024, 256, READ, work.Engine.TDMA),
                work.Ve("ln", 2 * 10**6, 1, work.ComputeUnit.MAIN),
                work.Dpe("qkv", 16 * 10**9, Scalar.F8E4M3, work.ComputeUnit.MAIN),
                work.Ve("rot", 2 * 10**9, 1, work.ComputeUnit.MAIN),
                work.Dpe("attn", 10 * 10**9, Scalar.F8E4M3, work.ComputeUnit.MAIN),
                work.Hbm("wo", 2 * 1024 * 1024, 256, READ, work.Engine.TDMA),
                work.Dpe("oproj", 5 * 10**9, Scalar.F8E4M3, work.ComputeUnit.MAIN),
                work.Hbm("wm", 2 * 1024 * 1024, 256, READ, work.Engine.TDMA),
                work.Dpe("mlp", 5 * 10**9, Scalar.F8E4M3, work.ComputeUnit.MAIN),
                work.Hbm(
                    "kv_wr", 215 * 1024 * 1024, 256, work.HbmDirection.WRITE, work.Engine.TDMA
                ),
                work.Ve("fnorm", 10**6, 1, work.ComputeUnit.MAIN),
            ),
            (),
        ),
    )
    m, env = Machine(), Envelope(())
    prog = build(sched, v_ir, env, m)
    by_name = {op.named: i for i, op in enumerate(prog.parameters.operations)}
    for nm in ("wq", "ln", "qkv", "rot", "attn"):
        assert any(ch.shift_max == 1 for ch in prog.parameters.choices[by_name[nm]])
    assert all(ch.shift_max == 0 for ch in prog.parameters.choices[by_name["mlp"]])

    out = solve(sched, v_ir, env, m, Duration.parse("5s"))
    assert isinstance(out, Optimal | Bounded)
    assert isinstance(verify(out, sched, v_ir, env, m), Ok)
    reg = out.certificate.regimes[0]
    shifts = {
        prog.parameters.operations[d.operation].named: d.shift for d in reg.assignment.operations
    }
    assert shifts["ln"] == 1 and shifts["qkv"] == 1 and shifts["rot"] == 1
    assert shifts["mlp"] == 0 and shifts["kv_wr"] == 0

    zero_chs = tuple(tuple(replace(c, shift_max=0) for c in row) for row in prog.parameters.choices)
    no_shift = replace(
        prog,
        parameters=replace(prog.parameters, choices=zero_chs),
        variables=replace(prog.variables, shift_max=0),
    )
    base_sol = solve_region(no_shift, Duration.parse("3s"))
    assert isinstance(base_sol, RegionSolution)
    assert reg.assignment.shapes[0].period < base_sol.assignment.shapes[0].period

    pre_attn = frozenset({"wq", "ln", "qkv", "rot"})
    a2a_chs = tuple(
        tuple(
            replace(c, shift_max=1 if prog.parameters.operations[i].named in pre_attn else 0)
            for c in row
        )
        for i, row in enumerate(prog.parameters.choices)
    )
    a2a_prog = replace(prog, parameters=replace(prog.parameters, choices=a2a_chs))
    a2a_sol = solve_region(a2a_prog, Duration.parse("3s"))
    assert isinstance(a2a_sol, RegionSolution)
    assert check_assignment(prog, a2a_sol.assignment) is None
    assert a2a_sol.assignment.shapes[0].period < base_sol.assignment.shapes[0].period
    a2a_shifts = {
        prog.parameters.operations[d.operation].named: d.shift
        for d in a2a_sol.assignment.operations
    }
    assert a2a_shifts["ln"] == 1 and a2a_shifts["qkv"] == 1 and a2a_shifts["rot"] == 1
    assert a2a_shifts["attn"] == 0 and a2a_shifts["oproj"] == 0 and a2a_shifts["mlp"] == 0

    bad_ops = tuple(
        OperationChoice(d.operation, d.choice, 1 if d.operation == by_name["rot"] else 0)
        for d in base_sol.assignment.operations
    )
    st0 = base_sol.assignment.shapes[0]
    bad_sh = [d.shift for d in bad_ops]
    pro_b, epi_b = modulo_bounds(
        st0.period.to_ticks(),
        [v.to_ticks() for v in st0.starts],
        [v.to_ticks() for v in st0.ends],
        bad_sh,
    )
    bad_assign = replace(
        base_sol.assignment,
        operations=bad_ops,
        shapes=(
            ShapeTiming(
                0,
                st0.period,
                st0.starts,
                st0.ends,
                Duration.from_ticks(pro_b),
                Duration.from_ticks(epi_b),
            ),
        ),
    )
    err = check_assignment(prog, bad_assign)
    assert err is not None and "shift" in err.reason

    a2a_sched = apply_assignment(sched, prog, a2a_sol.assignment)
    src = schedule.render(a2a_sched)
    assert "let xn_init = scope.run::<RmsNorm, _, _>((First,), &h);" in src
    assert "let qkv_init = scope.run::<QkvProj, _, _>((First,), (&xn_init, &wq_init));" in src
    assert "let q_init = scope.run::<Rotary, _, _>((First,), &qkv_init);" in src
    assert (
        "let (layer_out, q_last) = scope.each::<Layer, _, _>("
        "ValidCount::new(layers.get().saturating_sub(1), layers.name()), (h, q_init), " in src
    )
    assert "|layer_scope, l, (h, q)|" in src
    assert "let xn_next = layer_scope.run::<RmsNorm, _, _>((l + Shift::<1>,), &h_next);" in src
    assert (
        "let qkv_next = layer_scope.run::<QkvProj, _, _>((l + Shift::<1>,), (&xn_next, &wq_next));"
        in src
    )
    assert "let q_next = layer_scope.run::<Rotary, _, _>((l + Shift::<1>,), &qkv_next);" in src
    assert "(h_next, q_next)" in src
    assert "let a_last = scope.run::<Attention, _, _>((Last,), &q_last);" in src
    assert (
        "let h_next_last = scope.run::<Mlp, _, _>((Last,), (&o_last, &wm_last, &layer_out));" in src
    )
    assert "let out_f = scope.run::<FinalNorm, _, _>((First,), &h_next_last);" in src
    assert "xn_last" not in src and "qkv_last" not in src and "wq_last" not in src
    assert ScheduleIr.model_validate_json(a2a_sched.model_dump_json()) == a2a_sched
    assert ScheduleIr.model_validate_json(out.schedule.model_dump_json()) == out.schedule


def test_tiled_panel_shift_with_operands_pipelines_and_verifies() -> None:
    """Multi-trip tiled `Each<Row>` pipelines ops with operands into `1+n+1` with TCB proof."""
    el = Pair(left=Symbol(symbol="RowCap", size=64), right=Broadcast(size=64))
    hbm_in = HbmTensor(name="inp", scalar=Scalar.BF16, chip=ONE, element=el)
    pos = (Index(var="t"),)
    r_ld = Run(
        bind="x", op="LoadPanel", named="lx", position=pos,
        operands=(Operand(name="inp"),), output="x",
        axes=(("Row", IteratorKind.PARALLEL),), dma=Dma.TENSOR,
    )  # fmt: skip
    r_nm = Run(
        bind="xn", op="NormPanel", named="nm", position=pos,
        operands=(Operand(name="x"),), output="xn",
        axes=(("Row", IteratorKind.PARALLEL),), tu=Tu.MAIN,
    )  # fmt: skip
    r_mm = Run(
        bind="y", op="MatmulPanel", named="mm", position=pos,
        operands=(Operand(name="xn"),), output="y",
        axes=(("Row", IteratorKind.PARALLEL),), tu=Tu.MAIN,
    )  # fmt: skip
    r_st = Run(
        bind="out", op="StorePanel", named="sy", position=pos,
        operands=(Operand(name="y"), Operand(name="inp")), output="out",
        axes=(("Row", IteratorKind.PARALLEL),), dma=Dma.TENSOR,
    )  # fmt: skip
    loop = Each(
        axis="Row", tile=16, count="rows", var="t",
        carry="inp", bind="row_out", init="inp", result="out", body=(r_ld, r_nm, r_mm, r_st),
    )  # fmt: skip
    sched = ScheduleIr(
        family="unit::panel_pipe",
        chips=1,
        counts=(("Row", "rows", 64),),
        tensors=(
            hbm_in,
            dm_tensor("x", 4096),
            dm_tensor("xn", 4096),
            dm_tensor("y", 4096),
            hbm_in.model_copy(update={"name": "out"}),
        ),
        body=(loop,),
    )
    v_ir = VisaIr(
        "panel_pipe",
        1,
        work.Graph(
            (
                work.Hbm("lx", 40 * 1024 * 1024, 256, READ, work.Engine.TDMA),
                work.Ve("nm", 2 * 10**6, 1, work.ComputeUnit.MAIN),
                work.Dpe("mm", 12 * 10**9, Scalar.F8E4M3, work.ComputeUnit.MAIN),
                work.Hbm("sy", 40 * 1024 * 1024, 256, work.HbmDirection.WRITE, work.Engine.TDMA),
            ),
            (),
        ),
    )
    env = Envelope((AxisRange("Row", range(64, 65)),))
    m = Machine()
    out = solve(sched, v_ir, env, m, Duration.parse("5s"))
    assert isinstance(out, Optimal | Bounded)
    assert isinstance(verify(out, sched, v_ir, env, m), Ok)
    reg = out.certificate.regimes[0]
    prog = build(sched, v_ir, env, m)
    shifts = {
        prog.parameters.operations[d.operation].named: d.shift for d in reg.assignment.operations
    }
    assert shifts["lx"] == 1 and shifts["sy"] == 0

    src = schedule.render(out.schedule)
    assert "let x_init = scope.run::<LoadPanel, _, _>((First,), &inp);" in src
    assert "t + Shift::<1>" in src
    assert "let out_last = scope.run::<StorePanel, _, _>((Last,), (&y_last, &row_out));" in src
    assert ScheduleIr.model_validate_json(out.schedule.model_dump_json()) == out.schedule


def test_order_bundles_prevents_tdma_fifo_hol_blocking() -> None:
    """Critical-path TDMA exchanges/activations preempt downstream weight prefetches on TDMA."""
    pos = (Index(var="l"),)
    ot_pos = (Index(var="l"), Index(var="ot"))
    ch = Choice(
        ChoiceId(0), work.ComputeUnit.MAIN, MemoryContention.UNCONTENDED, work.MemorySpace.DM
    )

    def make_each(idx: int, deps: tuple[str, ...]) -> Each:
        acc = Operand(name=f"acc_{idx}")
        ops = (*(Operand(name=d) for d in deps), acc)
        body_r = Run(
            bind=f"p_{idx}",
            op="Contract",
            named=f"mm_{idx}",
            position=ot_pos,
            operands=ops,
            output=f"p_{idx}",
            move_operands=(f"acc_{idx}",),
            tu=Tu.MAIN,
        )
        return Each(
            axis="OutTile",
            tile=2,
            count="ots",
            var="ot",
            carry=f"acc_{idx}",
            bind=f"e_{idx}",
            init="Carry::zero()",
            result=f"p_{idx}",
            body=(body_r,),
        )

    w_gate = Run(
        bind="w_gate", op="Load", named="lw_g", position=pos, operands=(), output="w_gate",
        dma=Dma.TENSOR,
    )  # fmt: skip
    o_swap = Run(
        bind="o_swap", op="Swap", named="sw_o", position=pos,
        operands=(Operand(name="o_tile"),), output="o_swap", exec_method=ClusterSwapMethod(),
    )  # fmt: skip
    resid = Run(
        bind="resid", op="Add", named="add", position=pos,
        operands=(Operand(name="o_swap"),), output="resid", tu=Tu.MAIN,
    )  # fmt: skip
    act_mlp = Run(
        bind="act_mlp", op="Multicast", named="mc_mlp", position=pos,
        operands=(Operand(name="resid"),), output="act_mlp", dma=Dma.TENSOR,
    )  # fmt: skip
    e_gate = make_each(4, ("act_mlp", "w_gate"))
    plans_swap = {
        ("lw_g", "w_gate"): RunPlan(ch, shift=0, start=300, dual_unit=False, end=343),
        ("sw_o", "o_swap"): RunPlan(ch, shift=0, start=305, dual_unit=False, end=315),
        ("add", "resid"): RunPlan(ch, shift=0, start=315, dual_unit=False, end=325),
        ("mc_mlp", "act_mlp"): RunPlan(ch, shift=0, start=325, dual_unit=False, end=335),
        ("mm_4", "p_4"): RunPlan(ch, shift=0, start=350, dual_unit=True, end=380),
    }
    ordered = order_bundles(((w_gate,), (o_swap,), (resid,), (act_mlp,), (e_gate,)), plans_swap)
    binds = [st.bind for st in ordered if isinstance(st, Run | Each)]
    assert binds.index("o_swap") < binds.index("w_gate")
    assert binds == ["o_swap", "w_gate", "resid", "act_mlp", "e_4"]

    w_q = Run(
        bind="w_q", op="Load", named="lw_q", position=pos, operands=(), output="w_q",
        dma=Dma.TENSOR,
    )  # fmt: skip
    act_qkv = Run(
        bind="act_qkv", op="Multicast", named="mc_qkv", position=pos,
        operands=(Operand(name="q_in"),), output="act_qkv", dma=Dma.TENSOR,
    )  # fmt: skip
    e_k = make_each(1, ("act_qkv",))
    e_q = make_each(2, ("act_qkv", "w_q"))
    plans_act = {
        ("lw_q", "w_q"): RunPlan(ch, shift=0, start=10, dual_unit=False, end=25),
        ("mc_qkv", "act_qkv"): RunPlan(ch, shift=0, start=12, dual_unit=False, end=18),
        ("mm_1", "p_1"): RunPlan(ch, shift=0, start=20, dual_unit=True, end=30),
        ("mm_2", "p_2"): RunPlan(ch, shift=0, start=35, dual_unit=True, end=50),
    }
    ordered_act = order_bundles(((w_q,), (act_qkv,), (e_k,), (e_q,)), plans_act)
    act_binds = [st.bind for st in ordered_act if isinstance(st, Run | Each)]
    assert act_binds == ["act_qkv", "w_q", "e_1", "e_2"]


def test_cpsat_chooses_outcluster_act_in_trf_and_clusterswap_only_on_k_split() -> None:
    """CP-SAT picks `OutCluster` + `Act-in-TRF` (0 swap/multicast) and swaps only on K split."""
    m = Machine()
    chip = ONE
    cl_b = Broadcast(size=2)
    cl_cols = Modulo(inner=Symbol(symbol="Cols", size=4096), modulo=2)
    cl_k = Modulo(inner=Symbol(symbol="Reduce", size=4096), modulo=2)
    sl_k32 = Pair(
        left=Modulo(inner=Stride(inner=Symbol(symbol="Reduce", size=4096), stride=8), modulo=4),
        right=Modulo(inner=Symbol(symbol="Reduce", size=4096), modulo=8),
    )
    sl_cols32 = Modulo(inner=Stride(inner=Symbol(symbol="Cols", size=4096), stride=2), modulo=32)
    el_row = Symbol(symbol="Row", size=16)
    el_k_part = Stride(inner=Symbol(symbol="Reduce", size=4096), stride=32)
    el_w = Pair(
        left=Stride(inner=Symbol(symbol="Cols", size=4096), stride=64),
        right=Symbol(symbol="Reduce", size=4096),
    )

    act_dm = DmTensor(
        name="x",
        scalar=Scalar.F8E4M3,
        chip=chip,
        cluster=cl_b,
        slice=sl_k32,
        element=Pair(left=el_row, right=el_k_part),
    )
    wt_out = DmTensor(
        name="w", scalar=Scalar.F8E4M3, chip=chip, cluster=cl_cols, slice=sl_cols32, element=el_w
    )
    out_dm = DmTensor(
        name="y",
        scalar=Scalar.F8E4M3,
        chip=chip,
        cluster=cl_cols,
        slice=sl_cols32,
        element=Pair(left=el_row, right=Stride(inner=Symbol(symbol="Cols", size=4096), stride=64)),
    )
    r_x = Run(
        bind="x",
        op="Act",
        named="act_op",
        position=(At(step=0),),
        operands=(),
        output="x",
        axes=(("Row", IteratorKind.PARALLEL), ("Reduce", IteratorKind.PARALLEL)),
        tu=Tu.MAIN,
    )
    r_w = Run(
        bind="w",
        op="LoadWt",
        named="wt_op",
        position=(At(step=0),),
        operands=(),
        output="w",
        axes=(("Cols", IteratorKind.PARALLEL), ("Reduce", IteratorKind.PARALLEL)),
        dma=Dma.TENSOR,
    )
    r_mm = Run(
        bind="y",
        op="Contract",
        named="mm",
        position=(At(step=0),),
        operands=(Operand(name="x"), Operand(name="w")),
        output="y",
        axes=(
            ("Row", IteratorKind.PARALLEL),
            ("Cols", IteratorKind.PARALLEL),
            ("Reduce", IteratorKind.REDUCTION),
        ),
        tu=Tu.MAIN,
    )
    v_ir = VisaIr(
        "tensor_space",
        1,
        work.Graph(
            (
                work.Ve("act_op", 65536, 1, work.ComputeUnit.MAIN),
                work.Hbm("wt_op", 8 * 1024 * 1024, 256, READ, work.Engine.TDMA),
                work.Dpe("mm", 16 * 4096 * 4096, Scalar.F8E4M3, work.ComputeUnit.MAIN, rows=16),
            ),
            (),
        ),
    )
    env = Envelope(
        (
            AxisRange("Row", range(16, 17)),
            AxisRange("Cols", range(4096, 4097)),
            AxisRange("Reduce", range(4096, 4097)),
        )
    )
    sched_out = ScheduleIr(
        family="unit::tensor_out",
        chips=1,
        counts=(("Row", "rows", 16), ("Cols", "cols", 4096), ("Reduce", "ks", 4096)),
        tensors=(act_dm, wt_out, out_dm),
        body=(r_x, r_w, r_mm),
    )
    res_out = solve(sched_out, v_ir, env, m, Duration.parse("3s"))
    assert isinstance(res_out, Optimal | Bounded)
    assert isinstance(verify(res_out, sched_out, v_ir, env, m), Ok)
    prog_out = build(sched_out, v_ir, env, m)
    mm_idx = next(i for i, o in enumerate(prog_out.parameters.operations) if o.named == "mm")
    reg_out = res_out.certificate.regimes[0]
    chosen_out = prog_out.parameters.choices[mm_idx][
        int(reg_out.assignment.operations[mm_idx].choice)
    ]
    assert chosen_out.mapping is not None
    assert chosen_out.mapping.cluster == spacetime.ClusterSharding.OUT_CLUSTER
    assert chosen_out.mapping.trf_operand == spacetime.TrfOperand.ACTIVATION
    assert chosen_out.mapping.count_kind(spacetime.TransferKind.CLUSTER_SWAP) == 0
    assert chosen_out.mapping.count_kind(spacetime.TransferKind.HBM_MULTICAST) == 0
    assert chosen_out.mapping.count_kind(spacetime.TransferKind.SWITCH) >= 1
    assert any(
        c.mapping is not None
        and c.mapping.cluster == spacetime.ClusterSharding.REDUCE_CLUSTER
        and c.mapping.trf_operand == spacetime.TrfOperand.WEIGHT
        and c.costs[0].duration.upper > chosen_out.costs[0].duration.upper
        for c in prog_out.parameters.choices[mm_idx]
    )

    wt_k = wt_out.model_copy(update={"cluster": cl_k})
    out_b = out_dm.model_copy(update={"cluster": cl_b})
    sched_k = sched_out.model_copy(
        update={"family": "unit::tensor_k", "tensors": (act_dm, wt_k, out_b)}
    )
    res_k = solve(sched_k, v_ir, env, m, Duration.parse("3s"))
    assert isinstance(res_k, Optimal | Bounded)
    assert isinstance(verify(res_k, sched_k, v_ir, env, m), Ok)
    prog_k = build(sched_k, v_ir, env, m)
    mm_k = next(i for i, o in enumerate(prog_k.parameters.operations) if o.named == "mm")
    reg_k = res_k.certificate.regimes[0]
    chosen_k = prog_k.parameters.choices[mm_k][int(reg_k.assignment.operations[mm_k].choice)]
    assert chosen_k.mapping is not None
    assert chosen_k.mapping.cluster == spacetime.ClusterSharding.REDUCE_CLUSTER
    assert chosen_k.mapping.count_kind(spacetime.TransferKind.CLUSTER_SWAP) == 1


def test_tiling_excludes_axis_independent_runs_and_unlocks_512() -> None:
    """`tile_candidates` ignores `each.axis`/`each.var`-independent runs and unlocks `8..512`."""
    r_trf = Run(
        bind="w_trf",
        op="DirectCast",
        named="trf_w",
        position=(Index(var="l"), Index(var="ot")),
        operands=(Operand(name="w_dm"),),
        output="w_trf",
        axes=(("Out", IteratorKind.PARALLEL), ("In", IteratorKind.REDUCTION)),
        dma=Dma.TENSOR,
    )
    r_mm = Run(
        bind="y",
        op="Contract<Tile64>",
        named="mm",
        position=(Index(var="l"), Index(var="t"), Index(var="ot")),
        operands=(Operand(name="x"), Operand(name="w_trf")),
        output="y",
        axes=(("Row", IteratorKind.PARALLEL), ("Out", IteratorKind.PARALLEL)),
        tu=Tu.MAIN,
    )
    ot_loop = Each(
        axis="OutTile",
        tile=None,
        count="ots",
        var="ot",
        carry="acc",
        bind="mm_out",
        init="Carry::zero()",
        result="y",
        body=(r_trf, r_mm),
    )
    row_loop = Each(
        axis="Row",
        tile=64,
        count="rows",
        var="t",
        carry="x",
        bind="row_out",
        init="x",
        result="mm_out",
        body=(ot_loop,),
    )
    env_512 = Envelope((AxisRange("Row", range(1, 513)),))
    assert tile_candidates(row_loop, env_512, 1) == (8, 16, 32, 64, 128, 256, 512)


def test_nested_each_len3_outer_shift_attention_cut() -> None:
    """Nested `Each<OutTile>` inside `Each<Row>` inside `Each<Layer>` shifts atomically."""
    el = Pair(left=Symbol(symbol="Row", size=64), right=Broadcast(size=64))
    hbm_in = HbmTensor(name="h_in", scalar=Scalar.BF16, chip=ONE, element=el)
    r_wq = Run(
        bind="wq",
        op="LoadQ",
        named="lw_q",
        position=(Index(var="l"),),
        operands=(),
        output="wq",
        dma=Dma.TENSOR,
    )
    r_qmm = Run(
        bind="qt",
        op="QProj",
        named="q_mm",
        position=(Index(var="l"), Index(var="t"), Index(var="ot")),
        operands=(Operand(name="wq"), Operand(name="q_acc")),
        output="qt",
        move_operands=("q_acc",),
        axes=(("Row", IteratorKind.PARALLEL), ("OutTile", IteratorKind.PARALLEL)),
        tu=Tu.MAIN,
    )
    e_ot = Each(
        axis="OutTile",
        tile=None,
        count="ots",
        var="ot",
        carry="q_acc",
        bind="q_out",
        init="Carry::zero()",
        result="qt",
        body=(r_qmm,),
    )
    r_attn = Run(
        bind="ao",
        op="Attn",
        named="attn",
        position=(Index(var="l"), Index(var="t")),
        operands=(Operand(name="h"), Operand(name="q_out")),
        output="ao",
        axes=(("Row", IteratorKind.PARALLEL),),
        tu=Tu.MAIN,
    )
    r_mlp = Run(
        bind="ho",
        op="Mlp",
        named="mlp",
        position=(Index(var="l"), Index(var="t")),
        operands=(Operand(name="ao"),),
        output="ho",
        axes=(("Row", IteratorKind.PARALLEL),),
        tu=Tu.MAIN,
    )
    e_row = Each(
        axis="Row",
        tile=64,
        count="rows",
        var="t",
        carry="h",
        bind="row_out",
        init="h",
        result="ho",
        body=(r_wq, e_ot, r_attn, r_mlp),
    )
    e_layer = Each(
        axis="Layer",
        tile=None,
        count="layers",
        var="l",
        carry="h",
        bind="layer_out",
        init="h_in",
        result="row_out",
        body=(e_row,),
    )
    sched = ScheduleIr(
        family="unit::nested_len3_shift",
        chips=1,
        counts=(("Layer", "layers", 4), ("Row", "rows", 64), ("OutTile", "ots", 2)),
        tensors=(
            hbm_in,
            dm_tensor("wq", 8 * 1024 * 1024),
            dm_tensor("qt", 4096),
            dm_tensor("ao", 4096),
            dm_tensor("ho", 4096),
        ),
        body=(e_layer,),
    )
    v_ir = VisaIr(
        "nested_len3_shift",
        1,
        work.Graph(
            (
                work.Hbm("lw_q", 16 * 1024 * 1024, 256, READ, work.Engine.TDMA),
                work.Dpe("q_mm", 20 * 10**9, Scalar.F8E4M3, work.ComputeUnit.MAIN),
                work.Dpe("attn", 20 * 10**9, Scalar.F8E4M3, work.ComputeUnit.MAIN),
                work.Dpe("mlp", 20 * 10**9, Scalar.F8E4M3, work.ComputeUnit.MAIN),
            ),
            (),
        ),
    )
    env = Envelope((AxisRange("Row", range(16, 17)),))
    m = Machine()
    out = solve(sched, v_ir, env, m, Duration.parse("3s"))
    assert isinstance(out, Optimal | Bounded)
    assert isinstance(verify(out, sched, v_ir, env, m), Ok)
    reg = out.certificate.regimes[0]
    prog = build(sched, v_ir, env, m)
    shifts = {
        prog.parameters.operations[d.operation].named: d.shift for d in reg.assignment.operations
    }
    assert (
        shifts["lw_q"] == 1 and shifts["q_mm"] == 1 and shifts["attn"] == 0 and shifts["mlp"] == 0
    )
    src = schedule.render(out.schedule)
    assert "q_out_init" in src and "q_out_next" in src and "l + Shift::<1>" in src
    assert "ao_last" in src and "ho_last" in src
    assert ScheduleIr.model_validate_json(out.schedule.model_dump_json()) == out.schedule


def test_order_bundles_pcie_window_largest_dma_and_shifted_drain() -> None:
    """`Dma.PCIE` windows prioritize largest ready `Dma.TENSOR` loads and drain `shift=1` tails."""
    pos = (Index(var="l"),)
    shift_pos = (Index(var="l", shift=1),)

    def make_choice(dm_bytes: int) -> Choice:
        return Choice(
            ChoiceId(0),
            work.ComputeUnit.MAIN,
            MemoryContention.UNCONTENDED,
            work.MemorySpace.DM,
            1,
            False,
            1,
            (ShapeCost(Interval.ZERO, out_dm=dm_bytes),),
        )

    ch0 = make_choice(0)
    pcie_a = Run(
        bind="pcie_a", op="LinkA", named="pcie_a", position=pos, operands=(),
        output="pcie_a", dma=Dma.PCIE,
    )  # fmt: skip
    w_loc = Run(
        bind="w_loc", op="Load", named="w_loc", position=pos, operands=(),
        output="w_loc", dma=Dma.TENSOR,
    )  # fmt: skip
    sh_a = Run(
        bind="sh_a", op="SharedA", named="sh_a", position=pos, operands=(Operand(name="w_loc"),),
        output="sh_a", tu=Tu.MAIN,
    )  # fmt: skip
    w_small = Run(
        bind="w_small", op="Load", named="w_small", position=pos, operands=(),
        output="w_small", dma=Dma.TENSOR,
    )  # fmt: skip
    w_med = Run(
        bind="w_med", op="Load", named="w_med", position=pos, operands=(),
        output="w_med", dma=Dma.TENSOR,
    )  # fmt: skip
    w_big = Run(
        bind="w_big", op="Load", named="w_big", position=pos, operands=(),
        output="w_big", dma=Dma.TENSOR,
    )  # fmt: skip
    write_a = Run(
        bind="write_a", op="WriteA", named="write_a", position=pos,
        operands=(Operand(name="pcie_a"), Operand(name="sh_a")), output="write_a", tu=Tu.MAIN,
    )  # fmt: skip
    post_a = Run(
        bind="post_a", op="PostA", named="post_a", position=pos, operands=(),
        output="post_a", tu=Tu.MAIN,
    )  # fmt: skip
    plans_a = {
        ("pcie_a", "pcie_a"): RunPlan(ch0, shift=0, start=0, dual_unit=False, end=120),
        ("w_loc", "w_loc"): RunPlan(
            make_choice(8 << 20), shift=0, start=2, dual_unit=False, end=10
        ),
        ("sh_a", "sh_a"): RunPlan(ch0, shift=0, start=10, dual_unit=False, end=25),
        ("w_small", "w_small"): RunPlan(
            make_choice(512 << 10), shift=0, start=1, dual_unit=False, end=3
        ),
        ("w_med", "w_med"): RunPlan(
            make_choice(8 << 20), shift=0, start=30, dual_unit=False, end=38
        ),
        ("w_big", "w_big"): RunPlan(
            make_choice(32 << 20), shift=0, start=40, dual_unit=False, end=70
        ),
        ("write_a", "write_a"): RunPlan(ch0, shift=0, start=120, dual_unit=False, end=125),
        ("post_a", "post_a"): RunPlan(ch0, shift=0, start=200, dual_unit=False, end=240),
    }
    ordered_a = order_bundles(
        ((pcie_a,), (w_small,), (w_loc,), (sh_a,), (w_med,), (w_big,), (write_a,), (post_a,)),
        plans_a,
    )
    binds_a = [st.bind for st in ordered_a if isinstance(st, Run)]
    assert binds_a.index("pcie_a") < binds_a.index("w_big") < binds_a.index("write_a")
    assert binds_a.index("w_big") < binds_a.index("w_med") < binds_a.index("w_small")
    assert binds_a.index("sh_a") < binds_a.index("write_a") < binds_a.index("post_a")

    pcie_b = Run(
        bind="pcie_b", op="LinkB", named="pcie_b", position=pos, operands=(),
        output="pcie_b", dma=Dma.PCIE,
    )  # fmt: skip
    sh_b = Run(
        bind="sh_b", op="SharedB", named="sh_b", position=pos, operands=(),
        output="sh_b", tu=Tu.MAIN,
    )  # fmt: skip
    write_b = Run(
        bind="write_b", op="WriteB", named="write_b", position=pos,
        operands=(Operand(name="pcie_b"), Operand(name="sh_b")), output="write_b", tu=Tu.MAIN,
    )  # fmt: skip
    w_next_big = Run(
        bind="w_next_big", op="Load", named="w_nb", position=shift_pos, operands=(),
        output="w_next_big", dma=Dma.TENSOR,
    )  # fmt: skip
    w_next_small = Run(
        bind="w_next_small", op="Load", named="w_ns", position=shift_pos, operands=(),
        output="w_next_small", dma=Dma.TENSOR,
    )  # fmt: skip
    w_next_late = Run(
        bind="w_next_late", op="Load", named="w_nl", position=shift_pos, operands=(),
        output="w_next_late", dma=Dma.TENSOR,
    )  # fmt: skip
    plans_b = {
        ("pcie_b", "pcie_b"): RunPlan(ch0, shift=0, start=0, dual_unit=False, end=120),
        ("sh_b", "sh_b"): RunPlan(ch0, shift=0, start=5, dual_unit=False, end=20),
        ("w_nb", "w_next_big"): RunPlan(
            make_choice(32 << 20), shift=1, start=30, dual_unit=False, end=60
        ),
        ("w_ns", "w_next_small"): RunPlan(
            make_choice(4 << 20), shift=1, start=121, dual_unit=False, end=124
        ),
        ("w_nl", "w_next_late"): RunPlan(
            make_choice(4 << 20), shift=1, start=125, dual_unit=False, end=130
        ),
        ("write_b", "write_b"): RunPlan(ch0, shift=0, start=120, dual_unit=False, end=125),
    }
    ordered_b = order_bundles(
        ((pcie_b,), (sh_b,), (w_next_big,), (w_next_small,), (w_next_late,), (write_b,)),
        plans_b,
    )
    binds_b = [st.bind for st in ordered_b if isinstance(st, Run)]
    assert binds_b.index("pcie_b") < binds_b.index("w_next_big") < binds_b.index("write_b")
    assert binds_b.index("w_next_big") < binds_b.index("w_next_small") < binds_b.index("write_b")
    assert binds_b.index("write_b") < binds_b.index("w_next_late")


def test_nested_hybrid_each_shift_and_hoisted_weight_scope() -> None:
    """Nested `Block -> SubBlock -> Row -> Group` + `Row` solves, verifies, and keeps scope."""
    el = Pair(left=Symbol(symbol="RowCap", size=512), right=Broadcast(size=64))
    hbm_in = HbmTensor(name="streams_in", scalar=Scalar.BF16, chip=Broadcast(size=2), element=el)
    ar = (("Row", IteratorKind.PARALLEL),)
    g_pos = (Index(var="b"), Index(var="g"))
    rt_pos = (Index(var="b"), Index(var="g"), Index(var="rt"))
    pg_pos = (Index(var="b"), Index(var="g"), Index(var="rt"), Index(var="pg"))
    rq_pos = (Index(var="b"), Index(var="rq"))

    r_sub_lx = Run(
        bind="s_x", op="LoadAct", named="sub_load_x", position=rt_pos,
        operands=(Operand(name="streams_in"),), output="s_x", axes=ar, dma=Dma.TENSOR,
    )  # fmt: skip
    r_sub_lw = Run(
        bind="s_w", op="LoadWt", named="sub_load_w", position=rt_pos,
        operands=(), output="s_w", dma=Dma.TENSOR,
    )  # fmt: skip
    r_sub_p = Run(
        bind="s_p", op="Contract", named="sub_proj", position=rt_pos,
        operands=(Operand(name="s_x"), Operand(name="s_w")), output="s_p", axes=ar, tu=Tu.MAIN,
    )  # fmt: skip
    r_grp_g = Run(
        bind="g_w", op="GatherWt", named="grp_gather", position=pg_pos,
        operands=(), output="g_w", dma=Dma.TENSOR,
    )  # fmt: skip
    r_grp_e = Run(
        bind="g_y", op="GroupExec", named="grp_exec", position=pg_pos,
        operands=(Operand(name="s_p"), Operand(name="g_w"), Operand(name="g_acc")),
        output="g_y", axes=ar, tu=Tu.MAIN,
    )  # fmt: skip
    e_grp = Each(
        axis="Group", tile=1, count="groups", var="pg", carry="g_acc",
        bind="s_grp_loop", init="Carry::zero()", result="g_y", body=(r_grp_g, r_grp_e),
    )  # fmt: skip
    r_sub_st = Run(
        bind="sub_out", op="StoreAct", named="sub_store", position=rt_pos,
        operands=(Operand(name="s_grp_loop"), Operand(name="streams_in")),
        output="sub_out", axes=ar, dma=Dma.TENSOR,
    )  # fmt: skip
    e_sub_row = Each(
        axis="Row", tile=64, count="rows", var="rt", carry="streams_in",
        bind="s_tile_out", init="streams_in", result="sub_out",
        body=(r_sub_lx, r_sub_lw, r_sub_p, e_grp, r_sub_st),
    )  # fmt: skip
    e_sub = Each(
        axis="SubBlock", tile=None, count="sub_blocks", var="g", carry="streams_in",
        bind="sub_blk_out", init="streams_in", result="s_tile_out", body=(e_sub_row,),
    )  # fmt: skip
    r_tail_lx = Run(
        bind="t_x", op="LoadAct", named="tail_load_x", position=rq_pos,
        operands=(Operand(name="sub_blk_out"),), output="t_x", axes=ar, dma=Dma.TENSOR,
    )  # fmt: skip
    r_tail_lw = Run(
        bind="t_w", op="LoadWt", named="tail_load_w", position=rq_pos,
        operands=(), output="t_w", dma=Dma.TENSOR,
    )  # fmt: skip
    r_tail_p = Run(
        bind="t_p", op="Contract", named="tail_proj", position=rq_pos,
        operands=(Operand(name="t_x"), Operand(name="t_w")), output="t_p", axes=ar, tu=Tu.MAIN,
    )  # fmt: skip
    r_tail_st = Run(
        bind="tail_out", op="StoreAct", named="tail_store", position=rq_pos,
        operands=(Operand(name="t_p"), Operand(name="sub_blk_out")),
        output="tail_out", axes=ar, dma=Dma.TENSOR,
    )  # fmt: skip
    e_tail_row = Each(
        axis="Row", tile=64, count="rows", var="rq", carry="sub_blk_out",
        bind="t_tile_out", init="sub_blk_out", result="tail_out",
        body=(r_tail_lx, r_tail_lw, r_tail_p, r_tail_st),
    )  # fmt: skip
    e_blk = Each(
        axis="Block", tile=None, count="blocks", var="b", carry="streams_in",
        bind="blk_out", init="streams_in", result="t_tile_out", body=(e_sub, e_tail_row),
    )  # fmt: skip
    sched = ScheduleIr(
        family="unit::nested_hybrid",
        chips=2,
        counts=(
            ("Block", "blocks", 10),
            ("SubBlock", "sub_blocks", 3),
            ("Row", "rows", 512),
            ("Group", "groups", 16),
        ),
        tensors=(
            hbm_in,
            dm_tensor("s_x", 65536),
            dm_tensor("s_w", 8 * 1024 * 1024),
            dm_tensor("s_p", 65536),
            dm_tensor("g_w", 4 * 1024 * 1024),
            dm_tensor("g_y", 65536),
            hbm_in.model_copy(update={"name": "sub_out"}),
            dm_tensor("t_x", 65536),
            dm_tensor("t_w", 8 * 1024 * 1024),
            dm_tensor("t_p", 65536),
            hbm_in.model_copy(update={"name": "tail_out"}),
        ),
        body=(e_blk,),
    )
    v_ir = VisaIr(
        "nested_hybrid",
        2,
        work.Graph(
            (
                work.Hbm("sub_load_x", 65536, 256, READ, work.Engine.TDMA),
                work.Hbm("sub_load_w", 8 * 1024 * 1024, 256, READ, work.Engine.TDMA),
                work.Dpe("sub_proj", 8 * 10**9, Scalar.F8E4M3, work.ComputeUnit.MAIN),
                work.Hbm("grp_gather", 4 * 1024 * 1024, 256, READ, work.Engine.TDMA),
                work.Dpe("grp_exec", 4 * 10**9, Scalar.F8E4M3, work.ComputeUnit.MAIN),
                work.Hbm("sub_store", 65536, 256, work.HbmDirection.WRITE, work.Engine.TDMA),
                work.Hbm("tail_load_x", 65536, 256, READ, work.Engine.TDMA),
                work.Hbm("tail_load_w", 8 * 1024 * 1024, 256, READ, work.Engine.TDMA),
                work.Dpe("tail_proj", 8 * 10**9, Scalar.F8E4M3, work.ComputeUnit.MAIN),
                work.Hbm("tail_store", 65536, 256, work.HbmDirection.WRITE, work.Engine.TDMA),
            ),
            (),
        ),
    )
    env = Envelope((AxisRange("Row", range(1, 513)),))
    tgt = Target(Machine(chips=2), Compiler(sram_reserve=0.125))
    out = solve(sched, v_ir, env, tgt, Duration.parse("5s"))
    assert isinstance(out, Optimal | Bounded)
    ver = verify(out, sched, v_ir, env, tgt)
    assert isinstance(ver, Ok), f"verify failed: {ver}"
    src = schedule.render(out.schedule)
    assert src.count("(") == src.count(")")
    assert "(First, g)" not in src
    assert "rt + Shift" not in src
    assert "rq + Shift" not in src

    bad_loop = ScheduleIr(
        family="unit::bad_loop",
        chips=1,
        counts=(("Block", "blocks", 2),),
        tensors=(dm_tensor("w", 4096),),
        body=(
            Run(
                bind="w_init",
                op="LoadWt",
                named="lw",
                position=(At(step=0), Index(var="g")),
                operands=(),
                output="w_init",
            ),  # fmt: skip
        ),
    )
    assert any("unbound loop var 'g'" in msg for msg in check_scope(bad_loop).messages)

    bad_next = ScheduleIr(
        family="unit::bad_next",
        chips=1,
        counts=(("Block", "blocks", 2), ("SubBlock", "subs", 2)),
        tensors=(hbm_in, dm_tensor("w", 4096), dm_tensor("y", 4096)),
        body=(
            Run(
                bind="w_next",
                op="LoadWt",
                named="lw",
                position=(At(step=0),),
                operands=(),
                output="w_next",
            ),  # fmt: skip
            Run(
                bind="y",
                op="Op",
                named="op",
                position=(At(step=0),),
                operands=(Operand(name="w"),),
                output="y",
            ),  # fmt: skip
        ),
    )
    assert any("unbound operand 'w'" in msg for msg in check_scope(bad_next).messages)

    bad_carry = ScheduleIr(
        family="unit::bad_carry",
        chips=1,
        counts=(("Block", "blocks", 2),),
        tensors=(hbm_in, dm_tensor("x", 4096), hbm_in.model_copy(update={"name": "out"})),
        body=(
            Run(
                bind="x_init",
                op="Load",
                named="lx",
                position=(At(step=0),),
                operands=(Operand(name="streams_in"),),
                output="x_init",
            ),  # fmt: skip
            Each(
                axis="Block",
                tile=None,
                count="blocks",
                var="b",
                carry="x",
                bind="blk",
                init="x_init",
                result="out",
                body=(
                    Run(
                        bind="out",
                        op="Store",
                        named="st",
                        position=(Index(var="b"),),
                        operands=(Operand(name="x"),),
                        output="out",
                    ),
                ),  # fmt: skip
            ),
        ),
    )
    assert any("carry residency mismatch" in msg for msg in check_scope(bad_carry).messages)
    assert g_pos[0].var == "b"


def test_branch_else_body_preserved_in_loops_and_shift() -> None:
    """`loops.collect_sites`, `collect_shifted`, and `is_shifted_each` traverse `else_body`."""
    run_then = Run(
        bind="a_next", op="OpA", named="op_a", position=(Index(var="l", shift=1),),
        operands=(), output="a_next", dma=Dma.TENSOR,
    )  # fmt: skip
    run_else = Run(
        bind="b_next", op="OpB", named="op_b", position=(Index(var="l", shift=1),),
        operands=(), output="b_next", dma=Dma.TENSOR,
    )  # fmt: skip
    branch = Branch(
        axis="Row",
        threshold=32,
        reason=CapacityReason(resource=work.MemorySpace.DM, limit=65536),
        then_body=(run_then,),
        else_body=(run_else,),
    )
    sites, _, _ = loops.collect_sites((branch,))
    assert {site.run.named for site in sites} == {"op_a", "op_b"}

    shifted = collect_shifted((branch,), {}, "l")
    assert {item.run.bind for item in shifted} == {"a_next", "b_next"}

    inner = Each(
        axis="Sub", tile=None, count="subs", var="s", carry="()",
        bind="sub_out", init="()", result="()", body=(branch,),
    )  # fmt: skip
    choice_zero = Choice(
        ChoiceId(0), Tu.MAIN, MemoryContention.UNCONTENDED, work.MemorySpace.DM, 1, False, 1, (), 64
    )
    plans_both = {
        ("op_a", "a"): RunPlan(choice_zero, shift=1, start=0, dual_unit=False, end=10),
        ("op_b", "b"): RunPlan(choice_zero, shift=0, start=0, dual_unit=False, end=10),
    }
    assert not is_shifted_each(inner, plans_both)
    plans_all = {
        ("op_a", "a"): RunPlan(choice_zero, shift=1, start=0, dual_unit=False, end=10),
        ("op_b", "b"): RunPlan(choice_zero, shift=1, start=0, dual_unit=False, end=10),
    }
    assert is_shifted_each(inner, plans_all)


def test_order_bundles_pcie_preempts_shifted_compute_and_dma() -> None:
    """`PdmaMethod` launches ahead of ready `shift=1` compute and `shift=1` TDMA loads."""
    pos1 = (Index(var="l", shift=1),)
    ch0 = Choice(
        ChoiceId(0),
        work.ComputeUnit.MAIN,
        MemoryContention.UNCONTENDED,
        work.MemorySpace.DM,
        1,
        False,
        1,
        (ShapeCost(Interval.ZERO),),
    )
    w_hc = Run(
        bind="w_hc_next", op="LoadHc", named="w_hc", position=pos1, operands=(),
        output="w_hc_next", dma=Dma.TENSOR,
    )  # fmt: skip
    prod = Run(
        bind="prod_next", op="ProdOp", named="prod", position=pos1, operands=(),
        output="prod_next", tu=Tu.MAIN,
    )  # fmt: skip
    sib = Run(
        bind="sib_next", op="SiblingComp", named="sib", position=pos1, operands=(),
        output="sib_next", tu=Tu.MAIN,
    )  # fmt: skip
    pcie = Run(
        bind="pcie_next", op="PcieLink", named="pcie", position=pos1,
        operands=(Operand(name="prod_next"),), output="pcie_next", dma=Dma.PCIE,
    )  # fmt: skip
    bar = Run(
        bind="bar_next", op="Barrier", named="bar", position=pos1,
        operands=(Operand(name="pcie_next"), Operand(name="sib_next")),
        output="bar_next", tu=Tu.MAIN,
    )  # fmt: skip
    plans_eq = {
        ("w_hc", "w_hc"): RunPlan(ch0, shift=1, start=100, dual_unit=False, end=105),
        ("prod", "prod"): RunPlan(ch0, shift=1, start=0, dual_unit=False, end=100),
        ("sib", "sib"): RunPlan(ch0, shift=1, start=100, dual_unit=False, end=120),
        ("pcie", "pcie"): RunPlan(ch0, shift=1, start=100, dual_unit=False, end=210),
        ("bar", "bar"): RunPlan(ch0, shift=1, start=210, dual_unit=False, end=215),
    }
    ordered_eq = order_bundles(((w_hc,), (prod,), (sib,), (pcie,), (bar,)), plans_eq)
    binds_eq = [s.bind for s in ordered_eq if isinstance(s, Run)]
    assert binds_eq.index("pcie_next") < binds_eq.index("sib_next") < binds_eq.index("bar_next")
    assert binds_eq.index("pcie_next") < binds_eq.index("w_hc_next")

    plans_early = {
        **plans_eq,
        ("sib", "sib"): RunPlan(ch0, shift=1, start=95, dual_unit=False, end=115),
        ("w_hc", "w_hc"): RunPlan(ch0, shift=1, start=98, dual_unit=False, end=102),
    }
    ordered_early = order_bundles(((w_hc,), (prod,), (sib,), (pcie,), (bar,)), plans_early)
    binds_early = [s.bind for s in ordered_early if isinstance(s, Run)]
    assert binds_early.index("pcie_next") < binds_early.index("sib_next")
    assert binds_early.index("pcie_next") < binds_early.index("w_hc_next")


def test_pipelined_each_count_decrement_and_tie_breaker() -> None:
    """`1+n+1` cuts decrement `Each` counts while period ties prefer pure weight prefetch."""
    l_pos = (Index(var="l"),)
    r_w0 = Run(
        bind="w0", op="LoadW0", named="w0", position=l_pos, operands=(), output="w0", dma=Dma.TENSOR
    )
    r_m0 = Run(
        bind="a0", op="Stage0", named="m0", position=l_pos,
        operands=(Operand(name="h"), Operand(name="w0")), output="a0", tu=Tu.MAIN,
    )  # fmt: skip
    r_w1 = Run(
        bind="w1", op="LoadW1", named="w1", position=l_pos, operands=(), output="w1", dma=Dma.TENSOR
    )
    r_m1 = Run(
        bind="h_next", op="Stage1", named="m1", position=l_pos,
        operands=(Operand(name="a0"), Operand(name="w1")), output="h_next", tu=Tu.MAIN,
    )  # fmt: skip
    layer = Each(
        axis="Layer", tile=None, count="layers", var="l",
        carry="h", bind="layer_out", init="h", result="h_next", body=(r_w0, r_m0, r_w1, r_m1),
    )  # fmt: skip
    sched = ScheduleIr(
        family="unit::tie_wp",
        chips=1,
        counts=(("Layer", "layers", 8),),
        tensors=(
            dm_tensor("h", 4096),
            dm_tensor("w0", 4096),
            dm_tensor("a0", 4096),
            dm_tensor("w1", 4096),
            dm_tensor("h_next", 4096),
        ),
        body=(layer,),
    )
    v_ir = VisaIr(
        "tie_wp",
        1,
        work.Graph(
            (
                work.Hbm("w0", 4 * 1024 * 1024, 256, READ, work.Engine.TDMA),
                work.Dpe("m0", 20 * 10**9, Scalar.F8E4M3, work.ComputeUnit.MAIN),
                work.Hbm("w1", 4 * 1024 * 1024, 256, READ, work.Engine.TDMA),
                work.Dpe("m1", 20 * 10**9, Scalar.F8E4M3, work.ComputeUnit.MAIN),
            ),
            (),
        ),
    )
    m, env = Machine(), Envelope(())
    out = solve(sched, v_ir, env, m, Duration.parse("5s"))
    assert isinstance(out, Optimal | Bounded)
    assert isinstance(verify(out, sched, v_ir, env, m), Ok)
    prog = build(sched, v_ir, env, m)
    shifts = {
        prog.parameters.operations[d.operation].named: d.shift
        for d in out.certificate.regimes[0].assignment.operations
    }
    assert shifts["m0"] == 0 and shifts["m1"] == 0
    src = schedule.render(out.schedule)
    assert "(Last,)" not in src
    assert "scope.each::<Layer, _, _>(layers," in src
    assert "saturating_sub" not in src
    each_node = next(s for s in out.schedule.body if isinstance(s, Each))
    assert each_node.trip_offset == 0

    tiled_cut = Each(
        axis="Row", tile=16, count="rows", var="t", carry="h", bind="row_out",
        init="h", result="h_next", body=(r_m0,), trip_offset=-1,
    )  # fmt: skip
    tiled_sched = ScheduleIr(
        family="unit::tiled_dec",
        chips=1,
        counts=(("Row", "rows", 64),),
        tensors=(dm_tensor("h", 4096), dm_tensor("w0", 4096), dm_tensor("a0", 4096)),
        body=(tiled_cut,),
    )
    tiled_src = schedule.render(tiled_sched)
    assert "ValidCount::new(rows.get().saturating_sub(16), rows.name())" in tiled_src
    assert ScheduleIr.model_validate_json(tiled_sched.model_dump_json()) == tiled_sched


def test_order_bundles_pcie_window_tdma_before_sibling_and_sub_after_tdma() -> None:
    """Open `PdmaMethod` windows emit ready `TdmaMethod` before sibling `MAIN` and `SUB`."""
    position = (Index(var="l"),)
    shifted_position = (Index(var="l", shift=1),)

    def make_choice(dm_bytes: int, unit: work.ComputeUnit = work.ComputeUnit.MAIN) -> Choice:
        return Choice(
            ChoiceId(0),
            unit,
            MemoryContention.UNCONTENDED,
            work.MemorySpace.DM,
            1,
            False,
            1,
            (ShapeCost(Interval.ZERO, out_dm=dm_bytes),),
        )

    zero_choice = make_choice(0)
    pcie_run = Run(
        bind="pcie_run", op="LinkPcie", named="pcie_run", position=position, operands=(),
        output="pcie_run", dma=Dma.PCIE,
    )  # fmt: skip
    local_load = Run(
        bind="local_load", op="LoadLocal", named="local_load", position=position, operands=(),
        output="local_load", dma=Dma.TENSOR,
    )  # fmt: skip
    sibling_main = Run(
        bind="sibling_main", op="SiblingMain", named="sibling_main", position=position,
        operands=(Operand(name="local_load"),), output="sibling_main", tu=Tu.MAIN,
    )  # fmt: skip
    large_load = Run(
        bind="large_load", op="LoadLarge", named="large_load", position=position, operands=(),
        output="large_load", dma=Dma.TENSOR,
    )  # fmt: skip
    medium_load = Run(
        bind="medium_load", op="LoadMedium", named="medium_load", position=position, operands=(),
        output="medium_load", dma=Dma.TENSOR,
    )  # fmt: skip
    shifted_load = Run(
        bind="shifted_load_next", op="LoadShifted", named="shifted_load",
        position=shifted_position, operands=(), output="shifted_load_next", dma=Dma.TENSOR,
    )  # fmt: skip
    barrier_run = Run(
        bind="barrier_run", op="WriteBarrier", named="barrier_run", position=position,
        operands=(Operand(name="pcie_run"), Operand(name="sibling_main")),
        output="barrier_run", tu=Tu.MAIN,
    )  # fmt: skip
    window_plans = {
        ("pcie_run", "pcie_run"): RunPlan(zero_choice, shift=0, start=0, dual_unit=False, end=160),
        ("local_load", "local_load"): RunPlan(
            make_choice(8 << 20), shift=0, start=0, dual_unit=False, end=8
        ),
        ("sibling_main", "sibling_main"): RunPlan(
            zero_choice, shift=0, start=8, dual_unit=False, end=108
        ),
        ("large_load", "large_load"): RunPlan(
            make_choice(32 << 20), shift=0, start=20, dual_unit=False, end=50
        ),
        ("medium_load", "medium_load"): RunPlan(
            make_choice(8 << 20), shift=0, start=12, dual_unit=False, end=20
        ),
        ("shifted_load", "shifted_load"): RunPlan(
            make_choice(16 << 20), shift=1, start=50, dual_unit=False, end=65
        ),
        ("barrier_run", "barrier_run"): RunPlan(
            zero_choice, shift=0, start=160, dual_unit=False, end=165
        ),
    }
    ordered_window = order_bundles(
        (
            (pcie_run,),
            (local_load,),
            (sibling_main,),
            (medium_load,),
            (large_load,),
            (shifted_load,),
            (barrier_run,),
        ),
        window_plans,
    )
    window_binds = [step.bind for step in ordered_window if isinstance(step, Run)]
    assert window_binds == [
        "pcie_run",
        "local_load",
        "large_load",
        "shifted_load_next",
        "medium_load",
        "sibling_main",
        "barrier_run",
    ]

    early_sibling = sibling_main.model_copy(update={"operands": ()})
    early_plans = {
        ("pcie_run", "pcie_run"): RunPlan(
            zero_choice, shift=0, start=100, dual_unit=False, end=220
        ),
        ("sibling_main", "sibling_main"): RunPlan(
            zero_choice, shift=0, start=10, dual_unit=False, end=30
        ),
        ("shifted_load", "shifted_load"): RunPlan(
            make_choice(32 << 20), shift=1, start=130, dual_unit=False, end=160
        ),
        ("barrier_run", "barrier_run"): RunPlan(
            zero_choice, shift=0, start=220, dual_unit=False, end=225
        ),
    }
    ordered_early = order_bundles(
        ((early_sibling,), (pcie_run,), (shifted_load,), (barrier_run,)), early_plans
    )
    early_binds = [step.bind for step in ordered_early if isinstance(step, Run)]
    assert early_binds == ["pcie_run", "shifted_load_next", "sibling_main", "barrier_run"]

    sub_choice = make_choice(0, work.ComputeUnit.SUB)
    sub_direct = Run(
        bind="sub_stage", op="StageSub", named="sub_stage", position=position, operands=(),
        output="sub_stage", tu=Tu.SUB,
    )  # fmt: skip
    sub_switch = Run(
        bind="sub_switch", op="StageSwitch", named="sub_switch", position=position, operands=(),
        output="sub_switch", exec_method=SwitchMethod(tu=Tu.SUB, switch=Forwarding()),
    )  # fmt: skip
    tdma_load = Run(
        bind="tdma_load", op="LoadAct", named="tdma_load", position=position, operands=(),
        output="tdma_load", dma=Dma.TENSOR,
    )  # fmt: skip
    tdma_late = Run(
        bind="tdma_late", op="LoadLate", named="tdma_late", position=position, operands=(),
        output="tdma_late", dma=Dma.TENSOR,
    )  # fmt: skip
    consumer_main = Run(
        bind="consumer_main", op="Consume", named="consumer_main", position=position,
        operands=(Operand(name="sub_stage"), Operand(name="tdma_load")),
        output="consumer_main", tu=Tu.MAIN,
    )  # fmt: skip
    late_consumer = Run(
        bind="late_consumer", op="ConsumeLate", named="late_consumer", position=position,
        operands=(Operand(name="consumer_main"), Operand(name="tdma_late")),
        output="late_consumer", tu=Tu.MAIN,
    )  # fmt: skip
    sub_plans = {
        ("sub_stage", "sub_stage"): RunPlan(sub_choice, shift=0, start=0, dual_unit=False, end=10),
        ("tdma_load", "tdma_load"): RunPlan(
            make_choice(8 << 20), shift=0, start=5, dual_unit=False, end=25
        ),
        ("tdma_late", "tdma_late"): RunPlan(
            make_choice(8 << 20), shift=0, start=8, dual_unit=False, end=16
        ),
        ("consumer_main", "consumer_main"): RunPlan(
            zero_choice, shift=0, start=50, dual_unit=False, end=80
        ),
        ("late_consumer", "late_consumer"): RunPlan(
            zero_choice, shift=0, start=120, dual_unit=False, end=140
        ),
    }
    ordered_sub = order_bundles(
        ((sub_direct,), (tdma_load,), (tdma_late,), (consumer_main,), (late_consumer,)),
        sub_plans,
    )
    sub_binds = [step.bind for step in ordered_sub if isinstance(step, Run)]
    assert sub_binds.index("tdma_load") < sub_binds.index("sub_stage")
    assert sub_binds.index("sub_stage") < sub_binds.index("tdma_late")

    switch_consumer = consumer_main.model_copy(
        update={"operands": (Operand(name="sub_switch"), Operand(name="tdma_load"))}
    )
    switch_plans = {
        ("sub_switch", "sub_switch"): RunPlan(
            sub_choice, shift=0, start=0, dual_unit=False, end=10
        ),
        ("tdma_load", "tdma_load"): RunPlan(
            make_choice(8 << 20), shift=0, start=5, dual_unit=False, end=25
        ),
        ("consumer_main", "consumer_main"): RunPlan(
            zero_choice, shift=0, start=50, dual_unit=False, end=80
        ),
    }
    ordered_switch = order_bundles(((sub_switch,), (tdma_load,), (switch_consumer,)), switch_plans)
    switch_binds = [step.bind for step in ordered_switch if isinstance(step, Run)]
    assert switch_binds == ["tdma_load", "sub_switch", "consumer_main"]


def test_render_shift_carry_scaled_and_sequencer_calls() -> None:
    """`render()` keeps Shift DM carries out of `forward`, emits single `Scaled`, and `call`s."""
    hbm_el = Pair(left=Symbol(symbol="Row", size=512), right=Broadcast(size=64))
    x_hbm = HbmTensor(name="x", scalar=Scalar.BF16, chip=ONE, element=hbm_el)
    st_hbm = HbmTensor(name="state", scalar=Scalar.F32, chip=ONE, element=Broadcast(size=64))
    w_init = Run(
        bind="w_init", op="Transfer", named="w_init", position=(At(step=0),), operands=(),
        output="w_init", outputs=("w_init", "w_scales_init"), call="load", leaf="wt",
        type_args=("WtDm",), dma=Dma.TENSOR,
    )  # fmt: skip
    r_ld = Run(
        bind="h",
        op="LoadRow",
        named="ld",
        position=(Index(var="b"),),
        operands=(Operand(name="x"),),
        output="h",
        call="run_at",
        type_args=("Tile64",),
        dma=Dma.TENSOR,
    )
    r_mm = Run(
        bind="y", op="Contract", named="mm", position=(Index(var="b"),),
        operands=(Operand(name="h"), Operand(name="w")), output="y",
        call="run2", type_args=("OutDm<Tile64>",), tu=Tu.MAIN,
    )  # fmt: skip
    r_use = Run(
        bind="z", op="Update", named="upd", position=(Index(var="b"),),
        operands=(Operand(name="y"), Operand(name="state")), output="z",
        call="run2", type_args=("Tile64",), tu=Tu.MAIN,
    )  # fmt: skip
    r_st = Run(
        bind="x_out", op="StoreRow", named="st", position=(Index(var="b"),),
        operands=(Operand(name="z"), Operand(name="x")), output="x_out",
        call="run2_at", type_args=("Tile64",), dma=Dma.TENSOR,
    )  # fmt: skip
    w_next = Run(
        bind="w_next", op="Transfer", named="w_next", position=(Index(var="b", shift=1),),
        operands=(), output="w_next", outputs=("w_next", "w_scales_next"), call="load", leaf="wt",
        type_args=("WtDm",), dma=Dma.TENSOR,
    )  # fmt: skip
    loop = Each(
        axis="Block", tile=None, count="blocks", var="b", carry="(x, w)", bind="(b_out, _)",
        init="(x, w_init)", result="(x_out, w_next)", body=(r_ld, r_mm, r_use, r_st, w_next),
    )  # fmt: skip
    sched = ScheduleIr(
        family="unit::hybrid",
        chips=1,
        counts=(("Block", "blocks", 4),),
        tensors=(
            x_hbm,
            st_hbm,
            dm_tensor("w", 4096),
            dm_tensor("w_scales", 256, Scalar.F32),
            dm_tensor("h", 4096),
            dm_tensor("y", 4096),
            dm_tensor("z", 4096),
            x_hbm.model_copy(update={"name": "x_out"}),
        ),
        body=(w_init, loop),
    )
    src = schedule.render(sched)
    sig = src.split("-> S::Handle<mapping::OutputHbm>", 1)[0]
    assert "pub fn forward<S: Sequencer<Model = Model>>(" in sig
    assert "use super::layout::*;" in src
    assert "w: S::Handle<" not in sig
    assert "w_scales: S::Handle<" not in sig
    assert "x: S::Handle<mapping::OutputHbm>" in sig
    assert "state: S::Handle<mapping::StateHbm>" in sig
    assert 'let w_init = scope.load::<"wt", _, WtDm, _>((First,));' in src
    assert 'let w_next = block_scope.load::<"wt", _, WtDm, _>((b + Shift::<1>,));' in src
    assert "(w_init, w_scales_init)" not in src
    assert "(w_next, w_scales_next)" not in src
    assert "block_scope.run_at((b,), LoadRow::<Tile64>::new(), &x)" in src
    assert "block_scope.run2((b,), Contract::<OutDm<Tile64>>::new(), &h, &w)" in src
    assert "block_scope.run2_at((b,), StoreRow::<Tile64>::new(), &z, &x)" in src


def test_multiblock_envelope_verify_and_hierarchy_period_floor() -> None:
    """Multi-block `Envelope` `verify()` and multi-block `Shape` `hierarchy()` match 1 period."""
    el = Pair(left=Symbol(symbol="Row", size=512), right=Broadcast(size=64))
    hbm = HbmTensor(name="x", scalar=Scalar.BF16, chip=ONE, element=el)
    ar = (("Row", IteratorKind.PARALLEL),)
    p_sub = (Index(var="b"), Index(var="g"), Index(var="t"))
    p_tail = (Index(var="b"), Index(var="t"))
    r_s1 = Run(
        bind="w1", op="LoadWt", named="w1", position=(Index(var="b"), Index(var="g")),
        operands=(), output="w1", dma=Dma.TENSOR,
    )  # fmt: skip
    r_s2 = Run(
        bind="y1", op="MM", named="m1", position=p_sub, operands=(Operand(name="w1"),),
        output="y1", axes=ar, tu=Tu.MAIN,
    )  # fmt: skip
    r_t1 = Run(
        bind="w2", op="LoadWt", named="w2", position=(Index(var="b"),), operands=(), output="w2",
        dma=Dma.TENSOR,
    )  # fmt: skip
    r_t2 = Run(
        bind="y2", op="MM", named="m2", position=p_tail, operands=(Operand(name="w2"),),
        output="y2", axes=ar, tu=Tu.MAIN,
    )  # fmt: skip
    e_sub_row = Each(
        axis="Row", tile=64, count="rows", var="t", carry="x", bind="sr", init="x",
        result="y1", body=(r_s1, r_s2),
    )  # fmt: skip
    e_sub = Each(
        axis="GdnSub", tile=None, count="gdn_subs", var="g", carry="x", bind="sg", init="x",
        result="sr", body=(e_sub_row,),
    )  # fmt: skip
    e_tail_row = Each(
        axis="Row", tile=64, count="rows", var="t", carry="sg", bind="tr", init="sg",
        result="y2", body=(r_t1, r_t2),
    )  # fmt: skip
    e_blk = Each(
        axis="Block", tile=None, count="blocks", var="b", carry="x", bind="bo", init="x",
        result="tr", body=(e_sub, e_tail_row),
    )  # fmt: skip
    sched = ScheduleIr(
        family="unit::multiblock",
        chips=2,
        counts=(("Block", "blocks", 16), ("GdnSub", "gdn_subs", 3), ("Row", "rows", 512)),
        tensors=(
            hbm,
            dm_tensor("w1", 1024 * 1024),
            dm_tensor("y1", 4096),
            dm_tensor("w2", 1024 * 1024),
            dm_tensor("y2", 4096),
        ),  # fmt: skip
        body=(e_blk,),
    )
    v_ir = VisaIr(
        "multiblock",
        2,
        work.Graph(
            (
                work.Hbm("w1", 2 * 1024 * 1024, 256, READ, work.Engine.TDMA),
                work.Dpe("m1", 8 * 10**9, Scalar.F8E4M3, work.ComputeUnit.MAIN),
                work.Hbm("w2", 2 * 1024 * 1024, 256, READ, work.Engine.TDMA),
                work.Dpe("m2", 8 * 10**9, Scalar.F8E4M3, work.ComputeUnit.MAIN),
            ),
            (),
        ),
    )
    m = Machine(chips=2)
    env = Envelope((
        AxisRange("Block", range(16, 17)),
        AxisRange("GdnSub", range(3, 4)),
        AxisRange("Row", range(1, 513)),
    ))  # fmt: skip
    out = solve(sched, v_ir, env, m, Duration.parse("3s"))
    assert isinstance(out, Optimal | Bounded)
    ver = verify(out, sched, v_ir, env, m)
    assert isinstance(ver, Ok), f"multi-block verify failed: {ver}"

    hier = hierarchy(
        sched,
        v_ir,
        Shape((("Block", 10), ("GdnSub", 3), ("Row", 1))),
        m,
        Duration.parse("3s"),
    )
    assert isinstance(hier, Ok), f"multi-block hierarchy failed: {hier}"


def test_dead_branch_pruning_and_inner_index_hoist_guard() -> None:
    """Dead inner `Branch` folds on sub-envelopes and inner-index `Run`s are never hoisted."""
    r_small = Run(
        bind="s_out", op="SmallOp", named="small_op", position=(Index(var="t"),), operands=(),
        output="s_out", axes=(("Row", IteratorKind.PARALLEL),), tu=Tu.MAIN,
    )  # fmt: skip
    r_large = Run(
        bind="l_out", op="LargeOp", named="large_op", position=(Index(var="t"),), operands=(),
        output="l_out", axes=(("Row", IteratorKind.PARALLEL),), tu=Tu.MAIN,
    )  # fmt: skip
    br = Branch(
        axis="Row", threshold=32,
        reason=CrossoverReason(low_label="Row<=32", high_label="Row>32"),
        then_body=(Each(axis="Row", tile=32, count="rows", var="t", carry="()", body=(r_small,)),),
        else_body=(Each(axis="Row", tile=64, count="rows", var="t", carry="()", body=(r_large,)),),
    )  # fmt: skip
    sched_br = ScheduleIr(
        family="unit::prune_br", chips=1, counts=(("Row", "rows", 64),),
        tensors=(dm_tensor("s_out", 4096), dm_tensor("l_out", 4096)), body=(br,),
    )  # fmt: skip
    v_br = VisaIr(
        "prune_br",
        1,
        work.Graph(
            (
                work.Dpe("small_op", 4 * 10**9, Scalar.F8E4M3, work.ComputeUnit.MAIN),
                work.Dpe("large_op", 8 * 10**9, Scalar.F8E4M3, work.ComputeUnit.MAIN),
            ),
            (),
        ),
    )
    env_br = Envelope((AxisRange("Row", range(1, 65)),))
    out_br = solve(sched_br, v_br, env_br, Machine(), Duration.parse("3s"))
    assert isinstance(out_br, Optimal | Bounded)
    assert isinstance(verify(out_br, sched_br, v_br, env_br, Machine()), Ok)

    r_pg = Run(
        bind="g_w", op="LoadGroup", named="lg", position=(Index(var="t"), Index(var="pg")),
        operands=(), output="g_w", axes=(), dma=Dma.TENSOR,
    )  # fmt: skip
    r_pg_c = Run(
        bind="g_y", op="ExecGroup", named="eg", position=(Index(var="t"), Index(var="pg")),
        operands=(Operand(name="g_w"),), output="g_y", axes=(("Row", IteratorKind.PARALLEL),),
        tu=Tu.MAIN,
    )  # fmt: skip
    e_pg = Each(axis="PairGroup", tile=None, count="pgs", var="pg", carry="()", body=(r_pg, r_pg_c))
    e_row = Each(axis="Row", tile=64, count="rows", var="t", carry="()", body=(e_pg,))
    sites, _, _ = loops.collect_sites((e_row,), (("Row", "rows", 512), ("PairGroup", "pgs", 16)))
    pg_site = next(s for s in sites if s.run.named == "lg")
    assert pg_site.hoist_kind == loops.HoistKind.NONE


def test_one_trip_tile_elision_preserves_first_coord_for_indexed_calls() -> None:
    """Eliding a 1-trip tiled `Each` replaces `t` with `First` (`At<0>`) only on `*_at` calls."""
    el_hbm = Pair(left=Symbol(symbol="Row", size=8), right=Broadcast(size=64))
    x_hbm = HbmTensor(name="x", scalar=Scalar.BF16, chip=ONE, element=el_hbm)
    st_hbm = HbmTensor(name="kv", scalar=Scalar.BF16, chip=ONE, element=Broadcast(size=64))
    ar = (("Row", IteratorKind.PARALLEL),)
    pos3 = (Index(var="b"), Index(var="g"), Index(var="t"))
    r_ld = Run(
        bind="ld_row", op="LoadRow<Tile8>", named="ld_row", position=pos3,
        operands=(Operand(name="x"),), output="ld_row", axes=ar, dma=Dma.TENSOR, call="run_at",
    )  # fmt: skip
    r_wt = Run(
        bind="wt_0", op="LoadWt", named="wt_0", position=(Index(var="b"), Index(var="g")),
        operands=(), output="wt_0", dma=Dma.TENSOR, call="load", leaf="wt", type_args=("WtDm",),
    )  # fmt: skip
    r_nm = Run(
        bind="norm_1", op="Norm", named="norm_1", position=pos3,
        operands=(Operand(name="ld_row"), Operand(name="wt_0")), output="norm_1", axes=ar,
        tu=Tu.MAIN, call="run2",
    )  # fmt: skip
    r_at = Run(
        bind="attn_2", op="Attn<Tile8>", named="attn_2", position=pos3,
        operands=(Operand(name="norm_1"), Operand(name="kv")), output="attn_2", axes=ar,
        tu=Tu.MAIN, call="run4_at",
    )  # fmt: skip
    r_st = Run(
        bind="st_row", op="StoreRow<Tile8>", named="st_row", position=pos3,
        operands=(Operand(name="attn_2"), Operand(name="x")), output="st_row", axes=ar,
        dma=Dma.TENSOR, call="run2_at",
    )  # fmt: skip
    e_row = Each(
        axis="Row", tile=8, count="rows", var="t", carry="x", bind="t_out", init="x",
        result="st_row", body=(r_ld, r_wt, r_nm, r_at, r_st),
    )  # fmt: skip
    e_sub = Each(
        axis="Sub", tile=None, count="subs", var="g", carry="x", bind="g_out", init="x",
        result="t_out", body=(e_row,),
    )  # fmt: skip
    e_blk = Each(
        axis="Block", tile=None, count="blocks", var="b", carry="x", bind="b_out", init="x",
        result="g_out", body=(e_sub,),
    )  # fmt: skip
    sched = ScheduleIr(
        family="unit::indexed_elide",
        chips=1,
        counts=(("Block", "blocks", 2), ("Sub", "subs", 3), ("Row", "rows", 8)),
        tensors=(
            x_hbm,
            st_hbm,
            dm_tensor("ld_row", 512),
            dm_tensor("wt_0", 512),
            dm_tensor("norm_1", 512),
            dm_tensor("attn_2", 512),
            x_hbm.model_copy(update={"name": "st_row"}),
        ),  # fmt: skip
        body=(e_blk,),
    )
    v_ir = VisaIr(
        "indexed_elide",
        1,
        work.Graph(
            (
                work.Hbm("ld_row", 1024, 256, READ, work.Engine.TDMA),
                work.Hbm("wt_0", 4096, 256, READ, work.Engine.TDMA),
                work.Dpe("norm_1", 10**7, Scalar.BF16, work.ComputeUnit.MAIN),
                work.Dpe("attn_2", 10**7, Scalar.BF16, work.ComputeUnit.MAIN),
                work.Hbm("st_row", 1024, 256, work.HbmDirection.WRITE, work.Engine.TDMA),
            ),
            (),
        ),
    )
    env = Envelope((AxisRange("Row", range(1, 9)),))
    out = solve(sched, v_ir, env, Machine(), Duration.parse("3s"))
    assert isinstance(out, Optimal | Bounded)
    assert isinstance(verify(out, sched, v_ir, env, Machine()), Ok)
    src = schedule.render(out.schedule)
    assert "run_at((b, g, First), LoadRow::<Tile8>::new(), &x)" in src
    assert "run4_at((b, g, First), Attn::<Tile8>::new(), &norm_1, &kv)" in src
    assert "run2_at((b, g, First), StoreRow::<Tile8>::new(), &attn_2, &x)" in src
    assert "run2((b, g), Norm::new(), &ld_row, &wt_0)" in src
    assert 'load::<"wt", _, WtDm, _>((b, g))' in src


def test_fission_with_one_trip_collapse_omits_unused_split_params() -> None:
    """Collapsing 1-trip fissioned loops never leaks synthetic `*_p1` HBM handles into `forward`."""
    el_hbm = Pair(left=Symbol(symbol="Row", size=8), right=Broadcast(size=64))
    x_hbm = HbmTensor(name="x", scalar=Scalar.BF16, chip=ONE, element=el_hbm)
    ar = (("Row", IteratorKind.PARALLEL),)
    pos = (Index(var="t"),)
    r_ld = Run(
        bind="ld_0", op="LoadRow::<Tile8>", named="ld_0", position=pos,
        operands=(Operand(name="x"),), output="ld_0", axes=ar, dma=Dma.TENSOR,
        role=OpRole.LOAD, call="run_at",
    )  # fmt: skip
    r_mid = Run(
        bind="mid_1", op="PhaseOne::<Tile8>", named="mid_1", position=pos,
        operands=(Operand(name="ld_0"),), output="mid_1", axes=ar, tu=Tu.MAIN, call="run",
    )  # fmt: skip
    r_end = Run(
        bind="end_2", op="PhaseTwo::<Tile8>", named="end_2", position=pos,
        operands=(Operand(name="mid_1"),), output="end_2", axes=ar, tu=Tu.MAIN, call="run",
    )  # fmt: skip
    r_st = Run(
        bind="st_3", op="StoreRow::<Tile8>", named="st_3", position=pos,
        operands=(Operand(name="end_2"), Operand(name="x")), output="st_3", axes=ar,
        dma=Dma.TENSOR, role=OpRole.STORE, call="run2_at",
    )  # fmt: skip
    loop = Each(
        axis="Row", tile=8, count="rows", var="t", carry="x", bind="t_out", init="x",
        result="st_3", body=(r_ld, r_mid, r_end, r_st),
    )  # fmt: skip
    sched = ScheduleIr(
        family="unit::fission_collapse",
        chips=1,
        counts=(("Row", "rows", 8),),
        tensors=(
            x_hbm,
            dm_tensor("ld_0", 512),
            dm_tensor("mid_1", 512),
            dm_tensor("end_2", 512),
            x_hbm.model_copy(update={"name": "st_3"}),
        ),  # fmt: skip
        body=(loop,),
    )
    fiss = fission.apply_fission(sched, ("mid_1",))
    assert fiss is not None
    assert any(t.name == "t_out_p1" for t in fiss.tensors)
    v_ir = VisaIr(
        "fission_collapse",
        1,
        work.Graph(
            (
                work.Hbm("ld_0", 1024, 256, READ, work.Engine.TDMA),
                work.Dpe("mid_1", 10**7, Scalar.BF16, work.ComputeUnit.MAIN),
                work.Dpe("end_2", 10**7, Scalar.BF16, work.ComputeUnit.MAIN),
                work.Hbm("st_3", 1024, 256, work.HbmDirection.WRITE, work.Engine.TDMA),
            ),
            (),
        ),
    )
    env = Envelope((AxisRange("Row", range(1, 9)),))
    prog = build(fiss, v_ir, env, Machine(), BuildOptions(floor_schedule=sched))
    sol = solve_region(prog, Duration.parse("3s"))
    assert isinstance(sol, RegionSolution)
    emitted = apply_assignment(fiss, prog, sol.assignment)
    assert all(t.name != "t_out_p1" for t in emitted.tensors)
    src = schedule.render(emitted)
    sig = src.split("-> S::Handle<mapping::OutputHbm>", 1)[0]
    assert "t_out_p1" not in sig
    assert "x: S::Handle<mapping::OutputHbm>" in sig


def test_empty_visa_hoist_enforces_dm_limit_and_per_slice_sram() -> None:
    """Empty-`VisaIr` weight hoisting enforces per-chip `dm_limit` and per-slice SRAM ceiling."""
    ch2 = Symbol(symbol="ChipAxis", size=2)
    cl2 = Symbol(symbol="Cl", size=2)
    sl256 = Broadcast(size=256)
    el_hbm = Pair(left=Symbol(symbol="Row", size=128), right=Broadcast(size=64))
    x_hbm = HbmTensor(name="x", scalar=Scalar.BF16, chip=ch2, element=el_hbm)
    ar = (("Row", IteratorKind.PARALLEL),)
    wt_specs = (
        ("w_a", 98304, 3072),
        ("w_b", 65536, 2048),
        ("w_c", 139264, 4352),
        ("w_d", 139264, 4352),
        ("w_e", 163840, 5120),
    )
    tensors: list[DmTensor | HbmTensor] = [x_hbm]
    body_runs: list[Run] = []
    prev = "x"
    for name, el_b, sc_b in wt_specs:
        tensors.append(
            DmTensor(
                name=name,
                scalar=Scalar.F8E4M3,
                chip=ch2,
                cluster=cl2,
                slice=sl256,
                element=Broadcast(size=el_b),
            )  # fmt: skip
        )
        tensors.append(
            DmTensor(
                name=f"{name}_scales",
                scalar=Scalar.F32,
                chip=ch2,
                cluster=cl2,
                slice=sl256,
                element=Broadcast(size=sc_b // 4),
            )  # fmt: skip
        )
        body_runs.append(
            Run(
                bind=name,
                op=f"Load_{name}",
                named=name,
                position=(Index(var="b"),),
                operands=(),
                output=name,
                dma=Dma.TENSOR,
            )  # fmt: skip
        )
        act_nm = f"act_{name}"
        tensors.append(
            DmTensor(
                name=act_nm,
                scalar=Scalar.BF16,
                chip=ch2,
                cluster=cl2,
                slice=sl256,
                element=Pair(left=Symbol(symbol="Tile64", size=64), right=Broadcast(size=16)),
            )
        )
        body_runs.append(
            Run(
                bind=act_nm,
                op="Compute<Tile64>",
                named=act_nm,
                position=(Index(var="b"), Index(var="t")),
                operands=(Operand(name=prev), Operand(name=name)),
                output=act_nm,
                axes=ar,
                tu=Tu.MAIN,
            )  # fmt: skip
        )
        prev = act_nm
    loop = Each(
        axis="Row", tile=64, count="rows", var="t", carry="x", bind="t_out", init="x",
        result=prev, body=tuple(body_runs),
    )  # fmt: skip
    outer = Each(
        axis="Block", tile=None, count="blocks", var="b", carry="x", bind="b_out", init="x",
        result="t_out", body=(loop,),
    )  # fmt: skip
    sched = ScheduleIr(
        family="unit::empty_hoist",
        chips=2,
        counts=(("Block", "blocks", 4), ("Row", "rows", 128)),
        tensors=tuple(tensors),
        body=(outer,),
    )
    empty_v = VisaIr("empty", 2, work.Graph((), (), ()))
    target = Target(Machine(), Compiler(sram_reserve=0.5))
    env = Envelope((AxisRange("Row", range(1, 129)),))
    out = solve(sched, empty_v, env, target, Duration.parse("3s"))
    assert isinstance(out, Optimal | Bounded)
    assert isinstance(verify(out, sched, empty_v, env, target), Ok)
    dm_lim = target.compiler.dm_limit(target.machine)
    sl_lim = target.compiler.slice_dm_limit(target.machine)
    for reg in out.certificate.regimes:
        prog = build(
            loops.prune_branches(sched, reg.envelope), empty_v, reg.envelope, target,
            BuildOptions(floor_schedule=sched),
        )  # fmt: skip
        hoisted_dm = sum(
            prog.parameters.choices[d.operation][int(d.choice)].costs[-1].out_dm
            for d in reg.assignment.operations
            if prog.parameters.choices[d.operation][int(d.choice)].hoisted
        )
        hoisted_sl = sum(
            prog.parameters.choices[d.operation][int(d.choice)].costs[-1].slice_dm
            for d in reg.assignment.operations
            if prog.parameters.choices[d.operation][int(d.choice)].hoisted
        )
        assert hoisted_dm <= dm_lim
        assert hoisted_sl <= sl_lim


def test_visa_join_resolves_reordered_and_branched_source_bindings(tmp_path: Path) -> None:
    """`VisaIr.join(runs)` resolves reordered multi-branch `.rs` bindings without positional zip."""
    rs_file = tmp_path / "gen_sched.rs"
    rs_file.write_text(
        "\n".join(
            (
                "pub fn forward() {",
                "    // arm 1 (small tile, reordered)",
                "    let act_ld = scope.run_at((b, First), LoadAct::<Tile8>::new(), &x);",
                '    let wt_ld = scope.load::<"wt", _, WtDm, _>((b,));',
                "    let mm_op = scope.run2((b,), Contract::<Tile8>::new(), &act_ld, &wt_ld);",
                "    // arm 2 (large tile, reordered)",
                "    let act_ld = scope.run_at((b, First), LoadAct::<Tile32>::new(), &x);",
                '    let wt_ld = scope.load::<"wt", _, WtDm, _>((b,));',
                "    let mm_op = scope.run2((b,), Contract::<Tile32>::new(), &act_ld, &wt_ld);",
                "}",
            )
        )
        + "\n",
        encoding="utf-8",
    )
    o_a1, o_w1, o_m1 = f"{rs_file}:3", f"{rs_file}:4", f"{rs_file}:5"
    o_a2, o_w2, o_m2 = f"{rs_file}:7", f"{rs_file}:8", f"{rs_file}:9"
    items = (
        work.Hbm(o_a1, 163_840, 256, READ, work.Engine.TDMA),
        work.Hbm(o_w1, 32_440_320, 256, READ, work.Engine.TDMA),
        work.Dpe(o_m1, 10**8, Scalar.F8E4M3, work.ComputeUnit.MAIN),
        work.Hbm(o_a2, 655_360, 256, READ, work.Engine.TDMA),
        work.Hbm(o_w2, 32_440_320, 256, READ, work.Engine.TDMA),
        work.Dpe(o_m2, 4 * 10**8, Scalar.F8E4M3, work.ComputeUnit.MAIN),
    )
    spans = tuple((CallerSpan(str(rs_file), int(it.origin.rsplit(":", 1)[1])),) for it in items)
    lives = (
        DmLive(o_a2, 655_360, 655_360, 1, 3, (o_m2,), ("Tile32",)),
        DmLive(o_w2, 32_440_320, 32_440_320, 2, 3, (o_m2,), ("Hidden",)),
        DmLive(o_m2, 45_957_120, 45_957_120, 3, 3, (o_m2,), ("Tile32",)),
    )
    raw_v = VisaIr(
        "gen_sched",
        2,
        work.Graph(items, ()),
        spans,
        {o_a2: 655_360, o_w2: 32_440_320, o_m2: 45_957_120},
        {o_a2: 655_360, o_w2: 32_440_320, o_m2: 0},
        lives,
    )
    runs = (
        Run(bind="wt_ld", op="LoadWt", named="wt_ld", position=(), operands=(), output="wt_ld",
            dma=Dma.TENSOR, call="load", leaf="wt"),
        Run(bind="act_ld", op="LoadAct", named="act_ld", position=(), operands=(), output="act_ld",
            dma=Dma.TENSOR, call="run_at"),
        Run(bind="mm_op", op="Contract", named="mm_op", position=(),
            operands=(Operand(name="act_ld"), Operand(name="wt_ld")), output="mm_op", tu=Tu.MAIN),
    )  # fmt: skip
    joined = raw_v.join(runs)
    assert joined.origin_peak_dm["wt_ld"] == 32_440_320
    assert joined.origin_peak_dm["act_ld"] == 655_360
    assert joined.origin_peak_dm["mm_op"] == 45_957_120
    assert len(joined.by_origin("wt_ld")) == 1
    assert len(joined.by_origin("act_ld")) == 1
    assert len(joined.by_origin("mm_op")) == 1


def test_contract_padded_slice_reduce_scratchpad_rejects_tile128_oom(tmp_path: Path) -> None:
    """Inter-slice `Tu` reduction scratchpad scales by tile ratio and rejects `Tile128` OOM."""
    ca_part = {
        "Pair": {
            "left": {
                "Stride": {"inner": {"Symbol": {"symbol": "OutDim", "size": 4352}}, "stride": 1088}
            },
            "right": {
                "Padding": {
                    "inner": {
                        "Stride": {
                            "inner": {"Symbol": {"symbol": "RedDim", "size": 5120}},
                            "stride": 128,
                        }
                    },
                    "padding": 64,
                    "kind": "Top",
                }
            },
        }
    }
    out_part = {
        "Pair": {
            "left": {
                "Stride": {"inner": {"Symbol": {"symbol": "OutDim", "size": 4352}}, "stride": 1088}
            },
            "right": {
                "Padding": {"inner": {"Broadcast": {"size": 1}}, "padding": 64, "kind": "Top"}
            },
        }
    }
    out_in_slice = {
        "Pair": {
            "left": {"Symbol": {"symbol": "Tile8", "size": 8}},
            "right": {
                "Modulo": {"inner": {"Symbol": {"symbol": "OutDim", "size": 4352}}, "modulo": 1088}
            },
        }
    }
    visa_doc = {
        "functions": {
            "contract_oom": {
                "body": [
                    {
                        "metadata": {"origin": "mm_gate"},
                        "kind": {
                            "TensorOp": {
                                "Tu": {
                                    "args": {
                                        "is_main_context": True,
                                        "output_element_type": "Bfloat16",
                                        "output_shape": {
                                            "region": "Sram",
                                            "mappings": {
                                                "Chip": {
                                                    "Symbol": {"symbol": "ChipAxis", "size": 2}
                                                },
                                                "Cluster": {"Symbol": {"symbol": "Cl", "size": 2}},
                                                "Partitioning": out_part,
                                                "InSlice": out_in_slice,
                                            },
                                        },
                                        "contraction_args": {
                                            "input_element_type": "Float8e4m3",
                                            "computation_shape": {
                                                "region": "Trf",
                                                "mappings": {
                                                    "Chip": {
                                                        "Symbol": {"symbol": "ChipAxis", "size": 2}
                                                    },
                                                    "Cluster": {
                                                        "Symbol": {"symbol": "Cl", "size": 2}
                                                    },
                                                    "Partitioning": ca_part,
                                                    "InSlice": {
                                                        "Pair": {
                                                            "left": {
                                                                "Symbol": {
                                                                    "symbol": "Tile8",
                                                                    "size": 8,
                                                                }
                                                            },
                                                            "right": {
                                                                "Broadcast": {"size": 139264}
                                                            },
                                                        }
                                                    },
                                                },
                                            },
                                            "output_shape": {
                                                "region": "Sram",
                                                "mappings": {
                                                    "Chip": {
                                                        "Symbol": {"symbol": "ChipAxis", "size": 2}
                                                    },
                                                    "Cluster": {
                                                        "Symbol": {"symbol": "Cl", "size": 2}
                                                    },
                                                    "Partitioning": ca_part,
                                                    "InSlice": out_in_slice,
                                                },
                                            },
                                        },
                                    },
                                    "inputs": {},
                                    "output": 1,
                                }
                            }
                        },
                    }
                ]
            }
        },
        "launches": [["contract_oom", {"chip": 2}]],
    }
    v_path = tmp_path / "contract_oom.visa.json"
    v_path.write_text(json.dumps(visa_doc), encoding="utf-8")
    loaded = visa.load(v_path)
    assert isinstance(loaded, Ok)
    v_ir = loaded.value
    assert v_ir.origin_peak_dm["mm_gate"] >= 8 * 1088 * 4 * 512

    ch2, cl2 = Symbol(symbol="ChipAxis", size=2), Symbol(symbol="Cl", size=2)
    sl_out = Padding(
        inner=Stride(inner=Symbol(symbol="OutDim", size=4352), stride=32),
        padding=256,
        padding_kind=PaddingKind.TOP,
    )
    out_dm = DmTensor(
        name="mm_gate",
        scalar=Scalar.BF16,
        chip=ch2,
        cluster=cl2,
        slice=sl_out,
        element=Pair(
            left=Symbol(symbol="Tile64", size=64),
            right=Modulo(inner=Symbol(symbol="OutDim", size=4352), modulo=32),
        ),
    )
    r_mm = Run(
        bind="mm_gate", op="Contract::<Tile64>", named="mm_gate", position=(Index(var="t"),),
        operands=(), output="mm_gate", axes=(("Row", IteratorKind.PARALLEL),), tu=Tu.MAIN,
    )  # fmt: skip
    sched = ScheduleIr(
        family="unit::contract_oom",
        chips=2,
        counts=(("Row", "rows", 128),),
        tensors=(out_dm,),
        body=(Each(axis="Row", tile=64, count="rows", var="t", carry="()", body=(r_mm,)),),
    )
    env = Envelope((AxisRange("Row", range(1, 129)),))
    target = Target(Machine(), Compiler(sram_reserve=0.125))
    prog = build(sched, v_ir, env, target)
    dm_lim = target.compiler.dm_limit(target.machine)
    t128_dm = [
        c.costs[-1].out_dm + c.costs[-1].scratch_dm
        for c in prog.parameters.choices[0]
        if c.tile == 128
    ]
    assert t128_dm and min(t128_dm) >= 285_212_672 > dm_lim
    out = solve(sched, v_ir, env, target, Duration.parse("3s"))
    assert isinstance(out, Optimal | Bounded)
    assert isinstance(verify(out, sched, v_ir, env, target), Ok)
    for reg in out.certificate.regimes:
        assert all(tile < 128 for _, tile in reg.assignment.tiles)


def test_hybrid_warmstart_unlocks_large_tile_and_hoist_under_dm_cap() -> None:
    """Multi-loop hybrid DAG with DM-tight weights unlocks `Tile32`/`Tile64` + hoist in budget."""
    one, ch2, cl2 = Broadcast(size=1), Symbol(symbol="ChipAxis", size=2), Broadcast(size=2)
    sl256 = Broadcast(size=256)
    x_hbm = HbmTensor(
        name="x", scalar=Scalar.BF16, chip=ch2,
        element=Pair(left=Symbol(symbol="Row", size=512), right=Broadcast(size=5120)),
    )  # fmt: skip
    w_a = DmTensor(
        name="w_a", scalar=Scalar.F8E4M3, chip=ch2, cluster=cl2, slice=sl256,
        element=Broadcast(size=32768),
    )  # fmt: skip
    w_b = DmTensor(
        name="w_b", scalar=Scalar.F8E4M3, chip=ch2, cluster=cl2, slice=sl256,
        element=Broadcast(size=131072),
    )  # fmt: skip
    act_a = DmTensor(
        name="act_a", scalar=Scalar.BF16, chip=ch2, cluster=cl2, slice=sl256,
        element=Pair(left=Symbol(symbol="Tile64", size=64), right=Broadcast(size=64)),
    )  # fmt: skip
    act_b = DmTensor(
        name="act_b", scalar=Scalar.BF16, chip=ch2, cluster=cl2, slice=sl256,
        element=Pair(left=Symbol(symbol="Tile64", size=64), right=Broadcast(size=64)),
    )  # fmt: skip
    ar = (("Row", IteratorKind.PARALLEL),)
    r_wa = Run(
        bind="w_a", op="LoadA", named="w_a", position=(Index(var="b"), Index(var="g")),
        operands=(), output="w_a", dma=Dma.TENSOR,
    )  # fmt: skip
    r_ca = Run(
        bind="act_a", op="ProjA::<Tile64>", named="proj_a",
        position=(Index(var="b"), Index(var="g"), Index(var="t")),
        operands=(Operand(name="x"), Operand(name="w_a")), output="act_a", axes=ar, tu=Tu.MAIN,
    )  # fmt: skip
    r_sa = Run(
        bind="s_a", op="StoreA::<Tile64>", named="store_a",
        position=(Index(var="b"), Index(var="g"), Index(var="t")),
        operands=(Operand(name="act_a"), Operand(name="x")), output="x", axes=ar, dma=Dma.TENSOR,
    )  # fmt: skip
    r_wb = Run(
        bind="w_b", op="LoadB", named="w_b", position=(Index(var="b"),),
        operands=(), output="w_b", dma=Dma.TENSOR,
    )  # fmt: skip
    r_cb = Run(
        bind="act_b", op="ProjB::<Tile64>", named="proj_b",
        position=(Index(var="b"), Index(var="t")),
        operands=(Operand(name="g_out"), Operand(name="w_b")), output="act_b", axes=ar, tu=Tu.MAIN,
    )  # fmt: skip
    r_sb = Run(
        bind="s_b", op="StoreB::<Tile64>", named="store_b",
        position=(Index(var="b"), Index(var="t")),
        operands=(Operand(name="act_b"), Operand(name="g_out")),
        output="x", axes=ar, dma=Dma.TENSOR,
    )  # fmt: skip
    loop_a = Each(
        axis="Row", tile=64, count="rows", var="t", carry="x", result="s_a",
        bind="t_a", init="x", body=(r_wa, r_ca, r_sa),
    )  # fmt: skip
    loop_g = Each(
        axis="Sub", tile=None, count="subs", var="g", carry="x", result="t_a",
        bind="g_out", init="x", body=(loop_a,),
    )  # fmt: skip
    loop_b = Each(
        axis="Row", tile=64, count="rows", var="t", carry="g_out", result="s_b",
        bind="t_b", init="g_out", body=(r_wb, r_cb, r_sb),
    )  # fmt: skip
    top = Each(
        axis="Block", tile=None, count="blocks", var="b", carry="x", result="t_b",
        bind="b_out", init="x", body=(loop_g, loop_b),
    )  # fmt: skip
    sched = ScheduleIr(
        family="unit::hybrid_warmstart", chips=2,
        counts=(("Block", "blocks", 4), ("Sub", "subs", 3), ("Row", "rows", 512)),
        tensors=(x_hbm, w_a, w_b, act_a, act_b), body=(top,),
    )  # fmt: skip
    v_ir = VisaIr(
        "hybrid_ws", 2,
        work.Graph(
            (
                work.Hbm("w_a", 16 * 1024 * 1024, 256, work.HbmDirection.READ, work.Engine.TDMA),
                work.Dpe("proj_a", 2 * 10**8, Scalar.F8E4M3, work.ComputeUnit.MAIN),
                work.Hbm("store_a", 163840, 256, work.HbmDirection.WRITE, work.Engine.TDMA),
                work.Hbm("w_b", 64 * 1024 * 1024, 256, work.HbmDirection.READ, work.Engine.TDMA),
                work.Dpe("proj_b", 4 * 10**8, Scalar.F8E4M3, work.ComputeUnit.MAIN),
                work.Hbm("store_b", 163840, 256, work.HbmDirection.WRITE, work.Engine.TDMA),
            ),
            (),
        ),
        origin_peak_dm={"proj_a": 140 * 1024 * 1024, "proj_b": 140 * 1024 * 1024},
    )  # fmt: skip
    env = Envelope(
        (
            AxisRange("Block", range(1, 2)),
            AxisRange("Sub", range(3, 4)),
            AxisRange("Row", range(1, 513)),
        )
    )
    target = Target(Machine(chips=2), Compiler(sram_reserve=0.125))
    out = solve(sched, v_ir, env, target, Duration.parse("6s"))
    assert isinstance(out, Optimal | Bounded)
    assert isinstance(verify(out, sched, v_ir, env, target), Ok)
    hi_reg = out.certificate.regimes[-1]
    max_tile = max(tile for ax, tile in hi_reg.assignment.tiles if ax == "Row")
    assert max_tile >= 32
    assert one.size == 1
