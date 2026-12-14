"""Regression tests for multi-output runs, sound pipelining, strict fit, and relaxation."""

from __future__ import annotations

import json
import time
from dataclasses import replace
from pathlib import Path

import pytest

from furiosa_opt_scheduler import cli
from furiosa_opt_scheduler.cost import Shape
from furiosa_opt_scheduler.ir import RlIr, ScheduleIr, VisaIr, rl, schedule, work
from furiosa_opt_scheduler.ir.mapping import Broadcast, Pair, Scalar, Symbol
from furiosa_opt_scheduler.ir.rl import SingleLoop, UnsupportedLoop
from furiosa_opt_scheduler.ir.rl.schema import RlSchema
from furiosa_opt_scheduler.ir.schedule import (
    At,
    Dma,
    Each,
    Index,
    IteratorKind,
    Operand,
    OpRole,
    Run,
    Tu,
)
from furiosa_opt_scheduler.ir.schedule.layout import DmTensor, HbmTensor, TrfTensor
from furiosa_opt_scheduler.ir.visa.span import CallerSpan, pick_callsite
from furiosa_opt_scheduler.machine import Duration, Interval, Machine, MemoryContention
from furiosa_opt_scheduler.refine import fit, measure
from furiosa_opt_scheduler.result import Err, Ok
from furiosa_opt_scheduler.search import (
    AxisRange,
    Bounded,
    Envelope,
    Optimal,
    ProvenInfeasible,
    RelaxSpec,
    relax,
    solve,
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
)
from furiosa_opt_scheduler.search.program.assignment import modulo_bounds
from furiosa_opt_scheduler.search.program.loops import tile_candidates
from furiosa_opt_scheduler.search.solver.synthesize import apply_assignment
from furiosa_opt_scheduler.search.solver.synthesize.order import RunPlan, order_bundles
from furiosa_opt_scheduler.search.solver.synthesize.pipeline import ShiftedRun, pipeline_each
from furiosa_opt_scheduler.search.verify import check_assignment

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
    """`schedule.render` emits `Carry::zero()` for default carries and `Sequencer<R>` bounds."""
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
    assert "pub fn forward<S: Sequencer<RowCap>>(" in src_hbm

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
    assert "pub fn forward<S: Sequencer<Row>>" in capsys.readouterr().out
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
        replace(dec, shift=1) if dec.operation in (i0, i1) else dec
        for dec in reg.assignment.operations
    )
    starts, ends = list(st.starts), list(st.ends)
    d0 = ends[i0].to_ticks() - starts[i0].to_ticks()
    d1 = ends[i1].to_ticks() - starts[i1].to_ticks()
    starts[i0], ends[i0] = Duration.from_ticks(0), Duration.from_ticks(d0)
    starts[i1], ends[i1] = Duration.from_ticks(d0), Duration.from_ticks(d0 + d1)
    assert ends[i1].to_ticks() <= starts[i_att].to_ticks()
    outer_sh = [
        0 if prog.parameters.operations[i].inner_shift else bad_ops[i].shift
        for i in range(len(bad_ops))
    ]
    pro, epi = modulo_bounds(
        st.period.to_ticks(), [v.to_ticks() for v in starts], [v.to_ticks() for v in ends], outer_sh
    )
    bad_st = replace(
        st,
        starts=tuple(starts),
        ends=tuple(ends),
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
