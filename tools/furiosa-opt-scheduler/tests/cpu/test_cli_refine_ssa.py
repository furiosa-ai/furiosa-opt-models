"""TDD tests for v1 SSA CLI (`optimize`/`certify`/`analyze`/`refine`), RLIR scopes, and TSVs."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest

from furiosa_opt_scheduler import cli, cost, search
from furiosa_opt_scheduler.ir import mapping, rl, visa, work
from furiosa_opt_scheduler.ir import schedule as sc
from furiosa_opt_scheduler.ir.schedule.layout import DmTensor, HbmTensor
from furiosa_opt_scheduler.machine import Duration, Machine
from furiosa_opt_scheduler.refine import diff, error, fit, measure
from furiosa_opt_scheduler.result import Err, Ok

ONE = mapping.Broadcast(size=1)
BF16 = mapping.Scalar.BF16
BUDGET = Duration.parse("3s")


def make_ssa_pipeline() -> sc.SsaSchedule:
    """Builds a minimal 2-op v1 Typed SSA schedule (`op:0` TDMA load -> `op:1` Main contract)."""
    return sc.SsaSchedule(
        family="unit::ssa_cli_pipe",
        chips=1,
        inputs=(sc.ValId(0), sc.ValId(1)),
        outputs=(sc.ValId(5),),
        tensors={
            sc.ValId(0): DmTensor(
                name="x",
                scalar=BF16,
                chip=ONE,
                cluster=ONE,
                slice=ONE,
                element=mapping.Broadcast(size=4096),
            ),
            sc.ValId(1): HbmTensor(
                name="w_hbm",
                scalar=BF16,
                chip=ONE,
                element=mapping.Broadcast(size=4096),
            ),
            sc.ValId(2): DmTensor(
                name="x_cur",
                scalar=BF16,
                chip=ONE,
                cluster=ONE,
                slice=ONE,
                element=mapping.Broadcast(size=4096),
            ),
            sc.ValId(3): DmTensor(
                name="w",
                scalar=BF16,
                chip=ONE,
                cluster=ONE,
                slice=ONE,
                element=mapping.Broadcast(size=4096),
            ),
            sc.ValId(4): DmTensor(
                name="y",
                scalar=BF16,
                chip=ONE,
                cluster=ONE,
                slice=ONE,
                element=mapping.Broadcast(size=4096),
            ),
            sc.ValId(5): DmTensor(
                name="out",
                scalar=BF16,
                chip=ONE,
                cluster=ONE,
                slice=ONE,
                element=mapping.Broadcast(size=4096),
            ),
        },
        body=(
            sc.FoldStep(
                axis="Layer",
                start=sc.Start(axis="Layer"),
                end=sc.End(axis="Layer"),
                var="l",
                carries=(
                    sc.CarryEdge(
                        init=sc.ValId(0),
                        param=sc.ValId(2),
                        result=sc.ValId(4),
                        out=sc.ValId(5),
                    ),
                ),
                body=(
                    sc.OpStep(
                        id=sc.StepId(0),
                        op="Transfer",
                        method=sc.TdmaMethod(),
                        args=(
                            sc.TensorRef(val=sc.ValId(1)),
                            sc.IndexRef(index=sc.Loop(var="l")),
                        ),
                        outs=(sc.ValId(3),),
                    ),
                    sc.OpStep(
                        id=sc.StepId(1),
                        op="Contract",
                        method=sc.DirectMethod(tu=work.ComputeUnit.MAIN),
                        args=(
                            sc.TensorRef(val=sc.ValId(2)),
                            sc.TensorRef(val=sc.ValId(3)),
                            sc.IndexRef(index=sc.Loop(var="l")),
                        ),
                        outs=(sc.ValId(4),),
                    ),
                ),
            ),
        ),
    )


def write_scoped_visa(path: Path) -> Path:
    """Writes a `--dump-visa` JSON fixture with `Device::scope` `op:0` and `op:1` tags."""
    doc = {
        "launches": [["unit_pipe", {"chip": 1}]],
        "functions": {
            "unit_pipe": {
                "body": [
                    {
                        "metadata": {"operator": {"scopes": ["layer", "op:0"]}},
                        "kind": {
                            "TensorOp": {
                                "Dma": {
                                    "output": 10,
                                    "args": {
                                        "input_buffer_type": "Dram",
                                        "output_buffer_type": "Sram",
                                        "input_element_type": "BFloat16",
                                        "output_element_type": "BFloat16",
                                        "input_shape": {
                                            "region": "Dram",
                                            "mappings": {
                                                "InSlice": {"Broadcast": {"size": 20_971_520}}
                                            },
                                        },
                                        "output_shape": {
                                            "region": "Sram",
                                            "mappings": {
                                                "Cluster": {"Broadcast": {"size": 2}},
                                                "Partitioning": {"Broadcast": {"size": 256}},
                                                "InSlice": {"Broadcast": {"size": 40_960}},
                                            },
                                        },
                                    },
                                }
                            }
                        },
                    },
                    {
                        "metadata": {"operator": {"scopes": ["layer", "op:1"]}},
                        "kind": {
                            "TensorOp": {
                                "Tu": {
                                    "inputs": [10],
                                    "args": {
                                        "is_main_context": True,
                                        "contraction_args": {
                                            "input_element_type": "Float8e4m3",
                                            "computation_shape": {
                                                "region": "Dm",
                                                "mappings": {
                                                    "Cluster": {"Broadcast": {"size": 2}},
                                                    "Partitioning": {"Broadcast": {"size": 256}},
                                                    "InSlice": {"Broadcast": {"size": 10_000_000}},
                                                },
                                            },
                                        },
                                        "output_element_type": "BFloat16",
                                    },
                                }
                            }
                        },
                    },
                ]
            }
        },
    }
    path.write_text(json.dumps(doc), encoding="utf-8")
    return path


def write_scoped_rlir(
    path: Path,
    *,
    hbm_bytes: int = 41_943_040,
    extra_barrier: bool = False,
) -> Path:
    """Writes an `rlir-structure/v2` fixture carrying `scope`/`scopes` `op:{id}` tags."""
    cmds: list[dict[str, object]] = [
        {
            "path": "root/0",
            "context": "dma",
            "kind": "DmaCommand",
            "name": "dma_load",
            "scope": "op:0",
            "inputs": [],
            "outputs": [10],
            "work": {
                "kind": "hbm",
                "bytes": hbm_bytes,
                "burst": 256,
                "direction": "read",
                "channel": "tdma",
            },
        },
        {
            "path": "root/1",
            "context": "main",
            "kind": "TuExec",
            "name": "tu_contract",
            "scopes": ["layer", "op:1"],
            "inputs": [10],
            "outputs": [11],
            "work": {
                "kind": "dpe",
                "macs": 5_120_000_000,
                "dtype": "f8e4m3",
                "unit": "main",
            },
        },
    ]
    if extra_barrier:
        cmds.append(
            {
                "path": "root/2",
                "context": "main",
                "kind": "TuExec",
                "name": "tu_extra",
                "scope": "op:2",
                "inputs": [11],
                "outputs": [12],
                "work": {
                    "kind": "dpe",
                    "macs": 1_000_000,
                    "dtype": "f8e4m3",
                    "unit": "main",
                },
            }
        )
    doc = {
        "schema": "rlir-structure/v2",
        "function": "unit_pipe",
        "chips": 1,
        "tasks": 1,
        "pe_text_bytes": [2048],
        "commands": cmds,
    }
    path.write_text(json.dumps(doc), encoding="utf-8")
    return path


def make_scoped_trace_tsv(
    *,
    op0_cycles: int,
    op1_cycles: int,
    total_cycles: int,
    lost: int = 0,
    include_scopes: bool = True,
) -> str:
    """Builds a `FURIOSA_OPT_PROFILE=trace` TSV with two clusters and optional `scope=op:{id}`."""
    rec = 100 - lost
    s0 = "\tscope=op:0" if include_scopes else ""
    s1 = "\tscopes=layer/op:1" if include_scopes else ""
    rows = (
        f"attempted=100\tbegin_cycle=100000\tcluster=0\tdur={total_cycles}\t"
        f"end_cycle={100000 + total_cycles}\tkernel=unit_pipe\tkind=task\tname=Task\t"
        f"recorded={rec}",
        f"attempted=100\tbegin_cycle=900000\tcluster=1\tdur={total_cycles - 20}\t"
        f"end_cycle={900000 + total_cycles - 20}\tkernel=unit_pipe\tkind=task\tname=Task\t"
        f"recorded={rec}",
        f"begin_cycle=100010\tcluster=0\tdur={op0_cycles}\tend_cycle={100010 + op0_cycles}\t"
        f"kernel=unit_pipe\tkind=dma\tname=DMA{s0}",
        f"begin_cycle=900010\tcluster=1\tdur={max(1, op0_cycles - 10)}\t"
        f"end_cycle={900010 + max(1, op0_cycles - 10)}\tkernel=unit_pipe\tkind=dma\tname=DMA{s0}",
        f"begin_cycle={100010 + op0_cycles}\tcluster=0\tdur={op1_cycles}\t"
        f"end_cycle={100010 + op0_cycles + op1_cycles}\tkernel=unit_pipe\tkind=main\t"
        f"name=Renegade::TuExec{s1}",
    )
    return "\n".join(rows) + "\n"


def test_cli_optimize_and_certify_v1_ssa(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """CLI `optimize` emits certified v1 SSA JSON + 4-method Rust; `certify` rejects tampering."""
    ssa = make_ssa_pipeline()
    ssa_in = tmp_path / "in.schedule.json"
    ssa_in.write_text(ssa.model_dump_json(indent=2), encoding="utf-8")
    visa_path = write_scoped_visa(tmp_path / "pipe.visa.json")
    ssa_out = tmp_path / "out.schedule.json"
    rust_out = tmp_path / "out.rs"

    rc = cli.main(
        [
            "scheduler",
            "optimize",
            str(ssa_in),
            "--visa",
            str(visa_path),
            "--budget",
            "3s",
            "--axis",
            "Layer=4",
            "--ssa-out",
            str(ssa_out),
            "--rust-out",
            str(rust_out),
        ]
    )
    assert rc == cli.ExitCode.OK
    stdout = capsys.readouterr().out
    assert "pub fn forward<S: Sequencer" in stdout
    assert "s.fold::<" in stdout
    assert "s.op(" in stdout
    assert "run::<" not in stdout
    assert rust_out.read_text(encoding="utf-8") == stdout

    emitted_ssa = sc.SsaSchedule.model_validate_json(ssa_out.read_text(encoding="utf-8"))
    assert emitted_ssa.schema_version == 1
    assert emitted_ssa.family == ssa.family

    cert_rc = cli.main(
        [
            "scheduler",
            "certify",
            str(ssa_in),
            "--visa",
            str(visa_path),
            "--budget",
            "3s",
            "--axis",
            "Layer=4",
        ]
    )
    assert cert_rc == cli.ExitCode.OK
    cert_payload = json.loads(capsys.readouterr().out)
    assert cert_payload["optimal"] is True
    assert cert_payload["floor_ratio"] >= 1.0

    tampered = ssa.model_copy(update={"body": ()})
    tampered_path = tmp_path / "tampered.schedule.json"
    tampered_path.write_text(tampered.model_dump_json(indent=2), encoding="utf-8")
    bad_rc = cli.main(
        [
            "scheduler",
            "certify",
            str(ssa_in),
            "--candidate",
            str(tampered_path),
            "--visa",
            str(visa_path),
            "--budget",
            "3s",
            "--axis",
            "Layer=4",
        ]
    )
    assert bad_rc == cli.ExitCode.VERIFICATION_FAILED
    assert capsys.readouterr().err


def test_cli_analyze_v1_ssa_monotone_hierarchy(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """CLI `analyze` on v1 SSA returns monotone `F0 <= F1 <= F2 <= F3 <= F4 <= U`."""
    ssa_in = tmp_path / "in.schedule.json"
    ssa_in.write_text(make_ssa_pipeline().model_dump_json(indent=2), encoding="utf-8")
    visa_path = write_scoped_visa(tmp_path / "pipe.visa.json")

    rc = cli.main(
        [
            "scheduler",
            "analyze",
            str(ssa_in),
            "--visa",
            str(visa_path),
            "--budget",
            "3s",
            "--axis",
            "Layer=4",
            "--dm-scale",
            "2.0",
        ]
    )
    assert rc == cli.ExitCode.OK
    payload = json.loads(capsys.readouterr().out)
    stages = payload["hierarchy"]["stages"]
    assert [st["level"] for st in stages] == [
        "physical",
        "precedence",
        "engines",
        "memory",
        "allowed",
    ]
    lowers = [st["lower"]["microseconds"] for st in stages]
    primal = payload["hierarchy"]["primal"]["microseconds"]
    assert lowers == sorted(lowers)
    assert lowers[-1] <= primal + 1e-3
    assert payload["counterfactual"] is not None


def test_measure_trace_tsv_step_id_and_fallback() -> None:
    """`measure.parse` groups `scope=op:{id}` spans, handles legacy TSVs, and refuses drops."""
    tsv = make_scoped_trace_tsv(op0_cycles=68_000, op1_cycles=40_000, total_cycles=108_000)
    parsed = measure.parse(tsv)
    assert isinstance(parsed, Ok)
    meas = parsed.value
    assert meas.device == Duration(54.0)
    assert [(w.name, w.elapsed) for w in meas.windows] == [
        ("op:0", Duration(34.0)),
        ("op:1", Duration(20.0)),
    ]

    legacy_tsv = make_scoped_trace_tsv(
        op0_cycles=68_000, op1_cycles=40_000, total_cycles=108_000, include_scopes=False
    )
    legacy = measure.parse(legacy_tsv)
    assert isinstance(legacy, Ok)
    assert legacy.value.device == Duration(54.0)
    assert legacy.value.windows == ()

    dropped_tsv = make_scoped_trace_tsv(
        op0_cycles=68_000, op1_cycles=40_000, total_cycles=108_000, lost=3
    )
    dropped = measure.parse(dropped_tsv)
    assert isinstance(dropped, Err) and dropped.error.site == "lost_hits"


def test_rlir_scopes_and_cegis_refine_roundtrip(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """RLIR `op:{id}` scopes join through `diff`, `error`, `fit`, `classify`, and `solve`."""
    ssa = make_ssa_pipeline()
    ssa_path = tmp_path / "pipe.schedule.json"
    ssa_path.write_text(ssa.model_dump_json(indent=2), encoding="utf-8")
    visa_path = write_scoped_visa(tmp_path / "pipe.visa.json")
    rl_ok_path = write_scoped_rlir(tmp_path / "pipe_ok.rlir.json")
    rl_drift_path = write_scoped_rlir(
        tmp_path / "pipe_drift.rlir.json", hbm_bytes=50_000_000, extra_barrier=True
    )

    loaded_v = visa.load(visa_path)
    loaded_rl = rl.load(rl_ok_path)
    loaded_drift = rl.load(rl_drift_path)
    assert isinstance(loaded_v, Ok) and isinstance(loaded_rl, Ok) and isinstance(loaded_drift, Ok)
    assert [item.origin for item in loaded_rl.value.graph.items] == ["op:0", "op:1"]

    m = Machine()
    stage2 = diff.diff(ssa, loaded_v.value, m)
    assert not stage2.transfer_changes
    stage3_ok = diff.diff(loaded_v.value, loaded_rl.value, m)
    assert not stage3_ok.has_drift
    stage3_drift = diff.diff(loaded_v.value, loaded_drift.value, m)
    assert stage3_drift.extra_hbm == (diff.HbmExcess("op:0", 50_000_000 - 41_943_040),)
    assert stage3_drift.extra_barriers == (diff.BarrierExcess("op:2", "data"),)

    tl_rl = cost.estimate(loaded_rl.value, cost.Shape((("Step", 1),)), m)
    op0_iv = error.window_interval("op:0", tl_rl.spans)
    op1_iv = error.window_interval("op:1", tl_rl.spans)
    assert op0_iv is not None and op1_iv is not None

    tsv = make_scoped_trace_tsv(
        op0_cycles=int(round(op0_iv.midpoint.microseconds * 2000.0)),
        op1_cycles=int(round(op1_iv.midpoint.microseconds * 2000.0)),
        total_cycles=int(round(tl_rl.total.midpoint.microseconds * 2000.0)),
    )
    meas_res = measure.parse_trace(tsv, noise=Duration(2.0))
    assert isinstance(meas_res, Ok)
    meas = meas_res.value
    assert isinstance(error.refute(meas, tl_rl), Ok)

    fit_res = fit.fit(((loaded_rl.value, meas),), m)
    assert fit_res.explained
    assert fit_res.machine.chip.hbm.sequential.nominal <= m.chip.hbm.peak
    assert fit_res.machine.chip.cluster.pe.tu.dpe.fp8.nominal <= (m.chip.cluster.pe.tu.dpe.peak_fp8)

    env = search.Envelope((search.AxisRange("Layer", range(4, 5)),))
    re_solved = search.solve(sc.to_schedule_ir(ssa), loaded_v.value, env, fit_res.machine, BUDGET)
    assert isinstance(re_solved, search.Optimal | search.Bounded)
    assert isinstance(
        search.certify(re_solved, sc.to_schedule_ir(ssa), loaded_v.value, env, fit_res.machine), Ok
    )

    base_meas = replace(meas, device=Duration(meas.device.microseconds + 50.0))
    verdict = fit.classify(
        re_solved, fit.EditComparison(ssa, loaded_v.value, meas, base_meas), fit_res.machine
    )
    assert verdict.classification in (
        fit.Classification.COVERAGE_GAP,
        fit.Classification.SOLVER_GAP,
        fit.Classification.MACHINE_ERROR,
        fit.Classification.AMBIGUOUS,
        fit.Classification.WITHIN_NOISE,
    )

    trace_path = tmp_path / "trace.tsv"
    trace_path.write_text(tsv, encoding="utf-8")
    rc_diff = cli.main(["refiner", "diff", "--upper", str(ssa_path), "--lower", str(visa_path)])
    assert rc_diff == cli.ExitCode.OK
    assert not json.loads(capsys.readouterr().out)["transfer_changes"]

    rc_refine = cli.main(
        [
            "refiner",
            "refine",
            str(ssa_path),
            "--visa",
            str(visa_path),
            "--rlir",
            str(rl_ok_path),
            "--profile",
            str(trace_path),
            "--budget",
            "2s",
        ]
    )
    assert rc_refine in (cli.ExitCode.OK, cli.ExitCode.DRIFT_DETECTED)
    ref_out = json.loads(capsys.readouterr().out)
    assert ref_out["fit"]["machine"]["chips"] == 1
    assert "suboptimality" in ref_out

    rc_fit = cli.main(["refiner", "fit", "--rlir", str(rl_ok_path), "--profile", str(trace_path)])
    assert rc_fit in (cli.ExitCode.OK, cli.ExitCode.DRIFT_DETECTED)
    assert "explained" in json.loads(capsys.readouterr().out)

    rc_cls = cli.main(
        [
            "refiner",
            "classify",
            "--base",
            str(ssa_path),
            "--edited",
            str(ssa_path),
            "--visa",
            str(visa_path),
            "--base-profile",
            str(trace_path),
            "--edited-profile",
            str(trace_path),
        ]
    )
    assert rc_cls == cli.ExitCode.OK
    assert json.loads(capsys.readouterr().out)["classification"] == "within_noise"
