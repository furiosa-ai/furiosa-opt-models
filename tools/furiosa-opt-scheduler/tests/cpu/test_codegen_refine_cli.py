"""Unit tests for editable @generated Rust emission, 4-way CEGIS refine (S6), and 6-verb CLI."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from furiosa_opt_scheduler.api import SearchSpec, Source, load, refine, solve
from furiosa_opt_scheduler.cli import main as cli_main
from furiosa_opt_scheduler.ir.program import (
    Branch,
    BranchArm,
    ContractionShape,
    FrozenMapping,
    Op,
    OpRole,
    Program,
    Space,
    SsaError,
    TensorSpec,
)
from furiosa_opt_scheduler.search.codegen.emit import (
    emit_contraction_table,
    emit_generated_rust,
    parse_generated_rust,
    parse_rust_config,
)
from furiosa_opt_scheduler.search.codegen.refine import RefinementVerdict

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"


def _two_op_prog() -> Program:
    sh = ContractionShape(64, 512, 512)
    ts = {
        0: TensorSpec(
            0, "x", Space.HBM, "bf16", FrozenMapping({"Rows": 64, "K": 512}), 64 * 512 * 2
        ),
        1: TensorSpec(
            1,
            "w",
            Space.HBM,
            "bf16",
            FrozenMapping({"K": 512, "N": 512}),
            512 * 512 * 2,
            weight_bytes=512 * 512 * 2,
        ),
        2: TensorSpec(
            2,
            "mid",
            Space.DM,
            "bf16",
            FrozenMapping({"Rows": 64, "N": 512}),
            64 * 512 * 2,
            contraction=sh,
        ),
        3: TensorSpec(
            3, "y", Space.HBM, "bf16", FrozenMapping({"Rows": 64, "N": 512}), 64 * 512 * 2
        ),
    }
    ops = (
        Op("proj0", "proj", OpRole.PROJ, (0, 1), (2,), shape=sh),
        Op("norm0", "norm", OpRole.NORM, (2,), (3,)),
    )
    return Program("two_op", (0, 1), (3,), ops, FrozenMapping(ts))


def test_codegen_emits_active_branch_only_and_strict_parser_rejects_bad_configs() -> None:
    ts = {
        i: TensorSpec(i, f"t{i}", Space.DM, "bf16", FrozenMapping({"Rows": 64, "N": 64}), 8192)
        for i in range(4)
    }
    op_a = Op("active_op", "ve", OpRole.VE, (0,), (1,))
    op_b = Op("dead_op", "ve", OpRole.VE, (0,), (2,))
    prog = Program(
        "br_emit",
        (0,),
        (3,),
        (
            Branch(
                "b",
                (BranchArm("live", (op_a,), (1,), True), BranchArm("dead", (op_b,), (2,), False)),
                (3,),
                active_arm=0,
            ),
        ),
        FrozenMapping(ts),
    )
    sol = solve(prog)
    assert "active_op" in sol.generated_rust
    assert "dead_op" not in sol.generated_rust

    with pytest.raises(SsaError, match="empty"):
        parse_rust_config("   ")
    with pytest.raises(SsaError, match="missing required constants"):
        parse_rust_config('pub mod x { pub const OP: &str = "a"; }')
    dup_const = (
        'pub mod x { pub const OP: &str = "a"; pub const OP: &str = "b"; '
        'pub const CANDIDATE: &str = "c"; pub const TILE_ROWS: usize = 64; '
        "pub const BUFFERING: usize = 1; pub const SRAM_PAGES: usize = 1; "
        "pub const TRF_KIB: f64 = 1.0; pub const VRF_KIB: f64 = 1.0; }"
    )
    with pytest.raises(SsaError, match="duplicate or conflicting"):
        parse_rust_config(dup_const)


def test_refine_four_way_verdicts_and_custom_candidate_s6() -> None:
    prog = _two_op_prog()
    sol = solve(prog)
    assert "CONTRACTIONS: &[Contraction]" in emit_contraction_table(
        prog, sol.chosen, {op.name: () for op in prog.all_ops()}
    )

    # 1. Unchanged config -> ALREADY_OPTIMAL.
    r_opt = refine(prog, sol.chosen, sol.generated_rust)
    assert r_opt.verdict == RefinementVerdict.ALREADY_OPTIMAL

    # 2. Custom unknown CANDIDATE name with valid numeric fields -> MISSING_COVERAGE (S6 fix!).
    custom_ok = sol.generated_rust.replace(
        f'pub const CANDIDATE: &str = "{sol.chosen["proj0"]}";',
        'pub const CANDIDATE: &str = "custom_hand_fp8_indexer";',
        1,
    )
    r_miss = refine(prog, sol.chosen, custom_ok)
    assert r_miss.verdict == RefinementVerdict.MISSING_COVERAGE
    assert any("custom_hand_fp8_indexer" in m for m in r_miss.missing_ops)

    # 3. Custom edit exceeding SRAM_PAGES = 16 -> OVER_CONSTRAINED.
    over_lines = [
        "    pub const SRAM_PAGES: usize = 99;" if "SRAM_PAGES" in ln and i < 12 else ln
        for i, ln in enumerate(custom_ok.splitlines())
    ]
    r_over = refine(prog, sol.chosen, "\n".join(over_lines))
    assert r_over.verdict == RefinementVerdict.OVER_CONSTRAINED
    assert r_over.violated_guards

    # 4. In-domain slower candidate -> COST_MODEL_MISRANK.
    alt_cfg = sol.generated_rust.replace(
        f'pub const CANDIDATE: &str = "{sol.chosen["norm0"]}";',
        'pub const CANDIDATE: &str = "norm_hbm";',
        1,
    )
    alt_lines = [
        "    pub const SRAM_PAGES: usize = 1;" if ("SRAM_PAGES" in ln and i > 10) else ln
        for i, ln in enumerate(alt_cfg.splitlines())
    ]
    r_mis = refine(prog, sol.chosen, "\n".join(alt_lines))
    assert r_mis.verdict in (
        RefinementVerdict.COST_MODEL_MISRANK,
        RefinementVerdict.ALREADY_OPTIMAL,
    )


def test_cli_six_verbs_end_to_end(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    visa = str(FIXTURES / "matmul_4096.visa.json")
    rlir = str(FIXTURES / "decoder_layer.rlir.json")
    tr = str(FIXTURES / "decoder_layer.trace.tsv")
    cert_p = tmp_path / "cert.json"
    rust_p = tmp_path / "cfg.rs"

    assert cli_main(["estimate", rlir, "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["kind"] == "rlir"

    assert cli_main(["bound", visa, "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["lower_bound_us"] > 0.0

    assert (
        cli_main(
            [
                "solve",
                visa,
                "--exact",
                "--emit-cert",
                str(cert_p),
                "--emit-rust",
                str(rust_p),
                "--json",
            ]
        )
        == 0
    )
    assert json.loads(capsys.readouterr().out)["verified"] is True

    assert cli_main(["verify", visa, "--cert", str(cert_p), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["verified"] is True

    # Tampered certificate must exit non-zero!
    bad_p = tmp_path / "bad.json"
    bad_obj = json.loads(cert_p.read_text(encoding="utf-8"))
    bad_obj["lower_bound_us"] = 999999.0
    bad_p.write_text(json.dumps(bad_obj), encoding="utf-8")
    assert cli_main(["verify", visa, "--cert", str(bad_p), "--json"]) == 1
    capsys.readouterr()

    assert cli_main(["verify", rlir, "--wait-elision", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["wait_status"] == "safe"

    assert cli_main(["attribute", rlir, "--trace", tr, "--launch", "0", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "verified"

    assert cli_main(["refine", visa, "--edited", str(rust_p), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["verdict"] == "already_optimal"
    assert isinstance(load(Source(Path(visa))), Program)
    assert solve(load(Source(Path(visa))), SearchSpec()).verdict.verified  # type: ignore[arg-type]


def test_generated_rust_roundtrip_rot_b3_chain_op_order_and_edge_bridges() -> None:
    """Bidirectional @generated Rust round-trips ContractionSpec, rot_b3, OP_ORDER, and edges."""
    from furiosa_opt_scheduler.machine.spec import Machine
    from furiosa_opt_scheduler.search.space.ops import populate_all

    rows = 512
    sh_a = ContractionShape(rows, 4096, 8192, fp8=True)
    sh_b = ContractionShape(rows, 8192, 4096, fp8=True)
    ts = {
        0: TensorSpec(
            0, "x", Space.DM, "bf16", FrozenMapping({"Rows": rows, "K": 4096}), rows * 8192
        ),
        1: TensorSpec(
            1,
            "w_oa",
            Space.HBM,
            "fp8",
            FrozenMapping({"K": 4096, "N": 8192}),
            4096 * 8192,
            weight_bytes=4096 * 8192,
            fp8=True,
        ),
        2: TensorSpec(
            2,
            "mid",
            Space.DM,
            "fp8",
            FrozenMapping({"Rows": rows, "Mid": 8192}),
            rows * 8192,
            contraction=sh_a,
            fp8=True,
        ),
        3: TensorSpec(
            3,
            "w_ob",
            Space.HBM,
            "fp8",
            FrozenMapping({"K": 8192, "N": 4096}),
            8192 * 4096,
            weight_bytes=8192 * 4096,
            fp8=True,
        ),
        4: TensorSpec(
            4,
            "y",
            Space.DM,
            "bf16",
            FrozenMapping({"Rows": rows, "Hidden": 4096}),
            rows * 8192,
            contraction=sh_b,
        ),
        5: TensorSpec(
            5, "side_in", Space.DM, "bf16", FrozenMapping({"Rows": rows, "H": 4096}), rows * 8192
        ),
        6: TensorSpec(
            6, "side_out", Space.DM, "bf16", FrozenMapping({"Rows": rows, "H": 4096}), rows * 8192
        ),
    }
    ops = (
        Op("a_oa", "mm", OpRole.PROJ, (0, 1), (2,), shape=sh_a),
        Op("a_ob", "mm", OpRole.PROJ, (2, 3), (4,), shape=sh_b),
        Op("side_norm", "norm", OpRole.NORM, (5,), (6,)),
    )
    prog = Program("chain_rt", (0, 1, 3, 5), (4, 6), ops, FrozenMapping(ts))
    m = Machine()
    sol = solve(prog, SearchSpec(machine=m))
    assert sol.verdict.verified

    pack = populate_all(prog, m)
    rot_a = next(c for c in pack.raw["a_oa"] if c.loop_mode == "rotated_pipe")
    rot_b = next(c for c in pack.raw["a_ob"] if c.loop_mode == "rotated_pipe")
    chosen = {"a_oa": rot_a.name, "a_ob": rot_b.name, "side_norm": sol.chosen["side_norm"]}
    order = ("side_norm", "a_oa", "a_ob")
    edges = {"a_ob:0": "noop"}

    rust_txt = emit_generated_rust(prog, chosen, pack.raw, op_order=order, edge_bridges=edges)
    assert "pub struct ContractionSpec" in rust_txt
    assert "pub struct ChainSchedule" in rust_txt
    assert "pub const OP_ORDER: &[&str]" in rust_txt
    assert "pub const EDGE_TRANSLAYOUTS: &[(&str, &str)]" in rust_txt

    parsed = parse_generated_rust(rust_txt)
    assert parsed.op_order == order
    assert parsed.edge_bridges.to_dict() == edges
    assert len(parsed.contractions) == 2
    assert {s.op for s in parsed.contractions} == {"a_oa", "a_ob"}
    assert all(s.loop_mode == "rotated_pipe" and s.buf == 3 for s in parsed.contractions)
    assert len(parsed.chains) == 1
    assert parsed.chains[0].mode == "rot_b3"
    assert parsed.chains[0].buf == 3
    assert tuple(parsed.chains[0].ops) == ("a_oa", "a_ob")

    ref_ok = refine(
        prog,
        chosen,
        rust_txt,
        SearchSpec(machine=m),
        baseline_op_order=order,
        baseline_edge_bridges=edges,
    )
    assert ref_ok.verdict == RefinementVerdict.ALREADY_OPTIMAL

    bad_ord = rust_txt.replace('"a_oa",\n    "a_ob",', '"a_ob",\n    "a_oa",')
    ref_bad = refine(
        prog,
        chosen,
        bad_ord,
        SearchSpec(machine=m),
        baseline_op_order=order,
        baseline_edge_bridges=edges,
    )
    assert ref_bad.verdict == RefinementVerdict.OVER_CONSTRAINED
    assert any("non-topological" in g for g in ref_bad.violated_guards)


def test_api_exposes_schedule_ir_json_and_core_cli_bridge(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Solution carries furiosa-opt-core ScheduleIr JSON (For/Branch/Window/Convert) and CLI."""
    import os
    import shutil
    import subprocess
    from typing import get_args

    from furiosa_opt_scheduler import api
    from furiosa_opt_scheduler.ir.program import Fold, Window
    from furiosa_opt_scheduler.search.codegen.schedule_ir import (
        BranchStmt,
        ConvertStmt,
        ForStmt,
        RunStmt,
        ScheduleContext,
        ScheduleQuant,
        ScheduleTransfer,
    )

    env_core_bin = os.environ.get("FURIOSA_OPT_CORE_BIN")
    sol = solve(_two_op_prog())
    ir = api.parse_schedule_json(sol.schedule_json)
    assert ir.fn_name == "two_op"
    assert ir.model_type == "TwoOpModel" and ir.state_type == "TwoOpState"
    run_stmts = [s for s in ir.stmts if isinstance(s, RunStmt)]
    converts = [s for s in ir.stmts if isinstance(s, ConvertStmt)]
    assert [s.path for s in run_stmts] == ["proj0", "norm0"]
    assert run_stmts[0].context == "Main"
    assert run_stmts[0].quantization == "Bf16"
    assert len(ir.mappings) >= 2 and any(c.transfer != "Noop" for c in converts)
    assert ir.result == "norm0"
    assert "CONTRACTIONS: &[Contraction]" in sol.contraction_table
    assert callable(api.transform_visa)

    bad_json = (
        '{"fn_name": "x", "model_type": "M", "state_type": "S", '
        '"stmts": [], "result": "", "extra": 1}'
    )
    with pytest.raises(SsaError, match="invalid schedule IR JSON"):
        api.parse_schedule_json(bad_json)

    fake_cli = tmp_path / "fake-core-cli.sh"
    fake_cli.write_text(
        '#!/bin/sh\ntest "$#" -eq 0 || exit 2\necho "// emitted-from-core-cli"\ncat\n',
        encoding="utf-8",
    )
    fake_cli.chmod(0o755)
    rs = api.emit_rust_via_core_cli(ir, core_cli=fake_cli)
    assert rs.startswith("// emitted-from-core-cli")
    assert '"fn_name":"two_op"' in rs

    monkeypatch.setenv("FURIOSA_OPT_CORE_BIN", str(fake_cli))
    rs_env = api.emit_rust_via_core_cli(ir)
    assert rs_env.startswith("// emitted-from-core-cli")

    with pytest.raises(SsaError, match="not found"):
        api.emit_rust_via_core_cli(ir, core_cli="")

    sh = ContractionShape(64, 512, 512)
    ts = {
        0: TensorSpec(0, "x", Space.DM, "bf16", FrozenMapping({"Rows": 64, "K": 512}), 65536),
        1: TensorSpec(1, "h", Space.DM, "bf16", FrozenMapping({"Rows": 64, "K": 512}), 65536),
        2: TensorSpec(
            2,
            "w",
            Space.HBM,
            "bf16",
            FrozenMapping({"K": 512, "N": 512}),
            524288,
            weight_bytes=524288,
        ),
        3: TensorSpec(
            3, "o", Space.DM, "bf16", FrozenMapping({"Rows": 64, "N": 512}), 65536, contraction=sh
        ),
        4: TensorSpec(4, "n", Space.DM, "bf16", FrozenMapping({"Rows": 64, "N": 512}), 65536),
        5: TensorSpec(5, "y", Space.HBM, "bf16", FrozenMapping({"Rows": 64, "N": 512}), 65536),
        6: TensorSpec(6, "b0", Space.DM, "bf16", FrozenMapping({"Rows": 64, "N": 512}), 65536),
        7: TensorSpec(7, "b1", Space.DM, "bf16", FrozenMapping({"Rows": 64, "N": 512}), 65536),
        8: TensorSpec(8, "bo", Space.DM, "bf16", FrozenMapping({"Rows": 64, "N": 512}), 65536),
        9: TensorSpec(9, "wo", Space.DM, "bf16", FrozenMapping({"Rows": 64, "N": 512}), 65536),
    }
    struct_prog = Program(
        "folded_branched_window",
        (0, 2),
        (9,),
        (
            Fold(
                "Layers",
                "Layers",
                4,
                (0,),
                (1,),
                (4,),
                (5,),
                (
                    Op("blk.proj", "mm", OpRole.PROJ, (1, 2), (3,), shape=sh),
                    Op("blk.norm", "norm", OpRole.NORM, (3,), (4,)),
                ),
            ),
            Branch(
                "Route",
                (
                    BranchArm("fast", (Op("route.a", "ve", OpRole.VE, (5,), (6,)),), (6,), True),
                    BranchArm("alt", (Op("route.b", "ve", OpRole.VE, (5,), (7,)),), (7,), True),
                ),
                (8,),
                active_arm=0,
            ),
            Window(
                "Stage",
                2,
                (),
                (Op("win.step", "ve", OpRole.VE, (8,), (9,)),),
                (),
                (9,),
            ),
        ),
        FrozenMapping(ts),
    )
    struct_spec = api.parse_schedule_json(solve(struct_prog).schedule_json)
    loops = [s for s in struct_spec.stmts if isinstance(s, ForStmt)]
    branches = [s for s in struct_spec.stmts if isinstance(s, BranchStmt)]
    assert len(loops) == 2 and loops[0].bound == "4" and loops[1].bound == "2"
    assert len(branches) == 1
    assert any(isinstance(s, RunStmt) and s.path == "blk.proj" for s in loops[0].body)
    assert any(
        isinstance(s, ConvertStmt) and s.from_map != s.to_map and s.transfer != "Noop"
        for s in loops[0].body
    )

    repo_bin = Path(__file__).resolve().parents[4] / "target" / "debug" / "furiosa-opt-core"
    found = (
        env_core_bin
        or shutil.which("furiosa-opt-core")
        or (str(repo_bin) if repo_bin.is_file() else None)
    )
    if found is not None:
        schema = json.loads(
            subprocess.run([found, "--schema"], text=True, capture_output=True, check=True).stdout
        )
        assert schema["Context"] == list(get_args(ScheduleContext))
        assert schema["Transfer"] == list(get_args(ScheduleTransfer))
        assert schema["Quantization"] == list(get_args(ScheduleQuant))
        assert schema["Mapping"] == ["Sequence", "Chip", "Cluster", "Slice", "InSlice"]

        live_rs = api.emit_rust_via_core_cli(ir, core_cli=found)
        assert live_rs.startswith("// @generated by furiosa-opt-core")
        assert "impl Mapping for " in live_rs
        assert "pub fn two_op(" in live_rs
        assert "is_legal_convert::<" in live_rs
        assert "model.proj0.forward(" in live_rs
        assert "model.norm0.forward(" in live_rs
        assert "Method::<{ Context::Main }" in live_rs

        struct_rs = api.emit_rust_via_core_cli(struct_spec, core_cli=found)
        assert "for _layers in 0..4 {" in struct_rs
        assert "model.blk.proj.forward(" in struct_rs
        assert "if " in struct_rs
        assert "for _stage in 0..2 {" in struct_rs

        monkeypatch.setenv("FURIOSA_OPT_CORE_BIN", found)
        rs_path = tmp_path / "emitted.rs"
        assert (
            cli_main(
                [
                    "solve",
                    str(FIXTURES / "matmul_4096.visa.json"),
                    "--emit-schedule",
                    str(rs_path),
                    "--json",
                ]
            )
            == 0
        )
        assert rs_path.read_text(encoding="utf-8").startswith("// @generated by furiosa-opt-core")


def test_cli_solve_emit_schedule_contractions_visa_and_rlir_exact(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """CLI solve writes emit flags and reports RlirGraph --exact bounds."""
    import furiosa_opt_scheduler.cli as cli_mod

    visa = str(FIXTURES / "matmul_4096.visa.json")
    rlir = str(FIXTURES / "decoder_layer.rlir.json")
    sched_p = tmp_path / "sched.json"
    contr_p = tmp_path / "generated.rs"
    visa_out = tmp_path / "out.visa.json"

    rc = cli_main(
        [
            "solve",
            visa,
            "--emit-schedule",
            str(sched_p),
            "--emit-contractions",
            str(contr_p),
            "--json",
        ]
    )
    assert rc == 0
    capsys.readouterr()
    sched_obj = json.loads(sched_p.read_text(encoding="utf-8"))
    assert "matmul_4096" in sched_obj["fn_name"]
    assert len(sched_obj["stmts"]) >= 1
    assert "CONTRACTIONS: &[Contraction]" in contr_p.read_text(encoding="utf-8")

    from furiosa_opt_scheduler.ir.visa import dump_ssa_json

    ssa_p = tmp_path / "two_op.ssa.json"
    ssa_p.write_text(json.dumps(dump_ssa_json(_two_op_prog())), encoding="utf-8")
    assert cli_main(["solve", str(ssa_p), "--emit-visa", str(visa_out), "--json"]) == 2
    capsys.readouterr()

    assert cli_main(["solve", visa, "--emit-visa", str(visa_out), "--json"]) == 0
    capsys.readouterr()
    raw_visa = json.loads(Path(visa).read_text(encoding="utf-8"))
    emitted_visa = json.loads(visa_out.read_text(encoding="utf-8"))
    assert emitted_visa["launches"] == raw_visa["launches"]
    assert set(emitted_visa["functions"]) == set(raw_visa["functions"])

    monkeypatch.setattr(cli_mod, "rlir_to_program", lambda _g: _two_op_prog())
    assert cli_main(["solve", rlir, "--exact", "--json"]) == 0
    exact_out = json.loads(capsys.readouterr().out)
    assert exact_out["exact_lower_bound_us"] > 0.0
    assert exact_out["exact_upper_bound_us"] >= exact_out["exact_lower_bound_us"]
    assert exact_out["exact_verified"] is True
    assert exact_out["exact_status"] in ("proven_optimal", "valid_gap")


def test_multichip_schedule_ir_chips_hbm_and_pdma(tmp_path: Path) -> None:
    """Multi-chip PCIE lowering propagates chip=4, clamps HBM cluster/slice=1, and forces Pdma."""
    import shutil

    from furiosa_opt_scheduler import api
    from furiosa_opt_scheduler.ir.program import AxisCut, ShapeTemplate
    from furiosa_opt_scheduler.search.codegen.schedule_ir import (
        ConvertStmt,
        RunStmt,
        mapping_spec,
        resolve_transfer,
    )

    hbm_tpl = ShapeTemplate(Space.HBM, "bf16", (("Rows", 128), ("Hidden", 1024)), active_slices=512)
    hbm_m = mapping_spec(hbm_tpl, 64, chips=4)
    assert (hbm_m.chip, hbm_m.cluster, hbm_m.slice) == ("4", "1", "1")
    explicit_chip = ShapeTemplate(
        Space.DM,
        "bf16",
        (("Rows", 128), ("Hidden", 1024)),
        cuts=(AxisCut("Hidden", 2, "chip"),),
    )
    assert mapping_spec(explicit_chip, 64, chips=4).chip == "2"

    dm_tpl = ShapeTemplate(Space.DM, "bf16", (("Rows", 128), ("N", 1024)))
    dm_m = mapping_spec(dm_tpl, 64, chips=4)
    assert resolve_transfer(None, dm_m, dm_m, pdma=True) == "Pdma"
    assert resolve_transfer("switch_sub", dm_m, dm_m, pdma=True) == "Pdma"

    sh = ContractionShape(128, 1024, 1024)
    ts = {
        0: TensorSpec(
            0, "x", Space.HBM, "bf16", FrozenMapping({"Rows": 128, "K": 1024}), 128 * 1024 * 2
        ),
        1: TensorSpec(
            1,
            "w",
            Space.HBM,
            "bf16",
            FrozenMapping({"K": 1024, "N": 1024}),
            1024 * 1024 * 2,
            weight_bytes=1024 * 1024 * 2,
        ),
        2: TensorSpec(
            2,
            "mid",
            Space.DM,
            "bf16",
            FrozenMapping({"Rows": 128, "N": 1024}),
            128 * 1024 * 2,
            contraction=sh,
        ),
        3: TensorSpec(
            3, "y", Space.DM, "bf16", FrozenMapping({"Rows": 128, "N": 1024}), 128 * 1024 * 2
        ),
    }
    ops = (
        Op("proj0", "mm", OpRole.PROJ, (0, 1), (2,), shape=sh),
        Op(
            "allreduce0",
            "all_reduce",
            OpRole.PCIE,
            (2,),
            (3,),
            effectful=True,
            attrs=FrozenMapping({"collective": "all_reduce"}),
        ),
    )
    prog = Program("tp4_pcie", (0, 1), (3,), ops, FrozenMapping(ts), chips_hint=4)

    for search_spec in (None, SearchSpec(chips=4)):
        sol = solve(prog, search_spec)
        assert sol.verdict.verified
        spec = api.parse_schedule_json(sol.schedule_json)
        assert spec.mappings and all(m.chip == "4" for m in spec.mappings)
        assert any(m.cluster == "1" and m.slice == "1" for m in spec.mappings)

        runs = {s.path: s for s in spec.stmts if isinstance(s, RunStmt)}
        ar_run = runs["allreduce0"]
        assert ar_run.context == "Pdma" and ar_run.transfer == "Pdma"
        ar_convs = [s for s in spec.stmts if isinstance(s, ConvertStmt) and s.bind in ar_run.args]
        assert ar_convs and all(c.transfer == "Pdma" for c in ar_convs)

    core_bin = (
        shutil.which("furiosa-opt-core") or "/root/ys/wt/s24-loc-diet/target/debug/furiosa-opt-core"
    )
    if Path(core_bin).is_file():
        sol = solve(prog, SearchSpec(chips=4))
        spec = api.parse_schedule_json(sol.schedule_json)
        rs = api.emit_rust_via_core_cli(spec, core_cli=core_bin)
        assert "type Chip = m![4];" in rs
        assert "type Chip = m![1];" not in rs
        assert "{ Context::Pdma }, { Transfer::Pdma }" in rs
        _ = tmp_path
