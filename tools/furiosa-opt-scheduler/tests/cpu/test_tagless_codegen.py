"""Tests for the 3-pass tagless-final Schedule codegen pipeline (algebra, lower, rust_emit)."""

from __future__ import annotations

import json

import pytest

from furiosa_opt_scheduler.ir.program import (
    AxisCut,
    ContractionShape,
    Engine as IrEngine,
    Fold,
    FrozenMapping,
    Op,
    OpRole,
    Program,
    ShapeTemplate,
    Space,
    SsaError,
    TensorSpec,
)
from furiosa_opt_scheduler.search.codegen.algebra import (
    SCHEMA_MANIFEST,
    ConvertStmt,
    EachStmt,
    Engine,
    Mapping,
    MemoryLevel,
    Method,
    ParamBinding,
    Quantization,
    RunStmt,
    ScheduleBlock,
    SequenceMapping,
    Transfer,
    validate_mapping,
)
from furiosa_opt_scheduler.search.codegen.bijection import (
    verify_rust_schema,
    verify_trace_bijection,
)
from furiosa_opt_scheduler.search.codegen.lower import lower_to_schedule, typecheck_schedule
from furiosa_opt_scheduler.search.codegen.rust_emit import emit_tagless_schedule
from furiosa_opt_scheduler.search.space.cuts import CutCandidate, Step


def make_mapping(
    memory: MemoryLevel = MemoryLevel.Dm,
    *,
    chip: int = 1,
    cluster: int = 2,
    pe: int = 4,
    slice_factor: int = 32,
    tile_rows: int = 64,
    depth: int = 1,
    sram_pages: int = 1,
) -> Mapping:
    return Mapping(
        memory=memory,
        chip=chip,
        cluster=cluster,
        pe=pe,
        slice_factor=slice_factor,
        sequence=SequenceMapping(tile_rows=tile_rows, depth=depth),
        sram_pages=sram_pages,
    )


def make_multi_family_program() -> tuple[
    Program, dict[str, str], dict[str, tuple[CutCandidate, ...]]
]:
    sh = ContractionShape(64, 512, 512, fp8=True)
    ts = {
        0: TensorSpec(0, "x", Space.DM, "bf16", FrozenMapping({"Rows": 64, "K": 512}), 65_536),
        1: TensorSpec(
            1,
            "w",
            Space.HBM,
            "fp8",
            FrozenMapping({"K": 512, "N": 512}),
            262_144,
            weight_bytes=262_144,
            fp8=True,
        ),
        2: TensorSpec(
            2,
            "proj_out",
            Space.DM,
            "bf16",
            FrozenMapping({"Rows": 64, "N": 512}),
            65_536,
            contraction=sh,
        ),
        3: TensorSpec(
            3, "norm_out", Space.DM, "bf16", FrozenMapping({"Rows": 64, "N": 512}), 65_536
        ),
        4: TensorSpec(
            4, "carry_in", Space.DM, "bf16", FrozenMapping({"Rows": 64, "N": 512}), 65_536
        ),
        5: TensorSpec(
            5, "attend_out", Space.DM, "bf16", FrozenMapping({"Rows": 64, "N": 512}), 65_536
        ),
        6: TensorSpec(6, "y", Space.DM, "bf16", FrozenMapping({"Rows": 64, "N": 512}), 65_536),
    }
    proj = Op("proj0", "proj", OpRole.PROJ, (0, 1), (2,), shape=sh)
    norm = Op("norm0", "norm", OpRole.NORM, (2,), (3,))
    attend = Op("attend0", "attend", OpRole.ATTEND, (4,), (5,))
    fold = Fold(
        name="kv_loop",
        axis="kv_block",
        count=4,
        init=(3,),
        carry_in=(4,),
        carry_out=(5,),
        outputs=(6,),
        body=(attend,),
    )
    prog = Program("decoder_step", (0, 1), (6,), (proj, norm, fold), FrozenMapping(ts))

    cuts_n32 = (AxisCut("N", 2, "cluster"), AxisCut("N", 32, "slice"))
    cuts_n16 = (AxisCut("N", 2, "cluster"), AxisCut("N", 16, "slice"))
    dm_x = ShapeTemplate(Space.DM, "bf16", (("Rows", 64), ("K", 512)), (), 512, 256)
    hbm_w = ShapeTemplate(Space.HBM, "fp8", (("K", 512), ("N", 512)), (), 512, 256)
    dm_n32 = ShapeTemplate(Space.DM, "bf16", (("Rows", 64), ("N", 512)), cuts_n32, 512, 256)
    dm_n16 = ShapeTemplate(Space.DM, "bf16", (("Rows", 64), ("N", 512)), cuts_n16, 512, 256)

    c_proj = CutCandidate(
        name="proj_fp8_n32",
        op_name="proj0",
        in_cuts=(dm_x, hbm_w),
        out_cuts=(dm_n32,),
        steps=(Step("mac", IrEngine.MAIN, 8.0, (), (0, 1)),),
        output_steps=(0,),
        sram_pages=6,
        trf_kib=16.0,
        vrf_kib=2.0,
        tile_rows=64,
        buffering=1,
    )
    c_norm = CutCandidate(
        name="norm_sub_n32",
        op_name="norm0",
        in_cuts=(dm_n32,),
        out_cuts=(dm_n32,),
        steps=(Step("rms", IrEngine.SUB, 2.0, (), (0,)),),
        output_steps=(0,),
        sram_pages=2,
        trf_kib=0.0,
        vrf_kib=4.0,
        tile_rows=64,
        buffering=1,
    )
    c_attend = CutCandidate(
        name="attend_main_n16",
        op_name="attend0",
        in_cuts=(dm_n16,),
        out_cuts=(dm_n32,),
        steps=(Step("qk_pv", IrEngine.MAIN, 5.0, (), (0,)),),
        output_steps=(0,),
        sram_pages=4,
        trf_kib=8.0,
        vrf_kib=4.0,
        tile_rows=64,
        buffering=1,
    )
    chosen = {"proj0": c_proj.name, "norm0": c_norm.name, "attend0": c_attend.name}
    domains = {"proj0": (c_proj,), "norm0": (c_norm,), "attend0": (c_attend,)}
    return prog, chosen, domains


def test_lower_multi_family_and_selective_convert_insertion() -> None:
    """Pass 1 lowers PROJ+NORM+ATTEND+Fold and inserts ConvertStmt only on mismatched edges."""
    prog, chosen, domains = make_multi_family_program()
    block = lower_to_schedule(
        prog,
        chosen,
        domains,
        op_order=("proj0", "norm0", "attend0"),
        edge_bridges={"attend0:0": "switch_main"},
    )
    assert typecheck_schedule(block) == block

    top_runs = [s for s in block.stmts if isinstance(s, RunStmt)]
    top_converts = [s for s in block.stmts if isinstance(s, ConvertStmt)]
    top_eaches = [s for s in block.stmts if isinstance(s, EachStmt)]

    assert [r.op for r in top_runs] == ["proj0", "norm0"]
    assert top_runs[0].method == Method(Engine.Main, Quantization.Fp8)
    assert top_runs[1].method == Method(Engine.Sub, Quantization.Bf16)
    # Matching edge proj0 -> norm0 (both dm_n32) must emit ZERO ConvertStmt.
    assert len(top_converts) == 0
    assert top_runs[1].args == (top_runs[0].bind,)

    # Fold lowers into EachStmt whose inner edge carry_in(n32) -> attend0(n16) emits ConvertStmt.
    assert len(top_eaches) == 1
    each = top_eaches[0]
    assert each.axis == "kv_block"
    assert each.count == 4
    assert each.init == top_runs[1].bind

    body_converts = [s for s in each.body.stmts if isinstance(s, ConvertStmt)]
    body_runs = [s for s in each.body.stmts if isinstance(s, RunStmt)]
    assert len(body_converts) == 1
    assert body_converts[0].transfer == Transfer.Switch
    assert body_converts[0].arg == each.carry_var
    assert body_converts[0].to_mapping.slice_factor == 16
    assert len(body_runs) == 1
    assert body_runs[0].op == "attend0"
    assert body_runs[0].args == (body_converts[0].bind,)
    assert each.body.result == body_runs[0].bind


def test_typecheck_rejects_ssa_and_mapping_violations() -> None:
    """Pass 2 rejects undefined uses, duplicate binds, Noop mismatch, bad Mapping, bad result."""
    m_a = make_mapping(slice_factor=32)
    m_b = make_mapping(slice_factor=16)
    meth = Method(Engine.Main, Quantization.Bf16)

    # (a) Undefined variable use.
    blk_undef = ScheduleBlock(
        fn_name="undef_fn",
        params=(ParamBinding("x", m_a),),
        stmts=(RunStmt("v0", "proj0", m_a, meth, ("missing_var",)),),
        result="v0",
    )
    with pytest.raises(SsaError, match="missing_var"):
        typecheck_schedule(blk_undef)

    # (b) Duplicate SSA bind.
    blk_dup = ScheduleBlock(
        fn_name="dup_fn",
        params=(ParamBinding("x", m_a),),
        stmts=(
            RunStmt("v0", "proj0", m_a, meth, ("x",)),
            RunStmt("v0", "norm0", m_a, meth, ("v0",)),
        ),
        result="v0",
    )
    with pytest.raises(SsaError, match="duplicate"):
        typecheck_schedule(blk_dup)

    # (c) ConvertStmt with Transfer.Noop on mismatched mappings.
    blk_noop = ScheduleBlock(
        fn_name="noop_fn",
        params=(ParamBinding("x", m_a),),
        stmts=(ConvertStmt("v0", m_b, Transfer.Noop, "x"),),
        result="v0",
    )
    with pytest.raises(SsaError, match="Noop"):
        typecheck_schedule(blk_noop)

    # (d) Illegal Mapping: sram_pages=17 and cluster*pe*slice_factor > 512.
    bad_sram = make_mapping(sram_pages=17)
    with pytest.raises(SsaError, match="sram_pages"):
        validate_mapping(bad_sram)
    blk_sram = ScheduleBlock(
        fn_name="bad_sram",
        params=(ParamBinding("x", m_a),),
        stmts=(RunStmt("v0", "proj0", bad_sram, meth, ("x",)),),
        result="v0",
    )
    with pytest.raises(SsaError, match="sram_pages"):
        typecheck_schedule(blk_sram)

    bad_slices = make_mapping(cluster=2, pe=4, slice_factor=65)
    blk_slices = ScheduleBlock(
        fn_name="bad_slices",
        params=(ParamBinding("x", bad_slices),),
        stmts=(),
        result="x",
    )
    with pytest.raises(SsaError):
        typecheck_schedule(blk_slices)

    # (e) Result out of scope (including inner EachStmt bind leaking outside).
    blk_res = ScheduleBlock(
        fn_name="bad_res",
        params=(ParamBinding("x", m_a),),
        stmts=(RunStmt("v0", "proj0", m_a, meth, ("x",)),),
        result="v_missing",
    )
    with pytest.raises(SsaError, match="v_missing"):
        typecheck_schedule(blk_res)

    inner = ScheduleBlock(
        fn_name="loop_body",
        params=(),
        stmts=(RunStmt("inner_v", "norm0", m_a, meth, ("c0",)),),
        result="inner_v",
    )
    blk_leak = ScheduleBlock(
        fn_name="leak_res",
        params=(ParamBinding("x", m_a),),
        stmts=(EachStmt("loop_v", "layer", 2, "x", "i0", "c0", inner),),
        result="inner_v",
    )
    with pytest.raises(SsaError, match="inner_v"):
        typecheck_schedule(blk_leak)


def test_emit_tagless_schedule_pretty_prints_clean_rust() -> None:
    """Pass 3 emits clean tagless-final Rust and rejects ill-typed blocks."""
    prog, chosen, domains = make_multi_family_program()
    block = lower_to_schedule(
        prog,
        chosen,
        domains,
        op_order=("proj0", "norm0", "attend0"),
        edge_bridges={"attend0:0": "switch_main"},
    )
    rs = emit_tagless_schedule(block)

    assert "use furiosa_opt_models::schedule::algebra::{" in rs
    assert "use furiosa_opt_models::schedule::tagless::{" in rs
    assert "pub fn decoder_step<S: Schedule>(s: &mut S," in rs
    assert 's.run(&Leaf::<(), "proj0",' in rs
    assert 's.run(&Leaf::<(), "norm0",' in rs
    assert "s.run(&Convert::<()," in rs
    assert "Transfer::Switch" in rs
    assert 's.each("kv_block", 4,' in rs
    assert 's.run(&Leaf::<(), "attend0",' in rs

    for banned in ("OpSchedule", "RegimeRow", "SpaceMap", "UnrollPolicy", "kill_before_reuse"):
        assert banned not in rs

    bad_block = ScheduleBlock(
        fn_name="bad_emit",
        params=(ParamBinding("x", make_mapping()),),
        stmts=(),
        result="undefined_res",
    )
    with pytest.raises(SsaError):
        emit_tagless_schedule(bad_block)


def test_schema_manifest_matches_closed_enums_and_fields() -> None:
    """SCHEMA_MANIFEST exports exact closed enums and struct fields for Rust parity checks."""
    assert tuple(SCHEMA_MANIFEST["MemoryLevel"]) == ("Hbm", "Dm", "Trf", "Vrf")
    assert tuple(SCHEMA_MANIFEST["Engine"]) == ("Main", "Sub", "Tdma", "Pdma")
    assert tuple(SCHEMA_MANIFEST["Quantization"]) == ("Bf16", "Fp8", "Nvfp4")
    assert tuple(SCHEMA_MANIFEST["Transfer"]) == ("Noop", "Switch", "Tdma", "Pdma", "Hbm")
    assert tuple(SCHEMA_MANIFEST["SequenceMapping"]) == ("tile_rows", "depth")
    assert tuple(SCHEMA_MANIFEST["Mapping"]) == (
        "memory",
        "chip",
        "cluster",
        "pe",
        "slice_factor",
        "sequence",
        "sram_pages",
    )
    assert tuple(SCHEMA_MANIFEST["Method"]) == ("engine", "quantization")


def serialize_trace_block(block: ScheduleBlock) -> dict[str, object]:
    def ser_map(mp: Mapping) -> dict[str, object]:
        return {
            "memory": mp.memory.value,
            "chip": mp.chip,
            "cluster": mp.cluster,
            "pe": mp.pe,
            "slice_factor": mp.slice_factor,
            "sequence": {"tile_rows": mp.sequence.tile_rows, "depth": mp.sequence.depth},
            "sram_pages": mp.sram_pages,
        }

    def ser_stmt(stmt: RunStmt | ConvertStmt | EachStmt) -> dict[str, object]:
        match stmt:
            case RunStmt(bind, op, mp, meth, args):
                return {
                    "Run": {
                        "bind": bind,
                        "op": op,
                        "mapping": ser_map(mp),
                        "method": {
                            "engine": meth.engine.value,
                            "quantization": meth.quantization.value,
                        },
                        "args": list(args),
                    }
                }
            case ConvertStmt(bind, to_m, transfer, arg):
                return {
                    "Convert": {
                        "bind": bind,
                        "to_mapping": ser_map(to_m),
                        "transfer": transfer.value,
                        "arg": arg,
                    }
                }
            case EachStmt(bind, axis, count, init, idx_v, carry_v, body):
                return {
                    "Each": {
                        "bind": bind,
                        "axis": axis,
                        "count": count,
                        "init": init,
                        "index_var": idx_v,
                        "carry_var": carry_v,
                        "body": serialize_trace_block(body),
                    }
                }

    return {
        "fn_name": block.fn_name,
        "params": [{"name": p.name, "mapping": ser_map(p.mapping)} for p in block.params],
        "stmts": [ser_stmt(s) for s in block.stmts],
        "result": block.result,
    }


def test_verify_rust_schema_exact_match_and_drift_detection() -> None:
    """verify_rust_schema accepts exact SCHEMA_MANIFEST and reports missing/extra variants."""
    exact_json = json.dumps({k: list(v) for k, v in SCHEMA_MANIFEST.items()})
    ok = verify_rust_schema(exact_json)
    assert ok.matched and not ok.missing_types and not ok.extra_types and not ok.diffs

    drifted = {k: list(v) for k, v in SCHEMA_MANIFEST.items()}
    drifted["Transfer"] = ["Noop", "Switch", "Tdma", "Pdma", "ExtraBus"]
    drifted["Mapping"] = [f for f in drifted["Mapping"] if f != "sram_pages"]
    bad = verify_rust_schema(json.dumps(drifted))
    assert not bad.matched
    by_type = {d.type_name: d for d in bad.diffs}
    assert tuple(by_type["Transfer"].missing) == ("Hbm",)
    assert tuple(by_type["Transfer"].extra) == ("ExtraBus",)
    assert tuple(by_type["Mapping"].missing) == ("sram_pages",)


def test_verify_trace_bijection_exact_isomorphism_and_mismatches() -> None:
    """verify_trace_bijection proves Trace(emit(ast)) == ast and pinpoints any structural drift."""
    prog, chosen, domains = make_multi_family_program()
    block = lower_to_schedule(
        prog,
        chosen,
        domains,
        op_order=("proj0", "norm0", "attend0"),
        edge_bridges={"attend0:0": "switch_main"},
    )
    traced = serialize_trace_block(block)
    ok = verify_trace_bijection(block, json.dumps(traced))
    assert ok.matched and ok.mismatch_path == ""

    reordered = serialize_trace_block(block)
    stmts_r = reordered["stmts"]
    assert isinstance(stmts_r, list)
    stmts_r[0], stmts_r[1] = stmts_r[1], stmts_r[0]
    r_res = verify_trace_bijection(block, json.dumps(reordered))
    assert not r_res.matched and "stmts[0]" in r_res.mismatch_path

    bad_map = serialize_trace_block(block)
    stmts_m = bad_map["stmts"]
    assert isinstance(stmts_m, list)
    stmts_m[0]["Run"]["mapping"]["slice_factor"] = 16
    m_res = verify_trace_bijection(block, json.dumps(bad_map))
    assert not m_res.matched and "stmts[0].mapping" in m_res.mismatch_path

    drop_conv = serialize_trace_block(block)
    stmts_c = drop_conv["stmts"]
    assert isinstance(stmts_c, list)
    each_body = stmts_c[2]["Each"]["body"]["stmts"]
    del each_body[0]
    c_res = verify_trace_bijection(block, json.dumps(drop_conv))
    assert not c_res.matched and "stmts[2].body.stmts" in c_res.mismatch_path

    bad_meth = serialize_trace_block(block)
    stmts_t = bad_meth["stmts"]
    assert isinstance(stmts_t, list)
    stmts_t[0]["Run"]["method"]["quantization"] = "Bf16"
    t_res = verify_trace_bijection(block, json.dumps(bad_meth))
    assert not t_res.matched and "stmts[0].method" in t_res.mismatch_path
