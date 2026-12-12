"""RED->GREEN unit tests for codegen seam fixes and calibrated merge/broadcast/SuperGroup laws."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from furiosa_opt_scheduler import Machine, ratchet
from furiosa_opt_scheduler.ir.program import (
    AxisCut,
    ContractionShape,
    Engine,
    FrozenMapping,
    Op,
    OpRole,
    Program,
    ShapeTemplate,
    Space,
    TensorSpec,
)
from furiosa_opt_scheduler.machine import merge_bcast_laws as mbl
from furiosa_opt_scheduler.search.codegen.module_lift import EmitOptions
from furiosa_opt_scheduler.search.codegen.schedule_ir import (
    ConvertStmt,
    RunStmt,
    build_schedule_ir,
    emit_rust_via_core_cli,
    mapping_spec,
)
from furiosa_opt_scheduler.search.space.cuts import Step, make_candidate

CAMEL_CASE_RE = re.compile(r"^[A-Z][A-Za-z0-9]*$")


def test_schedule_lower_borrows_multi_use_without_convert_and_normalizes_multi_arg() -> None:
    """Multi-use values borrow with & when conv is None and multi-arg ops stay ref-consistent."""
    dm_act = ShapeTemplate(
        Space.DM,
        "bf16",
        (("Rows", 128), ("Hidden", 256)),
        active_slices=512,
    )
    ts = {
        0: TensorSpec(
            0, "x", Space.HBM, "bf16", FrozenMapping({"Rows": 128, "Hidden": 256}), 128 * 256 * 2
        ),
        1: TensorSpec(
            1, "norm_out", Space.DM, "bf16", FrozenMapping({"Rows": 128, "Hidden": 256}), 65536
        ),
        2: TensorSpec(
            2, "act_out", Space.DM, "bf16", FrozenMapping({"Rows": 128, "Hidden": 256}), 65536
        ),
        3: TensorSpec(
            3, "add_out", Space.DM, "bf16", FrozenMapping({"Rows": 128, "Hidden": 256}), 65536
        ),
    }
    op_norm = Op("norm", "sub", OpRole.NORM, (0,), (1,))
    op_act = Op("act", "main", OpRole.VE, (1,), (2,))
    op_add = Op("add", "main", OpRole.ADD, (1, 2), (3,))
    prog = Program("residual_fanout", (0,), (3,), (op_norm, op_act, op_add), FrozenMapping(ts))
    st_sub = (Step("norm", Engine.SUB, 1.0, (), (0,)),)
    st_main = (Step("ve", Engine.MAIN, 1.0, (), (0,)),)
    domains = {
        "norm": (make_candidate("c0", op_norm, (dm_act,), (dm_act,), st_sub, 128),),
        "act": (make_candidate("c1", op_act, (dm_act,), (dm_act,), st_main, 128),),
        "add": (make_candidate("c2", op_add, (dm_act, dm_act), (dm_act,), st_main, 128),),
    }
    chosen = {"norm": "c0", "act": "c1", "add": "c2"}
    spec = build_schedule_ir(prog, chosen, domains, chips=1, opts=EmitOptions(module_lift=False))
    runs = {s.path: s for s in spec.stmts if isinstance(s, RunStmt)}
    convs = [s for s in spec.stmts if isinstance(s, ConvertStmt)]

    assert len(convs) == 1
    assert runs["act"].args == ["&norm"]
    assert runs["add"].args == ["&norm", "&act"]

    # When core CLI binary is available, verify rendered Rust contains borrowed fanout and builds.
    core_bin = os.environ.get("FURIOSA_OPT_CORE_BIN") or shutil.which("furiosa-opt-core")
    if core_bin:
        rust_src = emit_rust_via_core_cli(spec, core_cli=core_bin)
        assert "&norm" in rust_src
        assert "(&norm, &act)" in rust_src
        for mspec in spec.mappings:
            assert f"pub struct {mspec.name};" in rust_src


def test_mapping_struct_names_are_valid_rust_upper_camel_case(tmp_path: Path) -> None:
    """Generated Mapping struct names omit underscores and consecutive duplicate caps (KK)."""
    cases = (
        ShapeTemplate(Space.HBM, "bf16", (("Rows", 128), ("K", 256))),
        ShapeTemplate(Space.DM, "bf16", (("Rows", 128), ("K", 256)), active_slices=512),
        ShapeTemplate(
            Space.DM,
            "bf16",
            (("Rows", 128), ("N", 256)),
            cuts=(AxisCut("Rows", 2, "cluster"), AxisCut("N", 16, "slice")),
            active_slices=64,
        ),
        ShapeTemplate(Space.HBM, "bf16", (("Rows", 128), ("Hidden", 256))),
        ShapeTemplate(Space.HBM, "bf16", (("head_dim", 128), ("K", 256))),
    )
    names = [mapping_spec(tpl, 128, chips=1).name for tpl in cases]
    assert len(set(names)) == len(names)
    for name in names:
        assert "_" not in name
        assert "KK" not in name
        assert CAMEL_CASE_RE.match(name), f"not UpperCamelCase: {name}"
        assert "Cl" in name and "Sl" in name and "H" in name

    rustc = shutil.which("rustc")
    if rustc:
        rs = tmp_path / "camel_check.rs"
        rs.write_text("\n".join(f"pub struct {n};" for n in names) + "\n", encoding="utf-8")
        proc = subprocess.run(
            [rustc, "--crate-type", "lib", "-D", "warnings", "--out-dir", str(tmp_path), str(rs)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr


def test_mapping_spec_preserves_real_tensor_spec_axes_over_generic_kn() -> None:
    """Generic K/N template axes map back to real TensorSpec domain axes in dims and cuts."""
    ts_hidden = TensorSpec(
        0, "x", Space.DM, "bf16", FrozenMapping({"Rows": 128, "Hidden": 256}), 128 * 256 * 2
    )
    tpl_k = ShapeTemplate(
        Space.DM,
        "bf16",
        (("Rows", 128), ("K", 256)),
        cuts=(AxisCut("Rows", 2, "cluster"), AxisCut("K", 16, "slice")),
        active_slices=64,
    )
    ms = mapping_spec(tpl_k, 128, ts_hidden, chips=1)
    assert ms.cluster == "Rows / 64"
    assert ms.slice == "Hidden / 16 # 256"
    assert ms.in_slice == "Rows % 64, Hidden % 16"
    assert "Hidden" in ms.name and "K" not in ms.in_slice

    # Square tensor (Rows=256, Hidden=256) maps K -> Hidden while keeping Rows.
    ts_sq = TensorSpec(
        1, "sq", Space.HBM, "bf16", FrozenMapping({"Rows": 256, "Hidden": 256}), 256 * 256 * 2
    )
    ms_sq = mapping_spec(ShapeTemplate(Space.HBM, "bf16", (("Rows", 256), ("K", 256))), 256, ts_sq)
    assert ms_sq.in_slice == "Rows, Hidden"

    # Reordered TensorSpec axes still recover real domain name.
    ts_reord = TensorSpec(
        2, "ro", Space.HBM, "bf16", FrozenMapping({"Hidden": 512, "Rows": 64}), 64 * 512 * 2
    )
    ms_ro = mapping_spec(ShapeTemplate(Space.HBM, "bf16", (("Rows", 64), ("N", 512))), 64, ts_reord)
    assert ms_ro.in_slice == "Rows, Hidden"

    # Distinct non-generic template axes (Inter vs Hidden) are never overwritten.
    ms_distinct = mapping_spec(
        ShapeTemplate(Space.HBM, "bf16", (("Rows", 128), ("Inter", 256))), 128, ts_hidden
    )
    assert ms_distinct.in_slice == "Rows, Inter"


def test_module_lift_and_spec_lower_prune_unreferenced_mappings() -> None:
    """ScheduleIr omits MappingSpec entries not referenced by ConvertStmt, params, or result."""
    hbm_tpl = ShapeTemplate(Space.HBM, "bf16", (("Rows", 128), ("Hidden", 256)))
    dm_tpl = ShapeTemplate(Space.DM, "bf16", (("Rows", 128), ("Hidden", 256)), active_slices=512)
    ts = {
        0: TensorSpec(
            0, "x", Space.HBM, "bf16", FrozenMapping({"Rows": 128, "Hidden": 256}), 65536
        ),
        1: TensorSpec(
            1, "proj.weight", Space.HBM, "bf16", FrozenMapping({"Hidden": 256, "N": 256}), 131072
        ),
        2: TensorSpec(
            2, "y", Space.HBM, "bf16", FrozenMapping({"Rows": 128, "Hidden": 256}), 65536
        ),
    }
    op = Op(
        "proj.matmul",
        "main",
        OpRole.PROJ,
        (0, 1),
        (2,),
        shape=ContractionShape(m=128, k=256, n=256),
    )
    prog = Program("lifted_block", (0, 1), (2,), (op,), FrozenMapping(ts))
    cand = make_candidate(
        "c0",
        op,
        (hbm_tpl, hbm_tpl),
        (dm_tpl,),
        (Step("mm", Engine.MAIN, 2.0, (), (0, 1)),),
        128,
    )
    opts = EmitOptions(
        fn_name="block_step",
        model_type="BlockModel",
        state_type="()",
        input_type="&BlockInput",
        result_type="BlockOutput",
        module_lift=True,
    )
    lifted = build_schedule_ir(prog, {"proj.matmul": "c0"}, {"proj.matmul": (cand,)}, opts=opts)
    assert not any(isinstance(s, ConvertStmt) for s in lifted.stmts)
    assert lifted.mappings == []

    unlifted = build_schedule_ir(
        prog,
        {"proj.matmul": "c0"},
        {"proj.matmul": (cand,)},
        opts=EmitOptions(input_type="&BlockInput", result_type="BlockOutput", module_lift=False),
    )
    assert all(
        any(m.name in p.ty for p in unlifted.params)
        or any(
            isinstance(s, ConvertStmt) and m.name in (s.from_map, s.to_map) for s in unlifted.stmts
        )
        for m in unlifted.mappings
    )


def test_packed_down_weight_and_4to1_vs_2to1_slice_merge_red_to_green() -> None:
    """Packed down layout cuts load 26.71->13.83 us; ReadParts=64 4:1 merge regresses vs 32."""
    m = Machine(chips=2)
    iv = m.interval_pair()

    # RED: ignoring 4:1 DM merge cliff predicts ReadParts=64 (~78 us) faster than ReadParts=32.
    red = ratchet.Pair(
        "naive_read_parts64_flip",
        ratchet.Arm("parts32_packed", 85.53, 85.53),
        ratchet.Arm("parts64_4to1", 108.95, 78.0),
        noise=1.0,
    )
    assert red.status() == ratchet.RankStatus.FLIPPED

    # GREEN: packed down weight + 2:1 merge beats unpacked strided and 4:1 ReadParts=64.
    p32_pack = mbl.packed_down_and_slice_merge_us(
        m, rows=256, read_parts=32, packed_down=True, src_parts=32, dst_parts=16, inner_bytes=256
    )
    p32_strided = mbl.packed_down_and_slice_merge_us(
        m, rows=256, read_parts=32, packed_down=False, src_parts=32, dst_parts=16, inner_bytes=256
    )
    p64 = mbl.packed_down_and_slice_merge_us(
        m, rows=256, read_parts=64, packed_down=True, src_parts=64, dst_parts=16, inner_bytes=128
    )
    p32_r512 = mbl.packed_down_and_slice_merge_us(m, rows=512, read_parts=32, packed_down=True)
    p64_r512 = mbl.packed_down_and_slice_merge_us(m, rows=512, read_parts=64, packed_down=True)
    assert p32_pack.down_load_us == pytest.approx(13.83, abs=0.05)
    assert p32_strided.down_load_us == pytest.approx(26.71, abs=0.05)
    assert p32_pack.dm_merge_us == pytest.approx(3.43, abs=0.05)
    assert p64.dm_merge_us == pytest.approx(9.00, abs=0.05)
    assert p32_pack.total_us == pytest.approx(85.53, abs=0.1)
    assert p64.total_us == pytest.approx(108.95, abs=0.1)
    assert p32_pack.prefer_parts32_packed and not p64.prefer_parts32_packed
    assert p32_pack.total_us < p32_strided.total_us < p64.total_us
    assert p64_r512.total_us - p32_r512.total_us > 55.0
    assert (
        mbl.packed_down_and_slice_merge_us(iv.lo).total_us
        < p32_pack.total_us
        < mbl.packed_down_and_slice_merge_us(iv.hi).total_us
    )


def test_tdma_replica_floor_and_8slice_vs_64slice_index_select_red_to_green() -> None:
    """TDMA small-source broadcast hits ~0.38 us/rep floor so 8-slice beats 64-slice by 115 us."""
    m = Machine(chips=2)
    iv = m.interval_pair()

    # RED: byte-only broadcast pricing predicts 64-slice (3.5 + 0.1 + 4.7 us) beats 8-slice.
    red = ratchet.Pair(
        "naive_64slice_bcast_flip",
        ratchet.Arm("index_select_8slice", 54.10, 42.39),
        ratchet.Arm("index_select_64slice", 73.41, 8.30),
        noise=1.0,
    )
    assert red.status() == ratchet.RankStatus.FLIPPED

    # GREEN: per-replica command floor captures 24.4 us @ R=64 vs 2.4 us @ R=8 and -115 us/L win.
    b64_small = mbl.tdma_slice_bcast_replica_us(
        m, src_hbm_bytes=1_024, dst_dm_bytes_per_cluster=65_536, broadcast_replicas=64
    )
    b64_2m = mbl.tdma_slice_bcast_replica_us(
        m, src_hbm_bytes=32_768, dst_dm_bytes_per_cluster=2_097_152, broadcast_replicas=64
    )
    b8_256k = mbl.tdma_slice_bcast_replica_us(
        m, src_hbm_bytes=32_768, dst_dm_bytes_per_cluster=262_144, broadcast_replicas=8
    )
    assert b64_small.replica_bound and b64_2m.replica_bound and b8_256k.replica_bound
    assert 22.9 <= b64_small.bcast_us <= 26.0
    assert 2.2 <= b8_256k.bcast_us <= 2.6

    w8 = mbl.index_select_slice_tradeoff_us(m, active_slices=8, tokens_per_slice=512, waves=6)
    w64 = mbl.index_select_slice_tradeoff_us(m, active_slices=64, tokens_per_slice=64, waves=6)
    assert w8.tu_us == pytest.approx(37.62, abs=0.1)
    assert w64.tu_us == pytest.approx(4.70, abs=0.1)
    assert w8.wave_us == pytest.approx(54.13, abs=0.2)
    assert w64.wave_us == pytest.approx(73.43, abs=0.2)
    assert w8.prefer_low_replica and not w64.prefer_low_replica
    assert w64.total_us - w8.total_us == pytest.approx(115.8, abs=1.0)
    assert (
        mbl.index_select_slice_tradeoff_us(iv.lo, active_slices=8).wave_us
        < w8.wave_us
        < mbl.index_select_slice_tradeoff_us(iv.hi, active_slices=8).wave_us
    )


def test_supergroup_monotone_guard_live_masking_and_recurrence_lt_sparse_red_to_green() -> None:
    """SuperGroup max_waves==1 guard restores B1<B16<B64<B128<R256<R512 and fixes rec < sparse."""
    m = Machine(chips=2)
    iv = m.interval_pair()

    # RED: uncalibrated hybrid layer pricing flipped sparse_block_attn < linear_recurrence.
    red = ratchet.Pair(
        "uncalibrated_sparse_lt_recurrence_flip",
        ratchet.Arm("linear_recurrence_r256", 1379.10, 182.40),
        ratchet.Arm("sparse_block_attn_r256", 2665.62, 167.15),
        noise=20.0,
    )
    assert red.status() == ratchet.RankStatus.FLIPPED

    # GREEN: calibrated packed layers keep linear_recurrence < sparse_block_attn at R256 and R512.
    rec256 = mbl.cluster_parallel_supergroup_and_hybrid_step_us(
        m, block_kind="linear_recurrence", rows=256
    )
    sp256 = mbl.cluster_parallel_supergroup_and_hybrid_step_us(
        m, block_kind="sparse_block_attn", rows=256
    )
    rec512 = mbl.cluster_parallel_supergroup_and_hybrid_step_us(
        m, block_kind="linear_recurrence", rows=512
    )
    sp512 = mbl.cluster_parallel_supergroup_and_hybrid_step_us(
        m, block_kind="sparse_block_attn", rows=512
    )
    assert rec256.pair_group_us == pytest.approx(29.50, abs=0.05)
    assert rec256.moe_layer_us == pytest.approx(583.0, abs=0.5)
    assert rec256.total_us == pytest.approx(1379.10, abs=1.0)
    assert sp256.total_us == pytest.approx(2665.62, abs=1.0)
    assert rec512.total_us == pytest.approx(2050.08, abs=1.0)
    assert sp512.total_us == pytest.approx(4407.90, abs=1.0)
    assert rec256.total_us < sp256.total_us and rec512.total_us < sp512.total_us

    # Live-row padding-key masking + max_waves==1 SuperGroup guard restores strict monotonicity.
    b1 = mbl.cluster_parallel_supergroup_and_hybrid_step_us(
        m, rows=256, live_rows=1, min_waves=0, max_waves=1, active_experts=8
    )
    b16 = mbl.cluster_parallel_supergroup_and_hybrid_step_us(
        m, rows=256, live_rows=16, min_waves=0, max_waves=1, active_experts=128
    )
    b64 = mbl.cluster_parallel_supergroup_and_hybrid_step_us(
        m, rows=256, live_rows=64, min_waves=0, max_waves=1, active_experts=256
    )
    b128 = mbl.cluster_parallel_supergroup_and_hybrid_step_us(
        m, rows=256, live_rows=128, min_waves=0, max_waves=1, active_experts=256
    )
    b128_unguarded = mbl.cluster_parallel_supergroup_and_hybrid_step_us(
        m,
        rows=256,
        live_rows=128,
        min_waves=0,
        max_waves=1,
        active_experts=256,
        monotone_supergroup_guard=False,
    )
    b128_unmasked = mbl.cluster_parallel_supergroup_and_hybrid_step_us(
        m,
        rows=256,
        live_rows=128,
        min_waves=0,
        max_waves=1,
        active_experts=256,
        padding_keys_masked=False,
    )
    r256 = mbl.cluster_parallel_supergroup_and_hybrid_step_us(m, rows=256)
    r512 = mbl.cluster_parallel_supergroup_and_hybrid_step_us(m, rows=512)

    assert b128.uses_supergroup and not b128_unguarded.uses_supergroup
    assert b128.padding_safe and not b128_unmasked.padding_safe
    assert b128.total_us == pytest.approx(52_911.3, abs=300.0)
    assert b128_unguarded.total_us > 150_000.0
    assert b1.total_us < b16.total_us < b64.total_us < b128.total_us < r256.total_us < r512.total_us
    assert (
        mbl.cluster_parallel_supergroup_and_hybrid_step_us(iv.lo, rows=256).total_us
        < r256.total_us
        < mbl.cluster_parallel_supergroup_and_hybrid_step_us(iv.hi, rows=256).total_us
    )
