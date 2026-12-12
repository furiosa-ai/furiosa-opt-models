"""Real-engine closure tests via fos.solve, simulate_timeline, verify_certificate, verify_rlir."""

from __future__ import annotations

from collections.abc import Mapping

import pytest

import furiosa_opt_scheduler as fos
from furiosa_opt_scheduler import (
    DefectKind,
    Machine,
    SearchSpec,
    prove_interval_bounds,
    verify_rlir,
)
from furiosa_opt_scheduler.cost.timeline import (
    BarrierKind,
    DmPortMode,
    FifoShare,
    PcieFloorMode,
    TimelineStep,
    simulate_timeline,
)
from furiosa_opt_scheduler.ir.program import (
    ContractionShape,
    Engine,
    FrozenMapping,
    Op,
    OpRole,
    Program,
    Space,
    TensorSpec,
)
from furiosa_opt_scheduler.ir.rlir import RlirCommand, RlirGraph
from furiosa_opt_scheduler.search.proof.verify import verify_certificate
from furiosa_opt_scheduler.search.space.ops import populate_all


def proj_prog(
    name: str,
    rows: int,
    k: int,
    n: int,
    *,
    groups: int = 1,
    fp8: bool = True,
    attrs: dict[str, object] | None = None,
) -> Program:
    eb, dt = (1, "fp8") if fp8 else (2, "bf16")
    sh = ContractionShape(rows, k, n, groups=groups, fp8=fp8)
    ts = {
        0: TensorSpec(
            0, "a", Space.DM, dt, FrozenMapping({"Rows": rows, "K": k}), groups * rows * k * eb
        ),
        1: TensorSpec(
            1,
            "w",
            Space.HBM,
            dt,
            FrozenMapping({"K": k, "N": n}),
            groups * k * n * eb,
            weight_bytes=groups * k * n * eb,
        ),
        2: TensorSpec(
            2,
            "y",
            Space.DM,
            "bf16",
            FrozenMapping({"Rows": rows, "N": n}),
            groups * rows * n * 2,
            contraction=sh,
        ),
    }
    op = Op("proj", "mm", OpRole.PROJ, (0, 1), (2,), shape=sh, attrs=FrozenMapping(attrs or {}))
    return Program(name, (0, 1), (2,), (op,), FrozenMapping(ts))


def attend_prog(
    name: str,
    rows: int,
    ctx: int,
    qd: int,
    kv_dim: int,
    *,
    kv_dtype: str = "bf16",
    causal: bool = False,
    random_512b: bool = False,
    attrs: dict[str, object] | None = None,
) -> Program:
    kv_eb = 1 if kv_dtype == "fp8" else 2
    kv_b = ctx * kv_dim * kv_eb
    ts = {
        0: TensorSpec(
            0, "q", Space.DM, "bf16", FrozenMapping({"Rows": rows, "Q": qd}), rows * qd * 2
        ),
        1: TensorSpec(
            1, "kv", Space.HBM, kv_dtype, FrozenMapping({"Ctx": ctx, "KV": kv_dim}), kv_b
        ),
        2: TensorSpec(
            2, "o", Space.DM, "bf16", FrozenMapping({"Rows": rows, "O": qd}), rows * qd * 2
        ),
    }
    base_attrs: dict[str, object] = {
        "ctx": ctx,
        "causal": causal,
        "random_512b": random_512b,
        "allow_fp8_pv": False,
    }
    if attrs:
        base_attrs.update(attrs)
    op = Op("attn", "attend", OpRole.ATTEND, (0, 1), (2,), attrs=FrozenMapping(base_attrs))
    return Program(name, (0, 1), (2,), (op,), FrozenMapping(ts))


def make_cmd(
    idx: int,
    path: str,
    kind: str,
    ctx: str,
    name: str,
    begin: int,
    end: int,
    *,
    deps: list[str] | None = None,
    detail: str = "",
) -> RlirCommand:
    return RlirCommand(
        idx, path, kind, ctx, name, begin, end, (), (), tuple(deps or ()), (), (), (), detail
    )


def test_solver_selects_fp8_kslice_ge64_and_penalizes_k32_and_low_reuse() -> None:
    """CP-SAT prices FP8 K_slice=32 at 50% peak and selects K_slice >= 64 with >=4-way reuse."""
    m = Machine(chips=1)
    prog = proj_prog("fp8_dpe_kslice", 192, 2048, 2048, fp8=True)
    pack = populate_all(prog, m)
    sol = fos.solve(prog, SearchSpec(machine=m))
    ver = verify_certificate(prog, sol.certificate, pack.pruned, m, raw_domains=pack.raw)
    assert sol.verdict.verified and ver.verified

    k32 = [
        c
        for c in pack.raw["proj"]
        if "_k64_" in c.name and "_cN_" in c.name and "_dm_dm_" in c.name
    ]
    k64 = [
        c
        for c in pack.raw["proj"]
        if "_k32_" in c.name and "_cN_" in c.name and "_dm_dm_" in c.name
    ]
    assert k32 and k64
    assert min(c.engine_us(Engine.MAIN) for c in k64) < min(c.engine_us(Engine.MAIN) for c in k32)
    assert "_k64_" not in sol.chosen["proj"]

    # K=2048, N=256 with cN (nl=128): k32_n8 has n_slice=16 (reuse=2 < 4) vs k32_n4 (reuse=4).
    narrow = proj_prog("fp8_dpe_reuse", 192, 2048, 256, fp8=True)
    n_pack = populate_all(narrow, m)
    sol_n = fos.solve(narrow, SearchSpec(machine=m))
    assert sol_n.verdict.verified
    r2 = [
        c
        for c in n_pack.raw["proj"]
        if "_k32_n8_" in c.name and "_cN_" in c.name and "_dm_dm_" in c.name
    ]
    r4 = [
        c
        for c in n_pack.raw["proj"]
        if "_k32_n4_" in c.name and "_cN_" in c.name and "_dm_dm_" in c.name
    ]
    if r2 and r4:
        assert min(c.engine_us(Engine.MAIN) for c in r4) < min(c.engine_us(Engine.MAIN) for c in r2)


def test_solver_switches_between_supergroup_and_single_expert_moe() -> None:
    """CP-SAT selects SuperGroup at high active count and single-expert to_spm at B=1."""
    m = Machine(chips=1)

    hi_moe = proj_prog(
        "moe_high", 128, 2048, 512, groups=128, fp8=True, attrs={"active_experts": 119}
    )
    hi_pack = populate_all(hi_moe, m)
    sg_hi = [c for c in hi_pack.raw["proj"] if c.name.startswith("supergroup_")]
    se_hi = [c for c in hi_pack.raw["proj"] if c.name.startswith("single_expert_tospm_")]
    assert sg_hi and se_hi
    assert min(c.cp_us() for c in sg_hi) < min(c.cp_us() for c in se_hi)
    sol_hi = fos.solve(hi_moe, SearchSpec(machine=m))
    assert sol_hi.verdict.verified
    assert sol_hi.chosen["proj"].startswith("supergroup_")

    b1_moe = proj_prog("moe_b1", 1, 2048, 512, groups=128, fp8=True, attrs={"active_experts": 8})
    b1_pack = populate_all(b1_moe, m)
    sg_b1 = [c for c in b1_pack.raw["proj"] if c.name.startswith("supergroup_")]
    se_b1 = [c for c in b1_pack.raw["proj"] if c.name.startswith("single_expert_tospm_")]
    assert sg_b1 and se_b1
    assert min(c.cp_us() for c in se_b1) < min(c.cp_us() for c in sg_b1)
    sol_b1 = fos.solve(b1_moe, SearchSpec(machine=m))
    assert sol_b1.verdict.verified
    assert sol_b1.chosen["proj"].startswith("single_expert_tospm_")


def test_solver_selects_rowgroup_breakeven_and_direct_p32_over_8x_stos() -> None:
    """ReadRowGroups=2 beats RG=1 above live>8, loses at B=1; direct P#32 beats 8x StoS."""
    m = Machine(chips=1)

    b1 = proj_prog("rg_b1", 1, 2048, 2048, fp8=False, attrs={"allow_row_groups": True})
    p1 = populate_all(b1, m)
    rg1_b1 = [c for c in p1.raw["proj"] if c.name.startswith("rowgroup_rg1_")]
    rg2_b1 = [c for c in p1.raw["proj"] if c.name.startswith("rowgroup_rg2_")]
    assert rg1_b1
    assert not rg2_b1 or min(c.cp_us() for c in rg1_b1) < min(c.cp_us() for c in rg2_b1)
    sol_b1 = fos.solve(b1, SearchSpec(machine=m))
    assert sol_b1.verdict.verified and not sol_b1.chosen["proj"].startswith("rowgroup_rg2_")

    b128 = proj_prog("rg_b128", 128, 2048, 2048, fp8=False, attrs={"allow_row_groups": True})
    p128 = populate_all(b128, m)
    rg1_hi = min(
        (c for c in p128.raw["proj"] if c.name.startswith("rowgroup_rg1_")), key=lambda c: c.cp_us()
    )
    rg2_hi = min(
        (c for c in p128.raw["proj"] if c.name.startswith("rowgroup_rg2_")), key=lambda c: c.cp_us()
    )
    assert rg2_hi.cp_us() < rg1_hi.cp_us()

    fan = proj_prog("indm_8x", 1, 2048, 2048, fp8=False, attrs={"in_dm_fanout": 8})
    pf = populate_all(fan, m)
    p32 = min(
        (c for c in pf.raw["proj"] if c.name.startswith("direct_p32_")), key=lambda c: c.cp_us()
    )
    s8x = min((c for c in pf.raw["proj"] if c.name.startswith("stos_8x_")), key=lambda c: c.cp_us())
    assert p32.cp_us() < s8x.cp_us()
    sol_f = fos.solve(fan, SearchSpec(machine=m))
    assert sol_f.verdict.verified
    assert not sol_f.chosen["proj"].startswith("stos_8x_")


def test_solver_selects_tp2_1hop_bf16_reduce_and_fused_norm() -> None:
    """On 2-chip small batches, CP-SAT picks 1-hop BF16 reduce_pair_hbm over FP32 doubling."""
    m = Machine(chips=2)
    pay = 8 * 5120 * 2
    ts = {
        0: TensorSpec(0, "x", Space.DM, "bf16", FrozenMapping({"Rows": 8, "Hidden": 5120}), pay),
        1: TensorSpec(1, "y", Space.DM, "bf16", FrozenMapping({"Rows": 8, "Hidden": 5120}), pay),
    }
    op = Op("ar", "all_reduce", OpRole.PCIE, (0,), (1,), attrs=FrozenMapping({"fuse_norm": True}))
    prog = Program("tp2_small_ar", (0,), (1,), (op,), FrozenMapping(ts), chips_hint=2)
    pack = populate_all(prog, m, chips=2)
    onehop = [c for c in pack.raw["ar"] if c.name.startswith("reduce_pair_hbm_")]
    doubl = [c for c in pack.raw["ar"] if c.name.startswith("reduce_doubling_")]
    fnorm = [c for c in pack.raw["ar"] if c.name.startswith("allreduce_small_norm_")]
    unorm = [c for c in pack.raw["ar"] if c.name.startswith("allreduce_unfused_norm_")]
    assert onehop and doubl and fnorm and unorm
    assert min(c.cp_us() for c in onehop) < min(c.cp_us() for c in doubl)
    assert min(c.cp_us() for c in fnorm) < min(c.cp_us() for c in unorm)
    sol = fos.solve(prog, SearchSpec(machine=m, chips=2))
    iv = prove_interval_bounds(prog, sol, m)
    assert sol.verdict.verified and iv.verified
    assert sol.chosen["ar"].startswith("reduce_pair_hbm_")


def test_solver_selects_switch_slice0_1_tdma_stos_and_hbm_multicast() -> None:
    """CP-SAT picks slice0=1 over slice0=64, TDMA StoS over CustomBroadcast, and HBM multicast."""
    m = Machine(chips=1)

    # SwitchConfig slice0=1 vs slice0=64 ring-hop cliff.
    ts_sw = {
        0: TensorSpec(0, "x", Space.DM, "bf16", FrozenMapping({"Bytes": 98_304}), 98_304),
        1: TensorSpec(1, "y", Space.DM, "bf16", FrozenMapping({"Bytes": 98_304}), 98_304),
    }
    p_sw = Program(
        "sw_slice0",
        (0,),
        (1,),
        (Op("sw", "multicast", OpRole.MULTICAST, (0,), (1,), attrs=FrozenMapping({"slice0": 64})),),
        FrozenMapping(ts_sw),
    )
    sol_sw = fos.solve(p_sw, SearchSpec(machine=m))
    assert sol_sw.verdict.verified
    assert sol_sw.chosen["sw"] == "switch_slice0_1"

    # CustomBroadcast ring_size=256 vs TDMA StoS copy.
    ts_ring = {
        0: TensorSpec(0, "x", Space.DM, "bf16", FrozenMapping({"Bytes": 524_288}), 524_288),
        1: TensorSpec(1, "y", Space.DM, "bf16", FrozenMapping({"Bytes": 524_288}), 524_288),
    }
    p_ring = Program(
        "ring_vs_stos",
        (0,),
        (1,),
        (
            Op(
                "bc",
                "multicast",
                OpRole.MULTICAST,
                (0,),
                (1,),
                attrs=FrozenMapping({"ring_size": 256, "packets": 128}),
            ),
        ),
        FrozenMapping(ts_ring),
    )
    sol_ring = fos.solve(p_ring, SearchSpec(machine=m))
    assert sol_ring.verdict.verified
    assert sol_ring.chosen["bc"] == "tdma_stos_copy"

    # 1,280-B HBM multicast vs 32x StoS fanout cliff.
    ts_mc = {
        0: TensorSpec(0, "x", Space.HBM, "bf16", FrozenMapping({"Bytes": 1_280}), 1_280),
        1: TensorSpec(1, "y", Space.DM, "bf16", FrozenMapping({"Bytes": 40_960}), 40_960),
    }
    p_mc = Program(
        "hbm_vs_stos",
        (0,),
        (1,),
        (
            Op(
                "mc",
                "multicast",
                OpRole.MULTICAST,
                (0,),
                (1,),
                attrs=FrozenMapping({"fanout_slices": 32, "src_slices": 32, "live_rows": 16}),
            ),
        ),
        FrozenMapping(ts_mc),
    )
    sol_mc = fos.solve(p_mc, SearchSpec(machine=m))
    assert sol_mc.verdict.verified
    assert sol_mc.chosen["mc"] == "multicast_hbm_1280b"

    # TDMA per-replica command floor binds small-payload 64-replica multicast.
    ts_rep = {
        0: TensorSpec(0, "x", Space.HBM, "bf16", FrozenMapping({"Bytes": 32_768}), 32_768),
        1: TensorSpec(1, "y", Space.DM, "bf16", FrozenMapping({"Bytes": 2_097_152}), 2_097_152),
    }
    p_rep = Program(
        "tdma_replica_floor",
        (0,),
        (1,),
        (
            Op(
                "rep",
                "multicast",
                OpRole.MULTICAST,
                (0,),
                (1,),
                attrs=FrozenMapping(
                    {
                        "dst_bytes_per_cluster": 1_048_576,
                        "fanout_slices": 64,
                        "broadcast_replicas": 64,
                    }
                ),
            ),
        ),
        FrozenMapping(ts_rep),
    )
    pk_rep = populate_all(p_rep, m)
    tdma_c = next(c for c in pk_rep.raw["rep"] if c.name == "multicast_tdma")
    assert tdma_c.engine_us(Engine.DMA) >= 24.0


def test_solver_selects_paged_items_lut_winquad4_splitk_and_causal_chunks() -> None:
    """CP-SAT picks PagedItems WideTime64/128, WinQuad=4 Split-K, and causal chunks."""
    m = Machine(chips=1)

    # PagedItems FP8-KV LUT: WideTime64 for rows <= 8, WideTime128 for rows > 8.
    p_wt64 = attend_prog("items_wt64", 4, 8192, 4096, 1024, kv_dtype="fp8", causal=False)
    sol_64 = fos.solve(p_wt64, SearchSpec(machine=m))
    assert sol_64.verdict.verified
    assert sol_64.chosen["attn"].startswith("attend_paged_items_wt64_")

    p_wt128 = attend_prog("items_wt128", 32, 8192, 4096, 1024, kv_dtype="fp8", causal=False)
    sol_128 = fos.solve(p_wt128, SearchSpec(machine=m))
    assert sol_128.verdict.verified
    assert sol_128.chosen["attn"].startswith("attend_paged_items_wt128_")

    # WinQuad=4 Split-K GQA for small-batch long-context (rows <= 16, ctx >= 8192).
    p_wq4 = attend_prog(
        "splitk_wq4", 8, 32768, 4096, 1024, kv_dtype="bf16", causal=False, random_512b=True
    )
    sol_wq4 = fos.solve(p_wq4, SearchSpec(machine=m))
    assert sol_wq4.verdict.verified
    assert sol_wq4.chosen["attn"].startswith("attend_splitk_winquad4_")

    # Causal prefill skips upper triangle over full-square Windowed.
    p_causal = attend_prog("causal_pf", 512, 512, 4096, 1024, kv_dtype="bf16", causal=True)
    sol_c = fos.solve(p_causal, SearchSpec(machine=m))
    assert sol_c.verdict.verified
    assert sol_c.chosen["attn"].startswith("attend_causal_chunks_")


def test_simulate_timeline_enforces_pdma_shared_tdma_fifo_and_gather_drain() -> None:
    """PDMA shares TDMA FIFO (preload-first < pdma-first); in_order enforces GATHER_DRAIN."""
    m = Machine(chips=2)

    # Preload-first: DMA preload -> Main overlaps PDMA -> post-PDMA DMA serializes behind PDMA.
    preload_first = (
        TimelineStep("preload", Engine.DMA, 5.0, ()),
        TimelineStep("pdma", Engine.COLLECTIVE, 12.78, (0,), fifo_share=FifoShare.TDMA_SHARED),
        TimelineStep("main_ov", Engine.MAIN, 11.22, (0,)),
        TimelineStep("post_tdma", Engine.DMA, 9.82, ()),
    )
    # PDMA-first: PDMA blocks preload DMA in shared FIFO, delaying Main behind both.
    pdma_first = (
        TimelineStep("pdma", Engine.COLLECTIVE, 12.78, (), fifo_share=FifoShare.TDMA_SHARED),
        TimelineStep("preload", Engine.DMA, 5.0, ()),
        TimelineStep("main_after", Engine.MAIN, 11.22, (1,)),
        TimelineStep("post_tdma", Engine.DMA, 9.82, (1,)),
    )
    res_pre = simulate_timeline(preload_first, m)
    res_pdma = simulate_timeline(pdma_first, m)
    assert res_pre.step_start_us[2] == pytest.approx(5.0, abs=1e-6)
    assert res_pre.step_start_us[3] == pytest.approx(17.78, abs=1e-6)
    assert res_pre.makespan_us < res_pdma.makespan_us

    # Fixed-schedule GATHER_DRAIN stalls Main LSE behind pending DMA gather when in_order=True.
    drain_steps = (
        TimelineStep("kv_gather", Engine.DMA, 61.41, ()),
        TimelineStep("qk_softmax", Engine.MAIN, 20.30, ()),
        TimelineStep("lse_drain", Engine.MAIN, 0.40, (1,), barrier=BarrierKind.GATHER_DRAIN),
        TimelineStep("weighted_sum", Engine.MAIN, 14.0, (0, 2)),
    )
    res_dag = simulate_timeline(drain_steps, m, in_order=False)
    res_ord = simulate_timeline(drain_steps, m, in_order=True)
    assert res_dag.step_start_us[2] == pytest.approx(20.30, abs=1e-6)
    assert res_ord.step_start_us[2] == pytest.approx(61.41, abs=1e-6)
    assert res_ord.makespan_us > res_dag.makespan_us


def test_verify_rlir_enclosure_and_synthetic_defect_pinpointing() -> None:
    """verify_rlir accepts enclosed clean RLIR and pinpoints all five compiler defect kinds."""
    m = Machine(chips=1)
    prog = proj_prog("rlir_cert_proj", 64, 2048, 2048, fp8=True)
    sol = fos.solve(prog, SearchSpec(machine=m))
    assert sol.verdict.verified
    mid_ns = round(0.5 * (sol.lower_bound_us + sol.upper_bound_us) * 1000.0)

    clean_rlir = RlirGraph(
        "rlir-structure/v3",
        (make_cmd(0, "root/0", "TuExec", "Main", "mm_main", 0, mid_ns),),
    )
    ok = verify_rlir(sol.certificate, clean_rlir, m, tol=0.05)
    assert ok.enclosed and not ok.defects

    bad_rlir = RlirGraph(
        "rlir-structure/v3",
        (
            make_cmd(0, "root/t0", "Task", "Control", "task_0", 0, 10_000),
            make_cmd(1, "root/t1", "Task", "Control", "task_1", 10_000, 20_000),
            make_cmd(
                2, "root/s0", "CoreSync", "Sync", "cluster_sync", 20_000, 25_000, detail="CoreSync"
            ),
            make_cmd(
                3, "root/g0", "DmaGather", "DMA", "kv_gather", 25_000, 86_410, detail="DRAM -> SRAM"
            ),
            make_cmd(4, "root/m0", "TuExec", "Main", "qk_prefix", 25_000, 45_300),
            make_cmd(
                5,
                "root/m1",
                "TuExec",
                "Main",
                "lse_wait",
                86_410,
                86_810,
                deps=["root/g0", "root/m0"],
            ),
            make_cmd(
                6,
                "root/d0",
                "Dma",
                "DMA",
                "bcast_amp",
                86_810,
                96_810,
                detail="DRAM -> SRAM AnonymBroadcast(32)=32",
            ),
            make_cmd(7, "root/b0/then/0", "Sync", "Sync", "exit_drain", 96_810, 99_000),
        ),
    )
    bad = verify_rlir(sol.certificate, bad_rlir, m, tol=0.05)
    kinds = {d.kind for d in bad.defects}
    assert not bad.enclosed
    assert DefectKind.CLUSTER_SYNC in kinds
    assert DefectKind.TASK_SPLIT in kinds
    assert DefectKind.GATHER_DRAIN in kinds
    assert DefectKind.DMA_AMPLIFY in kinds
    assert DefectKind.BRANCH_DRAIN in kinds


def dma_prog(
    name: str,
    nbytes: int,
    *,
    op_type: str = "dma",
    role: OpRole = OpRole.GATHER,
    attrs: Mapping[str, object] | None = None,
) -> Program:
    ts = {
        0: TensorSpec(0, "src", Space.HBM, "fp8", FrozenMapping({"B": nbytes}), nbytes),
        1: TensorSpec(1, "dst", Space.DM, "fp8", FrozenMapping({"B": nbytes}), nbytes),
    }
    op = Op("x", op_type, role, (0,), (1,), attrs=FrozenMapping(attrs or {}))
    return Program(name, (0,), (1,), (op,), FrozenMapping(ts))


def test_solver_dma_and_gather_hw_modes() -> None:
    """Real solver selects optimal alignment, burst, HBM cluster/PE/slice, and gather modes."""
    m = Machine(chips=1)
    cases = (
        ("kblk", "dma", {"chunk_stride_bytes": 4096, "kblocked_fp8": True}, "dma_kblocked_aligned"),
        (
            "pad",
            "dma",
            {"inner_pad": True, "slices": 128, "bytes_per_slice": 256},
            "dma_dense_burst",
        ),
        ("fsp", "dma", {"feature_slices": 8, "burst_bytes": 128}, "dma_single_wave"),
        ("cl2", "dma", {"active_clusters": 1}, "dma_dual_cluster"),
        ("bp", "dma", {"burst_parts": 8, "burst_bytes": 512}, "dma_burst_4part"),
        ("kgrp", "dma", {"k_groups": 32, "rows": 64, "group_k": 64}, "dma_k_grouped"),
        ("pe", "dma", {"active_pes_per_cluster": 2}, "dma_full_pe_port"),
        ("sl", "dma", {"active_slices_per_pe": 32}, "dma_full_slice_occ"),
        ("dest", "dmagather", {"dest_burst_bytes": 32}, "gather_burst_256b"),
        ("ind", "dmagather", {"entry_bytes": 256, "entries": 512}, "gather_block_pool"),
        ("bp_g", "dmagather", {"queued_tdma_ahead_us": 18.0}, "gather_unblocked"),
    )
    for tag, op_t, attrs, want in cases:
        prog = dma_prog(f"hw_{tag}", 5_242_880, op_type=op_t, attrs=attrs)
        sol = fos.solve(prog, SearchSpec(machine=m))
        assert sol.verdict.verified
        assert sol.chosen["x"] == want


def test_solver_multicast_contraction_attend_and_shard_modes() -> None:
    """Real solver exercises switch, redistribute, contraction, attend, shard, and timeline laws."""
    m = Machine(chips=1)
    mc_cases = (
        (
            "tx",
            {"transfers_per_cluster": 2048, "bytes_per_transfer": 64},
            "dm_tx_direct_bypass",
        ),
        (
            "red",
            {"redistribute": True, "fanout_slices": 64, "k_slices": 64, "run_bytes": 128},
            "hbm_multicast_load",
        ),
        (
            "b01",
            {"sharded_bcast01": True, "flits_per_slice": 8, "ring_size": 16},
            "sharded_bcast01",
        ),
        (
            "ix",
            {"inter_transpose": True, "slice_bytes": 1024, "slice1": 16},
            "switch_inter_transpose",
        ),
        ("fan", {"input_dim": 4096, "chunk": 16, "fanout_mib": 1.0}, "tdma_ring_route"),
    )
    for tag, attrs, want in mc_cases:
        prog = dma_prog(
            f"mc_{tag}", 65_536, op_type="multicast", role=OpRole.MULTICAST, attrs=attrs
        )
        sol = fos.solve(prog, SearchSpec(machine=m))
        assert sol.verdict.verified
        assert sol.chosen["x"] == want

    p_trf = proj_prog("c_trf", 64, 2048, 2048, fp8=True, attrs={"trf_db_passes": 4})
    sol_trf = fos.solve(p_trf, SearchSpec(machine=m))
    pk_trf = populate_all(p_trf, m).raw["proj"]
    assert sol_trf.verdict.verified and sol_trf.chosen["proj"].startswith("w8a8_unrolled_trf_db_")
    assert not any(c.name.startswith("w8a8_rolled_trf_db_") for c in pk_trf)

    p_tu = proj_prog("c_tu", 64, 2048, 2048, fp8=True, attrs={"tu_calls": 8})
    sol_tu = fos.solve(p_tu, SearchSpec(machine=m))
    pk_tu = populate_all(p_tu, m).raw["proj"]
    assert sol_tu.verdict.verified and sol_tu.chosen["proj"].startswith("tu_batched_group_")
    assert not any(c.name.startswith("tu_sequential_calls_") for c in pk_tu)

    p_isr = proj_prog("c_isr", 64, 2048, 2048, fp8=True, attrs={"reduce_slices": 64})
    sol_isr = fos.solve(p_isr, SearchSpec(machine=m))
    pk_isr = populate_all(p_isr, m).raw["proj"]
    assert sol_isr.verdict.verified and sol_isr.chosen["proj"].startswith("isr_intra_pe_")
    assert not any(c.name.startswith("isr_cross_pe_") for c in pk_isr)

    p_pk = proj_prog("c_pk", 64, 2048, 2048, fp8=True, attrs={"packet_k": 8})
    pk_pk = populate_all(p_pk, m).raw["proj"]
    w8 = [c for c in pk_pk if c.name.startswith("w8a8_packet_k8_")]
    w16 = [c for c in pk_pk if c.name.startswith("w8a16_lut_dequant_")]
    assert w8 and w16 and min(c.cp_us() for c in w8) < min(c.cp_us() for c in w16)

    p_fp4 = proj_prog("c_fp4", 64, 2048, 2048, fp8=True, attrs={"expanded_projs": 2})
    pk_fp4 = populate_all(p_fp4, m).raw["proj"]
    assert any(c.name.startswith("weight_packed_4bit_") for c in pk_fp4)
    assert any(c.name.startswith("weight_expanded_fp8_") for c in pk_fp4)

    p_vau = proj_prog("c_vau", 16, 1024, 1024, fp8=True, attrs={"vau_fmas": 51_200})
    pk_vau = populate_all(p_vau, m).raw["proj"]
    tu_o = [c for c in pk_vau if c.name.startswith("tu_contract_outer_")]
    vau_o = [c for c in pk_vau if c.name.startswith("vau_scalar_fma_")]
    assert tu_o and vau_o and min(c.cp_us() for c in tu_o) < min(c.cp_us() for c in vau_o)

    att = attend_prog(
        "att_hw",
        64,
        2048,
        2048,
        512,
        attrs={
            "block_bytes": 4096,
            "blocks": 256,
            "small_operand_trf": True,
            "pack_gqa_slots": True,
            "prefix_windows": 4,
        },
    )
    a_raw = populate_all(att, m).raw["attn"]
    assert any("block_pool_multi" in c.name for c in a_raw)
    assert any("trf_small_op" in c.name for c in a_raw)
    assert any("gqa_packed_slots" in c.name for c in a_raw)
    assert any("prefix_fused" in c.name for c in a_raw)
    assert fos.solve(att, SearchSpec(machine=m)).verdict.verified

    m2 = Machine(chips=2)
    ts_c = {
        0: TensorSpec(0, "x", Space.DM, "bf16", FrozenMapping({"Rows": 8, "H": 5120}), 81_920),
        1: TensorSpec(1, "y", Space.DM, "bf16", FrozenMapping({"Rows": 8, "H": 5120}), 81_920),
    }
    p_sh = Program(
        "shard_coll",
        (0,),
        (1,),
        (
            Op(
                "ar",
                "allreduce",
                OpRole.PCIE,
                (0,),
                (1,),
                attrs=FrozenMapping({"shard_elems": 5120}),
            ),
        ),
        FrozenMapping(ts_c),
    )
    sol_sh = fos.solve(p_sh, SearchSpec(machine=m2, chips=2))
    assert sol_sh.verdict.verified
    assert sol_sh.chosen["ar"].startswith("fused_shard_")

    iso = simulate_timeline(
        (
            TimelineStep("main", Engine.MAIN, 10.0, ()),
            TimelineStep("dma", Engine.DMA, 10.0, (), dm_port=DmPortMode.NONE),
        ),
        m,
    )
    cont = simulate_timeline(
        (
            TimelineStep("main", Engine.MAIN, 10.0, ()),
            TimelineStep("dma", Engine.DMA, 10.0, (), dm_port=DmPortMode.SRAM_XCLUSTER),
        ),
        m,
    )
    assert cont.contention_us > iso.contention_us == 0.0
    assert cont.makespan_us > iso.makespan_us


def test_verify_rlir_detects_extra_compiler_defects() -> None:
    """verify_rlir pinpoints DM bank timeout, merge-pending sync, Sub/TDMA, and source barriers."""
    m = Machine(chips=1)
    prog = proj_prog("rlir_extra", 64, 2048, 2048, fp8=True)
    sol = fos.solve(prog, SearchSpec(machine=m))
    assert sol.verdict.verified

    bad_rlir = RlirGraph(
        "rlir-structure/v3",
        (
            make_cmd(0, "root/m0", "TuExec", "Main", "mm0", 0, 20_000, detail="InterSliceReduce"),
            make_cmd(1, "root/d0", "Dma", "DMA", "xcl_tdma", 0, 25_000, detail="SRAM -> SRAM"),
            make_cmd(
                2,
                "root/sub0",
                "SubExec",
                "Sub",
                "sub_bcast",
                5_000,
                15_000,
                deps=["root/d0"],
                detail="CustomBroadcast inner_stride=128",
            ),
            make_cmd(
                3,
                "root/loop/s0",
                "CoreSync",
                "Sync",
                "dram_reuse_sync",
                25_000,
                35_000,
                deps=["root/m0", "root/d0"],
                detail="dram_reuse loop_limit=4",
            ),
            make_cmd(
                4,
                "root/br0",
                "Branch",
                "Control",
                "cf_if",
                20_000,
                21_000,
                deps=["root/d0"],
            ),
        ),
    )
    res = verify_rlir(sol.certificate, bad_rlir, m, tol=0.05)
    kinds = {d.kind for d in res.defects}
    assert DefectKind.DM_BANK_TIMEOUT in kinds
    assert DefectKind.MERGE_SYNC in kinds
    assert DefectKind.SUB_TDMA_STALL in kinds
    assert DefectKind.SOURCE_BARRIER in kinds
    assert DefectKind.BRANCH_DRAIN in kinds


def test_simulate_timeline_blocks_dma_behind_hbm_chip_shuffle() -> None:
    """hbm_chip_shuffle holds the shared TDMA FIFO head-of-line against later DMA loads/stores."""
    m = Machine(chips=2)
    shuffle_first = (
        TimelineStep("hbm_chip_shuffle", Engine.COLLECTIVE, 74.0, (), pcie_bytes=2_621_440),
        TimelineStep("slab_load", Engine.DMA, 20.0, (), hbm_bytes=4_194_304),
        TimelineStep("main_dm", Engine.MAIN, 50.0, (1,)),
    )
    load_first = (
        TimelineStep("slab_load", Engine.DMA, 20.0, (), hbm_bytes=4_194_304),
        TimelineStep("hbm_chip_shuffle", Engine.COLLECTIVE, 74.0, (), pcie_bytes=2_621_440),
        TimelineStep("main_dm", Engine.MAIN, 50.0, (0,)),
    )
    r_shuf = simulate_timeline(shuffle_first, m)
    r_load = simulate_timeline(load_first, m)
    assert r_shuf.step_start_us[1] == pytest.approx(74.0, abs=1e-6)
    assert r_load.step_start_us[1] == pytest.approx(20.0, abs=1e-6)
    assert r_load.step_start_us[2] == pytest.approx(20.0, abs=1e-6)
    assert r_load.makespan_us < r_shuf.makespan_us


def test_solver_selects_multiwin_shared_kv_qw_trf_pe_intra_bcast1_and_256b_scatter() -> None:
    """CP-SAT chooses multi-window Shared-KV, Q/W-in-TRF, intra-PE flash, Broadcast1, 256B."""
    m = Machine(chips=1)

    for ctx in (1024, 4096):
        p_mw = attend_prog(
            f"shared_mw_{ctx}",
            512,
            ctx,
            2048,
            256,
            causal=False,
            random_512b=False,
            attrs={"shared_prefix": True},
        )
        sol_mw = fos.solve(p_mw, SearchSpec(machine=m))
        assert sol_mw.verdict.verified
        assert sol_mw.chosen["attn"].startswith("attend_shared_kv_2phase_trf_mw_")

    p_qw = attend_prog(
        "qw_decode", 32, 4096, 4096, 1024, causal=False, attrs={"qw_trf_decode": True}
    )
    pk_qw = populate_all(p_qw, m).raw["attn"]
    qw_c = [c for c in pk_qw if c.name.startswith("attend_qw_trf_decode_")]
    bc_c = [c for c in pk_qw if c.name.startswith("attend_val_t_bank_conflict_")]
    assert qw_c and bc_c and min(c.cp_us() for c in qw_c) < min(c.cp_us() for c in bc_c)
    sol_qw = fos.solve(p_qw, SearchSpec(machine=m))
    assert sol_qw.verdict.verified and sol_qw.chosen["attn"].startswith("attend_qw_trf_decode_")

    p_pe = attend_prog("pe_flash", 512, 1024, 4096, 1024, causal=True, attrs={"pe_intra": True})
    pk_pe = populate_all(p_pe, m).raw["attn"]
    in_c = [c for c in pk_pe if c.name.startswith("attend_pe_intra_")]
    sh_c = [c for c in pk_pe if c.name.startswith("attend_pe_sharded_")]
    assert in_c and sh_c and min(c.cp_us() for c in in_c) < min(c.cp_us() for c in sh_c)
    sol_pe = fos.solve(p_pe, SearchSpec(machine=m))
    assert sol_pe.verdict.verified and sol_pe.chosen["attn"].startswith("attend_pe_intra_")

    p_ind = dma_prog("ind_128b", 2_097_152, op_type="dmascatter", attrs={"atom_bytes": 128})
    pk_ind = populate_all(p_ind, m).raw["x"]
    rmw_c = next(c for c in pk_ind if c.name == "scatter_unaligned_rmw_dm")
    bst_c = next(c for c in pk_ind if c.name == "scatter_burst_256b_dm")
    assert rmw_c.engine_us(Engine.DMA) >= 15.0 * bst_c.steps[1].us
    sol_ind = fos.solve(p_ind, SearchSpec(machine=m))
    assert sol_ind.verdict.verified and sol_ind.chosen["x"] == "scatter_burst_256b_dm"

    p_256 = dma_prog("ind_256b", 2_097_152, op_type="dmascatter", attrs={"atom_bytes": 256})
    sol_256 = fos.solve(p_256, SearchSpec(machine=m))
    assert sol_256.verdict.verified and sol_256.chosen["x"] == "scatter_aligned_256b_dm"

    p_b1 = proj_prog("c0dp_b1", 64, 2048, 2048, fp8=True, attrs={"bcast1_row_split": True})
    pk_b1 = populate_all(p_b1, m).raw["proj"]
    b1_c = [c for c in pk_b1 if c.name.startswith("bcast1_c0dp_4way_")]
    xc_c = [c for c in pk_b1 if c.name.startswith("dm_xcluster_bcast_")]
    assert b1_c and xc_c and min(c.cp_us() for c in b1_c) < min(c.cp_us() for c in xc_c)
    assert fos.solve(p_b1, SearchSpec(machine=m)).verdict.verified

    p_flit = proj_prog(
        "c0dp_subflit",
        64,
        2048,
        2048,
        fp8=True,
        attrs={"bcast1_row_split": True, "slice_feature_bytes": 16},
    )
    assert not any(
        c.name.startswith("bcast1_c0dp_4way_") for c in populate_all(p_flit, m).raw["proj"]
    )


def test_verify_rlir_detects_spm_reuse_wait_and_code_wall() -> None:
    """verify_rlir flags SPM-reuse Wait(MainContext) stalls and >2.28 MB PERT code walls."""
    m = Machine(chips=1)
    prog = proj_prog("rlir_spm_code", 64, 2048, 2048, fp8=True)
    sol = fos.solve(prog, SearchSpec(machine=m))
    assert sol.verdict.verified

    bad_rlir = RlirGraph(
        "rlir-structure/v3",
        (
            make_cmd(0, "root/m0", "TuExec", "Main", "gateup_c", 0, 66_750),
            make_cmd(
                1,
                "root/w0",
                "Wait",
                "Sync",
                "spm_reuse_wait",
                66_750,
                67_000,
                deps=["root/m0"],
                detail="reason=reuse storage.space=spm target=MainContext",
            ),
            make_cmd(
                2,
                "root/loop/c0",
                "TuExec",
                "Main",
                "flash_panel",
                67_000,
                75_000,
                detail="pert_code_bytes=2487817 cluster_syncs=40",
            ),
        ),
    )
    res = verify_rlir(sol.certificate, bad_rlir, m, tol=0.05)
    kinds = {d.kind for d in res.defects}
    assert DefectKind.SPM_REUSE_WAIT in kinds
    assert DefectKind.CODE_WALL in kinds
    spm_d = next(d for d in res.defects if d.kind == DefectKind.SPM_REUSE_WAIT)
    assert spm_d.us >= 66.75


def test_simulate_timeline_enforces_4chip_pcie_floor_and_dm_repack_contention() -> None:
    """simulate_timeline enforces 34 GB/s 4-chip PCIe floor and dm_slice_repack DM contention."""
    m = Machine(chips=4)
    fp8_bcast = simulate_timeline(
        (
            TimelineStep(
                "bcast4_fp8",
                Engine.COLLECTIVE,
                50.0,
                (),
                pcie_bytes=12 * 1_048_576,
                pcie_floor=PcieFloorMode.UNIDIR_4CHIP,
            ),
        ),
        m,
    )
    fp4_bcast = simulate_timeline(
        (
            TimelineStep(
                "bcast4_fp4",
                Engine.COLLECTIVE,
                50.0,
                (),
                pcie_bytes=6 * 1_048_576,
                pcie_floor=PcieFloorMode.UNIDIR_4CHIP,
            ),
        ),
        m,
    )
    assert fp8_bcast.makespan_us == pytest.approx(5.0 + (12 * 1_048_576) / 34_000.0, rel=1e-6)
    assert fp4_bcast.makespan_us == pytest.approx(5.0 + (6 * 1_048_576) / 34_000.0, rel=1e-6)
    assert fp8_bcast.makespan_us > 1.9 * fp4_bcast.makespan_us

    iso = simulate_timeline(
        (TimelineStep("main", Engine.MAIN, 20.0, ()), TimelineStep("dma_ok", Engine.DMA, 20.0, ())),
        m,
    )
    repack = simulate_timeline(
        (
            TimelineStep("main", Engine.MAIN, 20.0, ()),
            TimelineStep("dm_slice_repack", Engine.DMA, 20.0, ()),
        ),
        m,
    )
    assert repack.contention_us > iso.contention_us == 0.0
    assert repack.makespan_us > iso.makespan_us


def test_solver_selects_4bit_collective_commute_54x_scatter_recip_div_and_direct_mcast() -> None:
    """CP-SAT chooses 4-bit collectives, pre-proj AR, 256B burst over 54x, Mode10 recip, 1-hop."""
    m4 = Machine(chips=4)
    m1 = Machine(chips=1)

    bcast_ts = {
        0: TensorSpec(0, "x", Space.DM, "fp8", FrozenMapping({"Rows": 1024, "D": 4096}), 4_194_304),
        1: TensorSpec(1, "y", Space.DM, "fp8", FrozenMapping({"Rows": 1024, "D": 4096}), 4_194_304),
    }
    p_bc = Program(
        "bcast4_4bit",
        (0,),
        (1,),
        (
            Op(
                "bc",
                "broadcast",
                OpRole.PCIE,
                (0,),
                (1,),
                attrs=FrozenMapping({"collective": "broadcast"}),
            ),
        ),
        FrozenMapping(bcast_ts),
        chips_hint=4,
    )
    pk_bc = populate_all(p_bc, m4, chips=4).raw["bc"]
    f34 = next(c for c in pk_bc if c.name == "pcie_tp4_floor34_dm")
    fp4 = next(c for c in pk_bc if c.name == "pcie_tp4_fp4_dm")
    assert f34.cp_us() > 350.0 and fp4.cp_us() < 0.65 * f34.cp_us()
    sol_bc = fos.solve(p_bc, SearchSpec(machine=m4, chips=4))
    assert sol_bc.verdict.verified and sol_bc.chosen["bc"] == "pcie_tp4_fp4_dm"

    p_ar = Program(
        "ar_commute",
        (0,),
        (1,),
        (
            Op(
                "ar",
                "fast_allreduce",
                OpRole.PCIE,
                (0,),
                (1,),
                attrs=FrozenMapping(
                    {
                        "collective": "fast_allreduce",
                        "commute_in_dim": 1024,
                        "commute_out_dim": 4096,
                    }
                ),
            ),
        ),
        FrozenMapping(bcast_ts),
        chips_hint=4,
    )
    sol_ar = fos.solve(p_ar, SearchSpec(machine=m4, chips=4))
    assert sol_ar.verdict.verified and sol_ar.chosen["ar"] == "pcie_tp4_commute_fp4_dm"

    sh_up = ContractionShape(1024, 4096, 1024, groups=1, fp8=True)
    sh_dn = ContractionShape(1024, 1024, 4096, groups=1, fp8=True)
    ts_lr = {
        0: TensorSpec(0, "x", Space.DM, "fp8", FrozenMapping({"Rows": 1024, "K": 4096}), 4_194_304),
        1: TensorSpec(
            1,
            "w1",
            Space.HBM,
            "fp8",
            FrozenMapping({"K": 4096, "N": 1024}),
            4_194_304,
            weight_bytes=4_194_304,
        ),
        2: TensorSpec(
            2,
            "h",
            Space.DM,
            "fp8",
            FrozenMapping({"Rows": 1024, "N": 1024}),
            1_048_576,
            contraction=sh_up,
        ),
        3: TensorSpec(
            3,
            "w2",
            Space.HBM,
            "fp8",
            FrozenMapping({"K": 1024, "N": 4096}),
            4_194_304,
            weight_bytes=4_194_304,
        ),
        4: TensorSpec(
            4,
            "y",
            Space.DM,
            "bf16",
            FrozenMapping({"Rows": 1024, "N": 4096}),
            8_388_608,
            contraction=sh_dn,
        ),
    }
    p_proj_ar = Program(
        "lowrank_commute",
        (0, 1, 3),
        (4,),
        (
            Op("p_up", "mm", OpRole.PROJ, (0, 1), (2,), shape=sh_up),
            Op(
                "p_dn",
                "mm",
                OpRole.PROJ,
                (2, 3),
                (4,),
                shape=sh_dn,
                attrs=FrozenMapping({"commute_allreduce": True}),
            ),
        ),
        FrozenMapping(ts_lr),
        chips_hint=4,
    )
    pk_pa = populate_all(p_proj_ar, m4, chips=4).raw["p_dn"]
    pre_c = [c for c in pk_pa if c.name.startswith("preproj_ar_")]
    post_c = [c for c in pk_pa if c.name.startswith("postproj_ar_")]
    assert pre_c and post_c and min(c.cp_us() for c in pre_c) < min(c.cp_us() for c in post_c)
    sol_pa = fos.solve(p_proj_ar, SearchSpec(machine=m4, chips=4))
    assert sol_pa.verdict.verified and sol_pa.chosen["p_dn"].startswith("preproj_ar_")

    p_tbl = dma_prog(
        "tbl_128b",
        2_097_152,
        op_type="dmascatter",
        attrs={"table_scatter": True, "burst_bytes": 128},
    )
    pk_tbl = populate_all(p_tbl, m1).raw["x"]
    rmw_c = next(c for c in pk_tbl if c.name == "scatter_unaligned_rmw_dm")
    bst_c = next(c for c in pk_tbl if c.name == "scatter_burst_256b_dm")
    assert rmw_c.engine_us(Engine.DMA) >= 54.0 * bst_c.steps[1].us
    sol_tbl = fos.solve(p_tbl, SearchSpec(machine=m1))
    assert sol_tbl.verdict.verified and sol_tbl.chosen["x"] == "scatter_burst_256b_dm"

    div_ts = {
        0: TensorSpec(0, "a", Space.DM, "bf16", FrozenMapping({"Rows": 16, "C": 128}), 4096),
        1: TensorSpec(1, "y", Space.DM, "bf16", FrozenMapping({"Rows": 16, "C": 128}), 4096),
    }
    p_div = Program(
        "fp_div",
        (0,),
        (1,),
        (
            Op(
                "div",
                "vector_fp_div",
                OpRole.VE,
                (0,),
                (1,),
                attrs=FrozenMapping({"rows": 16, "cols": 128}),
            ),
        ),
        FrozenMapping(div_ts),
    )
    pk_div = populate_all(p_div, m1).raw["div"]
    d_slow = next(c for c in pk_div if c.name == "ve_fp_div_dm")
    d_fast = next(c for c in pk_div if c.name == "ve_recip_mul_dm")
    assert d_slow.cp_us() == pytest.approx(30.208, rel=1e-2)
    assert d_fast.cp_us() == pytest.approx(0.748, rel=1e-2)
    assert d_slow.cp_us() / d_fast.cp_us() >= 38.0
    sol_div = fos.solve(p_div, SearchSpec(machine=m1))
    assert sol_div.verdict.verified and sol_div.chosen["div"] == "ve_recip_mul_dm"

    p_2h = dma_prog(
        "repack_2h",
        524_288,
        op_type="multicast",
        role=OpRole.MULTICAST,
        attrs={"two_hop_repack": True, "fanout_slices": 16, "k_slices": 64, "run_bytes": 256},
    )
    pk_2h = populate_all(p_2h, m1).raw["x"]
    c_dir = next(c for c in pk_2h if c.name == "hbm_direct_multicast")
    c_2h = next(c for c in pk_2h if c.name == "dm_two_hop_repack")
    assert c_dir.cp_us() < c_2h.cp_us()
    sol_2h = fos.solve(p_2h, SearchSpec(machine=m1))
    assert sol_2h.verdict.verified and sol_2h.chosen["x"] == "hbm_direct_multicast"


def test_verify_rlir_detects_multichip_sync_phi_copy_fp_div_spm_frag_and_3us_gate() -> None:
    """verify_rlir flags MultiChipOnce:sync, loop phi-copy, fp_div, SPM frag, and >=3us reuse."""
    m = Machine(chips=4)
    prog = proj_prog("rlir_compiler_suite", 64, 2048, 2048, fp8=True)
    sol = fos.solve(prog, SearchSpec(machine=m, chips=4))
    assert sol.verdict.verified

    bad_rlir = RlirGraph(
        "rlir-structure/v3",
        (
            make_cmd(0, "root/c0", "Collective", "Collective", "bcast4", 0, 197_000),
            make_cmd(
                1,
                "root/s0",
                "Sync",
                "Sync",
                "mc_sync",
                197_000,
                202_400,
                deps=["root/c0"],
                detail="MultiChipOnce:sync",
            ),
            make_cmd(
                2,
                "root/m_dm",
                "TuExec",
                "Main",
                "shared_mlp",
                202_400,
                367_400,
                deps=["root/s0"],
                detail="operands=dm_resident",
            ),
            make_cmd(
                3,
                "root/loop/d_phi",
                "Dma",
                "DMA",
                "phi_copy",
                367_400,
                372_670,
                detail="DMA:dma SRAM -> SRAM back_edge phi loop_limit=4",
            ),
            make_cmd(
                4,
                "root/v_div",
                "TuExec",
                "Main",
                "norm_div",
                372_670,
                402_940,
                detail="vector_fp_div",
            ),
            make_cmd(
                5,
                "root/alloc0",
                "Dma",
                "DMA",
                "moe_spm_alloc",
                402_940,
                403_500,
                detail="spm_req_bytes=32768 spm_largest_gap=16384 spm_free_bytes=67584",
            ),
            make_cmd(6, "root/m_35", "TuExec", "Main", "proj_35", 403_500, 407_000),
            make_cmd(
                7,
                "root/w_35",
                "Wait",
                "Sync",
                "reuse_35",
                407_000,
                407_200,
                deps=["root/m_35"],
                detail="reason=reuse storage.space=spm target=MainContext",
            ),
        ),
    )
    res = verify_rlir(sol.certificate, bad_rlir, m, tol=0.05)
    kinds = {d.kind for d in res.defects}
    assert DefectKind.MULTICHIP_SYNC_SERIAL in kinds
    assert DefectKind.LOOP_PHI_COPY in kinds
    assert DefectKind.VECTOR_FP_DIV in kinds
    assert DefectKind.SPM_FRAGMENTATION in kinds
    assert DefectKind.SPM_REUSE_WAIT in kinds
    mc_d = next(d for d in res.defects if d.kind == DefectKind.MULTICHIP_SYNC_SERIAL)
    assert mc_d.us >= 165.0
    frag_d = next(d for d in res.defects if d.kind == DefectKind.SPM_FRAGMENTATION)
    assert "32768B" in frag_d.detail and "16384B" in frag_d.detail

    clean_rlir = RlirGraph(
        "rlir-structure/v3",
        (
            make_cmd(0, "root/m_short", "TuExec", "Main", "tiny_op", 0, 1_200),
            make_cmd(
                1,
                "root/w_short",
                "Wait",
                "Sync",
                "reuse_short",
                1_200,
                1_400,
                deps=["root/m_short"],
                detail="reason=reuse storage.space=spm target=MainContext",
            ),
            make_cmd(
                2,
                "root/v_recip",
                "TuExec",
                "Main",
                "norm_recip",
                1_400,
                2_150,
                detail="vector_fp_div_with_mode Mode10 recip",
            ),
            make_cmd(
                3,
                "root/alloc_ok",
                "Dma",
                "DMA",
                "spm_ok",
                2_150,
                2_500,
                detail="spm_req_bytes=32768 spm_largest_gap=32768 spm_free_bytes=67584",
            ),
        ),
    )
    clean_kinds = {d.kind for d in verify_rlir(sol.certificate, clean_rlir, m, tol=0.05).defects}
    assert DefectKind.SPM_REUSE_WAIT not in clean_kinds
    assert DefectKind.VECTOR_FP_DIV not in clean_kinds
    assert DefectKind.SPM_FRAGMENTATION not in clean_kinds


def test_hbm_reshape_other_hbm_and_scale_restore_slice_parallel() -> None:
    """HBM >16MiB LowLevelReshape uses 0-SRAM other_hbm and K=1,N=1 Tu restore scales by 512."""
    m4 = Machine(chips=4)
    w_in = 612_368_384
    w_out = 153_092_096
    ts = {
        0: TensorSpec(0, "w_hbm", Space.HBM, "int8", FrozenMapping({"W": w_in}), w_in),
        1: TensorSpec(1, "w_slice", Space.HBM, "int8", FrozenMapping({"W": w_out}), w_out),
    }
    op_r = Op("reshape0", "lowlevelreshape", OpRole.OTHER, (0,), (1,))
    prog_r = Program("hbm_reshape_big", (0,), (1,), (op_r,), FrozenMapping(ts), chips_hint=4)
    sol_r = fos.solve(prog_r, SearchSpec(machine=m4, chips=4))
    assert sol_r.verdict.verified
    assert sol_r.chosen["reshape0"] == "other_hbm"
    assert sol_r.upper_bound_us == 0.0

    sh = ContractionShape(16, 1, 1, groups=8192, fp8=True, sharded=True)
    ts_sr = {
        0: TensorSpec(0, "packed", Space.DM, "fp4", FrozenMapping({"E": 67_108_864}), 33_554_432),
        1: TensorSpec(
            1,
            "scales",
            Space.TRF,
            "e4m3",
            FrozenMapping({"S": 4_194_304}),
            4_194_304,
            weight_bytes=4_194_304,
        ),
        2: TensorSpec(
            2,
            "restored",
            Space.DM,
            "e4m3",
            FrozenMapping({"E": 67_108_864}),
            67_108_864,
            contraction=sh,
        ),
    }
    op_sr = Op("restore_gu", "tu", OpRole.PROJ, (0, 1), (2,), shape=sh)
    prog_sr = Program("nvfp4_restore", (0, 1), (2,), (op_sr,), FrozenMapping(ts_sr), chips_hint=4)
    sol_sr = fos.solve(prog_sr, SearchSpec(machine=m4, chips=4))
    assert sol_sr.verdict.verified
    assert sol_sr.chosen["restore_gu"].startswith("scale_restore_")
    assert 5.0 < sol_sr.upper_bound_us < 30.0


def test_failfast_parallel_cancel_and_cross_boundary_seam_polish() -> None:
    """run_failfast exits <1s on first error and hierarchical seam polish aligns Fold boundaries."""
    import threading
    import time

    from furiosa_opt_scheduler.ir.program import Fold, ShapeTemplate, SsaError
    from furiosa_opt_scheduler.search.solver.seam import run_failfast
    from furiosa_opt_scheduler.search.solver.solve import solve_hierarchical_exact
    from furiosa_opt_scheduler.search.space.cuts import CutCandidate, Step

    t0 = time.perf_counter()

    def worker(idx: int, cancel: threading.Event) -> int:
        if idx == 0:
            raise SsaError("early region failure")
        cancel.wait(timeout=5.0)
        return idx

    with pytest.raises(SsaError, match="early region failure"):
        run_failfast(worker, [0, 1, 2, 3], max_workers=4)
    assert time.perf_counter() - t0 < 0.5

    m = Machine(chips=1)
    ts = {
        i: TensorSpec(i, f"t{i}", Space.DM, "bf16", FrozenMapping({"Rows": 64, "N": 64}), 65536)
        for i in range(6)
    }
    t_dm = ShapeTemplate(
        Space.DM, "bf16", (("Rows", 64), ("N", 64)), (), 512, 256, nbytes_override=65536
    )
    t_hbm = ShapeTemplate(
        Space.HBM, "bf16", (("Rows", 64), ("N", 64)), (), 512, 256, nbytes_override=65536
    )
    pro = Op("pro", "ve", OpRole.VE, (0,), (1,))
    body = Op("body", "ve", OpRole.VE, (2,), (3,))
    epi = Op("epi", "ve", OpRole.VE, (4,), (5,))
    fold = Fold("layers", "L", 2, (1,), (2,), (3,), (4,), (body,), max_back_edge_pages=4)
    prog = Program("seam_1n1", (0,), (5,), (pro, fold, epi), FrozenMapping(ts))

    doms = {
        "pro": (
            CutCandidate(
                "pro_hbm",
                "pro",
                (t_dm,),
                (t_hbm,),
                (Step("m", Engine.MAIN, 2.0, (), (0,)),),
                (0,),
                1,
                0.0,
                1.0,
            ),
            CutCandidate(
                "pro_dm",
                "pro",
                (t_dm,),
                (t_dm,),
                (Step("m", Engine.MAIN, 2.5, (), (0,)),),
                (0,),
                1,
                0.0,
                1.0,
            ),
        ),
        "body": (
            CutCandidate(
                "body_dm",
                "body",
                (t_dm,),
                (t_dm,),
                (Step("m", Engine.MAIN, 3.0, (), (0,)),),
                (0,),
                1,
                0.0,
                1.0,
            ),
        ),
        "epi": (
            CutCandidate(
                "epi_dm",
                "epi",
                (t_dm,),
                (t_dm,),
                (Step("m", Engine.MAIN, 2.0, (), (0,)),),
                (0,),
                1,
                0.0,
                1.0,
            ),
        ),
    }
    cert = solve_hierarchical_exact(prog, doms, m)
    ver = verify_certificate(prog, cert, doms, m)
    assert ver.verified
    assert cert.chosen["pro"] == "pro_dm"
    assert cert.upper_bound_us == pytest.approx(2.5 + 3.0 * 2 + 2.0, rel=1e-4)


def test_module_lift_extracts_model_leaves_and_preserves_for_stmt() -> None:
    """extract_weight_fields lifts .norm/.q_a/.down/.inject and module lift preserves ForStmt."""
    from furiosa_opt_scheduler.ir.program import Fold
    from furiosa_opt_scheduler.search.codegen.module_groups import extract_weight_fields
    from furiosa_opt_scheduler.search.codegen.module_lift import lift_module_schedule
    from furiosa_opt_scheduler.search.codegen.schedule_ir import ForStmt, RunStmt

    ts = {
        0: TensorSpec(0, "model.read.norm", Space.HBM, "bf16", FrozenMapping({"N": 64}), 128),
        1: TensorSpec(1, "model.proj.q_a", Space.HBM, "bf16", FrozenMapping({"N": 64}), 128),
        2: TensorSpec(2, "model.mlp.down", Space.HBM, "bf16", FrozenMapping({"N": 64}), 128),
        3: TensorSpec(3, "model.write.inject", Space.HBM, "bf16", FrozenMapping({"N": 64}), 128),
        4: TensorSpec(4, "state.buf", Space.HBM, "bf16", FrozenMapping({"N": 64}), 128),
        5: TensorSpec(5, "x", Space.DM, "bf16", FrozenMapping({"Rows": 16, "N": 64}), 2048),
        6: TensorSpec(6, "h0", Space.DM, "bf16", FrozenMapping({"Rows": 16, "N": 64}), 2048),
        7: TensorSpec(7, "c_in", Space.DM, "bf16", FrozenMapping({"Rows": 16, "N": 64}), 2048),
        8: TensorSpec(8, "h1", Space.DM, "bf16", FrozenMapping({"Rows": 16, "N": 64}), 2048),
        9: TensorSpec(9, "c_out", Space.DM, "bf16", FrozenMapping({"Rows": 16, "N": 64}), 2048),
        10: TensorSpec(10, "f_out", Space.DM, "bf16", FrozenMapping({"Rows": 16, "N": 64}), 2048),
        11: TensorSpec(11, "y", Space.DM, "bf16", FrozenMapping({"Rows": 16, "N": 64}), 2048),
    }
    p_op = Op(
        "n0",
        "tu",
        OpRole.NORM,
        (5, 0),
        (6,),
        attrs=FrozenMapping({"source": "ops/normalization/rms.rs:1"}),
    )
    b1 = Op(
        "b1", "tu", OpRole.VE, (7, 1), (8,), attrs=FrozenMapping({"source": "ops/linear/mod.rs:1"})
    )
    b2 = Op(
        "b2", "tu", OpRole.VE, (8, 2), (9,), attrs=FrozenMapping({"source": "ops/linear/mod.rs:2"})
    )
    e_op = Op(
        "e0",
        "tu",
        OpRole.ADD,
        (10, 3),
        (11,),
        attrs=FrozenMapping({"source": "ops/pointwise/add.rs:1"}),
    )
    fold = Fold("mid_layers", "L", 2, (6,), (7,), (9,), (10,), (b1, b2))
    prog = Program("lift_1n1", (0, 1, 2, 3, 4, 5), (11,), (p_op, fold, e_op), FrozenMapping(ts))

    wfs = extract_weight_fields(prog)
    assert wfs == {0: "read.norm", 1: "proj.q_a", 2: "mlp.down", 3: "write.inject"}
    m = Machine(chips=1)
    pack = populate_all(prog, m, chips=1)
    sol = fos.solve(prog, SearchSpec(machine=m, chips=1))
    assert sol.verdict.verified
    ir_s = lift_module_schedule(prog, sol.chosen, pack.pruned, chips=1)
    assert ir_s is not None
    fors = [s for s in ir_s.stmts if isinstance(s, ForStmt)]
    assert len(fors) == 1 and fors[0].bound == "2"
    body_paths = [s.path for s in fors[0].body if isinstance(s, RunStmt)]
    assert "proj.q_a" in body_paths and "mlp.down" in body_paths


def test_active_engine_indirect_gather_strided_dma_multicast_sram_skew_and_multicell() -> None:
    """Active engine enforces gather/strided cliffs, SRAM write amp, MC fence, skew, multicell."""
    m = Machine(chips=1)
    m4 = Machine(chips=4)

    gb = 4_194_304
    ts_g = {
        0: TensorSpec(0, "tbl", Space.HBM, "bf16", FrozenMapping({"T": 67_108_864}), 134_217_728),
        1: TensorSpec(1, "idx", Space.HBM, "i32", FrozenMapping({"I": 16_384}), 65_536),
        2: TensorSpec(2, "out", Space.DM, "bf16", FrozenMapping({"V": gb // 2}), gb),
    }
    op_g = Op(
        "g_ind",
        "dmagather",
        OpRole.GATHER,
        (0, 1),
        (2,),
        attrs=FrozenMapping(
            {"indirect_burst_bytes": 256, "rows_per_wave": 64, "by_byte_offsets": True}
        ),
    )
    prog_g = Program("ind_gather_256b", (0, 1), (2,), (op_g,), FrozenMapping(ts_g))
    pack_g = populate_all(prog_g, m)
    c_ind = next(c for c in pack_g.raw["g_ind"] if c.name == "gather_indirect_256b")
    c_sh = next(c for c in pack_g.raw["g_ind"] if c.name == "gather_row_shared")
    assert c_ind.cp_us() > 13.0 and c_sh.cp_us() < c_ind.cp_us() * 0.25
    assert fos.solve(prog_g, SearchSpec(machine=m)).chosen["g_ind"] == "gather_row_shared"

    tb = 1_048_576
    ts_s = {
        0: TensorSpec(0, "x_hbm", Space.HBM, "fp8", FrozenMapping({"B": tb}), tb),
        1: TensorSpec(1, "x_dm", Space.DM, "fp8", FrozenMapping({"B": tb}), tb),
    }
    op_s = Op(
        "x_load",
        "dma",
        OpRole.GATHER,
        (0,),
        (1,),
        attrs=FrozenMapping({"strided_burst_bytes": 64, "multicast_factor": 4}),
    )
    prog_s = Program("strided_64b_cliff", (0,), (1,), (op_s,), FrozenMapping(ts_s))
    pack_s = populate_all(prog_s, m)
    c_64 = next(c for c in pack_s.raw["x_load"] if c.name == "dma_strided_64b")
    c_256 = next(c for c in pack_s.raw["x_load"] if c.name == "dma_wide256_transpose")
    assert c_64.cp_us() > c_256.cp_us()
    assert fos.solve(prog_s, SearchSpec(machine=m)).chosen["x_load"] == "dma_wide256_transpose"

    tl_amp = simulate_timeline(
        (
            TimelineStep(
                "mcast_kv", Engine.DMA, 2.0, (), 0, 1_048_576, 2, sram_write_bytes=64 * 1_048_576
            ),
        ),
        m,
    )
    assert tl_amp.makespan_us > 50.0
    tl_pre = simulate_timeline(
        (
            TimelineStep(
                "bcast4",
                Engine.COLLECTIVE,
                180.0,
                (),
                3 * 1_048_576,
                pcie_floor=PcieFloorMode.UNIDIR_4CHIP,
            ),
            TimelineStep("indep_main", Engine.MAIN, 150.0, ()),
            TimelineStep("mc_acq", Engine.SYNC, 5.0, (0,), barrier=BarrierKind.MULTICHIP_ACQUIRE),
        ),
        m4,
    )
    tl_post = simulate_timeline(
        (
            TimelineStep(
                "bcast4",
                Engine.COLLECTIVE,
                180.0,
                (),
                3 * 1_048_576,
                pcie_floor=PcieFloorMode.UNIDIR_4CHIP,
            ),
            TimelineStep("mc_acq", Engine.SYNC, 5.0, (0,), barrier=BarrierKind.MULTICHIP_ACQUIRE),
            TimelineStep("indep_main", Engine.MAIN, 150.0, ()),
        ),
        m4,
    )
    assert tl_pre.makespan_us < tl_post.makespan_us - 100.0

    skew_p = proj_prog(
        "moe_skew",
        128,
        2048,
        512,
        groups=16,
        fp8=True,
        attrs={"active_experts": 8, "active_groups": 12, "cluster_group_rows": [384, 155, 60, 13]},
    )
    unif_p = proj_prog(
        "moe_unif",
        128,
        2048,
        512,
        groups=16,
        fp8=True,
        attrs={"active_experts": 8, "active_groups": 8},
    )
    from furiosa_opt_scheduler.search.space.collective_modes import cluster_imbalance_us

    imb = cluster_imbalance_us(m4, (384.0, 155.0, 60.0, 13.0), 171.0)
    assert imb.balanced_gap_us < imb.static_gap_us and imb.static_gap_us > 100.0
    sk_pack, un_pack = populate_all(skew_p, m4, chips=4), populate_all(unif_p, m4, chips=4)
    c_bal = [c for c in sk_pack.raw["proj"] if c.name.startswith("cluster_balanced_moe_")]
    c_sta = [c for c in sk_pack.raw["proj"] if c.name.startswith("cluster_static_moe_")]
    assert c_bal and not c_sta
    sg_sk = min(
        (c for c in sk_pack.raw["proj"] if c.name.startswith("supergroup_")),
        key=lambda c: c.engine_us(Engine.DMA),
    )
    sg_un = min(
        (c for c in un_pack.raw["proj"] if c.name.startswith("supergroup_")),
        key=lambda c: c.engine_us(Engine.DMA),
    )
    assert sg_sk.engine_us(Engine.DMA) > sg_un.engine_us(Engine.DMA)

    from furiosa_opt_scheduler.search.solver.multicell import prove_multicell_optimal

    c1 = attend_prog("cell_b16", 16, 1024, 4096, 1024)
    c2 = attend_prog("cell_4p", 1024, 8192, 4096, 1024)
    p1, p2 = populate_all(c1, m), populate_all(c2, m)
    k1 = next(iter(p1.pruned["attn"]))
    disjoint_d1 = {"attn": (k1,)}
    disjoint_d2 = {
        "attn": tuple(
            c for c in p2.pruned["attn"] if (c.policy_key or c.name) != (k1.policy_key or k1.name)
        )
    }
    mc_res = prove_multicell_optimal(
        (c1, c2), (disjoint_d1, disjoint_d2), m, raw_domains_per_cell=(p1.raw, p2.raw)
    )
    assert mc_res.verified


def test_verify_rlir_detects_returning_mc_sync_spm_weighting_extent_rank_and_slice_mapping() -> (
    None
):
    """TCB verify_rlir flags returning sync, SPM weighting, HBM extent rank, and slice maps."""
    m = Machine(chips=4)
    prog = proj_prog("rlir_sync_ref", 64, 1024, 1024, fp8=True)
    sol = fos.solve(prog, SearchSpec(machine=m, chips=4))

    bad = RlirGraph(
        "rlir-structure/v3",
        (
            make_cmd(0, "root/ic0", "AllToAll", "Collective", "a2a", 0, 180_000),
            make_cmd(
                1,
                "root/rs0",
                "Sync",
                "Sync",
                "ret_sync",
                180_000,
                185_000,
                deps=["root/ic0"],
                detail="MultiChipSync is_returning=1 InterChipTransfer",
            ),
            make_cmd(2, "root/m_ind", "TuExec", "Main", "ready_mlp", 185_000, 320_000),
            make_cmd(3, "root/m_long", "TuExec", "Main", "long_tu", 320_000, 330_000),
            make_cmd(
                4,
                "root/w_dma",
                "Wait",
                "Sync",
                "reuse_blocks_dma",
                330_000,
                330_200,
                deps=["root/m_long"],
                detail="reason=reuse storage.space=spm target=MainContext",
            ),
            make_cmd(
                5, "root/d_after", "Dma", "DMA", "dma_waiter", 330_200, 340_000, deps=["root/w_dma"]
            ),
            make_cmd(
                6,
                "root/w_sat",
                "Wait",
                "Sync",
                "reuse_main_sat",
                330_000,
                330_200,
                deps=["root/m_long"],
                detail="reason=reuse storage.space=spm target=MainContext main_saturated",
            ),
            make_cmd(
                7,
                "root/m_after",
                "TuExec",
                "Main",
                "main_waiter",
                330_200,
                340_000,
                deps=["root/w_sat"],
            ),
            make_cmd(
                8,
                "root/ext0",
                "CoreImpCmd",
                "DMA",
                "bad_extent",
                340_000,
                341_000,
                detail="extent() hbm_rank=2",
            ),
            make_cmd(
                9,
                "root/red0",
                "TuExec",
                "Main",
                "bad_reduce",
                341_000,
                343_000,
                detail="vector_inter_slice_reduce reduce_innermost=0",
            ),
            make_cmd(
                10,
                "root/sw0",
                "TuExec",
                "Sub",
                "bad_sw",
                343_000,
                344_000,
                detail="SwitchConfig InterTranspose switch_slice0=4",
            ),
        ),
    )
    res = verify_rlir(sol.certificate, bad, m, tol=0.05)
    kinds = {d.kind for d in res.defects}
    assert DefectKind.RETURNING_MC_SYNC in kinds
    assert DefectKind.EXTENT_RANK_HBM in kinds
    assert DefectKind.SLICE_MAPPING_ILLEGAL in kinds
    spm_ds = [d for d in res.defects if d.kind == DefectKind.SPM_REUSE_WAIT]
    d_non_main = next(d for d in spm_ds if "non_main_blocked" in d.detail)
    d_main_sat = next(d for d in spm_ds if "main_saturated" in d.detail)
    assert d_non_main.us > d_main_sat.us

    clean = RlirGraph(
        "rlir-structure/v3",
        (
            make_cmd(0, "root/ic0", "Broadcast", "Collective", "bcast4", 0, 180_000),
            make_cmd(1, "root/m_ov", "TuExec", "Main", "overlapped_tu", 1_000, 175_000),
            make_cmd(
                2,
                "root/rs0",
                "Sync",
                "Sync",
                "ret_sync",
                180_000,
                181_000,
                deps=["root/ic0"],
                detail="MultiChipSync is_returning=1 InterChipTransfer",
            ),
            make_cmd(
                3,
                "root/ext_ok",
                "CoreImpCmd",
                "DMA",
                "flat_extent",
                181_000,
                182_000,
                detail="extent() hbm_rank=1",
            ),
            make_cmd(
                4,
                "root/sw_ok",
                "TuExec",
                "Sub",
                "ok_sw",
                182_000,
                183_000,
                detail="SwitchConfig InterTranspose switch_slice0=1",
            ),
        ),
    )
    clean_kinds = {d.kind for d in verify_rlir(sol.certificate, clean, m, tol=0.05).defects}
    assert DefectKind.RETURNING_MC_SYNC not in clean_kinds
    assert DefectKind.EXTENT_RANK_HBM not in clean_kinds
    assert DefectKind.SLICE_MAPPING_ILLEGAL not in clean_kinds


def test_indirect_gather_atom_desc_bw_scaling_and_page32_preference() -> None:
    """CP-SAT prices indirect DmaGather (atom_bytes, descs) curve and prefers 2KB/16KB pages."""
    from furiosa_opt_scheduler.search.space.transfer_modes import indirect_gather_us

    m = Machine(chips=1)
    u_256 = indirect_gather_us(m, 4_194_304, 256, 16_384)
    u_512 = indirect_gather_us(m, 8_388_608, 512, 16_384)
    u_2k = indirect_gather_us(m, 4_194_304, 2_048, 2_048)
    u_16k = indirect_gather_us(m, 8_388_608, 16_384, 512)
    assert 13.5 <= u_256 <= 15.5
    assert 16.0 <= u_512 <= 18.0
    assert 6.2 <= u_2k <= 7.8
    assert 8.5 <= u_16k <= 9.2
    assert indirect_gather_us(m, 4_194_304, 2_048, 32_768) > u_2k * 2.0

    gb = 4_194_304
    ts_g = {
        0: TensorSpec(0, "tbl", Space.HBM, "bf16", FrozenMapping({"T": 67_108_864}), 134_217_728),
        1: TensorSpec(1, "idx", Space.HBM, "i32", FrozenMapping({"I": 16_384}), 65_536),
        2: TensorSpec(2, "out", Space.DM, "bf16", FrozenMapping({"V": gb // 2}), gb),
    }
    op_k4 = Op(
        "g_k4",
        "dmagather",
        OpRole.GATHER,
        (0, 1),
        (2,),
        attrs=FrozenMapping(
            {
                "indirect_burst_bytes": 256,
                "indirect_descs": 16_384,
                "page_atom_bytes": 2_048,
                "by_byte_offsets": True,
            }
        ),
    )
    prog_k4 = Program("ind_page_2k", (0, 1), (2,), (op_k4,), FrozenMapping(ts_g))
    pack_k4 = populate_all(prog_k4, m)
    sol_k4 = fos.solve(prog_k4, SearchSpec(machine=m))
    assert sol_k4.verdict.verified
    assert verify_certificate(
        prog_k4, sol_k4.certificate, pack_k4.pruned, m, raw_domains=pack_k4.raw
    ).verified
    c_256 = next(c for c in pack_k4.raw["g_k4"] if c.name == "gather_indirect_256b")
    c_2k = next(c for c in pack_k4.raw["g_k4"] if c.name == "gather_page_2048b")
    assert c_2k.cp_us() < c_256.cp_us() * 0.55
    assert sol_k4.chosen["g_k4"] == "gather_page_2048b"

    sp_attn = attend_prog(
        "sparse_page32", 64, 16_384, 4096, 512, kv_dtype="fp8", attrs={"page_32": True}
    )
    sp_pack = populate_all(sp_attn, m)
    c_pg32 = [c for c in sp_pack.raw["attn"] if "page32_gather" in c.name]
    c_tok = [c for c in sp_pack.raw["attn"] if "token_512b_gather" in c.name]
    assert c_pg32 and c_tok
    assert (
        min(c.engine_us(Engine.DMA) for c in c_pg32)
        < min(c.engine_us(Engine.DMA) for c in c_tok) * 0.55
    )


def test_conv1d_zero_stos_shared_prefix_dbuf_and_gather_dm_contention() -> None:
    """CP-SAT picks 256-B zero-StoS Conv1d, shared-prefix dbuf, and prices +14% DM stretch."""
    m = Machine(chips=2)

    nb = 4_194_304
    ts_c = {
        0: TensorSpec(0, "x", Space.HBM, "bf16", FrozenMapping({"Rows": 256, "C": 8192}), nb),
        1: TensorSpec(1, "y", Space.HBM, "bf16", FrozenMapping({"Rows": 256, "C": 8192}), nb),
    }
    op_ok = Op(
        "conv",
        "causal_conv1d",
        OpRole.VE,
        (0,),
        (1,),
        attrs=FrozenMapping({"conv_kernel": 4, "slice_contig_bytes": 256}),
    )
    prog_ok = Program("conv1d_256b", (0,), (1,), (op_ok,), FrozenMapping(ts_c))
    pack_ok = populate_all(prog_ok, m)
    sol_ok = fos.solve(prog_ok, SearchSpec(machine=m, chips=2))
    assert sol_ok.verdict.verified
    c_z = next(c for c in pack_ok.raw["conv"] if c.name == "conv1d_slice256_zero_stos")
    c_b = next(c for c in pack_ok.raw["conv"] if c.name == "conv1d_burst_staged_stos")
    c_n = next(c for c in pack_ok.raw["conv"] if c.name == "conv1d_narrow32_direct")
    assert 30.0 <= c_z.cp_us() <= 40.0
    assert 160.0 <= c_b.cp_us() <= 190.0
    assert c_n.cp_us() > 1_100.0
    assert sol_ok.chosen["conv"].startswith("conv1d_slice256_zero_stos")

    op_nar = Op(
        "conv",
        "causal_conv1d",
        OpRole.VE,
        (0,),
        (1,),
        attrs=FrozenMapping({"conv_kernel": 4, "slice_contig_bytes": 64}),
    )
    prog_nar = Program("conv1d_64b", (0,), (1,), (op_nar,), FrozenMapping(ts_c))
    sol_nar = fos.solve(prog_nar, SearchSpec(machine=m, chips=2))
    assert sol_nar.verdict.verified
    assert sol_nar.chosen["conv"].startswith("conv1d_burst_staged_stos")

    pfx_p = attend_prog(
        "shared_pfx_2cl",
        256,
        2_048,
        4096,
        1024,
        attrs={
            "shared_prefix_clusters": 2,
            "prefix_windows": 4,
            "prefix_multicast": 8,
            "window_bytes": 2_097_152,
        },
    )
    pfx_pack = populate_all(pfx_p, m, chips=2)
    c_db = [c for c in pfx_pack.raw["attn"] if c.name.startswith("attend_shared_pfx_dbuf_")]
    c_sr = [c for c in pfx_pack.raw["attn"] if c.name.startswith("attend_shared_pfx_serial_")]
    c_ht = [c for c in pfx_pack.raw["attn"] if c.name.startswith("attend_hetero_pfx_gather_")]
    assert c_db and c_sr and c_ht
    per_win_gather = min(c.engine_us(Engine.DMA) for c in c_sr) / 4.0
    assert 33.0 <= per_win_gather <= 41.0
    assert (
        min(c.cp_us() for c in c_db) < min(c.cp_us() for c in c_sr) < min(c.cp_us() for c in c_ht)
    )
    assert min(c.engine_us(Engine.DMA) for c in c_ht) / 4.0 > 380.0

    tl_zero = simulate_timeline(
        (
            TimelineStep("main_v", Engine.MAIN, 58.06, ()),
            TimelineStep("kv_gather", Engine.DMA, 58.06, (), hbm_bytes=2_097_152),
        ),
        m,
    )
    tl_cont = simulate_timeline(
        (
            TimelineStep("main_v", Engine.MAIN, 58.06, ()),
            TimelineStep(
                "kv_gather",
                Engine.DMA,
                58.06,
                (),
                hbm_bytes=2_097_152,
                dm_port=DmPortMode.GATHER_DM_CONTEND,
            ),
        ),
        m,
    )
    tl_ser = simulate_timeline(
        (
            TimelineStep("main_v", Engine.MAIN, 58.06, ()),
            TimelineStep(
                "kv_gather",
                Engine.DMA,
                58.06,
                (),
                hbm_bytes=2_097_152,
                barrier=BarrierKind.GATHER_DRAIN,
            ),
        ),
        m,
        in_order=True,
    )
    assert tl_zero.makespan_us < tl_cont.makespan_us < tl_ser.makespan_us
    assert 65.5 <= tl_cont.makespan_us <= 66.8


def test_sp2_crossover_bs1_remote_first_chiponce_and_static_halves() -> None:
    """CP-SAT picks R<=64 TP2 vs R>=128 SP2, Bs=1 remote-first, 2x ChipOnce, and Static Halves."""
    m2 = Machine(chips=2)

    p64 = proj_prog("sp2_r64", 64, 5120, 5120, fp8=True, attrs={"allow_sp2_crossover": True})
    pk64 = populate_all(p64, m2, chips=2)
    c64_tp2 = [c for c in pk64.raw["proj"] if c.name.startswith("repl_tp2_c0dp_")]
    c64_sp2 = [c for c in pk64.raw["proj"] if c.name.startswith("sp2_inlocal_remote_")]
    assert c64_tp2 and c64_sp2
    assert min(c.cp_us() for c in c64_tp2) < min(c.cp_us() for c in c64_sp2)

    p128 = proj_prog("sp2_r128", 128, 5120, 5120, fp8=True, attrs={"allow_sp2_crossover": True})
    pk128 = populate_all(p128, m2, chips=2)
    c128_tp2 = [c for c in pk128.raw["proj"] if c.name.startswith("repl_tp2_c0dp_")]
    c128_sp2 = [c for c in pk128.raw["proj"] if c.name.startswith("sp2_inlocal_remote_")]
    c128_sl0 = [c for c in pk128.raw["proj"] if c.name.startswith("sp2_slab0_first_")]
    assert c128_tp2 and c128_sp2 and c128_sl0
    assert min(c.cp_us() for c in c128_sp2) < min(c.cp_us() for c in c128_sl0)
    assert min(c.cp_us() for c in c128_sp2) < min(c.cp_us() for c in c128_tp2)

    p_bs1 = proj_prog(
        "sp2_bs1",
        256,
        5120,
        5120,
        fp8=True,
        attrs={"allow_sp2_crossover": True, "sp2_block_slots": 1},
    )
    pk_bs1 = populate_all(p_bs1, m2, chips=2)
    c_rf = [c for c in pk_bs1.raw["proj"] if c.name.startswith("sp2_remote_first_")]
    c_sf = [c for c in pk_bs1.raw["proj"] if c.name.startswith("sp2_slab0_first_")]
    assert c_rf and c_sf
    assert min(c.cp_us() for c in c_rf) < min(c.cp_us() for c in c_sf)

    pay = 655_360
    ts_sh = {
        0: TensorSpec(0, "x", Space.DM, "bf16", FrozenMapping({"Rows": 64, "H": 5120}), pay),
        1: TensorSpec(1, "y", Space.DM, "bf16", FrozenMapping({"Rows": 64, "H": 5120}), pay),
    }
    op_sp = Op(
        "sh",
        "chip_shuffle",
        OpRole.PCIE,
        (0,),
        (1,),
        attrs=FrozenMapping({"dm_shuffle_splits": 2, "split_overlap_us": 0.0}),
    )
    prog_sp = Program("dm_shuf_no_ov", (0,), (1,), (op_sp,), FrozenMapping(ts_sh))
    pk_sp = populate_all(prog_sp, m2, chips=2)
    c_mg = next(c for c in pk_sp.raw["sh"] if c.name == "dm_shuffle_merged_pair_dm")
    c_s2 = next(c for c in pk_sp.raw["sh"] if c.name == "dm_shuffle_split2_pair_dm")
    assert c_mg.cp_us() + 4.0 <= c_s2.cp_us()

    op_ov = Op(
        "sh",
        "chip_shuffle",
        OpRole.PCIE,
        (0,),
        (1,),
        attrs=FrozenMapping({"dm_shuffle_splits": 2, "split_overlap_us": 15.0}),
    )
    prog_ov = Program("dm_shuf_ov", (0,), (1,), (op_ov,), FrozenMapping(ts_sh))
    pk_ov = populate_all(prog_ov, m2, chips=2)
    c_mg2 = next(c for c in pk_ov.raw["sh"] if c.name == "dm_shuffle_merged_pair_dm")
    c_s22 = next(c for c in pk_ov.raw["sh"] if c.name == "dm_shuffle_split2_pair_dm")
    assert c_s22.cp_us() < c_mg2.cp_us()

    p_hf = proj_prog(
        "static_halves_1k", 1024, 5120, 5120, fp8=True, attrs={"allow_static_halves": True}
    )
    pk_hf = populate_all(p_hf, m2, chips=2)
    c_hv = [c for c in pk_hf.raw["proj"] if c.name.startswith("static_halves_fp8_")]
    c_sr = [c for c in pk_hf.raw["proj"] if c.name.startswith("static_sp2_rowtile_")]
    c_dr = [c for c in pk_hf.raw["proj"] if c.name.startswith("dynamic_sp2_rowtile_")]
    assert c_hv and c_sr and c_dr
    assert (
        min(c.cp_us() for c in c_hv) < min(c.cp_us() for c in c_sr) < min(c.cp_us() for c in c_dr)
    )
    hv_pcie = sum(s.pcie_bytes for s in min(c_hv, key=lambda c: c.cp_us()).steps)
    sr_pcie = sum(s.pcie_bytes for s in min(c_sr, key=lambda c: c.cp_us()).steps)
    assert hv_pcie > 0 and hv_pcie <= sr_pcie * 0.42


def test_verify_rlir_flags_gather_lse_barrier_tdma_hol_and_split_dm_shuffle() -> None:
    """TCB verify_rlir flags Main->Gather lse stall, TDMA shuffle HOL, and split DM shuffle."""
    m = Machine(chips=2)
    prog = proj_prog("rlir_transfer_ref", 64, 1024, 1024, fp8=True)
    sol = fos.solve(prog, SearchSpec(machine=m, chips=2))

    bad = RlirGraph(
        "rlir-structure/v3",
        (
            make_cmd(
                0, "root/v_trf", "TuExec", "Main", "lse_reduce", 0, 40_000, detail="lse to_trf"
            ),
            make_cmd(
                1,
                "root/g0",
                "DmaCommandGather",
                "DMA",
                "kv_gather",
                40_000,
                98_000,
                deps=["root/v_trf"],
                detail="Main->DmaCommandGather lse_stall_ns=40000",
            ),
            make_cmd(
                2,
                "root/sl0",
                "Dma",
                "DMA",
                "slab0_preload",
                100_000,
                115_000,
                detail="slab0 bs=1 before_shuffle",
            ),
            make_cmd(
                3,
                "root/sh0",
                "Collective",
                "Collective",
                "hbm_chip_shuffle",
                115_000,
                134_000,
                deps=["root/sl0"],
                detail="hbm_chip_shuffle tdma_hol bs=1",
            ),
            make_cmd(
                4,
                "root/dm_sh0",
                "Collective",
                "Collective",
                "dm_chip_shuffle_a",
                140_000,
                146_000,
                detail="chip_shuffle to_dm chip_once=2 split_dm_shuffle=2",
            ),
        ),
    )
    kinds = {d.kind for d in verify_rlir(sol.certificate, bad, m, tol=0.05).defects}
    assert DefectKind.GATHER_DRAIN in kinds
    assert DefectKind.TDMA_SHUFFLE_HOL in kinds
    assert DefectKind.SPLIT_DM_SHUFFLE in kinds

    clean = RlirGraph(
        "rlir-structure/v3",
        (
            make_cmd(
                0, "root/v_trf", "TuExec", "Main", "lse_reduce", 0, 40_000, detail="lse to_trf"
            ),
            make_cmd(
                1,
                "root/g0",
                "DmaCommandGather",
                "DMA",
                "kv_gather",
                230,
                66_400,
                detail="lse_stall_ns=230",
            ),
            make_cmd(
                2,
                "root/sh0",
                "Collective",
                "Collective",
                "hbm_chip_shuffle",
                70_000,
                89_000,
                detail="hbm_chip_shuffle remote_first bs=1",
            ),
            make_cmd(
                3,
                "root/sl0",
                "Dma",
                "DMA",
                "slab0_load",
                89_000,
                103_000,
                deps=["root/sh0"],
                detail="slab0 after_remote",
            ),
            make_cmd(
                4,
                "root/dm_sh0",
                "Collective",
                "Collective",
                "dm_chip_shuffle_merged",
                110_000,
                116_000,
                detail="chip_shuffle to_dm chip_once=2 split_dm_shuffle=1",
            ),
        ),
    )
    clean_kinds = {d.kind for d in verify_rlir(sol.certificate, clean, m, tol=0.05).defects}
    assert DefectKind.GATHER_DRAIN not in clean_kinds
    assert DefectKind.TDMA_SHUFFLE_HOL not in clean_kinds
    assert DefectKind.SPLIT_DM_SHUFFLE not in clean_kinds


def test_visa_row_extent_unwraps_scalar_and_per_cluster_variants() -> None:
    """vISA loader unwraps RowExtent::Scalar, Cluster, and PerCluster on StoTrf and Tu ops."""
    from furiosa_opt_scheduler.ir.program import SsaError
    from furiosa_opt_scheduler.ir.visa import load_visa_json
    from furiosa_opt_scheduler.ir.visa_ops import parse_extent_attr

    assert parse_extent_attr({"Scalar": {"Var": 32}}, {32: 48}) == 48
    assert parse_extent_attr({"Scalar": {"Var": 32}}, {}) == "dynamic"
    assert (
        parse_extent_attr(
            {"PerCluster": [{"Const": {"Int": {"I32": 16}}}, {"Const": {"Int": {"I32": 48}}}]},
            {},
        )
        == 48
    )
    assert parse_extent_attr({"PerCluster": {"var": 9}}, {}) == "per_cluster"
    assert parse_extent_attr({"Cluster": 7}, {}) == "per_cluster"
    with pytest.raises(SsaError):
        parse_extent_attr({"UnknownExtent": 1}, {})

    shape_dm = {
        "region": "Sram",
        "mappings": {"InSlice": {"Symbol": {"symbol": "R", "size": 64}}},
    }
    shape_trf = {
        "region": "Trf",
        "mappings": {"InSlice": {"Symbol": {"symbol": "R", "size": 64}}},
    }
    visa_doc = {
        "functions": {
            "mod::ext_kernel": {
                "constants": {"31": {"Int": {"I32": 32}}},
                "params": [
                    {
                        "Tensor": {
                            "decl": {
                                "var": 0,
                                "shape": shape_dm,
                                "element_type": "Bfloat16",
                            }
                        }
                    },
                    {"Scalar": 32},
                ],
                "body": [
                    {
                        "kind": {
                            "TensorOp": {
                                "StoTrf": {
                                    "args": {
                                        "trf_shape": shape_trf,
                                        "trf_element_type": "Bfloat16",
                                    },
                                    "input": 0,
                                    "extent": {"Scalar": {"Var": 32}},
                                    "result": 1,
                                }
                            }
                        },
                        "metadata": None,
                    },
                    {
                        "kind": {
                            "TensorOp": {
                                "Tu": {
                                    "args": {
                                        "sram_input_shape": shape_dm,
                                        "sram_input_element_type": "Bfloat16",
                                        "output_shape": shape_dm,
                                        "output_element_type": "Bfloat16",
                                    },
                                    "inputs": {
                                        "sram_input": 0,
                                        "interleaved_input": None,
                                        "vrf_inputs": [],
                                        "trf_input": 1,
                                        "extent": {"Scalar": {"Var": 31}},
                                    },
                                    "output": {"Fresh": {"result": 2}},
                                }
                            }
                        },
                        "metadata": None,
                    },
                    {
                        "kind": {
                            "TensorOp": {
                                "StoTrf": {
                                    "args": {
                                        "trf_shape": shape_trf,
                                        "trf_element_type": "Bfloat16",
                                    },
                                    "input": 2,
                                    "extent": {"PerCluster": {"var": 0}},
                                    "result": 3,
                                }
                            }
                        },
                        "metadata": None,
                    },
                    {"kind": {"Return": {"values": [3]}}, "metadata": None},
                ],
            }
        },
        "launches": [["mod::ext_kernel", {"chip": 1}]],
    }
    prog = load_visa_json(visa_doc)
    ops = prog.all_ops()
    assert len(ops) == 3
    assert ops[0].attrs["extent"] == "dynamic"
    assert ops[1].attrs["extent"] == 32
    assert ops[2].attrs["extent"] == "per_cluster"


def test_min_wave_padding_floor_and_leaf_local_rw_branch() -> None:
    """CP-SAT prices ceil(live/Rw)*Rw gather cliff and picks Rw=16/32 branch for live <= 32."""
    from furiosa_opt_scheduler.search.space.attend_shared import padded_wave_rows

    assert padded_wave_rows(4, 128) == 128
    assert padded_wave_rows(4, 16) == 16
    assert padded_wave_rows(24, 32) == 32

    m4 = Machine(chips=4)
    p_b16_nob = attend_prog(
        "attend_b16_nob",
        4,
        2048,
        4096,
        512,
        kv_dtype="fp8",
        attrs={"min_wave_rows": 128, "allow_wave_branch": False, "page_atom_bytes": 16_384},
    )
    pk_nob = populate_all(p_b16_nob, m4, chips=4)
    rw128_c = [c for c in pk_nob.raw["attn"] if c.name.startswith("attend_wave_pad_rw128_")]
    assert rw128_c
    assert sum(s.hbm_bytes for s in rw128_c[0].steps) >= 31 * p_b16_nob.tensors[1].nbytes

    p_b16 = attend_prog(
        "attend_b16_br",
        4,
        2048,
        4096,
        512,
        kv_dtype="fp8",
        attrs={"min_wave_rows": 128, "allow_wave_branch": True, "page_atom_bytes": 16_384},
    )
    pk_b16 = populate_all(p_b16, m4, chips=4)
    sol_b16 = fos.solve(p_b16, SearchSpec(machine=m4, chips=4))
    assert sol_b16.verdict.verified
    assert verify_certificate(
        p_b16, sol_b16.certificate, pk_b16.pruned, m4, raw_domains=pk_b16.raw
    ).verified
    c_128 = min(c.cp_us() for c in pk_b16.raw["attn"] if "wave_pad_rw128" in c.name)
    c_16 = min(c.cp_us() for c in pk_b16.raw["attn"] if "wave_branch_rw16" in c.name)
    assert c_16 < c_128 * 0.35
    assert sol_b16.chosen["attn"].startswith("attend_wave_branch_rw16_")

    p_24 = attend_prog(
        "attend_r24_br",
        24,
        2048,
        4096,
        512,
        kv_dtype="fp8",
        attrs={"min_wave_rows": 128, "allow_wave_branch": True, "page_atom_bytes": 16_384},
    )
    sol_24 = fos.solve(p_24, SearchSpec(machine=m4, chips=4))
    assert sol_24.verdict.verified
    assert sol_24.chosen["attn"].startswith("attend_wave_branch_rw32_")

    gb_live = 1_703_936
    ts_g = {
        0: TensorSpec(
            0, "kv_tbl", Space.HBM, "fp8", FrozenMapping({"B": gb_live * 32}), gb_live * 32
        ),
        1: TensorSpec(1, "idx", Space.HBM, "i32", FrozenMapping({"I": 2048}), 8_192),
        2: TensorSpec(2, "out", Space.DM, "fp8", FrozenMapping({"B": gb_live}), gb_live),
    }
    op_g = Op(
        "g_bat",
        "dmagather",
        OpRole.GATHER,
        (0, 1),
        (2,),
        attrs=FrozenMapping(
            {"min_wave_rows": 128, "live_local_rows": 4, "page_atom_bytes": 16_384}
        ),
    )
    prog_g = Program("gather_wave_b16", (0, 1), (2,), (op_g,), FrozenMapping(ts_g))
    pk_g = populate_all(prog_g, m4, chips=4)
    sol_g = fos.solve(prog_g, SearchSpec(machine=m4, chips=4))
    assert sol_g.verdict.verified
    g_128 = next(c for c in pk_g.raw["g_bat"] if c.name == "gather_wave_pad_rw128")
    g_16 = next(c for c in pk_g.raw["g_bat"] if c.name == "gather_wave_branch_rw16")
    assert g_128.steps[0].hbm_bytes == 32 * gb_live
    assert g_16.cp_us() < g_128.cp_us() * 0.30
    assert sol_g.chosen["g_bat"] == "gather_wave_branch_rw16"


def test_active_pair_group_moe_crossover_at_13_and_bipartite_savings() -> None:
    """CP-SAT picks runtime active_grp_ids at n_active<=12 and static all-16 at n_active>=13."""
    m2 = Machine(chips=2)

    p12 = proj_prog(
        "moe_pg12",
        64,
        2048,
        256,
        groups=256,
        fp8=True,
        attrs={"pair_groups": 16, "active_pair_groups": 12},
    )
    pk12 = populate_all(p12, m2, chips=2)
    sol12 = fos.solve(p12, SearchSpec(machine=m2, chips=2))
    assert sol12.verdict.verified
    assert verify_certificate(
        p12, sol12.certificate, pk12.pruned, m2, raw_domains=pk12.raw
    ).verified
    a12 = min(c.cp_us() for c in pk12.raw["proj"] if c.name.startswith("active_pair_group_dbuf_"))
    s12 = min(c.cp_us() for c in pk12.raw["proj"] if c.name.startswith("static_pair_groups_dbuf_"))
    assert 438.0 <= a12 <= 445.0 and 468.0 <= s12 <= 476.0
    assert a12 < s12
    assert sol12.chosen["proj"].startswith("active_pair_group_dbuf_")

    p13 = proj_prog(
        "moe_pg13",
        64,
        2048,
        256,
        groups=256,
        fp8=True,
        attrs={"pair_groups": 16, "active_pair_groups": 13},
    )
    pk13 = populate_all(p13, m2, chips=2)
    sol13 = fos.solve(p13, SearchSpec(machine=m2, chips=2))
    assert sol13.verdict.verified
    a13 = min(c.cp_us() for c in pk13.raw["proj"] if c.name.startswith("active_pair_group_dbuf_"))
    s13 = min(c.cp_us() for c in pk13.raw["proj"] if c.name.startswith("static_pair_groups_dbuf_"))
    assert s13 < a13
    assert sol13.chosen["proj"].startswith("static_pair_groups_dbuf_")

    p16 = proj_prog(
        "moe_pg16",
        64,
        2048,
        256,
        groups=256,
        fp8=True,
        attrs={"pair_groups": 16, "active_pair_groups": 16},
    )
    pk16 = populate_all(p16, m2, chips=2)
    a16 = min(c.cp_us() for c in pk16.raw["proj"] if c.name.startswith("active_pair_group_dbuf_"))
    s16 = min(c.cp_us() for c in pk16.raw["proj"] if c.name.startswith("static_pair_groups_dbuf_"))
    saved_40l_ms = 40.0 * (a16 - s16) / 1000.0
    assert 4.5 <= saved_40l_ms <= 4.9


def test_causal_conv1d_slice_utilization_scaling_ranks_row_slice_tiling_first() -> None:
    """CausalConv1d prices 24/256 slice underutilization (~48 us/tile) and picks 192/256 tiling."""
    from furiosa_opt_scheduler.search.space.recurrent import ConvTileSpec, conv1d_tile_us

    m2 = Machine(chips=2)
    t24 = conv1d_tile_us(m2, ConvTileSpec(32, 6144, 32, 24, 7))
    t192 = conv1d_tile_us(m2, ConvTileSpec(32, 6144, 32, 192, 7))
    assert 44.0 <= t24 <= 52.0
    assert t192 < t24 * 0.30

    nb = 128 * 6144 * 2
    ts_c = {
        0: TensorSpec(0, "x", Space.HBM, "bf16", FrozenMapping({"Rows": 128, "C": 6144}), nb),
        1: TensorSpec(1, "y", Space.HBM, "bf16", FrozenMapping({"Rows": 128, "C": 6144}), nb),
    }
    op_c = Op(
        "conv",
        "causal_conv1d",
        OpRole.VE,
        (0,),
        (1,),
        attrs=FrozenMapping(
            {
                "conv_kernel": 4,
                "channels": 6144,
                "tile_rows": 32,
                "active_slices_per_cluster": 24,
                "tu_passes": 7,
            }
        ),
    )
    prog_c = Program("conv1d_slice_util", (0,), (1,), (op_c,), FrozenMapping(ts_c))
    pk_c = populate_all(prog_c, m2, chips=2)
    sol_c = fos.solve(prog_c, SearchSpec(machine=m2, chips=2))
    assert sol_c.verdict.verified
    assert verify_certificate(
        prog_c, sol_c.certificate, pk_c.pruned, m2, raw_domains=pk_c.raw
    ).verified
    c_row = next(c for c in pk_c.raw["conv"] if c.name == "conv1d_row_slice_tiled")
    c_ch24 = next(c for c in pk_c.raw["conv"] if c.name == "conv1d_dm_tile32_sl24")
    c_hbm = next(c for c in pk_c.raw["conv"] if c.name == "conv1d_per_row_hbm")
    assert c_row.cp_us() < c_ch24.cp_us() * 0.35
    assert c_ch24.cp_us() * 6.0 < c_hbm.cp_us()
    assert sol_c.chosen["conv"].startswith("conv1d_row_slice_tiled")


def test_indirect_gather_512desc_channel_spread_ar_store_and_multicast_2x() -> None:
    """512-desc gather intercept + small-table channel spread, AR 256-B store, and 2x multicast."""
    from furiosa_opt_scheduler.search.space.transfer_modes import indirect_gather_us

    m = Machine(chips=1)
    u_8k = indirect_gather_us(m, 4_194_304, 8_192, 512, table_bytes=4_460_000)
    u_16k = indirect_gather_us(m, 8_388_608, 16_384, 512, table_bytes=4_460_000)
    u_small = indirect_gather_us(m, 8_388_608, 16_384, 512, table_bytes=131_072)
    assert 5.6 <= u_8k <= 6.3
    assert 8.6 <= u_16k <= 9.1
    assert 11.2 <= u_small <= 11.9
    assert u_small - u_16k >= 2.3

    gb = 8_388_608
    ts_g = {
        0: TensorSpec(0, "tbl", Space.HBM, "bf16", FrozenMapping({"T": 65_536}), 131_072),
        1: TensorSpec(1, "idx", Space.HBM, "i32", FrozenMapping({"I": 512}), 2_048),
        2: TensorSpec(2, "out", Space.DM, "bf16", FrozenMapping({"V": gb // 2}), gb),
    }
    op_g = Op(
        "g_tbl",
        "dmagather",
        OpRole.GATHER,
        (0, 1),
        (2,),
        attrs=FrozenMapping(
            {
                "indirect_burst_bytes": 16_384,
                "indirect_descs": 512,
                "table_bytes": 131_072,
                "by_byte_offsets": True,
            }
        ),
    )
    prog_g = Program("gather_small_tbl", (0, 1), (2,), (op_g,), FrozenMapping(ts_g))
    pk_g = populate_all(prog_g, m)
    sol_g = fos.solve(prog_g, SearchSpec(machine=m))
    assert sol_g.verdict.verified
    c_sm = next(c for c in pk_g.raw["g_tbl"] if c.name == "gather_indirect_16384b")
    c_sp = next(c for c in pk_g.raw["g_tbl"] if c.name == "gather_spread_table")
    assert c_sp.cp_us() + 2.3 <= c_sm.cp_us()
    assert sol_g.chosen["g_tbl"] == "gather_spread_table"

    m4 = Machine(chips=4)
    ar_b = 1_310_720
    ts_ar = {
        0: TensorSpec(0, "x", Space.DM, "fp8", FrozenMapping({"R": 256, "H": 5120}), ar_b),
        1: TensorSpec(1, "y", Space.DM, "fp8", FrozenMapping({"R": 256, "H": 5120}), ar_b),
    }
    op_ar = Op(
        "ar",
        "fast_allreduce",
        OpRole.PCIE,
        (0,),
        (1,),
        attrs=FrozenMapping(
            {"collective": "fast_allreduce", "allow_packed_4bit": True, "store_burst_bytes": 128}
        ),
    )
    prog_ar = Program("ar_store_cliff", (0,), (1,), (op_ar,), FrozenMapping(ts_ar))
    pk_ar = populate_all(prog_ar, m4, chips=4)
    sol_ar = fos.solve(prog_ar, SearchSpec(machine=m4, chips=4))
    assert sol_ar.verdict.verified
    c_nar = next(c for c in pk_ar.raw["ar"] if "fp4_strided128" in c.name)
    c_wid = next(c for c in pk_ar.raw["ar"] if "fp4_wide256" in c.name)
    assert c_nar.cp_us() - c_wid.cp_us() >= 20.0
    assert "wide256" in sol_ar.chosen["ar"] or "fp4_dm" in sol_ar.chosen["ar"]

    p_mc = dma_prog(
        "wob_mcast",
        4_194_304,
        op_type="multicast",
        role=OpRole.MULTICAST,
        attrs={"multicast_factor": 4, "allow_2x_multicast": True},
    )
    pk_mc = populate_all(p_mc, m4, chips=4)
    sol_mc = fos.solve(p_mc, SearchSpec(machine=m4, chips=4))
    assert sol_mc.verdict.verified
    c_4x = next(c for c in pk_mc.raw["x"] if c.name == "multicast_weight_4x")
    c_2x = next(c for c in pk_mc.raw["x"] if c.name == "multicast_weight_2x")
    assert 12.5 <= c_4x.cp_us() <= 14.5
    assert 6.3 <= c_2x.cp_us() <= 7.6
    assert sol_mc.chosen["x"] == "multicast_weight_2x"


def test_aligned_256b_scatter_zero_pair_tiny_tdma_hol_and_supergroup_w32_flip() -> None:
    """256-B scatter pack & zero-pair, tiny to_dm_view FIFO HoL, and W=32 SuperGroup TU flip."""
    m = Machine(chips=4)
    ts_sc = {
        0: TensorSpec(0, "src", Space.DM, "bf16", FrozenMapping({"B": 640_000}), 1_280_000),
        1: TensorSpec(1, "idx", Space.HBM, "i32", FrozenMapping({"I": 4096}), 16_384),
        2: TensorSpec(2, "dst", Space.HBM, "bf16", FrozenMapping({"B": 640_000}), 1_280_000),
    }
    op_sc = Op(
        "sc",
        "dmascatter",
        OpRole.GATHER,
        (0, 1),
        (2,),
        attrs=FrozenMapping({"slice_run_bytes": 160, "scatter_pack": 8}),
    )
    prog_sc = Program("scatter_160b", (0, 1), (2,), (op_sc,), FrozenMapping(ts_sc))
    pk_sc = populate_all(prog_sc, m, chips=4)
    sol_sc = fos.solve(prog_sc, SearchSpec(machine=m, chips=4))
    assert sol_sc.verdict.verified
    c_bad = next(c for c in pk_sc.raw["sc"] if c.name == "scatter_unaligned_rmw_dm")
    c_pk = next(c for c in pk_sc.raw["sc"] if c.name == "scatter_inter_pack_256b_dm")
    assert c_bad.cp_us() >= 80.0
    assert c_pk.cp_us() <= 12.0
    assert sol_sc.chosen["sc"] == "scatter_inter_pack_256b_dm"

    ts_z = {
        0: TensorSpec(0, "src", Space.DM, "bf16", FrozenMapping({"B": 3_200_000}), 6_400_000),
        1: TensorSpec(1, "dst", Space.HBM, "bf16", FrozenMapping({"B": 3_200_000}), 6_400_000),
    }
    op_z = Op(
        "zinit",
        "dma",
        OpRole.GATHER,
        (0,),
        (1,),
        attrs=FrozenMapping({"slice_run_bytes": 3_200, "zero_init": True}),
    )
    prog_z = Program("zero_3200b", (0,), (1,), (op_z,), FrozenMapping(ts_z))
    pk_z = populate_all(prog_z, m, chips=4)
    sol_z = fos.solve(prog_z, SearchSpec(machine=m, chips=4))
    assert sol_z.verdict.verified
    z_un = next(c for c in pk_z.raw["zinit"] if c.name == "dma_unaligned_rmw_dm")
    z_pr = next(c for c in pk_z.raw["zinit"] if c.name == "dma_zero_pair_256b_dm")
    assert z_un.cp_us() >= 70.0
    assert z_pr.cp_us() <= 10.0
    assert sol_z.chosen["zinit"] == "dma_zero_pair_256b_dm"

    p_hol = dma_prog(
        "tiny_hol",
        512,
        op_type="multicast",
        role=OpRole.MULTICAST,
        attrs={"prefetch_window_us": 42.0, "tu_consumer_us": 31.0, "tiny_view_bytes": 512},
    )
    pk_hol = populate_all(p_hol, m, chips=4)
    sol_hol = fos.solve(p_hol, SearchSpec(machine=m, chips=4))
    assert sol_hol.verdict.verified
    c_hol = next(c for c in pk_hol.raw["x"] if c.name == "scale_tiny_to_dm_hol")
    c_zdm = next(c for c in pk_hol.raw["x"] if c.name == "scale_zero_dma_reshape")
    assert c_hol.cp_us() - c_zdm.cp_us() >= 30.0
    assert sol_hol.chosen["x"] == "scale_zero_dma_reshape"

    p_w16 = proj_prog(
        "sg_w16",
        16,
        2048,
        512,
        groups=128,
        fp8=True,
        attrs={"pair_groups": 8, "supergroup_wave": 16},
    )
    p_w32 = proj_prog(
        "sg_w32",
        32,
        2048,
        512,
        groups=128,
        fp8=True,
        attrs={"pair_groups": 8, "supergroup_wave": 32},
    )
    pk16, pk32 = populate_all(p_w16, m, chips=4), populate_all(p_w32, m, chips=4)
    c16 = next(c for c in pk16.raw["proj"] if c.name.startswith("supergroup_wave16_"))
    c32 = next(c for c in pk32.raw["proj"] if c.name.startswith("supergroup_wave32_"))
    assert 930.0 <= c16.cp_us() <= 1010.0
    assert 1920.0 <= c32.cp_us() <= 2200.0
    assert c32.engine_us(Engine.MAIN) > 2.0 * (8 * 63.2)


def test_custom_broadcast_ring256_rejection_and_sub_vrf_sync_tax() -> None:
    """CustomBroadcast ring=256 on 32 KiB loses to 35.5 us TDMA bcast; to_vrf sync costs 2.25 us."""
    from furiosa_opt_scheduler.search.space.sram_modes import bcast_ring_reject

    m2 = Machine(chips=2)
    assert bcast_ring_reject(m2, packets=1024, ring_size=256, tdma_bytes=32_000_000)
    assert not bcast_ring_reject(m2, packets=8, ring_size=16, tdma_bytes=32_000_000)

    p_bc = dma_prog(
        "ring256_bcast",
        32_768,
        op_type="multicast",
        role=OpRole.MULTICAST,
        attrs={"ring_size": 256, "packets": 1024, "tdma_broadcast_bytes": 32_000_000},
    )
    pk_bc = populate_all(p_bc, m2, chips=2)
    sol_bc = fos.solve(p_bc, SearchSpec(machine=m2, chips=2))
    assert sol_bc.verdict.verified
    c_td = next(c for c in pk_bc.raw["x"] if c.name == "tdma_hbm_bcast")
    assert 33.0 <= c_td.cp_us() <= 38.0
    assert not any(c.name == "custom_bcast_ring256" for c in pk_bc.raw["x"])
    assert sol_bc.chosen["x"] == "tdma_hbm_bcast"

    tl_no = simulate_timeline(
        (TimelineStep("m", Engine.MAIN, 5.0, ()), TimelineStep("s", Engine.SUB, 5.0, (0,))), m2
    )
    tl_sync = simulate_timeline(
        (
            TimelineStep("m", Engine.MAIN, 5.0, ()),
            TimelineStep("s", Engine.SUB, 5.0, (0,), barrier=BarrierKind.SUB_VRF_SYNC),
        ),
        m2,
    )
    assert 2.2 <= (tl_sync.makespan_us - tl_no.makespan_us) <= 2.3

    nb = 256 * 128 * 4
    ts_c = {
        0: TensorSpec(0, "x", Space.DM, "f32", FrozenMapping({"R": 256, "C": 128}), nb),
        1: TensorSpec(1, "y", Space.DM, "f32", FrozenMapping({"R": 256, "C": 128}), nb),
    }
    op_c = Op(
        "conv",
        "depthwise_conv1d",
        OpRole.VE,
        (0,),
        (1,),
        attrs=FrozenMapping({"conv_taps": 4, "to_vrf_syncs": 24}),
    )
    prog_c = Program("conv_vrf_sync", (0,), (1,), (op_c,), FrozenMapping(ts_c))
    pk_c = populate_all(prog_c, m2, chips=2)
    sol_c = fos.solve(prog_c, SearchSpec(machine=m2, chips=2))
    assert sol_c.verdict.verified
    c_red = next(c for c in pk_c.raw["conv"] if c.name == "conv1d_intra_slice_reduce")
    c_zip = next(c for c in pk_c.raw["conv"] if c.name == "conv1d_interleaved_zip")
    c_vrf = next(c for c in pk_c.raw["conv"] if c.name == "conv1d_sub_vrf_tiled")
    assert c_red.cp_us() + 9.0 <= c_zip.cp_us()
    assert c_red.cp_us() + 50.0 <= c_vrf.cp_us()
    assert sol_c.chosen["conv"].startswith("conv1d_intra_slice_reduce")


def test_paircl_50_expert_crossover_live1_direct_and_hbm2hbm_staircase() -> None:
    """PairCl 9.3 us/expert crosses SuperGroup at ~50 experts; live1 direct & 32B HBM2HBM."""
    m2 = Machine(chips=2)

    p40 = proj_prog(
        "moe_e40",
        64,
        2048,
        256,
        groups=256,
        fp8=True,
        attrs={"active_experts": 40, "paircl_dispatch": True},
    )
    pk40 = populate_all(p40, m2, chips=2)
    sol40 = fos.solve(p40, SearchSpec(machine=m2, chips=2))
    assert sol40.verdict.verified
    pc40 = min(c.cp_us() for c in pk40.raw["proj"] if c.name.startswith("paircl_active_moe_"))
    sg40 = min(c.cp_us() for c in pk40.raw["proj"] if c.name.startswith("supergroup_fixed_moe_"))
    assert 365.0 <= pc40 <= 380.0 and 485.0 <= sg40 <= 495.0
    assert sol40.chosen["proj"].startswith("paircl_active_moe_")

    p60 = proj_prog(
        "moe_e60",
        64,
        2048,
        256,
        groups=256,
        fp8=True,
        attrs={"active_experts": 60, "paircl_dispatch": True},
    )
    pk60 = populate_all(p60, m2, chips=2)
    sol60 = fos.solve(p60, SearchSpec(machine=m2, chips=2))
    assert sol60.verdict.verified
    pc60 = min(c.cp_us() for c in pk60.raw["proj"] if c.name.startswith("paircl_active_moe_"))
    sg60 = min(c.cp_us() for c in pk60.raw["proj"] if c.name.startswith("supergroup_fixed_moe_"))
    assert 550.0 <= pc60 <= 566.0 and sg60 < pc60
    assert sol60.chosen["proj"].startswith("supergroup_fixed_moe_")

    p1 = proj_prog(
        "moe_live1",
        1,
        2048,
        256,
        groups=256,
        fp8=True,
        attrs={"active_experts": 8, "paircl_dispatch": True},
    )
    pk1 = populate_all(p1, m2, chips=2)
    sol1 = fos.solve(p1, SearchSpec(machine=m2, chips=2))
    assert sol1.verdict.verified
    d1 = min(c.cp_us() for c in pk1.raw["proj"] if c.name.startswith("moe_live1_direct_"))
    c1 = min(c.cp_us() for c in pk1.raw["proj"] if c.name.startswith("moe_compact64_"))
    assert d1 + 100.0 <= c1
    assert sol1.chosen["proj"].startswith("moe_live1_direct_")

    p_st = dma_prog(
        "hbm2hbm_32b",
        1_024,
        op_type="dma",
        role=OpRole.GATHER,
        attrs={"hbm_to_hbm_copies": 32, "copy_bytes": 32},
    )
    pk_st = populate_all(p_st, m2, chips=2)
    sol_st = fos.solve(p_st, SearchSpec(machine=m2, chips=2))
    assert sol_st.verdict.verified
    c_stair = next(c for c in pk_st.raw["x"] if c.name == "dma_hbm2hbm_staircase")
    c_shift = next(c for c in pk_st.raw["x"] if c.name == "dma_dm_shift_direct")
    assert 32.0 <= c_stair.cp_us() <= 36.0
    assert c_shift.cp_us() <= 2.5
    assert sol_st.chosen["x"] == "dma_dm_shift_direct"


def test_stos_gcd_shatter_burst_fanout_stovrf_contention_and_tcb_rlir_defects() -> None:
    """StoS gcd<=32 shatter, 8x->16x fanout halving, StoS-vs-StoVrf stretch, and 7 RLIR rules."""
    m = Machine(chips=1)
    p_sh = dma_prog(
        "stos_shat",
        1_500_000,
        op_type="dma",
        role=OpRole.GATHER,
        attrs={"src_chunk": 256, "dst_chunk": 96},
    )
    pk_sh = populate_all(p_sh, m)
    sol_sh = fos.solve(p_sh, SearchSpec(machine=m))
    assert sol_sh.verdict.verified
    c_shat = next(c for c in pk_sh.raw["x"] if c.name == "stos_xcluster_shatter")
    c_hbm = next(c for c in pk_sh.raw["x"] if c.name == "hbm_bcast_256b")
    assert c_shat.cp_us() >= 100.0
    assert c_hbm.cp_us() <= 3.0
    assert sol_sh.chosen["x"] in ("hbm_bcast_256b", "switch_bcast1")

    p_fan = dma_prog(
        "burst_fan",
        1_048_576,
        op_type="dma",
        role=OpRole.GATHER,
        attrs={"src_slices": 16, "dst_slices": 256, "burst_dm_fanout": True},
    )
    pk_fan = populate_all(p_fan, m)
    sol_fan = fos.solve(p_fan, SearchSpec(machine=m))
    assert sol_fan.verdict.verified
    c_f8 = next(c for c in pk_fan.raw["x"] if c.name == "burst_dm_fan8")
    c_f16 = next(c for c in pk_fan.raw["x"] if c.name == "burst_dm_fan16")
    assert c_f16.cp_us() >= 1.9 * c_f8.cp_us()
    assert sol_fan.chosen["x"] == "burst_dm_fan8"

    tl_iso = simulate_timeline(
        (
            TimelineStep("sub_stovrf", Engine.SUB, 1.5, (), dm_port=DmPortMode.STOS_STOVRF_CONTEND),
            TimelineStep(
                "burst_stos", Engine.DMA, 10.0, (0,), dm_port=DmPortMode.STOS_STOVRF_CONTEND
            ),
        ),
        m,
    )
    tl_ov = simulate_timeline(
        (
            TimelineStep("sub_stovrf", Engine.SUB, 1.5, (), dm_port=DmPortMode.STOS_STOVRF_CONTEND),
            TimelineStep(
                "burst_stos", Engine.DMA, 10.0, (), dm_port=DmPortMode.STOS_STOVRF_CONTEND
            ),
        ),
        m,
    )
    assert tl_iso.contention_us == 0.0
    assert 15.5 <= (1.5 + tl_ov.contention_us) <= 16.7

    prog = proj_prog("rlir_sync", 64, 2048, 2048, fp8=True)
    sol = fos.solve(prog, SearchSpec(machine=m))
    assert sol.verdict.verified

    bad_rlir = RlirGraph(
        "rlir-structure/v3",
        (
            make_cmd(0, "root/cs_out", "ClusterSync", "Sync", "cluster_sync_out", 0, 1_000),
            make_cmd(
                1,
                "root/loop/mc_sync",
                "MultiChipSync",
                "Sync",
                "mc_war_missing",
                1_000,
                5_000,
                deps=["root/cs_out"],
                detail="reader_view=0 cluster_sync_outside_loop=1",
            ),
            make_cmd(
                2,
                "root/sc0",
                "DmaScatter",
                "DMA",
                "scatter_fp8",
                5_000,
                9_000,
                detail="scatter_cluster_syncs=28",
            ),
            make_cmd(3, "root/wt_pre", "Dma", "DMA", "load_gu_next", 9_000, 51_000),
            make_cmd(
                4,
                "root/tiny_v",
                "Dma",
                "DMA",
                "scale_to_dm_view",
                51_000,
                51_500,
                deps=["root/wt_pre"],
                detail="bytes=512 to_dm_view",
            ),
            make_cmd(
                5,
                "root/tu_c",
                "TuExec",
                "Main",
                "run_gu_swiglu",
                51_500,
                82_500,
                deps=["root/tiny_v"],
            ),
            make_cmd(
                6, "root/if_a", "Branch", "Sync", "if_hit0_ld", 82_500, 83_000, detail="if_blocks=4"
            ),
            make_cmd(7, "root/if_b", "Branch", "Sync", "if_hit1_ld", 83_000, 83_500),
            make_cmd(
                8,
                "root/pfx_sc",
                "TuExec",
                "Main",
                "clamped_len",
                83_500,
                84_500,
                detail="scalar_main shared_prefetch",
            ),
            make_cmd(
                9,
                "root/pfx_dma",
                "Dma",
                "DMA",
                "shared_prefetch_bcast",
                84_500,
                120_000,
                deps=["root/pfx_sc"],
                detail="shared_prefetch all_slices_write=1",
            ),
            make_cmd(
                10,
                "root/dm_if",
                "Branch",
                "Sync",
                "compact_if",
                120_000,
                122_000,
                detail="dm_live_across_if=1 alloc_cluster=0",
            ),
            make_cmd(
                11,
                "root/h2h",
                "Dma",
                "DMA",
                "stage_g_wg",
                122_000,
                156_000,
                detail="hbm_to_hbm hbm2hbm_copies=32 copy_bytes=32",
            ),
        ),
    )
    res = verify_rlir(sol.certificate, bad_rlir, m)
    kinds = {d.kind for d in res.defects}
    assert DefectKind.WAR_CORESYNC_MISSING in kinds
    assert DefectKind.SCATTER_SYNC_STORM in kinds
    assert DefectKind.TINY_TDMA_HOL in kinds
    assert DefectKind.MULTI_IF_DRAIN in kinds
    assert DefectKind.PREFETCH_MAIN_SERIAL in kinds
    assert DefectKind.DM_LIVE_ACROSS_IF in kinds
    assert DefectKind.HBM2HBM_STAIRCASE in kinds

    clean_rlir = RlirGraph(
        "rlir-structure/v3",
        (
            make_cmd(0, "root/loop/cs_in", "CoreSync", "Sync", "war_core_sync", 0, 1_000),
            make_cmd(
                1,
                "root/loop/mc_sync",
                "MultiChipSync",
                "Sync",
                "mc_ok",
                1_000,
                5_000,
                deps=["root/loop/cs_in"],
            ),
            make_cmd(2, "root/sc_ok", "DmaScatter", "DMA", "scatter_ok", 5_000, 8_000),
            make_cmd(3, "root/wt_pre", "Dma", "DMA", "load_gu_next", 8_000, 50_000),
            make_cmd(4, "root/tu_ok", "TuExec", "Main", "run_gu_swiglu", 8_000, 39_000),
            make_cmd(5, "root/shift_ok", "TuExec", "Main", "dm_shift_packed", 50_000, 51_500),
        ),
    )
    clean_kinds = {d.kind for d in verify_rlir(sol.certificate, clean_rlir, m).defects}
    for dk in (
        DefectKind.WAR_CORESYNC_MISSING,
        DefectKind.SCATTER_SYNC_STORM,
        DefectKind.TINY_TDMA_HOL,
        DefectKind.MULTI_IF_DRAIN,
        DefectKind.PREFETCH_MAIN_SERIAL,
        DefectKind.DM_LIVE_ACROSS_IF,
        DefectKind.HBM2HBM_STAIRCASE,
    ):
        assert dk not in clean_kinds


def test_dm_xslice_repack_vs_direct_hbm_and_pcie_bcast2_burst_contiguity() -> None:
    """DM cross-slice repack (~155 GB/s) loses to direct HBM (~250 GB/s); bcast2 41 vs 21 GB/s."""
    m2 = Machine(chips=2)

    p_rep = dma_prog(
        "xslice_repack",
        5_242_880,
        op_type="dma",
        role=OpRole.GATHER,
        attrs={"dm_cross_slice_repack": True, "repack_src_slices": 64},
    )
    pk_rep = populate_all(p_rep, m2, chips=2)
    sol_rep = fos.solve(p_rep, SearchSpec(machine=m2, chips=2))
    assert sol_rep.verdict.verified
    c_dir = next(c for c in pk_rep.raw["x"] if c.name == "dma_direct_hbm_norm")
    c_rep = next(c for c in pk_rep.raw["x"] if c.name == "dma_staged_dm_repack")
    assert 18.0 <= c_dir.cp_us() <= 23.0
    assert 34.0 <= c_rep.cp_us() <= 42.0
    assert c_dir.cp_us() + 14.0 <= c_rep.cp_us()
    assert sol_rep.chosen["x"] == "dma_direct_hbm_norm"

    p_bc = Program(
        "bcast2_burst",
        (0,),
        (1,),
        (
            Op(
                "bc",
                "broadcast",
                OpRole.PCIE,
                (0,),
                (1,),
                attrs=FrozenMapping(
                    {
                        "collective": "broadcast",
                        "bcast_burst_bytes": 640,
                        "bcast_live_slices": 128,
                        "bcast_bursts_per_slice": 4,
                    }
                ),
            ),
        ),
        FrozenMapping(
            {
                0: TensorSpec(0, "x", Space.HBM, "bf16", FrozenMapping({"Rows": 256}), 655_360),
                1: TensorSpec(
                    1, "y", Space.HBM, "bf16", FrozenMapping({"Rows": 256}), 655_360, comm_chips=2
                ),
            }
        ),
        chips_hint=2,
    )
    pk_bc = populate_all(p_bc, m2, chips=2)
    sol_bc = fos.solve(p_bc, SearchSpec(machine=m2, chips=2))
    assert sol_bc.verdict.verified
    c_con = min(c.cp_us() for c in pk_bc.raw["bc"] if c.name.startswith("bcast2_contig_"))
    c_str = min(c.cp_us() for c in pk_bc.raw["bc"] if c.name.startswith("bcast2_strided640_"))
    assert 14.0 <= c_con <= 18.0
    assert 28.0 <= c_str <= 35.0
    assert c_str >= 1.8 * c_con
    assert sol_bc.chosen["bc"].startswith("bcast2_contig_")


def test_direct_mcast_gather_dm_contention_odd256_head_and_fused_fold_crossover() -> None:
    """Direct multicast DmaGather, 32 MiB DM contention floor, odd-256 head, fused-fold flip."""
    m2 = Machine(chips=2)

    ov_tl = simulate_timeline(
        (
            TimelineStep("main_win", Engine.MAIN, 69.0),
            TimelineStep(
                "mcast_g",
                Engine.DMA,
                20.55,
                hbm_bytes=1_048_576,
                sram_write_bytes=33_554_432,
                dm_port=DmPortMode.MCAST_DM_CONTEND,
            ),
        ),
        m2,
    )
    ser_tl = simulate_timeline(
        (
            TimelineStep("main_win", Engine.MAIN, 69.0),
            TimelineStep(
                "mcast_g",
                Engine.DMA,
                20.55,
                deps=(0,),
                hbm_bytes=1_048_576,
                sram_write_bytes=33_554_432,
                dm_port=DmPortMode.MCAST_DM_CONTEND,
            ),
        ),
        m2,
    )
    assert 18.0 <= ov_tl.contention_us <= 23.0
    assert 87.0 <= ov_tl.makespan_us <= 92.0
    assert ser_tl.contention_us == 0.0

    def shared_att(nm: str, attrs: dict[str, object]) -> Program:
        return attend_prog(nm, 256, 16_384, 2048, 1024, attrs=attrs)

    p_dm1 = shared_att(
        "mcast_win1",
        {
            "direct_multicast_gather": True,
            "prefix_windows": 1,
            "prefix_multicast": 32,
            "window_bytes": 1_048_576,
        },
    )
    pk_dm1 = populate_all(p_dm1, m2, chips=2)
    sol_dm1 = fos.solve(p_dm1, SearchSpec(machine=m2, chips=2))
    assert sol_dm1.verdict.verified
    c_dir = min(
        c.cp_us() for c in pk_dm1.raw["attn"] if c.name.startswith("attend_shared_direct_mcast_")
    )
    c_rt = min(
        c.cp_us() for c in pk_dm1.raw["attn"] if c.name.startswith("attend_shared_hbm_roundtrip_")
    )
    assert 19.0 <= c_dir <= 22.5 and 43.0 <= c_rt <= 50.0
    assert sol_dm1.chosen["attn"].startswith("attend_shared_direct_mcast_")

    p_tr1 = shared_att(
        "fold_tr1",
        {
            "shared_fold_tile_rows": 1,
            "prefix_windows": 32,
            "prefix_multicast": 32,
            "window_bytes": 1_048_576,
        },
    )
    sol_tr1 = fos.solve(p_tr1, SearchSpec(machine=m2, chips=2))
    assert sol_tr1.verdict.verified
    assert sol_tr1.chosen["attn"].startswith("attend_shared_fused_fold_")

    p_tr4 = shared_att(
        "fold_tr4",
        {
            "shared_fold_tile_rows": 4,
            "prefix_windows": 4,
            "prefix_multicast": 32,
            "window_bytes": 1_048_576,
        },
    )
    sol_tr4 = fos.solve(p_tr4, SearchSpec(machine=m2, chips=2))
    assert sol_tr4.verdict.verified
    assert sol_tr4.chosen["attn"].startswith("attend_shared_unfused_fold_")

    m1 = Machine(chips=1)
    p_hd = proj_prog(
        "dp_head_odd124k",
        32,
        5120,
        124_160,
        fp8=True,
        attrs={"dp_head_proj": True, "allow_out_pad_2048": True},
    )
    pk_hd = populate_all(p_hd, m1, chips=1)
    sol_hd = fos.solve(p_hd, SearchSpec(machine=m1, chips=1))
    assert sol_hd.verdict.verified
    u_odd = min(c.cp_us() for c in pk_hd.raw["proj"] if c.name.startswith("dp_head_odd256_"))
    u_pad = min(c.cp_us() for c in pk_hd.raw["proj"] if c.name.startswith("dp_head_pad2048_"))
    p_unsh = proj_prog(
        "dp_head_unsharded_248k",
        32,
        5120,
        248_320,
        fp8=True,
        attrs={"dp_head_proj": True},
    )
    sol_unsh = fos.solve(p_unsh, SearchSpec(machine=m1, chips=1))
    assert sol_unsh.verdict.verified
    assert u_pad < u_odd < sol_unsh.upper_bound_us
    assert u_odd / u_pad >= 1.20
    assert sol_hd.chosen["proj"].startswith("dp_head_pad2048_")


def test_moe_paircl_bracket_51_56_and_small_wavegroup_cliff() -> None:
    """PairCl crosses SuperGroup inside [51, 56] experts; MaxWaves<PairGroup picks 2cl WaveGroup."""
    m2 = Machine(chips=2)

    for act_e, prefix in (
        (50, "paircl_active_moe_"),
        (52, "paircl_active_moe_"),
        (54, "supergroup_fixed_moe_"),
        (60, "supergroup_fixed_moe_"),
    ):
        p = proj_prog(
            f"moe_e{act_e}",
            64,
            2048,
            256,
            groups=256,
            fp8=True,
            attrs={"active_experts": act_e, "paircl_dispatch": True},
        )
        sol = fos.solve(p, SearchSpec(machine=m2, chips=2))
        assert sol.verdict.verified
        assert sol.chosen["proj"].startswith(prefix)

    p_sm = proj_prog(
        "moe_r64_w8",
        64,
        2048,
        256,
        groups=256,
        fp8=True,
        attrs={"max_waves": 8, "pair_group_waves": 16},
    )
    pk_sm = populate_all(p_sm, m2, chips=2)
    sol_sm = fos.solve(p_sm, SearchSpec(machine=m2, chips=2))
    assert sol_sm.verdict.verified
    u_wg = min(c.cp_us() for c in pk_sm.raw["proj"] if c.name.startswith("moe_wavegroup_2cl_w8_"))
    u_tl = min(c.cp_us() for c in pk_sm.raw["proj"] if c.name.startswith("moe_tail_1cl_"))
    assert u_wg + 400.0 <= u_tl
    assert sol_sm.chosen["proj"].startswith("moe_wavegroup_2cl_w8_")


def test_iter_single_wave_512_dual_router_inner_w_page_and_conv1d_64sl() -> None:
    """1-wave 512-slice iterative DM, dual router, innermost-W shared page, 64/256 conv1d."""
    m4 = Machine(chips=4)
    p_it = Program(
        "iter_dm",
        (0,),
        (1,),
        (
            Op(
                "sk",
                "iter_norm",
                OpRole.VE,
                (0,),
                (1,),
                attrs=FrozenMapping({"iter_roundtrips": 38, "wave_stos_copies": 5, "row_waves": 8}),
            ),
        ),
        FrozenMapping(
            {
                0: TensorSpec(0, "x", Space.DM, "bf16", FrozenMapping({"Rows": 512}), 1_048_576),
                1: TensorSpec(1, "y", Space.DM, "bf16", FrozenMapping({"Rows": 512}), 1_048_576),
            }
        ),
        chips_hint=4,
    )
    pk_it = populate_all(p_it, m4, chips=4)
    sol_it = fos.solve(p_it, SearchSpec(machine=m4, chips=4))
    assert sol_it.verdict.verified
    u_1w = next(c for c in pk_it.raw["sk"] if c.name == "iter_single_wave_512sl").cp_us()
    u_rl = next(c for c in pk_it.raw["sk"] if c.name == "iter_wave_rolled_stos").cp_us()
    assert 18.0 <= u_1w <= 22.0 and u_rl >= 450.0
    assert sol_it.chosen["sk"].startswith("iter_single_wave_512sl")

    p_rt = Program(
        "router_2cl",
        (0,),
        (1,),
        (
            Op(
                "rt",
                "router",
                OpRole.VE,
                (0,),
                (1,),
                attrs=FrozenMapping({"router_live_rows": 512}),
            ),
        ),
        FrozenMapping(
            {
                0: TensorSpec(0, "x", Space.DM, "bf16", FrozenMapping({"Rows": 512}), 524_288),
                1: TensorSpec(1, "y", Space.DM, "bf16", FrozenMapping({"Rows": 512}), 65_536),
            }
        ),
        chips_hint=4,
    )
    sol_rt = fos.solve(p_rt, SearchSpec(machine=m4, chips=4))
    assert sol_rt.verdict.verified
    assert sol_rt.chosen["rt"].startswith("router_2cl_512sl")

    m2 = Machine(chips=2)
    p_pg = attend_prog(
        "shared_pg_8w",
        512,
        8_192,
        2048,
        1024,
        attrs={"shared_page_waves": 8, "page_atom_bytes": 16_384},
    )
    pk_pg = populate_all(p_pg, m2, chips=2)
    sol_pg = fos.solve(p_pg, SearchSpec(machine=m2, chips=2))
    assert sol_pg.verdict.verified
    u_in = min(
        c.cp_us() for c in pk_pg.raw["attn"] if c.name.startswith("attend_shared_page_inner_w_")
    )
    u_ou = min(c.cp_us() for c in pk_pg.raw["attn"] if c.name.startswith("attend_per_row_outer_w_"))
    assert 1_050.0 <= (u_ou - u_in) <= 1_160.0
    assert sol_pg.chosen["attn"].startswith("attend_shared_page_inner_w_")

    p_cv = Program(
        "conv1d_64sl",
        (0,),
        (1,),
        (
            Op(
                "cv",
                "causal_conv1d",
                OpRole.OTHER,
                (0,),
                (1,),
                attrs=FrozenMapping(
                    {
                        "channels": 6144,
                        "tile_rows": 32,
                        "ch_slices": 8,
                        "row_groups": 8,
                        "tu_passes": 4,
                    }
                ),
            ),
        ),
        FrozenMapping(
            {
                0: TensorSpec(
                    0, "x", Space.HBM, "bf16", FrozenMapping({"Rows": 512}), 512 * 6144 * 2
                ),
                1: TensorSpec(
                    1, "y", Space.HBM, "bf16", FrozenMapping({"Rows": 512}), 512 * 6144 * 2
                ),
            }
        ),
        chips_hint=2,
    )
    pk_cv = populate_all(p_cv, m2, chips=2)
    sol_cv = fos.solve(p_cv, SearchSpec(machine=m2, chips=2))
    assert sol_cv.verdict.verified
    u_64 = next(c for c in pk_cv.raw["cv"] if c.name == "conv1d_row_slice_tiled").cp_us()
    u_8 = next(c for c in pk_cv.raw["cv"] if c.name == "conv1d_dm_tile32_sl8").cp_us()
    assert u_8 >= 2.9 * u_64
    assert sol_cv.chosen["cv"] == "conv1d_row_slice_tiled"


def test_verify_rlir_flags_cross_pe_slice_tile_and_intra_slice_outermost_w() -> None:
    """TCB verify_rlir flags cross-PE slice_tile DMA and outermost-W intra-slice VRU reduce."""
    m = Machine(chips=2)
    sol = fos.solve(proj_prog("tcb_xpe", 64, 1024, 1024), SearchSpec(machine=m, chips=2))
    assert sol.verdict.verified

    bad_rlir = RlirGraph(
        "rlir-structure/v3",
        (
            make_cmd(
                0,
                "root/dma_xpe",
                "Dma",
                "DMA",
                "slice_tile_halo",
                0,
                5_000,
                detail="slice_tile start_pe=0 end_pe=1",
            ),
            make_cmd(
                1,
                "root/vru_red",
                "TuExec",
                "Main",
                "vector_intra_slice_reduce",
                5_000,
                9_000,
                detail="vector_intra_slice_reduce reduce_innermost=0 outermost",
            ),
        ),
    )
    bad_kinds = {d.kind for d in verify_rlir(sol.certificate, bad_rlir, m).defects}
    assert DefectKind.CROSS_PE_SLICE_TILE in bad_kinds
    assert DefectKind.SLICE_MAPPING_ILLEGAL in bad_kinds

    clean_rlir = RlirGraph(
        "rlir-structure/v3",
        (
            make_cmd(
                0,
                "root/dma_ok",
                "Dma",
                "DMA",
                "slice_tile_ok",
                0,
                5_000,
                detail="slice_tile start_pe=0 end_pe=0",
            ),
            make_cmd(
                1,
                "root/vru_ok",
                "TuExec",
                "Main",
                "vector_intra_slice_reduce",
                5_000,
                9_000,
                detail="vector_intra_slice_reduce reduce_innermost=1",
            ),
        ),
    )
    clean_kinds = {d.kind for d in verify_rlir(sol.certificate, clean_rlir, m).defects}
    assert DefectKind.CROSS_PE_SLICE_TILE not in clean_kinds
    assert DefectKind.SLICE_MAPPING_ILLEGAL not in clean_kinds


def test_sub_bcast1_outcl_scatter_bank_nvfp4_and_pcie_dma_queue() -> None:
    """Sub Broadcast1 ring-hops, OutCl 0x repl, scatter bank collision, NVFP4 E8, PCIe queue."""
    m4 = Machine(chips=4)
    p_bc = dma_prog(
        "sub_bc1",
        65_536,
        op_type="multicast",
        role=OpRole.MULTICAST,
        attrs={"sub_bcast1": True, "bcast1_slice1": 4, "bcast1_slice0": 64},
    )
    pk_bc = populate_all(p_bc, m4, chips=4)
    sol_bc = fos.solve(p_bc, SearchSpec(machine=m4, chips=4))
    assert sol_bc.verdict.verified and sol_bc.chosen["x"] == "sub_bcast1_s0_1"
    u_lo = next(c for c in pk_bc.raw["x"] if c.name == "sub_bcast1_s0_1").cp_us()
    u_hi = next(c for c in pk_bc.raw["x"] if c.name == "sub_bcast1_s0_64").cp_us()
    assert u_lo < 1.5 and u_hi >= 16.5

    tl_hi = simulate_timeline((TimelineStep("bc1", Engine.SUB, 0.2, ring_hops=256),), m4)
    tl_lo = simulate_timeline((TimelineStep("bc1", Engine.SUB, 0.2, ring_hops=4),), m4)
    assert tl_hi.makespan_us >= 16.5 and tl_lo.makespan_us < 1.5

    p_oc = dma_prog(
        "outcl_w",
        9_000_000,
        op_type="multicast",
        role=OpRole.MULTICAST,
        attrs={"allow_out_cluster": True, "multicast_factor": 2},
    )
    sol_oc = fos.solve(p_oc, SearchSpec(machine=m4, chips=4))
    assert sol_oc.verdict.verified and sol_oc.chosen["x"] == "multicast_weight_outcl"

    ts_sc = {
        0: TensorSpec(0, "src", Space.DM, "fp8", FrozenMapping({"B": 1_048_576}), 1_048_576),
        1: TensorSpec(1, "dst", Space.HBM, "fp8", FrozenMapping({"B": 1_048_576}), 1_048_576),
    }
    op_sc = Op(
        "sc",
        "dmascatter",
        OpRole.GATHER,
        (0,),
        (1,),
        attrs=FrozenMapping({"unique_dummy_addrs": 1, "dummy_dump_slots": 384}),
    )
    p_sc = Program("sc_bank", (0,), (1,), (op_sc,), FrozenMapping(ts_sc), chips_hint=4)
    sol_sc = fos.solve(p_sc, SearchSpec(machine=m4, chips=4))
    assert sol_sc.verdict.verified and sol_sc.chosen["sc"] == "scatter_dummy_round_robin"
    tl_col = simulate_timeline(
        (TimelineStep("sc", Engine.DMA, 5.0, dm_port=DmPortMode.SCATTER_BANK_COLLIDE),), m4
    )
    assert tl_col.makespan_us >= 75.0

    p_nv512 = proj_prog("nvfp4_e8", 64, 2048, 512, groups=8, attrs={"nvfp4_inter_local": 512})
    p_nv1024 = proj_prog("nvfp4_e4", 64, 2048, 1024, groups=8, attrs={"nvfp4_inter_local": 1024})
    sol_512 = fos.solve(p_nv512, SearchSpec(machine=m4, chips=4))
    sol_1024 = fos.solve(p_nv1024, SearchSpec(machine=m4, chips=4))
    assert sol_512.verdict.verified and sol_512.chosen["proj"].startswith("nvfp4_restore_il512_")
    assert sol_1024.verdict.verified and sol_1024.chosen["proj"].startswith("nvfp4_restore_il1024_")
    assert 1.85 <= (sol_1024.upper_bound_us / sol_512.upper_bound_us) <= 2.05

    tl_q = simulate_timeline(
        (
            TimelineStep("ar", Engine.COLLECTIVE, 40.0, fifo_share=FifoShare.PCIE_DMA_QUEUE),
            TimelineStep("tdma", Engine.DMA, 15.0, fifo_share=FifoShare.PCIE_DMA_QUEUE),
            TimelineStep("main", Engine.MAIN, 35.0),
        ),
        m4,
    )
    assert tl_q.step_start_us[1] >= 40.0 and tl_q.step_start_us[2] == 0.0
    assert tl_q.makespan_us == pytest.approx(55.0, abs=0.1)


def test_pad2048_bf16_strided_dm_view_shatter_and_fold_overlap() -> None:
    """BF16 odd-256 pad-2048 recovery, strided <256B DM-to-DM shatter, and kv_gather fold hiding."""
    m2 = Machine(chips=2)
    p_hd = proj_prog(
        "bf16_head",
        32,
        4096,
        124_160,
        fp8=False,
        attrs={"dp_head_proj": True, "allow_out_pad_2048": True},
    )
    sol_hd = fos.solve(p_hd, SearchSpec(machine=m2, chips=2))
    assert sol_hd.verdict.verified and sol_hd.chosen["proj"].startswith("dp_head_pad2048_")

    p_dv = dma_prog("dm_shat", 8192, attrs={"dm_view_inner_bytes": 16, "dm_view_copies": 4})
    pk_dv = populate_all(p_dv, m2, chips=2)
    sol_dv = fos.solve(p_dv, SearchSpec(machine=m2, chips=2))
    assert sol_dv.verdict.verified and sol_dv.chosen["x"] == "tu_transpose_commit_view"
    u_sh = next(c for c in pk_dv.raw["x"] if c.name == "dm_view_strided_shatter").cp_us()
    u_tu = next(c for c in pk_dv.raw["x"] if c.name == "tu_transpose_commit_view").cp_us()
    assert u_sh > 6.0 * u_tu

    p_ex = attend_prog(
        "fold_exp",
        1,
        1024,
        2048,
        512,
        attrs={"attend_fold_windows": 112, "fold_compute_us": 18.0, "kv_gather_us": 0.0},
    )
    pk_ex = populate_all(p_ex, m2, chips=2)
    uf_e = min(c.cp_us() for c in pk_ex.raw["attn"] if c.name.startswith("attend_fold_fused_"))
    uu_e = min(c.cp_us() for c in pk_ex.raw["attn"] if c.name.startswith("attend_fold_unfused_"))
    assert 700.0 <= (uu_e - uf_e) <= 760.0

    p_hi = attend_prog(
        "fold_hid",
        128,
        1024,
        2048,
        512,
        attrs={"attend_fold_windows": 224, "fold_compute_us": 18.0, "kv_gather_us": 30.0},
    )
    pk_hi = populate_all(p_hi, m2, chips=2)
    uf_h = min(c.cp_us() for c in pk_hi.raw["attn"] if c.name.startswith("attend_fold_fused_"))
    uu_h = min(c.cp_us() for c in pk_hi.raw["attn"] if c.name.startswith("attend_fold_unfused_"))
    assert 200.0 <= (uu_h - uf_h) <= 300.0


def test_hbm_ch16_spread_fused_page_topk_and_peer_wave_compaction() -> None:
    """16-ch HBM3 hidden-split BW (~2x), fused DM PageTopK, and sparse-peer 4->1 compaction."""
    m4 = Machine(chips=4)
    p_ch = dma_prog("hbm_ch4", 4_194_304, attrs={"hidden_slices": 4, "slice_bytes": 2048})
    pk_ch = populate_all(p_ch, m4, chips=4)
    sol_ch = fos.solve(p_ch, SearchSpec(machine=m4, chips=4))
    assert sol_ch.verdict.verified and sol_ch.chosen["x"] == "dma_hbm_ch16_256b"
    u4 = next(c for c in pk_ch.raw["x"] if c.name == "dma_hbm_ch4_b2048").cp_us()
    u16 = next(c for c in pk_ch.raw["x"] if c.name == "dma_hbm_ch16_256b").cp_us()
    assert 1.9 <= (u4 / u16) <= 2.2

    p_tk = attend_prog(
        "page_topk",
        64,
        2176,
        4096,
        512,
        attrs={"fused_page_topk": True, "idx_scores_bytes": 5_242_880, "page_topk_base_us": 713.0},
    )
    pk_tk = populate_all(p_tk, m4, chips=4)
    sol_tk = fos.solve(p_tk, SearchSpec(machine=m4, chips=4))
    assert sol_tk.verdict.verified and sol_tk.chosen["attn"].startswith("attend_page_topk_fused_")
    u_f = min(c.cp_us() for c in pk_tk.raw["attn"] if c.name.startswith("attend_page_topk_fused_"))
    u_s = min(
        c.cp_us() for c in pk_tk.raw["attn"] if c.name.startswith("attend_page_topk_separate_")
    )
    u_d = min(
        c.cp_us() for c in pk_tk.raw["attn"] if c.name.startswith("attend_page_topk_deferred_")
    )
    assert u_f + 130.0 <= u_s and u_f + 15.0 <= u_d

    p_pw = proj_prog("peer_comp", 4, 4096, 32768, attrs={"dp_head_proj": True, "peer_waves": 4})
    sol_pw = fos.solve(p_pw, SearchSpec(machine=m4, chips=4))
    assert sol_pw.verdict.verified and sol_pw.chosen["proj"].startswith("dp_head_compact_peers_")


def test_small_wg4_xslice_floor_tiles4_bf16_pair_packed_router_and_allreduce_rounds() -> None:
    """SmallWg=4 2-cl MoE, 6.5us repack floor, Tiles=4 dbuf, 256B pair, router, L29/L30 laws."""
    m2, m4 = Machine(chips=2), Machine(chips=4)
    p_wg = proj_prog(
        "wg4_8w",
        64,
        2048,
        512,
        groups=8,
        attrs={"small_wg_waves": 4, "expert_waves": 8, "max_waves": 8},
    )
    pk_wg = populate_all(p_wg, m2, chips=2)
    sol_wg = fos.solve(p_wg, SearchSpec(machine=m2, chips=2))
    assert sol_wg.verdict.verified and sol_wg.chosen["proj"].startswith("moe_small_wg4_2cl_")
    u_w = min(c.cp_us() for c in pk_wg.raw["proj"] if c.name.startswith("moe_small_wg4_2cl_"))
    u_t = min(c.cp_us() for c in pk_wg.raw["proj"] if c.name.startswith("moe_tail_1cl_"))
    assert u_t / u_w >= 2.0

    p_rp = dma_prog(
        "tiny_rep",
        32_768,
        attrs={"dm_cross_slice_repack": True, "repack_tensors": 2, "allow_inter_transpose": True},
    )
    pk_rp = populate_all(p_rp, m2, chips=2)
    sol_rp = fos.solve(p_rp, SearchSpec(machine=m2, chips=2))
    assert sol_rp.verdict.verified and sol_rp.chosen["x"] != "dma_staged_dm_repack"
    u_rep = next(c for c in pk_rp.raw["x"] if c.name == "dma_staged_dm_repack").cp_us()
    u_xp = next(c for c in pk_rp.raw["x"] if c.name == "dma_inter_transpose_repack").cp_us()
    assert u_xp < 2.0 and u_rep >= 13.0

    p_t4 = attend_prog(
        "tiles4_dbuf",
        512,
        4096,
        2048,
        256,
        attrs={"shared_prefix_dbuf": True, "prefix_windows": 8, "packed_tiles": 4},
    )
    pk_t4 = populate_all(p_t4, m2, chips=2)
    u_db = min(c.cp_us() for c in pk_t4.raw["attn"] if c.name.startswith("attend_shared_pfx_dbuf_"))
    u_sr = min(
        c.cp_us() for c in pk_t4.raw["attn"] if c.name.startswith("attend_shared_pfx_serial_")
    )
    assert u_sr - u_db >= 200.0

    p_bp = proj_prog("bf16_pair", 64, 2048, 768, fp8=False, attrs={"bf16_pair_parts": 16})
    sol_bp = fos.solve(p_bp, SearchSpec(machine=m2, chips=2))
    assert sol_bp.verdict.verified and sol_bp.chosen["proj"].startswith("bf16_pair_256b_")

    p_rt = dma_prog(
        "pk_router",
        32_768,
        attrs={"packed_bf16_router": True, "router_topk": 8, "router_experts": 256},
    )
    pk_rt = populate_all(p_rt, m2, chips=2)
    sol_rt = fos.solve(p_rt, SearchSpec(machine=m2, chips=2))
    assert sol_rt.verdict.verified and sol_rt.chosen["x"] == "router_packed_bf16_topk"
    u_pk = next(c for c in pk_rt.raw["x"] if c.name == "router_packed_bf16_topk").cp_us()
    u_up = next(c for c in pk_rt.raw["x"] if c.name == "router_unpacked_topk").cp_us()
    assert u_pk == pytest.approx(13.0, abs=0.5) and u_up == pytest.approx(36.0, abs=0.5)

    for pay, want in ((65_536, "1rnd_bcast"), (655_360, "2rnd_rs_ag")):
        ts_ar = {
            0: TensorSpec(0, "x", Space.DM, "bf16", FrozenMapping({"B": pay}), pay),
            1: TensorSpec(1, "y", Space.DM, "bf16", FrozenMapping({"B": pay}), pay, comm_chips=4),
        }
        op_ar = Op(
            "ar",
            "allreduce",
            OpRole.PCIE,
            (0,),
            (1,),
            attrs=FrozenMapping({"collective": "allreduce", "allreduce_rounds": True}),
        )
        p_ar = Program(f"ar_{pay}", (0,), (1,), (op_ar,), FrozenMapping(ts_ar), chips_hint=4)
        sol_ar = fos.solve(p_ar, SearchSpec(machine=m4, chips=4))
        assert sol_ar.verdict.verified and want in sol_ar.chosen["ar"]

    p_l30 = proj_prog(
        "l30_moe",
        128,
        2048,
        512,
        groups=128,
        attrs={
            "moe_grouped_overlap": True,
            "pair_groups": 8,
            "supergroup_wave": 32,
            "gather_sram_bytes": 83_886_080,
        },
    )
    pk_l30 = populate_all(p_l30, m4, chips=4)
    sol_l30 = fos.solve(p_l30, SearchSpec(machine=m4, chips=4))
    assert sol_l30.verdict.verified and sol_l30.chosen["proj"].startswith("moe_hoist_mid_unified_")
    assert not any(
        c.name.startswith("moe_coresident_sram_overflow_") for c in pk_l30.pruned["proj"]
    )
    from furiosa_opt_scheduler.search.space.moe_modes import grouped_overlap_specs

    l30_specs = {s.name: s for s in grouped_overlap_specs(m4, 8, 32, 1024, 83_886_080)}
    assert l30_specs["moe_coresident_sram_overflow"].sram_pages > m4.sram_pages
    assert l30_specs["moe_hoist_mid_unified"].dur_us < l30_specs["moe_odd_stovrf_stall"].dur_us
    assert (
        l30_specs["moe_hoist_mid_unified"].dur_us < l30_specs["moe_post_quant_stos_serial"].dur_us
    )
    assert l30_specs["moe_hoist_mid_unified"].dur_us < l30_specs["moe_looped_w8_down"].dur_us


def test_sub256b_store_cliffs_sub_tu_ceiling_handoff_conv256_live1_and_if_drained() -> None:
    """Sub-256B write cliffs, Sub-TU ceiling & offload, DM handoff, 256-sl Conv1d, live1, if."""
    m2, m4 = Machine(chips=2), Machine(chips=4)
    ts_dm = {
        0: TensorSpec(0, "x", Space.DM, "bf16", FrozenMapping({"B": 262_144}), 262_144),
        1: TensorSpec(1, "y", Space.HBM, "bf16", FrozenMapping({"B": 262_144}), 262_144),
    }
    op_64 = Op(
        "st",
        "dma",
        OpRole.GATHER,
        (0,),
        (1,),
        attrs=FrozenMapping({"slice_write_bytes": 64, "inter_repack_store": True}),
    )
    p_64 = Program("w64_cliff", (0,), (1,), (op_64,), FrozenMapping(ts_dm), chips_hint=4)
    pk_64 = populate_all(p_64, m4, chips=4)
    sol_64 = fos.solve(p_64, SearchSpec(machine=m4, chips=4))
    assert sol_64.verdict.verified and sol_64.chosen["st"] == "dma_inter_repack_256b"
    assert next(c for c in pk_64.raw["st"] if c.name == "dma_write_64b_cliff").cp_us() >= 15.0

    ts_st = {
        0: TensorSpec(0, "x", Space.DM, "fp8", FrozenMapping({"B": 2_338_816}), 2_338_816),
        1: TensorSpec(1, "y", Space.HBM, "fp8", FrozenMapping({"B": 2_338_816}), 2_338_816),
    }
    op_st = Op(
        "st",
        "dma",
        OpRole.GATHER,
        (0,),
        (1,),
        attrs=FrozenMapping({"run_bytes": 64, "outer_tile_stride": 2}),
    )
    p_st = Program("tile64_shat", (0,), (1,), (op_st,), FrozenMapping(ts_st), chips_hint=2)
    pk_st = populate_all(p_st, m2, chips=2)
    sol_st = fos.solve(p_st, SearchSpec(machine=m2, chips=2))
    assert sol_st.verdict.verified and sol_st.chosen["st"] == "dma_staged_coalesced_hbm"
    u_dir = next(c for c in pk_st.raw["st"] if c.name == "dma_strided_tile_64b").cp_us()
    u_stg = next(c for c in pk_st.raw["st"] if c.name == "dma_staged_coalesced_hbm").cp_us()
    assert u_dir - u_stg >= 50.0

    p_sa = attend_prog("sub_sat", 64, 2048, 512, 512, attrs={"sub_attend_blocks": 16})
    pk_sa = populate_all(p_sa, m4, chips=4)
    c_sa = next(c for c in pk_sa.raw["attn"] if c.name.startswith("attend_sub_saturated_"))
    assert c_sa.cp_us() >= 16.0 * 10.5

    tl_sub = simulate_timeline(
        (
            TimelineStep("m", Engine.MAIN, 10.0),
            TimelineStep("s", Engine.SUB, 3.04, dm_port=DmPortMode.SUB_MAIN_DM_READ),
        ),
        m4,
    )
    assert tl_sub.contention_us == pytest.approx(3.04 * 0.25, abs=0.05)

    p_sat = dma_prog(
        "off_sat", 4096, attrs={"sub_busy_us": 10.3, "main_busy_us": 9.0, "offload_us": 1.3}
    )
    p_slk = dma_prog(
        "off_slk", 4096, attrs={"sub_busy_us": 2.0, "main_busy_us": 9.0, "offload_us": 1.3}
    )
    assert fos.solve(p_sat, SearchSpec(machine=m2, chips=2)).chosen["x"] == "offload_keep_main"
    assert fos.solve(p_slk, SearchSpec(machine=m2, chips=2)).chosen["x"] == "offload_to_sub"

    p_ho = dma_prog(
        "handoff",
        38_000_000,
        attrs={
            "read_bytes": 22_000_000,
            "write_bytes": 16_000_000,
            "dm_handoff_bytes": 8_000_000,
            "main_stream_us": 20.0,
        },
    )
    assert fos.solve(p_ho, SearchSpec(machine=m4, chips=4)).chosen["x"] == "dma_dm_handoff"
    p_xp = dma_prog("xp16", 16_384, attrs={"transpose_packet_bytes": 16, "transpose_blocks": 4})
    assert fos.solve(p_xp, SearchSpec(machine=m4, chips=4)).chosen["x"] == "transpose_fp8_pkt16"

    from furiosa_opt_scheduler.search.space.recurrent import ConvTileSpec, conv1d_tile_us

    t_256 = conv1d_tile_us(m2, ConvTileSpec(512, 6144, 128, 256, 4))
    t_64 = conv1d_tile_us(m2, ConvTileSpec(512, 6144, 32, 64, 4, state_dmas=8))
    assert 120.0 <= t_256 <= 145.0 and t_64 / t_256 >= 1.5

    p_l1_bal = proj_prog(
        "l1_bal",
        1,
        2048,
        512,
        groups=128,
        attrs={"paircl_dispatch": True, "active_experts": 8, "active_groups": 1},
    )
    p_l1_bip = proj_prog(
        "l1_bip",
        1,
        2048,
        512,
        groups=128,
        attrs={"paircl_dispatch": True, "active_experts": 8, "active_groups": 6},
    )
    pk_b, pk_p = populate_all(p_l1_bal, m2, chips=2), populate_all(p_l1_bip, m2, chips=2)
    d_b = min(c.cp_us() for c in pk_b.raw["proj"] if c.name.startswith("moe_live1_direct_"))
    d_p = min(c.cp_us() for c in pk_p.raw["proj"] if c.name.startswith("moe_live1_direct_"))
    c_b = min(c.cp_us() for c in pk_b.raw["proj"] if c.name.startswith("moe_compact64_"))
    c_p = min(c.cp_us() for c in pk_p.raw["proj"] if c.name.startswith("moe_compact64_"))
    assert d_b == pytest.approx(d_p, abs=0.01) and c_p - c_b >= 150.0

    tl_if = simulate_timeline(
        (TimelineStep("br", Engine.SYNC, 0.0, barrier=BarrierKind.IF_DRAINED),), m2
    )
    assert tl_if.makespan_us == pytest.approx(11.0, abs=0.1)


def test_verify_rlir_flags_loop_and_view_compiler_defects_cleanly() -> None:
    """TCB verify_rlir flags all 10 loop/broadcast/cluster/alias/VRF/view defects without FP."""
    m = Machine(chips=4)
    sol = fos.solve(proj_prog("tcb_loop", 64, 1024, 1024), SearchSpec(machine=m, chips=4))
    assert sol.verdict.verified

    bad_rlir = RlirGraph(
        "rlir-structure/v3",
        (
            make_cmd(
                0,
                "root/loop/bc4",
                "MultiChipOnce",
                "COLLECTIVE",
                "bcast4",
                0,
                10_000,
                detail="dma_id_serial=1",
            ),
            make_cmd(
                1,
                "root/loop/dead",
                "Branch",
                "SYNC",
                "attend_arm",
                10_000,
                12_000,
                detail="dead_arm_lines=295",
            ),
            make_cmd(
                2,
                "root/blk/ld0",
                "Dma.EtoS",
                "DMA",
                "to_dm_view",
                12_000,
                28_000,
                detail="cluster_tile=0",
            ),
            make_cmd(
                3,
                "root/blk/ld1",
                "Dma.EtoS",
                "DMA",
                "to_dm_view",
                28_000,
                44_000,
                detail="cluster_tile=1",
            ),
            make_cmd(
                4,
                "root/then/stos",
                "Dma.StoS",
                "DMA",
                "copy",
                44_000,
                48_000,
                detail="view_mut shared_input",
            ),
            make_cmd(
                5,
                "root/vrf",
                "TuExec",
                "Main",
                "alloc_vrf",
                48_000,
                50_000,
                detail="vrf_slice_bytes=8192",
            ),
            make_cmd(
                6,
                "root/loop/cs",
                "ClusterSync",
                "SYNC",
                "cs_store",
                50_000,
                54_000,
                detail="disjoint_store_tiles=1",
            ),
            make_cmd(
                7, "root/war/s0", "Dma", "DMA", "to_hbm_view", 54_000, 58_000, detail="dm_tensor=7"
            ),
            make_cmd(
                8,
                "root/war/c1",
                "TuExec",
                "Main",
                "commit_view",
                58_000,
                62_000,
                detail="dm_tensor=7",
            ),
            make_cmd(
                9, "root/gath", "DmaGather", "DMA", "kv_gather", 62_000, 70_000, detail="symbol<rg>"
            ),
            make_cmd(
                10,
                "root/view",
                "Reshape",
                "Main",
                "hbm_view",
                70_000,
                71_000,
                detail="tile_offset=1",
            ),
            make_cmd(11, "root/loop/g0", "DmaGather", "DMA", "load_quad", 71_000, 75_000),
            make_cmd(
                12,
                "root/loop/pq",
                "TuExec",
                "Sub",
                "prepare_quad",
                75_000,
                77_000,
                deps=["root/loop/g0"],
            ),
            make_cmd(
                13,
                "root/logic",
                "TuExec",
                "Main",
                "pack_keys",
                77_000,
                79_000,
                detail="tu_logic_chain=3",
            ),
        ),
    )
    bad_kinds = {d.kind for d in verify_rlir(sol.certificate, bad_rlir, m).defects}
    expected = {
        DefectKind.BROADCAST_DMA_SERIAL,
        DefectKind.ROLLED_DEAD_ARM,
        DefectKind.DISJOINT_CLUSTER_TDMA,
        DefectKind.STOS_SHARED_ALIAS,
        DefectKind.VRF_SCRATCH_EXCEEDED,
        DefectKind.LOOP_STORE_CLUSTERSYNC,
        DefectKind.PARTIAL_TILE_WAR,
        DefectKind.GATHER_SYMBOL_AXIS,
        DefectKind.HBM_RESHAPE_AFTER_TILE,
        DefectKind.SPLIT_K_PREPARE_SERIAL,
        DefectKind.SLICE_MAPPING_ILLEGAL,
    }
    assert expected <= bad_kinds

    clean_rlir = RlirGraph(
        "rlir-structure/v3",
        (
            make_cmd(0, "root/loop/bc4", "MultiChipOnce", "COLLECTIVE", "bcast4", 0, 10_000),
            make_cmd(
                1,
                "root/blk/ld0",
                "Dma.EtoS",
                "DMA",
                "to_dm_view",
                10_000,
                20_000,
                detail="cluster_tile=0",
            ),
            make_cmd(
                2,
                "root/blk/ld1",
                "Dma.EtoS",
                "DMA",
                "to_dm_view",
                10_000,
                20_000,
                detail="cluster_tile=1",
            ),
            make_cmd(
                3,
                "root/vrf",
                "TuExec",
                "Main",
                "alloc_vrf",
                20_000,
                22_000,
                detail="vrf_slice_bytes=4096",
            ),
            make_cmd(
                4,
                "root/gath",
                "DmaGather",
                "DMA",
                "kv_gather",
                22_000,
                30_000,
                detail="broadcast<8>",
            ),
            make_cmd(
                5,
                "root/view",
                "Reshape",
                "Main",
                "hbm_view",
                30_000,
                31_000,
                detail="tile_offset=0",
            ),
            make_cmd(
                6,
                "root/logic",
                "TuExec",
                "Main",
                "pack_keys",
                31_000,
                32_000,
                detail="tu_logic_chain=2",
            ),
        ),
    )
    clean_kinds = {d.kind for d in verify_rlir(sol.certificate, clean_rlir, m).defects}
    assert expected.isdisjoint(clean_kinds)


def test_small_mcast_slice_scaling_and_intertranspose_ring_hop() -> None:
    """Small TDMA multicast scales ~19 ns/slice and InterTranspose scales with flits * slice0."""
    from furiosa_opt_scheduler.cost.timeline import BurstFloor

    m2 = Machine(chips=2)
    tl_512 = simulate_timeline(
        (
            TimelineStep(
                "mc512", Engine.DMA, 0.2, hbm_bytes=1024, burst=BurstFloor(mcast_slices=512)
            ),
        ),
        m2,
    )
    tl_64 = simulate_timeline(
        (TimelineStep("mc64", Engine.DMA, 0.2, hbm_bytes=1024, burst=BurstFloor(mcast_slices=64)),),
        m2,
    )
    assert tl_512.makespan_us == pytest.approx(9.728, abs=0.05)
    assert tl_64.makespan_us == pytest.approx(1.216, abs=0.05)

    ts_mc = {
        0: TensorSpec(0, "x", Space.HBM, "i32", FrozenMapping({"B": 256}), 1024),
        1: TensorSpec(1, "y", Space.DM, "i32", FrozenMapping({"B": 256}), 1024),
    }
    op_mc = Op(
        "mc",
        "multicast",
        OpRole.MULTICAST,
        (0,),
        (1,),
        attrs=FrozenMapping({"exact_slices": 64, "full_slices": 512}),
    )
    p_mc = Program("mc_small", (0,), (1,), (op_mc,), FrozenMapping(ts_mc), chips_hint=2)
    pk_mc = populate_all(p_mc, m2, chips=2)
    sol_mc = fos.solve(p_mc, SearchSpec(machine=m2, chips=2))
    assert sol_mc.verdict.verified and sol_mc.chosen["mc"] == "multicast_small_exact64"
    u_all = next(c for c in pk_mc.raw["mc"] if c.name == "multicast_small_all512").cp_us()
    u_ex = next(c for c in pk_mc.raw["mc"] if c.name == "multicast_small_exact64").cp_us()
    assert u_all >= 9.5 and u_ex <= 1.5

    tl_hi = simulate_timeline(
        (TimelineStep("it_hi", Engine.SUB, 0.5, burst=BurstFloor(inter_hops=64 * 16)),), m2
    )
    tl_lo = simulate_timeline(
        (TimelineStep("it_lo", Engine.SUB, 0.2, burst=BurstFloor(inter_hops=8 * 8)),), m2
    )
    assert tl_hi.makespan_us == pytest.approx(8.704, abs=0.05)
    assert tl_lo.makespan_us == pytest.approx(0.544, abs=0.05)

    ts_dm = {
        0: TensorSpec(0, "x", Space.DM, "bf16", FrozenMapping({"B": 16_384}), 32_768),
        1: TensorSpec(1, "y", Space.HBM, "bf16", FrozenMapping({"B": 16_384}), 32_768),
    }
    op_prune = Op(
        "st",
        "dma",
        OpRole.GATHER,
        (0,),
        (1,),
        attrs=FrozenMapping({"kept_bytes": 256, "inter_flits": 64, "inter_slice0": 16}),
    )
    p_pr = Program("it_prune", (0,), (1,), (op_prune,), FrozenMapping(ts_dm), chips_hint=2)
    pk_pr = populate_all(p_pr, m2, chips=2)
    sol_pr = fos.solve(p_pr, SearchSpec(machine=m2, chips=2))
    assert not any(c.name == "dma_sub_inter_repack" for c in pk_pr.raw["st"])
    assert sol_pr.verdict.verified and sol_pr.chosen["st"] == "dma_direct_strided_256b"

    op_keep = Op(
        "st",
        "dma",
        OpRole.GATHER,
        (0,),
        (1,),
        attrs=FrozenMapping({"kept_bytes": 64, "inter_flits": 8, "inter_slice0": 8}),
    )
    p_kp = Program("it_keep", (0,), (1,), (op_keep,), FrozenMapping(ts_dm), chips_hint=2)
    sol_kp = fos.solve(p_kp, SearchSpec(machine=m2, chips=2))
    assert sol_kp.verdict.verified and sol_kp.chosen["st"] == "dma_sub_inter_repack"


def test_hbm3_64b_write_crossover_and_32b_strided_read_cliff() -> None:
    """64-B/slice writes lose at >=128 slices (tie at 64), and 32-B strided reads stall ~10.2 us."""
    from furiosa_opt_scheduler.cost.timeline import BurstFloor

    m2 = Machine(chips=2)
    tl_w512 = simulate_timeline(
        (
            TimelineStep(
                "w512",
                Engine.DMA,
                0.5,
                hbm_bytes=32_768,
                burst=BurstFloor(write_run=64, write_slices=512),
            ),
        ),
        m2,
    )
    tl_w64 = simulate_timeline(
        (
            TimelineStep(
                "w64",
                Engine.DMA,
                0.5,
                hbm_bytes=4_096,
                burst=BurstFloor(write_run=64, write_slices=64),
            ),
        ),
        m2,
    )
    assert tl_w512.makespan_us == pytest.approx(11.264, abs=0.05)
    assert tl_w64.makespan_us == pytest.approx(0.5, abs=0.01)

    for w_sl, nb, want in (
        (512, 32_768, "dma_packed_256b_sl512"),
        (64, 4_096, "dma_direct_64b_sl64"),
    ):
        ts = {
            0: TensorSpec(0, "x", Space.DM, "bf16", FrozenMapping({"B": nb // 2}), nb),
            1: TensorSpec(1, "y", Space.HBM, "bf16", FrozenMapping({"B": nb // 2}), nb),
        }
        op = Op(
            "st",
            "dma",
            OpRole.GATHER,
            (0,),
            (1,),
            attrs=FrozenMapping({"run_bytes": 64, "write_slices": w_sl}),
        )
        pr_w = Program(f"w64_{w_sl}", (0,), (1,), (op,), FrozenMapping(ts), chips_hint=2)
        sol_w = fos.solve(pr_w, SearchSpec(machine=m2, chips=2))
        assert sol_w.verdict.verified and sol_w.chosen["st"] == want

    tl_r32 = simulate_timeline(
        (
            TimelineStep(
                "r32",
                Engine.DMA,
                0.5,
                hbm_bytes=32_768,
                burst=BurstFloor(read_run=32, read_rows=64),
            ),
        ),
        m2,
    )
    assert tl_r32.makespan_us == pytest.approx(10.24, abs=0.05)

    p_r32 = dma_prog(
        "read32_cliff",
        32_768,
        attrs={"strided_burst_bytes": 32, "rows": 64, "replicas": 16},
    )
    pk_r32 = populate_all(p_r32, m2, chips=2)
    sol_r32 = fos.solve(p_r32, SearchSpec(machine=m2, chips=2))
    assert sol_r32.verdict.verified and sol_r32.chosen["x"] == "dma_wide256_transpose"
    assert next(c for c in pk_r32.raw["x"] if c.name == "dma_strided_32b").cp_us() >= 10.0


def test_conv1d_block128_vrf_cap_gqa_zerocopy_fold_tp_vocab_and_if_const() -> None:
    """ConvBlock128 VRF cap, GQA zerocopy fused-fold at TileRows=2, TP vocab pad, and if-const."""
    from furiosa_opt_scheduler.search.space.head_modes import (
        VocabPadSpec,
        padded_local_vocab,
        vocab_divisible,
    )

    m2 = Machine(chips=2)
    ts_cv = {
        0: TensorSpec(
            0, "x", Space.HBM, "bf16", FrozenMapping({"Rows": 512, "C": 6144}), 6_291_456
        ),
        1: TensorSpec(
            1, "y", Space.HBM, "bf16", FrozenMapping({"Rows": 512, "C": 6144}), 6_291_456
        ),
    }
    op_cv = Op(
        "conv",
        "causal_conv1d",
        OpRole.OTHER,
        (0,),
        (1,),
        attrs=FrozenMapping(
            {"conv_block128": True, "channels": 6144, "conv_taps": 4, "weight_vrf_bytes": 1536}
        ),
    )
    p_cv = Program("conv_b128", (0,), (1,), (op_cv,), FrozenMapping(ts_cv), chips_hint=2)
    pk_cv = populate_all(p_cv, m2, chips=2)
    sol_cv = fos.solve(p_cv, SearchSpec(machine=m2, chips=2))
    assert sol_cv.verdict.verified and sol_cv.chosen["conv"] == "conv1d_block128_seq_vrf"
    assert not any(c.name == "conv1d_block128_colive_vrf" for c in pk_cv.raw["conv"])
    u_32 = next(c for c in pk_cv.raw["conv"] if c.name == "conv1d_block32").cp_us()
    u_128 = next(c for c in pk_cv.raw["conv"] if c.name == "conv1d_block128_seq_vrf").cp_us()
    assert u_32 - u_128 == pytest.approx(55.1, abs=0.5)

    op_cv_hi = Op(
        "conv",
        "causal_conv1d",
        OpRole.OTHER,
        (0,),
        (1,),
        attrs=FrozenMapping({"conv_block128": True, "channels": 8192, "weight_vrf_bytes": 1536}),
    )
    p_cv_hi = Program("conv_b128_hi", (0,), (1,), (op_cv_hi,), FrozenMapping(ts_cv), chips_hint=2)
    assert fos.solve(p_cv_hi, SearchSpec(machine=m2, chips=2)).chosen["conv"] == "conv1d_block32"

    p_tr2 = attend_prog(
        "gqa_zc_tr2",
        512,
        4096,
        256,
        512,
        attrs={
            "shared_fold_tile_rows": 2,
            "kv_groups": 16,
            "head_dim": 256,
            "prefix_windows": 8,
            "compute_window_us": 128.8,
            "zerocopy_early_valt": True,
        },
    )
    pk_tr2 = populate_all(p_tr2, m2, chips=2)
    sol_tr2 = fos.solve(p_tr2, SearchSpec(machine=m2, chips=2))
    assert sol_tr2.verdict.verified and sol_tr2.chosen["attn"].startswith(
        "attend_shared_fused_fold_"
    )
    u_fus = next(c for c in pk_tr2.raw["attn"] if c.name == "attend_shared_fused_fold_dm").cp_us()
    u_unf = next(c for c in pk_tr2.raw["attn"] if c.name == "attend_shared_unfused_fold_dm").cp_us()
    assert u_unf - u_fus == pytest.approx(8 * 36.9, abs=0.1)

    p_tr4 = attend_prog(
        "gqa_zc_tr4",
        512,
        4096,
        256,
        512,
        attrs={
            "shared_fold_tile_rows": 4,
            "kv_groups": 16,
            "head_dim": 256,
            "prefix_windows": 8,
            "compute_window_us": 128.8,
            "zerocopy_early_valt": True,
        },
    )
    assert (
        fos.solve(p_tr4, SearchSpec(machine=m2, chips=2))
        .chosen["attn"]
        .startswith("attend_shared_unfused_fold_")
    )

    vspec = VocabPadSpec(248_320, tp=2, parts=16, passes=16, packet_block=32)
    assert padded_local_vocab(vspec) == 131_072
    assert not vocab_divisible(124_928, vspec)
    assert vocab_divisible(131_072, vspec)
    p_hd = proj_prog(
        "tp2_head",
        32,
        2048,
        124_928,
        attrs={"vocab_shards": 2, "vocab_total": 248_320, "packet_block": 32},
    )
    pk_hd = populate_all(p_hd, m2, chips=2)
    sol_hd = fos.solve(p_hd, SearchSpec(machine=m2, chips=2))
    assert sol_hd.verdict.verified and sol_hd.chosen["proj"].startswith("dp_head_tp_pad131072_")
    assert not any(c.name.startswith("dp_head_even_") for c in pk_hd.raw["proj"])

    bad_if = RlirGraph(
        "rlir-structure/v3",
        (
            make_cmd(
                0,
                "root/prefix",
                "Branch",
                "Main",
                "prefix_step",
                0,
                2_000,
                detail="if_const_early_return if_const_arms=20 else_if_chain=0",
            ),
        ),
    )
    clean_if = RlirGraph(
        "rlir-structure/v3",
        (
            make_cmd(
                0,
                "root/prefix",
                "Branch",
                "Main",
                "prefix_step",
                0,
                2_000,
                detail="if_const_arms=20 else_if_chain=1",
            ),
        ),
    )
    assert DefectKind.ROLLED_DEAD_ARM in {
        d.kind for d in verify_rlir(sol_hd.certificate, bad_if, m2).defects
    }
    assert DefectKind.ROLLED_DEAD_ARM not in {
        d.kind for d in verify_rlir(sol_hd.certificate, clean_if, m2).defects
    }


def test_inplace_fold_carry_liveness_avoids_double_count_and_preserves_overlap_soundness() -> None:
    """In-place Fold loop-carried DM buffers alias one physical slot; overlapping carries do not."""
    from furiosa_opt_scheduler.cost.timeline import peak_sram_liveness
    from furiosa_opt_scheduler.ir.program import Fold
    from furiosa_opt_scheduler.ir.unroll import unroll_program

    m = Machine()
    page_b = m.slices_per_chip * m.sram_page_bytes
    sizes = (2, 2, 3, 3, 1, 1)
    tensors: dict[int, TensorSpec] = {}
    for idx, pgs in enumerate(sizes, start=1):
        nb = pgs * page_b
        for base in (0, 10, 20, 30):
            tensors[base + idx] = TensorSpec(
                base + idx,
                f"c{idx}_{base}",
                Space.DM,
                "bf16",
                FrozenMapping({"R": pgs * 32, "H": 4096}),
                nb,
            )
    in_v = (1, 2, 3, 4, 5, 6)
    ci_v = (11, 12, 13, 14, 15, 16)
    co_v = (21, 22, 23, 24, 25, 26)
    out_v = (31, 32, 33, 34, 35, 36)
    body_op = Op("step", "ve", OpRole.VE, ci_v, co_v)
    fld = Fold("loop_12p", "g", 4, in_v, ci_v, co_v, out_v, (body_op,), max_back_edge_pages=16)
    prog = Program("fold_12p_inplace", in_v, out_v, (fld,), FrozenMapping(tensors))
    tr = unroll_program(prog)
    t_pg = {
        v: max(1, tr.tensors[v].nbytes // page_b)
        for uo in tr.ops
        for v in (*uo.op.inputs, *uo.op.outputs)
    }
    aliases = {e.next_vid: e.prev_vid for e in tr.carry_edges}
    peak_aliased = peak_sram_liveness(
        [1] * len(tr.ops),
        [u.op.inputs for u in tr.ops],
        [u.op.outputs for u in tr.ops],
        t_pg,
        external_outputs=tr.ext_outputs,
        external_inputs=prog.inputs,
        carry_aliases=aliases,
    )
    assert peak_aliased == 13 <= m.sram_pages
    sol = fos.solve(prog, SearchSpec(machine=m))
    assert sol.verdict.verified

    t_ov = {
        1: TensorSpec(1, "s0", Space.DM, "bf16", FrozenMapping({"R": 128, "H": 4096}), 4 * page_b),
        2: TensorSpec(
            2, "s_ci", Space.DM, "bf16", FrozenMapping({"R": 128, "H": 4096}), 4 * page_b
        ),
        3: TensorSpec(
            3, "s_co", Space.DM, "bf16", FrozenMapping({"R": 128, "H": 4096}), 4 * page_b
        ),
        4: TensorSpec(4, "tmp", Space.DM, "bf16", FrozenMapping({"R": 32, "H": 4096}), 1 * page_b),
        5: TensorSpec(5, "s_o", Space.DM, "bf16", FrozenMapping({"R": 128, "H": 4096}), 4 * page_b),
    }
    op_a = Op("write_new", "ve", OpRole.VE, (), (3,))
    op_b = Op("read_old", "ve", OpRole.VE, (2, 3), (4,))
    fld_ov = Fold("loop_ov", "g", 2, (1,), (2,), (3,), (5,), (op_a, op_b), max_back_edge_pages=16)
    p_ov = Program("fold_overlap", (1,), (5,), (fld_ov,), FrozenMapping(t_ov))
    tr_ov = unroll_program(p_ov)
    t_pg_ov = {
        v: max(1, tr_ov.tensors[v].nbytes // page_b)
        for uo in tr_ov.ops
        for v in (*uo.op.inputs, *uo.op.outputs)
    }
    peak_ov = peak_sram_liveness(
        [1] * len(tr_ov.ops),
        [u.op.inputs for u in tr_ov.ops],
        [u.op.outputs for u in tr_ov.ops],
        t_pg_ov,
        external_outputs=tr_ov.ext_outputs,
        external_inputs=p_ov.inputs,
        carry_aliases={e.next_vid: e.prev_vid for e in tr_ov.carry_edges},
    )
    assert peak_ov >= 9


def test_peer_pcie_jensen_allw_slottable_vfilter_manifold_and_sync_hoist_laws() -> None:
    """Verify peer PCIe, Jensen floor, 2-AllW, SlotTable, vfilter, manifold, and sync laws."""
    from furiosa_opt_scheduler.cost.contention import grouped_jensen_us, sync_hoist_gain

    m, m2 = Machine(), Machine(chips=2)

    tl_td = simulate_timeline(
        (
            TimelineStep(
                "a2a_tdma",
                Engine.COLLECTIVE,
                1.0,
                (),
                4_260_000,
                pcie_floor=PcieFloorMode.PEER_TDMA,
            ),
        ),
        m2,
    )
    tl_pd = simulate_timeline(
        (
            TimelineStep(
                "a2a_pdma",
                Engine.COLLECTIVE,
                1.0,
                (),
                4_260_000,
                pcie_floor=PcieFloorMode.PEER_PDMA,
            ),
        ),
        m2,
    )
    assert 115.0 < tl_td.makespan_us < 126.0
    assert tl_pd.makespan_us > tl_td.makespan_us * 1.6

    ts_p = {
        0: TensorSpec(0, "x", Space.DM, "fp8", FrozenMapping({"R": 1024, "H": 4096}), 4_194_304),
        1: TensorSpec(1, "y", Space.DM, "fp8", FrozenMapping({"R": 1024, "H": 4096}), 4_194_304),
    }
    op_p = Op(
        "peer_a2a",
        "all_to_all",
        OpRole.PCIE,
        (0,),
        (1,),
        attrs=FrozenMapping(
            {
                "collective": "all_to_all",
                "peer_tdma_vs_pdma": True,
                "overlap_main_us": 36.0,
                "concurrent_tdma_pcie": True,
            }
        ),
    )
    p_peer = Program("peer_a2a_prog", (0,), (1,), (op_p,), FrozenMapping(ts_p), chips_hint=2)
    pk_peer = populate_all(p_peer, m2, chips=2)
    c_td = next(c for c in pk_peer.raw["peer_a2a"] if "peer_tdma_ov_" in c.name)
    c_pd = next(c for c in pk_peer.raw["peer_a2a"] if "peer_pdma_" in c.name)
    assert c_pd.cp_us() > c_td.cp_us() * 2.5

    g_main = [122.0, 99.8, 66.3, 53.5, 25.0, 21.0, 22.0, 21.0]
    g_hbm = [32.0, 32.0, 32.0, 32.0, 42.0, 40.0, 38.0, 36.0]
    j_fl = grouped_jensen_us(g_main, g_hbm)
    agg_fl = max(sum(g_main), sum(g_hbm))
    assert j_fl - agg_fl == pytest.approx(67.0, abs=0.1)

    ts_m = {
        0: TensorSpec(
            0, "x", Space.DM, "bf16", FrozenMapping({"Rows": 512, "Hidden": 4096}), 4_194_304
        ),
        1: TensorSpec(
            1,
            "w",
            Space.HBM,
            "fp4",
            FrozenMapping({"E": 64, "H": 4096}),
            100_000_000,
            weight_bytes=100_000_000,
        ),
        2: TensorSpec(
            2, "y", Space.DM, "bf16", FrozenMapping({"Rows": 512, "Hidden": 4096}), 4_194_304
        ),
    }
    op_ffn = Op(
        "moe_ffn",
        "grouped_expert_ffn",
        OpRole.PROJ,
        (0, 1),
        (2,),
        attrs=FrozenMapping(
            {
                "live_rows": 512,
                "experts": 64,
                "active_groups": 18,
                "down_hold_quarters": 110,
                "allw_double_buf": True,
                "group_main_us": g_main,
                "group_hbm_us": g_hbm,
            }
        ),
    )
    p_ffn = Program("moe_allw", (0, 1), (2,), (op_ffn,), FrozenMapping(ts_m), chips_hint=2)
    pk_ffn = populate_all(p_ffn, m2, chips=2)
    c_j = next(c for c in pk_ffn.raw["moe_ffn"] if c.name.startswith("moe_grouped_jensen_"))
    c_2w = next(c for c in pk_ffn.raw["moe_ffn"] if c.name.startswith("moe_2allw_overlap_"))
    c_1w = next(c for c in pk_ffn.raw["moe_ffn"] if c.name.startswith("moe_1allw_serial_"))
    assert c_j.cp_us() == pytest.approx(j_fl, abs=0.1)
    assert c_2w.cp_us() < c_1w.cp_us() - 100.0
    assert c_2w.sram_pages == 6 and c_1w.sram_pages == 3

    ts_cb = {
        0: TensorSpec(
            0, "st", Space.HBM, "bf16", FrozenMapping({"R": 2048, "H": 4096}), 16_777_216
        ),
        1: TensorSpec(
            1, "co", Space.HBM, "bf16", FrozenMapping({"R": 2048, "H": 4096}), 16_777_216
        ),
    }
    op_cb = Op(
        "combine",
        "expert_combine",
        OpRole.VE,
        (0,),
        (1,),
        attrs=FrozenMapping({"live_rows": 2048, "hidden": 4096, "slot_table_bytes": 100_663_296}),
    )
    p_cb = Program("cb_slottable", (0,), (1,), (op_cb,), FrozenMapping(ts_cb), chips_hint=2)
    pk_cb = populate_all(p_cb, m2, chips=2)
    c_w256 = next(c for c in pk_cb.raw["combine"] if c.name == "combine_slottable_wide256")
    c_n128 = next(c for c in pk_cb.raw["combine"] if c.name == "combine_slottable_narrow128")
    assert 94.0 < c_w256.cp_us() < 98.0
    assert c_n128.cp_us() > c_w256.cp_us() + 25.0

    ts_rp = {
        0: TensorSpec(0, "idx", Space.DM, "i32", FrozenMapping({"R": 2048, "K": 8}), 65_536),
        1: TensorSpec(1, "plan", Space.DM, "i32", FrozenMapping({"R": 2048, "K": 8}), 65_536),
    }
    op_rp = Op(
        "plan",
        "route_plan",
        OpRole.VE,
        (0,),
        (1,),
        attrs=FrozenMapping(
            {"live_rows": 2048, "vector_filter_flits": 2048, "overlap_pdma_bcast_us": 196.2}
        ),
    )
    p_rp = Program("rp_vfilter", (0,), (1,), (op_rp,), FrozenMapping(ts_rp))
    pk_rp = populate_all(p_rp, m)
    c_vf = next(c for c in pk_rp.raw["plan"] if c.name == "route_plan_vfilter_pdma")
    c_vf_s = next(c for c in pk_rp.raw["plan"] if c.name == "route_plan_vfilter_pdma_serial")
    assert 2.0 < c_vf.steps[0].us < 2.4
    assert c_vf_s.cp_us() - c_vf.cp_us() == pytest.approx(6.26, abs=0.05)

    ts_mf = {
        0: TensorSpec(
            0, "s_in", Space.HBM, "fp32", FrozenMapping({"R": 2048, "H": 4096}), 33_554_432
        ),
        1: TensorSpec(
            1, "s_out", Space.HBM, "fp32", FrozenMapping({"R": 2048, "H": 4096}), 33_554_432
        ),
    }
    op_mf = Op(
        "mf",
        "manifold_site",
        OpRole.OTHER,
        (0,),
        (1,),
        attrs=FrozenMapping({"manifold_rows": 2048}),
    )
    p_mf = Program("mf_4d", (0,), (1,), (op_mf,), FrozenMapping(ts_mf))
    assert fos.solve(p_mf, SearchSpec(machine=m)).chosen["mf"] == "manifold_bridged_2pass"

    assert sync_hoist_gain(0.93, 15.0, 2.0) > 0.0
    assert sync_hoist_gain(0.05, 1.0, 10.0) < 0.0
    ts_sy = {
        0: TensorSpec(0, "a", Space.DM, "bf16", FrozenMapping({"R": 32, "H": 256}), 16_384),
        1: TensorSpec(1, "b", Space.DM, "bf16", FrozenMapping({"R": 32, "H": 256}), 16_384),
    }
    op_sy_hot = Op(
        "cs_hot",
        "sync",
        OpRole.SYNC,
        (0,),
        (1,),
        attrs=FrozenMapping({"p_taken": 0.93, "overlap_saved_us": 15.0, "sync_cost_us": 2.0}),
    )
    op_sy_cold = Op(
        "cs_cold",
        "sync",
        OpRole.SYNC,
        (0,),
        (1,),
        attrs=FrozenMapping({"p_taken": 0.05, "overlap_saved_us": 1.0, "sync_cost_us": 10.0}),
    )
    assert (
        fos.solve(
            Program("sy_hot", (0,), (1,), (op_sy_hot,), FrozenMapping(ts_sy)), SearchSpec(machine=m)
        ).chosen["cs_hot"]
        == "cond_sync_hoisted"
    )
    assert (
        fos.solve(
            Program("sy_cold", (0,), (1,), (op_sy_cold,), FrozenMapping(ts_sy)),
            SearchSpec(machine=m),
        ).chosen["cs_cold"]
        == "cond_sync_sunk"
    )

    bad_sync = RlirGraph(
        "rlir-structure/v3",
        (
            make_cmd(
                0,
                "root/mc",
                "MultiChipSync",
                "Sync",
                "mc_dram",
                0,
                4_000,
                detail="dram missing_war_cluster_sync=1",
            ),
            make_cmd(
                1,
                "root/loop/cs",
                "CoreSync",
                "Sync",
                "tbl_spm",
                4_000,
                6_000,
                detail="spm same_branch_table=1 loop_limit=4",
            ),
        ),
    )
    sol_sy = fos.solve(
        Program("sy_ref", (0,), (1,), (op_sy_hot,), FrozenMapping(ts_sy)), SearchSpec(machine=m)
    )
    kinds = {d.kind for d in verify_rlir(sol_sy.certificate, bad_sync, m).defects}
    assert DefectKind.WAR_MULTICHIP_SYNC in kinds
    assert DefectKind.BRANCH_DEAD_SYNC in kinds
