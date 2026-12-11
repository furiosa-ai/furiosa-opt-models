"""TDD RED->GREEN tests for broadcast/RMW, contention, DP-pair, zero-repack MoE, and RLIR guards."""

from __future__ import annotations

import pytest

from furiosa_opt_scheduler import Machine, ratchet
from furiosa_opt_scheduler.ir.rlir import audit_rlir, load_rlir, resolve_trip_weights
from furiosa_opt_scheduler.machine import broadcast_rmw_laws as brl
from tests.calibration import moe_repack_laws as mrl


def test_hbm_broadcast_sram_write_and_1_to_n_stos_red_to_green() -> None:
    """Broadcast scales with destination DM bytes/cluster, stride, gather unroll, and 1->N StoS."""
    m = Machine(chips=2)
    iv = m.interval_pair()

    # RED: pricing HBM->DM broadcast by unique HBM source bytes flips 1->256 StoS & gather-bcast.
    red = ratchet.Pair(
        "naive_unique_hbm_ignores_sram_write_bw_flip",
        ratchet.Arm("hbm_bcast_32mib", 61.69, 102.94),
        ratchet.Arm("gather_bcast_unrolled", 102.94, 61.69),
        noise=1.0,
    )
    assert red.status() == ratchet.RankStatus.FLIPPED

    # GREEN: exact destination-DM-scaled BW across wide burst, 128-B stride, gather, and 1->256.
    b32 = brl.hbm_broadcast_sram_write_us(
        m, 33_554_432, mode="hbm_broadcast", unique_hbm_bytes=1_048_576, inner_row_bytes=16_384
    )
    g32 = brl.hbm_broadcast_sram_write_us(
        m, 33_554_432, mode="gather_broadcast", unique_hbm_bytes=1_048_576
    )
    s512 = brl.hbm_broadcast_sram_write_us(
        m, 8_388_608, mode="hbm_broadcast", unique_hbm_bytes=4_194_304, inner_row_bytes=512
    )
    s128 = brl.hbm_broadcast_sram_write_us(
        m, 8_388_608, mode="hbm_broadcast", unique_hbm_bytes=4_194_304, inner_row_bytes=128
    )
    hi_fan = brl.hbm_broadcast_sram_write_us(
        m, 10_485_760, mode="hbm_broadcast", unique_hbm_bytes=81_920, fanout_slices=256
    )
    stos = brl.hbm_broadcast_sram_write_us(
        m, 10_485_760, mode="stos_1_to_n", unique_hbm_bytes=81_920, fanout_slices=256
    )
    skv = brl.hbm_broadcast_sram_write_us(
        m, 8_388_608, mode="hbm_broadcast", unique_hbm_bytes=262_144, fanout_slices=32
    )
    assert b32.broadcast_us == pytest.approx(61.69, abs=0.2)
    assert g32.broadcast_us == pytest.approx(102.94, abs=0.2)
    assert s512.broadcast_us == pytest.approx(13.80, abs=0.2)
    assert s128.broadcast_us == pytest.approx(26.71, abs=0.2)
    assert hi_fan.broadcast_us == pytest.approx(53.99, abs=0.2)
    assert stos.broadcast_us == pytest.approx(98.95, abs=0.2)
    assert skv.broadcast_us == pytest.approx(23.61, abs=0.2)
    assert hi_fan.reject_weight_in_trf and not skv.reject_weight_in_trf
    assert b32.broadcast_us < g32.broadcast_us
    assert s512.broadcast_us < s128.broadcast_us
    assert hi_fan.broadcast_us < stos.broadcast_us
    assert (
        brl.hbm_broadcast_sram_write_us(iv.lo, 33_554_432).broadcast_us
        < b32.broadcast_us
        < brl.hbm_broadcast_sram_write_us(iv.hi, 33_554_432).broadcast_us
    )


def test_unaligned_hbm_store_rmw_residual_and_padding_safety_red_to_green() -> None:
    """Sub-256B stores trigger RMW thrashing (8.4x); FP8 lookup hides dequant; padding safety."""
    m = Machine(chips=4)
    iv = m.interval_pair()

    # RED: ignoring 256-B HBM write alignment flips 1,280-B burst vs 320-B RMW thrashing.
    red = ratchet.Pair(
        "naive_ignores_256b_rmw_alignment_flip",
        ratchet.Arm("burst_1280b", 31.6, 94.1),
        ratchet.Arm("rmw_320b", 94.1, 31.6),
        noise=1.0,
    )
    assert red.status() == ratchet.RankStatus.FLIPPED

    # GREEN: 320-B (72.85 us) and 160-B (36.38 us) RMW vs 1,280-B (8.72 us) and 256-B (0.62 us).
    rmw320 = brl.unaligned_hbm_store_rmw_us(m, 2_621_440, 320, residual_mode="gated_b128")
    rmw160 = brl.unaligned_hbm_store_rmw_us(m, 655_360, 160)
    burst1280 = brl.unaligned_hbm_store_rmw_us(m, 2_621_440, 1_280, residual_mode="gated_b128")
    burst256 = brl.unaligned_hbm_store_rmw_us(m, 262_144, 256)
    assert not rmw320.aligned_256b and not rmw160.aligned_256b
    assert burst1280.aligned_256b and burst256.aligned_256b
    assert rmw320.store_us == pytest.approx(72.85, abs=0.2)
    assert rmw160.store_us == pytest.approx(36.38, abs=0.2)
    assert burst1280.store_us == pytest.approx(8.72, abs=0.2)
    assert burst256.store_us == pytest.approx(0.62, abs=0.05)
    assert rmw320.store_us / burst1280.store_us > 8.0
    assert burst1280.total_us < rmw320.total_us

    # Gated residual + FP8 lookup beats Sinkhorn-20 + BF16 weight DMA.
    gated = brl.unaligned_hbm_store_rmw_us(
        m, 0, 256, residual_mode="gated_b1", use_fp8_weight_lookup=True, weight_bytes=3_276_800
    )
    sinkhorn = brl.unaligned_hbm_store_rmw_us(
        m,
        0,
        256,
        residual_mode="sinkhorn20_b1",
        use_fp8_weight_lookup=False,
        weight_bytes=3_276_800,
    )
    assert gated.weight_dma_us == pytest.approx(5.34, abs=0.1)
    assert sinkhorn.weight_dma_us == pytest.approx(10.0, abs=0.1)
    assert gated.total_us < sinkhorn.total_us

    # Recurrent padding-row poisoning safety flag.
    unsafe = brl.unaligned_hbm_store_rmw_us(
        m,
        0,
        256,
        live_rows=16,
        envelope_rows=128,
        stateful_full_scan=True,
        sibling_neg_inf=True,
        tail_bitwise_zeroed=False,
    )
    safe = brl.unaligned_hbm_store_rmw_us(
        m,
        0,
        256,
        live_rows=16,
        envelope_rows=128,
        stateful_full_scan=True,
        sibling_neg_inf=True,
        tail_bitwise_zeroed=True,
    )
    assert not unsafe.padding_safe and safe.padding_safe
    assert (
        brl.unaligned_hbm_store_rmw_us(iv.lo, 2_621_440, 320).store_us
        < rmw320.store_us
        < brl.unaligned_hbm_store_rmw_us(iv.hi, 2_621_440, 320).store_us
    )


def test_burst_dm_stos_cluster_sync_and_stovrf_gather_contention_red_to_green() -> None:
    """BurstDm StoS-vs-DramToS ClusterSync and Sub StoVrf-vs-Gather serialization laws."""
    m = Machine(chips=2)
    iv = m.interval_pair()

    # RED: ignoring BurstDm ClusterSync stall flips pre-slab vs interleaved output stores.
    red = ratchet.Pair(
        "naive_ignores_burst_dm_cluster_sync_flip",
        ratchet.Arm("store_before_slab", 1900.91, 1932.42),
        ratchet.Arm("store_interleaved_slab", 1932.42, 1900.91),
        noise=8.0,
    )
    assert red.status() == ratchet.RankStatus.FLIPPED

    # GREEN: BurstDm StoS overlapping DramToS slab adds remaining_dram_to_s_us ClusterSync stall.
    clean = brl.burst_stos_and_gather_contention_us(
        m,
        remaining_dram_to_s_us=17.84,
        store_needs_burst=True,
        burst_overlaps_slab=False,
        slab_count=3,
        base_us=1900.91,
    )
    stalled = brl.burst_stos_and_gather_contention_us(
        m,
        remaining_dram_to_s_us=17.84,
        store_needs_burst=True,
        burst_overlaps_slab=True,
        slab_count=3,
        base_us=1900.91,
    )
    assert clean.cluster_sync_us == pytest.approx(2.0, abs=0.05)
    assert stalled.cluster_sync_us == pytest.approx(19.84, abs=0.1)
    assert clean.total_us < stalled.total_us

    # StoVrf vs DmaCommandGather contention stretches StoVrf and serializes window latency.
    n8_ser = brl.burst_stos_and_gather_contention_us(
        m,
        gather_dma_us=22.0,
        uncontended_stovrf_us=5.27,
        weighted_sum_us=9.1,
        fold_us=12.0,
        stovrf_overlaps_gather=True,
    )
    n8_opt = brl.burst_stos_and_gather_contention_us(
        m,
        gather_dma_us=22.0,
        uncontended_stovrf_us=5.27,
        weighted_sum_us=9.1,
        fold_us=12.0,
        stovrf_overlaps_gather=False,
    )
    n16_ser = brl.burst_stos_and_gather_contention_us(
        m,
        gather_dma_us=66.8,
        uncontended_stovrf_us=9.98,
        weighted_sum_us=78.2,
        fold_us=35.0,
        stovrf_overlaps_gather=True,
    )
    assert n8_ser.stovrf_total_us == pytest.approx(14.73, abs=0.3)
    assert n8_ser.per_window_us == pytest.approx(43.1, abs=0.1)
    assert n8_opt.per_window_us < n8_ser.per_window_us
    assert n16_ser.stovrf_total_us == pytest.approx(38.7, abs=0.8)
    assert n16_ser.per_window_us == pytest.approx(180.0, abs=0.2)
    assert (
        brl.burst_stos_and_gather_contention_us(
            iv.lo,
            gather_dma_us=22.0,
            weighted_sum_us=9.1,
            fold_us=12.0,
            stovrf_overlaps_gather=True,
        ).per_window_us
        < n8_ser.per_window_us
        < brl.burst_stos_and_gather_contention_us(
            iv.hi,
            gather_dma_us=22.0,
            weighted_sum_us=9.1,
            fold_us=12.0,
            stovrf_overlaps_gather=True,
        ).per_window_us
    )


def test_dp_pair_weight_halving_memset_overlap_and_hybrid_layer_ranking_red_to_green() -> None:
    """DP-pair halves small-batch weight DMA; memset overlaps sub; recurrence < sparse_attn."""
    m = Machine(chips=2)
    iv = m.interval_pair()

    # RED: prior wave flipped sparse_block_attn < linear_recurrence (167 < 182 vs 1,643 < 3,057).
    red = ratchet.Pair(
        "prior_wave_hybrid_layer_flip",
        ratchet.Arm("linear_recurrence_r256", 1643.49, 182.40),
        ratchet.Arm("sparse_block_attn_r256", 3056.93, 167.15),
        noise=20.0,
    )
    assert red.status() == ratchet.RankStatus.FLIPPED

    # GREEN: recurrence < sparse_block_attn at both R=256 (1.86x) and R=512 (2.09x).
    rec256 = brl.dp_pair_and_hybrid_layer_us(m, layer_kind="linear_recurrence", rows=256)
    spa256 = brl.dp_pair_and_hybrid_layer_us(m, layer_kind="sparse_block_attn", rows=256)
    rec512 = brl.dp_pair_and_hybrid_layer_us(m, layer_kind="linear_recurrence", rows=512)
    spa512 = brl.dp_pair_and_hybrid_layer_us(m, layer_kind="sparse_block_attn", rows=512)
    assert rec256.layer_us == pytest.approx(1643.5, abs=0.5)
    assert spa256.layer_us == pytest.approx(3056.9, abs=0.5)
    assert rec512.layer_us == pytest.approx(2436.8, abs=0.5)
    assert spa512.layer_us == pytest.approx(5081.4, abs=0.5)
    assert rec256.layer_us < spa256.layer_us and rec512.layer_us < spa512.layer_us

    # 2-cluster DP-pair weight halving (382.8 -> 191.4 MB/L, 2.21x speedup on small-batch decode).
    dp = brl.dp_pair_and_hybrid_layer_us(
        m,
        live_rows=8,
        passes=4,
        clusters=2,
        weight_bytes_per_layer=382_800_000,
        sharding="dp_pair",
        layers=64,
        base_us=9_354.63,
    )
    rt = brl.dp_pair_and_hybrid_layer_us(
        m,
        live_rows=8,
        passes=4,
        clusters=2,
        weight_bytes_per_layer=382_800_000,
        sharding="row_tile",
        layers=64,
        extra_envelope_chunks=7,
        base_us=9_354.63,
    )
    assert dp.dp_pair_eligible and dp.effective_weight_bytes == 191_400_000
    assert rt.effective_weight_bytes == 382_800_000
    assert dp.total_us == pytest.approx(23_082.63, abs=20.0)
    assert rt.total_us == pytest.approx(50_991.0, abs=100.0)
    assert dp.total_us < rt.total_us

    # Sub-vs-DMA ParallelMemSet overlap exposes 26 us across 4 waves (not 134 us raw).
    with_ms = brl.dp_pair_and_hybrid_layer_us(m, memset_removed=False, memset_waves=4)
    no_ms = brl.dp_pair_and_hybrid_layer_us(m, memset_removed=True, memset_waves=4)
    assert with_ms.exposed_memset_us == pytest.approx(26.0, abs=0.5)
    assert no_ms.exposed_memset_us == 0.0
    assert (
        brl.dp_pair_and_hybrid_layer_us(iv.lo, layer_kind="linear_recurrence", rows=256).layer_us
        < rec256.layer_us
        < brl.dp_pair_and_hybrid_layer_us(iv.hi, layer_kind="linear_recurrence", rows=256).layer_us
    )


def test_zero_repack_moe_f_split_interleave_sync_and_constraints_red_to_green() -> None:
    """Zero-repack group8 beats F-split; models widen/interleave/sync/drain & safety flags."""
    m = Machine(chips=4)
    iv = m.interval_pair()

    # RED: ignoring F-split x-dup and broadcast widening flips zero-repack group8 vs group4.
    red = ratchet.Pair(
        "naive_ignores_f_split_repack_penalty_flip",
        ratchet.Arm("group8_full", 100_000.0, 119_494.0),
        ratchet.Arm("group4_f_split", 119_494.0, 100_000.0),
        noise=50.0,
    )
    assert red.status() == ratchet.RankStatus.FLIPPED

    # GREEN: full F-split (+19.49 ms) & hybrid tail (+8.94 ms) strictly slower than group8.
    g8 = mrl.zero_repack_moe_and_sync_us(m, routed_layers=40, decode_rows=1792, base_us=100_000.0)
    g4_full = mrl.zero_repack_moe_and_sync_us(
        m,
        routed_layers=40,
        decode_rows=1792,
        group_mode="group4_f_split_full",
        base_us=100_000.0,
    )
    g4_hyb = mrl.zero_repack_moe_and_sync_us(
        m,
        routed_layers=40,
        decode_rows=1792,
        group_mode="group8_bulk_group4_tail",
        code_bytes=2_460_208,
        base_us=100_000.0,
    )
    assert g4_full.f_split_penalty_us == pytest.approx(19_501.0, abs=30.0)
    assert g4_hyb.f_split_penalty_us == pytest.approx(8_939.0, abs=30.0)
    assert g8.total_us < g4_hyb.total_us < g4_full.total_us
    assert g8.code_budget_fits and not g4_hyb.code_budget_fits

    # Widen hoist + interleave_gu, split MultiChipSync, if-guarded peer tail, and safety gates.
    hoist = mrl.zero_repack_moe_and_sync_us(
        m, routed_layers=40, k256_waves=2, hoist_widen_past_k256=True, interleave_gu=False
    )
    sync_x = mrl.zero_repack_moe_and_sync_us(m, routed_layers=40, split_wa_broadcast=True)
    drain = mrl.zero_repack_moe_and_sync_us(
        m, routed_layers=40, k256_waves=2, if_guarded_peer_tail=True, hoist_peer_index=True
    )
    bad_color = mrl.zero_repack_moe_and_sync_us(m, local_down_no_params=True)
    bad_ulp = mrl.zero_repack_moe_and_sync_us(m, crosses_768_row_boundary=True)
    assert hoist.widen_and_interleave_us == pytest.approx(1_141.0, abs=5.0)
    assert sync_x.extra_sync_us == pytest.approx(128.0, abs=2.0)
    assert drain.if_drain_us == pytest.approx(200.0, abs=2.0)
    assert g8.coloring_safe and not bad_color.coloring_safe
    assert g8.ulp_row_order_safe and not bad_ulp.ulp_row_order_safe
    assert (
        mrl.zero_repack_moe_and_sync_us(
            iv.lo, routed_layers=40, decode_rows=1792, group_mode="group4_f_split_full"
        ).f_split_penalty_us
        < g4_full.f_split_penalty_us
        < mrl.zero_repack_moe_and_sync_us(
            iv.hi, routed_layers=40, decode_rows=1792, group_mode="group4_f_split_full"
        ).f_split_penalty_us
    )


def test_moe_supergroup_min_waves_zero_cliff_and_pcie_prologue_laws_red_to_green() -> None:
    """Non-monotone min_waves==0 SuperGroup cliff plus PCIe mirage and early-shared overflow."""
    m = Machine(chips=4)
    iv = m.interval_pair()

    # RED: monotone envelope assumption flips B128 (167.42 ms) vs R256 SuperGroup (72.88 ms).
    red = ratchet.Pair(
        "naive_monotone_flips_supergroup_cliff",
        ratchet.Arm("r256_supergroup", 72_882.35, 72_882.35),
        ratchet.Arm("b128_min_waves0", 167_418.56, 66_000.0),
        noise=100.0,
    )
    assert red.status() == ratchet.RankStatus.FLIPPED

    # GREEN: B1 < R256 < B16 < B64 < B128 non-monotone silicon ordering preserved strictly.
    b1 = mrl.moe_supergroup_cliff_us(m, min_waves=0, max_waves=1, active_experts=8, live_rows=1)
    r256 = mrl.moe_supergroup_cliff_us(
        m, min_waves=1, max_waves=1, active_experts=256, live_rows=256
    )
    b16 = mrl.moe_supergroup_cliff_us(m, min_waves=0, max_waves=1, active_experts=110, live_rows=16)
    b64 = mrl.moe_supergroup_cliff_us(m, min_waves=0, max_waves=1, active_experts=200, live_rows=64)
    b128 = mrl.moe_supergroup_cliff_us(
        m, min_waves=0, max_waves=1, active_experts=248, live_rows=128
    )
    assert r256.uses_supergroup and not b128.uses_supergroup
    assert b1.total_us < r256.total_us < b16.total_us < b64.total_us < b128.total_us
    assert b128.total_us == pytest.approx(166_802.0, abs=1_000.0)

    # Async PCIe overlap mirage (0 credit without PcieDmaWait), early shared overflow, SWA win.
    base_p = mrl.pcie_prologue_and_compressor_wave_us(m, hash_layers=3, base_us=144_106.0)
    decouple = mrl.pcie_prologue_and_compressor_wave_us(
        m, hash_layers=3, decouple_paired_pcie=True, has_pcie_wait=False, base_us=144_106.0
    )
    early_sh = mrl.pcie_prologue_and_compressor_wave_us(
        m, hash_layers=3, early_shared_in_prologue=True, use_ctx_net_delta=True, base_us=144_106.0
    )
    swa_win = mrl.pcie_prologue_and_compressor_wave_us(
        m, hash_layers=3, skip_swa_wave1_and_prewiden=True, base_us=145_565.0
    )
    assert decouple.pcie_decouple_credit_us == 0.0
    assert base_p.total_us < decouple.total_us and base_p.total_us < early_sh.total_us
    assert swa_win.total_us == pytest.approx(145_044.0, abs=1.0)
    assert (
        mrl.moe_supergroup_cliff_us(
            iv.lo, min_waves=0, max_waves=1, active_experts=248, live_rows=128
        ).total_us
        < b128.total_us
        < mrl.moe_supergroup_cliff_us(
            iv.hi, min_waves=0, max_waves=1, active_experts=248, live_rows=128
        ).total_us
    )


def test_rlir_runtime_guarded_loop_prevents_dead_arm_capacity_explosion() -> None:
    """Runtime-index-guarded loop inside exclusive branch defaults to 1.0 trip, not static 63."""

    def imp_eq_flag(out_t: int, in_t: int, then_v: int, else_v: int) -> str:
        return (
            f'Instruction(Operator {{ name: "", option: CoreImpCmd {{ inputs: [T{in_t}], '
            f"outputs: [T{out_t}], stmt: Imperative {{ consts_map: [], body: ["
            'Declare { ty: Scalar(I(B32)), name: "__scalar_tmp0", '
            'init: Some(ArrayAccess { array: "__scalar_v0", indices: [] }) }, '
            'Declare { ty: Scalar(Bool), name: "__scalar_tmp1", '
            'init: Some(Binary { op: Eq, lhs: Var("__scalar_tmp0"), '
            "rhs: Const(Int(B32, 0)) }) }, "
            'Declare { ty: Scalar(I(B32)), name: "__scalar_tmp2", init: None }, '
            'If { cond: Unary { op: Copy, operand: Var("__scalar_tmp1") }, '
            'then_body: [Assign { target: Var("__scalar_tmp2"), '
            f"value: Unary {{ op: Copy, operand: Const(Int(B32, {then_v})) }} }}], "
            'else_body: [Assign { target: Var("__scalar_tmp2"), '
            f"value: Unary {{ op: Copy, operand: Const(Int(B32, {else_v})) }} }}] "
            "} ] } } })"
        )

    def imp_lt(out_t: int, idx_t: int, lim_t: int) -> str:
        return (
            'Instruction(Operator { name: "", option: CoreImpCmd { '
            f"inputs: [T{idx_t}, T{lim_t}], "
            f"outputs: [T{out_t}], stmt: Imperative {{ body: ["
            'Declare { ty: Scalar(Bool), name: "__scalar_tmp2", '
            'init: Some(Binary { op: Lt, lhs: Var("__scalar_tmp0"), '
            'rhs: Var("__scalar_tmp1") }) }] } } })'
        )

    raw = {
        "schema": "rlir-structure/v3",
        "commands": [
            {
                "path": "root/10",
                "kind": "loop",
                "context": "control",
                "trips": {"limit": 2, "dynamic": None},
                "detail": "LoopInterface { loop_index: T50, limit: 2, dynamic_limit: None }",
            },
            {
                "path": "root/10/0",
                "kind": "DmaCommand",
                "context": "dma",
                "begin": 0,
                "end": 100_000,
            },
            {
                "path": "root/20",
                "kind": "CoreImpCmd",
                "context": "core",
                "outputs": [101],
                "detail": imp_eq_flag(101, 10, 1, 0),
            },
            {
                "path": "root/21",
                "kind": "loop",
                "context": "control",
                "trips": {"limit": 1, "dynamic": None},
                "detail": "LoopInterface { loop_index: T200, limit: 1, dynamic_limit: None }",
            },
            {
                "path": "root/21/1",
                "kind": "CoreImpCmd",
                "context": "core",
                "outputs": [201],
                "detail": imp_lt(201, 200, 101),
            },
            {"path": "root/21/2", "kind": "branch", "context": "control", "detail": "guard=T201"},
            {
                "path": "root/21/2/then/0",
                "kind": "DmaCommand",
                "context": "dma",
                "begin": 0,
                "end": 80_000,
            },
            {
                "path": "root/22",
                "kind": "CoreImpCmd",
                "context": "core",
                "outputs": [102],
                "detail": imp_eq_flag(102, 10, 0, 1),
            },
            {
                "path": "root/23",
                "kind": "loop",
                "context": "control",
                "trips": {"limit": 1, "dynamic": None},
                "detail": "LoopInterface { loop_index: T300, limit: 1, dynamic_limit: None }",
            },
            {
                "path": "root/23/1",
                "kind": "CoreImpCmd",
                "context": "core",
                "outputs": [301],
                "detail": imp_lt(301, 300, 102),
            },
            {"path": "root/23/2", "kind": "branch", "context": "control", "detail": "guard=T301"},
            {
                "path": "root/23/2/then/5",
                "kind": "loop",
                "context": "control",
                "trips": {"limit": 63, "dynamic": None},
                "detail": "LoopInterface { loop_index: T400, limit: 63, dynamic_limit: None }",
            },
            {
                "path": "root/23/2/then/5/1",
                "kind": "CoreImpCmd",
                "context": "core",
                "outputs": [401],
                "detail": imp_lt(401, 400, 999),
            },
            {
                "path": "root/23/2/then/5/2",
                "kind": "branch",
                "context": "control",
                "detail": "guard=T401",
            },
            {
                "path": "root/23/2/then/5/2/then/0",
                "kind": "DmaCommand",
                "context": "dma",
                "begin": 0,
                "end": 120_000,
            },
        ],
    }
    g = load_rlir(raw)
    m = Machine(chips=2)

    # Static unguarded loop keeps 2.0 trips; runtime-index-guarded loop defaults to 1.0 (not 63.0).
    res = resolve_trip_weights(g)
    assert res.weights["root/10/0"] == pytest.approx(2.0)
    assert res.weights["root/23/2/then/5/2/then/0"] == pytest.approx(1.0)

    # Default audit folds exclusive arms with max (200 + max(80, 120) = 320 us, NOT 7,760 us!).
    aud_default = audit_rlir(g, m)
    assert aud_default.engine_us["DMA"] == pytest.approx(320.0)
    assert aud_default.schedule_us < 400.0

    # Explicit scenario trip_counts=0.0 keeps exclusive folding (200 + max(80, 0) = 280 us).
    aud_zero = audit_rlir(g, m, trip_counts={"root/23/2/then/5": 0.0})
    assert aud_zero.engine_us["DMA"] == pytest.approx(280.0)

    # Explicit scenario trip_counts=63.0 honors full decode capacity (200 + 63 * 120 = 7,760 us).
    aud_full = audit_rlir(g, m, trip_counts={"root/23/2/then/5": 63.0})
    assert aud_full.engine_us["DMA"] == pytest.approx(7_760.0)
