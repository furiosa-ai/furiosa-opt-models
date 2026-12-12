"""TDD RED->GREEN tests for batched TU, inner-pad bursts, profile gates, and shard-reduce laws."""

from __future__ import annotations

import pytest

from furiosa_opt_scheduler import (
    Machine,
    Program,
    SearchSpec,
    prove_interval_bounds,
    ratchet,
    solve,
)
from furiosa_opt_scheduler.ir.program import (
    ContractionShape,
    FrozenMapping,
    Op,
    OpRole,
    Space,
    TensorSpec,
)
from furiosa_opt_scheduler.machine import batch_tu_laws as btl, sparse_block_laws as sbl


def test_batched_tu_contraction_and_r512_ranking_flip_red_to_green() -> None:
    """Batched TU removes sub-us LUT/VRU backpressure and captures R=256 vs R=512 ranking flip."""
    m = Machine(chips=2)
    iv = m.interval_pair()

    # RED: ignoring back-to-back LUT+VRU backpressure or switch overhead flips both regimes.
    red_unif_r256 = ratchet.Pair(
        "naive_unbatched_beats_shared_batch_r256",
        ratchet.Arm("uniform_shared_batch_r256", 1226.69, 1300.0),
        ratchet.Arm("balanced_unbatched_r256", 1535.20, 1200.0),
        noise=10.0,
    )
    red_bal_r512 = ratchet.Pair(
        "naive_uniform_beats_balanced_r512_flip",
        ratchet.Arm("balanced_group_batch_r512", 1780.75, 1980.0),
        ratchet.Arm("uniform_8_switches_r512", 1924.81, 1640.0),
        noise=10.0,
    )
    assert red_unif_r256.status() == ratchet.RankStatus.FLIPPED
    assert red_bal_r512.status() == ratchet.RankStatus.FLIPPED

    # GREEN: 8x8 sequential (11.21 us) & pingpong (12.17 us) vs 1-shot shared (2.23) & group (2.53).
    seq_down = btl.batched_tu_contraction_us(m, "sequential_8x", op_kind="down_w8a16", calls=8)
    pp_down = btl.batched_tu_contraction_us(m, "pingpong_8x", op_kind="down_w8a16", calls=8)
    sh_down = btl.batched_tu_contraction_us(m, "batched_shared", op_kind="down_w8a16", calls=1)
    gp_down = btl.batched_tu_contraction_us(
        m, "batched_group", op_kind="down_w8a16", calls=1, groups=8, wave=8, k_slice_bytes=32
    )
    sh_gu = btl.batched_tu_contraction_us(m, "batched_shared", op_kind="gate_up_w8a8", calls=1)
    gp_gu = btl.batched_tu_contraction_us(m, "batched_group", op_kind="gate_up_w8a8", calls=1)
    epi_8 = btl.batched_tu_contraction_us(
        m, "batched_shared", epilogue_slices=8, quantize_overlapped=False, vrf_per_slice_bytes=8192
    )
    epi_64 = btl.batched_tu_contraction_us(
        m, "batched_shared", epilogue_slices=64, quantize_overlapped=True, vrf_per_slice_bytes=4096
    )

    assert seq_down.contraction_us == pytest.approx(11.21, abs=0.02)
    assert pp_down.contraction_us == pytest.approx(12.17, abs=0.02)
    assert sh_down.contraction_us == pytest.approx(2.228, abs=0.01)
    assert gp_down.contraction_us == pytest.approx(2.53, abs=0.01)
    assert sh_gu.contraction_us == pytest.approx(2.019, abs=0.01)
    assert gp_gu.contraction_us == pytest.approx(2.00, abs=0.01)
    assert gp_down.trf_fits_batch and epi_64.vrf_feasible and not epi_8.vrf_feasible
    assert epi_8.epilogue_us == pytest.approx(5.37, abs=0.02)
    assert epi_64.epilogue_us == pytest.approx(0.96, abs=0.02)
    assert epi_8.quant_exposed_us == pytest.approx(3.11, abs=0.02)
    assert epi_64.quant_exposed_us == 0.0

    # R=512 flip: balanced 1-shot group batching strictly beats uniform with 8 expert switches.
    bal_512 = btl.batched_tu_contraction_us(
        m, "batched_group", groups=32, per_group_us=28.30, rows=512, base_prefix_us=875.15
    )
    unif_512 = btl.batched_tu_contraction_us(
        m,
        "batched_shared",
        groups=32,
        per_group_us=26.35,
        rows=512,
        expert_switches=8,
        include_gather_scatter=True,
        base_prefix_us=875.15,
    )
    assert bal_512.total_us == pytest.approx(1780.75, abs=0.5)
    assert unif_512.total_us == pytest.approx(1925.55, abs=1.0)
    assert bal_512.total_us < unif_512.total_us
    assert (
        ratchet.Pair(
            "r512_balanced_beats_uniform",
            ratchet.Arm("balanced_r512", 1780.75, bal_512.total_us),
            ratchet.Arm("uniform_r512", 1924.81, unif_512.total_us),
            noise=10.0,
        ).status()
        == ratchet.RankStatus.OK
    )
    assert (
        btl.batched_tu_contraction_us(iv.lo, "sequential_8x").contraction_us
        < seq_down.contraction_us
        < btl.batched_tu_contraction_us(iv.hi, "sequential_8x").contraction_us
    )


def test_inner_pad_burst_fanin_and_source_order_barriers_red_to_green() -> None:
    """Inner 1#2 padding, 256->1 fan-in, DM transpose, dead reload, and source-order stalls."""
    m = Machine(chips=2)
    iv = m.interval_pair()

    # RED: naive full-slice burst pricing ranks 1#2 padding equal to dense contiguous bursts.
    red_pad = ratchet.Pair(
        "naive_inner_pad_equal_dense",
        ratchet.Arm("dense_2_128sl", 4.0, 4.0),
        ratchet.Arm("inner_pad_1of2_128sl", 80.8, 4.0),
        noise=1.0,
    )
    assert red_pad.status() == ratchet.RankStatus.FLIPPED

    # GREEN: 20-55x inner-pad cliff, 256->1 fan-in regression, K-blocked producer win, dead reload.
    pad_128 = btl.inner_pad_burst_cliff_us(m, "inner_pad_1of2", slices=128, tensors=2)
    dns_128 = btl.inner_pad_burst_cliff_us(m, "dense", slices=128, tensors=2)
    pad_1sl = btl.inner_pad_burst_cliff_us(m, "inner_pad_1of2", slices=1, bytes_per_slice=2048)
    dns_1sl = btl.inner_pad_burst_cliff_us(m, "dense", slices=1, bytes_per_slice=2048)
    fanin = btl.inner_pad_burst_cliff_us(m, "fanin_256_to_1", tensors=2)
    direct = btl.inner_pad_burst_cliff_us(m, "direct_256_64b_hbm", tensors=2)
    g64 = btl.inner_pad_burst_cliff_us(m, "indexed_gather_64b")
    g512 = btl.inner_pad_burst_cliff_us(m, "indexed_gather_512b")
    dm_xp = btl.inner_pad_burst_cliff_us(m, "dm_128_to_256_transpose", base_layer_us=177.40)
    kb_q = btl.inner_pad_burst_cliff_us(m, "kblocked_quant_producer", base_layer_us=177.40)
    db_ok = btl.inner_pad_burst_cliff_us(m, "double_buf_exact")
    db_cl = btl.inner_pad_burst_cliff_us(m, "double_buf_clamped_reload")

    assert pad_128.avoid_staging and pad_128.effective_run_bytes == 4
    assert pad_128.transfer_us == pytest.approx(80.75, abs=0.5)
    assert dns_128.transfer_us == pytest.approx(4.0, abs=0.05)
    assert pad_1sl.transfer_us == pytest.approx(27.92, abs=0.05)
    assert dns_1sl.transfer_us == pytest.approx(0.5, abs=0.02)
    assert fanin.avoid_staging and direct.total_us < fanin.total_us
    assert g512.total_us == pytest.approx(5.08, abs=0.05) and g512.total_us < g64.total_us
    assert kb_q.total_us == pytest.approx(185.90, abs=0.1) and kb_q.total_us < dm_xp.total_us
    assert db_ok.total_us == pytest.approx(40.0, abs=0.1) and db_cl.total_us == pytest.approx(
        63.0, abs=0.1
    )

    # Source-graph Sub-after-DMA stall (+49/+94 us) and loop-interior if DMA drain (+56/+137 us).
    st_256 = btl.source_order_barrier_us(
        m, 256, sub_before_main_after_dma=True, loop_interior_if_drain=True
    )
    st_512 = btl.source_order_barrier_us(
        m, 512, sub_before_main_after_dma=True, loop_interior_if_drain=True
    )
    assert st_256.sub_after_dma_stall_us == pytest.approx(49.0, abs=0.1)
    assert st_256.loop_if_drain_us == pytest.approx(56.0, abs=0.1)
    assert st_512.sub_after_dma_stall_us == pytest.approx(94.0, abs=0.1)
    assert st_512.loop_if_drain_us == pytest.approx(137.0, abs=0.1)
    assert (
        btl.source_order_barrier_us(iv.lo, 512, sub_before_main_after_dma=True).total_stall_us
        < st_512.sub_after_dma_stall_us
        < btl.source_order_barrier_us(iv.hi, 512, sub_before_main_after_dma=True).total_stall_us
    )


def test_profile_feature_gate_transfer_and_macro_codesize_red_to_green() -> None:
    """Feature-gated savings never transfer to disabled profiles; macro closures inflate code."""
    m = Machine(chips=4)

    # RED: transferring gated savings across profiles flips disabled profile ahead of enabled.
    red_gate = ratchet.Pair(
        "naive_cross_profile_gate_transfer_flip",
        ratchet.Arm("gated_profile_on", 90_030.0, 90_030.0),
        ratchet.Arm("gated_profile_off", 90_469.0, 89_769.0),
        noise=50.0,
    )
    assert red_gate.status() == ratchet.RankStatus.FLIPPED

    # GREEN: gated savings apply only when cfg_gate_enabled=True; hoisting cuts -35,456 B code.
    on = btl.feature_gate_and_macro_codesize_us(
        m,
        90_469.0,
        cfg_gate_enabled=True,
        profile_overhead_us=261.0,
        gated_opt_savings_us=700.0,
        runtime_closure_in_macro=False,
    )
    off = btl.feature_gate_and_macro_codesize_us(
        m,
        90_469.0,
        cfg_gate_enabled=False,
        profile_overhead_us=0.0,
        gated_opt_savings_us=700.0,
        runtime_closure_in_macro=True,
    )
    assert on.effective_step_us == pytest.approx(90_030.0, abs=0.5)
    assert off.effective_step_us == pytest.approx(90_469.0, abs=0.5)
    assert on.effective_step_us < off.effective_step_us
    assert not on.exceeds_code_gate and on.code_bytes == 2_439_648
    assert off.exceeds_code_gate and off.code_bytes == 2_475_104
    assert off.delta_code_bytes == 35_456


def test_block_paged_gather_occupancy_vau_tu_and_small_trf_attend_red_to_green() -> None:
    """3-tier block gather, 4-level occupancy ladder, VAU-vs-TU 31x crossover, and 9x small TRF."""
    m = Machine(chips=4)
    iv = m.interval_pair()

    # 3-tier block gather: multi-block 961 GB/s, 256-slice 822 GB/s, 512-slice FIFO cap 666 GB/s.
    multi = sbl.block_paged_gather_bw_us(m, 16_384, 4_096, blocks_per_slice=8, active_slices=512)
    sl256 = sbl.block_paged_gather_bw_us(m, 32_768, 256, blocks_per_slice=1, active_slices=256)
    fifo = sbl.block_paged_gather_bw_us(m, 32_768, 512, blocks_per_slice=1, active_slices=512)
    tok = sbl.block_paged_gather_bw_us(m, 256, 262_144, concurrent_rows=64)
    assert multi.uses_block_pool and not multi.fifo_saturated
    assert multi.gather_us == pytest.approx(69.81, abs=0.1)
    assert sl256.gather_us == pytest.approx(10.21, abs=0.05)
    assert fifo.fifo_saturated and 24.0 <= fifo.gather_us <= 26.5
    assert not tok.uses_block_pool and tok.gather_us > 300_000.0

    # 4-level HBM3 occupancy ladder: 652 / 761 / 963 / 1,213 GB/s.
    o1 = sbl.pe_slice_occupancy_hbm_us(m, 15_728_640, active_clusters=1, active_pes_per_cluster=4)
    o2 = sbl.pe_slice_occupancy_hbm_us(m, 15_728_640, active_clusters=2, active_pes_per_cluster=2)
    o3 = sbl.pe_slice_occupancy_hbm_us(
        m, 15_728_640, active_clusters=2, active_pes_per_cluster=4, active_slices_per_pe=32
    )
    o4 = sbl.pe_slice_occupancy_hbm_us(
        m, 31_457_280, active_clusters=2, active_pes_per_cluster=4, active_slices_per_pe=64
    )
    assert o1.effective_gbps == pytest.approx(652.4, abs=0.5)
    assert o2.effective_gbps == pytest.approx(761.3, abs=0.5)
    assert o3.effective_gbps == pytest.approx(962.6, abs=0.5) and o3.latency_us == pytest.approx(
        16.34, abs=0.05
    )
    assert o4.effective_gbps == pytest.approx(1212.7, abs=0.5) and o4.latency_us == pytest.approx(
        25.94, abs=0.05
    )

    # VAU (32.18) + all-to-all transpose (31.67) vs TU (1.47 us) and staged 1-slice store (0.90).
    tu = sbl.vau_vs_tu_contraction_us(
        m, use_tu_contract=True, sites=2, store_slices=128, staged_1slice_store=True
    )
    vau = sbl.vau_vs_tu_contraction_us(
        m, use_tu_contract=False, sites=2, store_slices=128, staged_1slice_store=False
    )
    assert tu.prefer_tu and tu.tu_contract_us == pytest.approx(1.47, abs=0.02)
    assert vau.vau_us == pytest.approx(32.18, abs=0.05)
    assert vau.dm_transpose_us == pytest.approx(31.67, abs=0.05)
    assert vau.store_us == pytest.approx(12.71, abs=0.05) and tu.store_us == pytest.approx(
        0.90, abs=0.02
    )
    assert tu.total_us < vau.total_us

    # TRF-small-operand attend (9.0x at B1: 290 -> 32.23 us) + packed GQA tile (63.5 us/tile).
    kv8 = sbl.trf_small_operand_attend_us(m, steps=8, small_operand_in_trf=False)
    sm1 = sbl.trf_small_operand_attend_us(m, steps=1, small_operand_in_trf=True, packed_gqa_tiles=2)
    assert kv8.attend_compute_us == pytest.approx(290.0, abs=0.5)
    assert sm1.attend_compute_us == pytest.approx(32.23, abs=0.1)
    assert sm1.packed_gqa_staging_us == pytest.approx(127.0, abs=0.5)
    assert (
        sbl.trf_small_operand_attend_us(iv.lo, 8, small_operand_in_trf=False).attend_compute_us
        < kv8.attend_compute_us
        < sbl.trf_small_operand_attend_us(iv.hi, 8, small_operand_in_trf=False).attend_compute_us
    )


def test_fused_shard_reduce_crossover_and_two_chip_sp2_lower_bound_soundness() -> None:
    """Fused Shard<N> crossover (B1 win / B128 flip), 48L continuity, and 2-chip SP2 LB check."""
    m4 = Machine(chips=4)

    # L12 crossover: wins at passes=1, C<=512; regresses at passes>1 or C>=1024.
    f_b1 = sbl.fused_shard_reduce_crossover_us(
        m4,
        fused_shard_reduce=True,
        passes=1,
        chunk_elems=128,
        calls=2,
        aux_saved_us=2.79,
        base_step_us=503.36,
    )
    s_b1 = sbl.fused_shard_reduce_crossover_us(
        m4, fused_shard_reduce=False, passes=1, chunk_elems=128, calls=2, base_step_us=503.36
    )
    f_b128 = sbl.fused_shard_reduce_crossover_us(
        m4, fused_shard_reduce=True, passes=2, chunk_elems=1024, calls=2, base_step_us=838.93
    )
    s_b128 = sbl.fused_shard_reduce_crossover_us(
        m4, fused_shard_reduce=False, passes=2, chunk_elems=1024, calls=2, base_step_us=838.93
    )
    assert f_b1.prefer_fused_shard and f_b1.total_us == pytest.approx(489.38, abs=0.2)
    assert f_b1.total_us < s_b1.total_us
    assert not f_b128.prefer_fused_shard and f_b128.total_us == pytest.approx(842.86, abs=0.2)
    assert s_b128.total_us < f_b128.total_us

    # L13 cross-layer continuous residual streams save 1.70 / 2.55 / 3.16 ms across 48 layers.
    cont_b64 = sbl.fused_shard_reduce_crossover_us(
        m4,
        fused_shard_reduce=False,
        layers=48,
        continuous_streams=True,
        live_rows=64,
        base_step_us=36_451.68,
    )
    cont_b128 = sbl.fused_shard_reduce_crossover_us(
        m4,
        fused_shard_reduce=False,
        layers=48,
        continuous_streams=True,
        live_rows=128,
        base_step_us=49_870.0,
    )
    assert cont_b64.boundary_saved_us == pytest.approx(2544.6, abs=10.0)
    assert cont_b128.boundary_saved_us == pytest.approx(3158.2, abs=10.0)

    # 2-chip 9-op dense+shared layer lower-bound soundness: SP2/TDMA keeps L_phys <= 185.90 us.
    ts = {
        0: TensorSpec(0, "x", Space.HBM, "bf16", FrozenMapping({"R": 256, "H": 2048}), 1_048_576),
        1: TensorSpec(1, "w1", Space.HBM, "e4m3", FrozenMapping({"H": 2048, "N": 2048}), 4_194_304),
        2: TensorSpec(2, "w2", Space.HBM, "e4m3", FrozenMapping({"H": 2048, "N": 2048}), 4_194_304),
        3: TensorSpec(3, "w3", Space.HBM, "bf16", FrozenMapping({"H": 2048, "I": 512}), 2_097_152),
        4: TensorSpec(4, "w4", Space.HBM, "e4m3", FrozenMapping({"I": 256, "H": 2048}), 524_288),
        10: TensorSpec(10, "n1", Space.DM, "bf16", FrozenMapping({"R": 256, "H": 2048}), 1_048_576),
        11: TensorSpec(11, "p1", Space.DM, "bf16", FrozenMapping({"R": 256, "H": 2048}), 1_048_576),
        12: TensorSpec(12, "p2", Space.DM, "bf16", FrozenMapping({"R": 256, "H": 2048}), 1_048_576),
        13: TensorSpec(13, "c1", Space.DM, "bf16", FrozenMapping({"R": 256, "H": 2048}), 1_048_576),
        14: TensorSpec(14, "n2", Space.DM, "bf16", FrozenMapping({"R": 256, "H": 2048}), 1_048_576),
        15: TensorSpec(15, "gu", Space.DM, "bf16", FrozenMapping({"R": 256, "I": 512}), 262_144),
        16: TensorSpec(16, "act", Space.DM, "bf16", FrozenMapping({"R": 256, "I": 256}), 131_072),
        17: TensorSpec(17, "dn", Space.DM, "bf16", FrozenMapping({"R": 256, "H": 2048}), 1_048_576),
        18: TensorSpec(18, "c2", Space.DM, "bf16", FrozenMapping({"R": 256, "H": 2048}), 1_048_576),
    }
    ops = (
        Op("norm1", "tu", OpRole.NORM, (0,), (10,)),
        Op(
            "proj1",
            "tu",
            OpRole.PROJ,
            (10, 1),
            (11,),
            shape=ContractionShape(256, 2048, 2048, fp8=True),
        ),
        Op(
            "proj2",
            "tu",
            OpRole.PROJ,
            (11, 2),
            (12,),
            shape=ContractionShape(256, 2048, 2048, fp8=True),
        ),
        Op("coll1", "tensordmadramchipshuffle", OpRole.PCIE, (12,), (13,)),
        Op("norm2", "tu", OpRole.NORM, (13,), (14,)),
        Op("proj3", "tu", OpRole.PROJ, (14, 3), (15,), shape=ContractionShape(256, 2048, 512)),
        Op("act1", "tu", OpRole.VE, (15,), (16,)),
        Op(
            "proj4",
            "tu",
            OpRole.PROJ,
            (16, 4),
            (17,),
            shape=ContractionShape(256, 256, 2048, fp8=True),
        ),
        Op("coll2", "tensordmadramchipshuffle", OpRole.PCIE, (17,), (18,)),
    )
    prog = Program(
        "tp2_dense_9op_block", (0, 1, 2, 3, 4), (18,), ops, FrozenMapping(ts), chips_hint=2
    )
    spec = SearchSpec(chips=2)
    sol = solve(prog, spec)
    ib = prove_interval_bounds(prog, sol, spec)
    assert sol.verdict.verified and ib.verified
    assert ib.l_phys_us <= 185.90

    # Validation guards reject invalid arguments.
    with pytest.raises(ValueError):
        btl.batched_tu_contraction_us(m4, "batched_shared", calls=0)
    with pytest.raises(ValueError):
        sbl.pe_slice_occupancy_hbm_us(m4, 1024, active_slices_per_pe=128)
