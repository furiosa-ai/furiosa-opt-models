"""TDD RED->GREEN tests for 64-KiB alignment, DM tx wall, TRF-db, store order, SP2, and gather."""

from __future__ import annotations

import pytest

from furiosa_opt_scheduler import Machine, ratchet
from furiosa_opt_scheduler.machine import alignment_laws as al


def test_hbm_kblocked_64kib_alignment_vs_65chunk_cliff_red_to_green() -> None:
    """64-KiB aligned 64-chunk (0xA0000) beats 65-chunk (0xA2800) 2.55x and strided BF16 10.7x."""
    m = Machine(chips=2)
    iv = m.interval_pair()

    # RED: static DMA ignores 65-chunk 0xA2800 alignment cliff and flips 65-chunk ahead of 64-chunk.
    red_65 = ratchet.Pair(
        "static_dma_65chunk_flip",
        ratchet.Arm("kblocked_64chunk_0xa0000", 746.17, 734.162),
        ratchet.Arm("kblocked_65chunk_0xa2800", 748.13, 726.958),
        noise=0.5,
    )
    assert red_65.status() == ratchet.RankStatus.FLIPPED

    # GREEN: 64-chunk 2.11 us vs 65-chunk 5.38 us (2.55x) vs strided BF16 22.55 us (10.7x).
    c64 = al.hbm_kblocked_64kib_alignment_us(m, 5_242_880, 0xA0000)
    c65 = al.hbm_kblocked_64kib_alignment_us(m, 5_242_880, 0xA2800)
    bf16 = al.hbm_kblocked_64kib_alignment_us(m, 5_242_880, 0xA0000, layout="strided_bf16")
    dn64 = al.hbm_kblocked_64kib_alignment_us(m, 8_912_896, 0xA0000)
    dn_bf16 = al.hbm_kblocked_64kib_alignment_us(m, 8_912_896, 0xA0000, layout="strided_bf16")

    assert c64.aligned_64kib and not c65.aligned_64kib and not bf16.aligned_64kib
    assert c64.selected_dma_us == pytest.approx(2.11, abs=0.02)
    assert c65.selected_dma_us == pytest.approx(5.38, abs=0.02)
    assert c65.cliff_ratio == pytest.approx(2.55, abs=0.01)
    assert bf16.selected_dma_us == pytest.approx(22.55, abs=0.05)
    assert bf16.cliff_ratio == pytest.approx(10.69, abs=0.05)
    assert dn64.selected_dma_us == pytest.approx(9.05, abs=0.05)
    assert dn_bf16.selected_dma_us / dn64.selected_dma_us == pytest.approx(3.22, abs=0.05)

    r256_64 = al.hbm_kblocked_64kib_alignment_us(
        m, 5_242_880, 0xA0000, linear_loads=2, scale_loads=1, base_layer_us=737.95
    )
    r256_65 = al.hbm_kblocked_64kib_alignment_us(
        m, 5_242_880, 0xA2800, linear_loads=2, scale_loads=0, base_layer_us=737.95
    )
    r1024_64 = al.hbm_kblocked_64kib_alignment_us(
        m, 5_242_880, 0xA0000, linear_loads=26, scale_loads=4, base_layer_us=2603.47
    )
    r1024_65 = al.hbm_kblocked_64kib_alignment_us(
        m, 5_242_880, 0xA2800, linear_loads=26, scale_loads=0, base_layer_us=2603.47
    )
    assert r256_64.total_us < r256_65.total_us
    assert r1024_64.total_us < r1024_65.total_us
    assert r1024_65.total_us - r1024_64.total_us == pytest.approx(69.02, abs=1.0)
    assert (
        al.hbm_kblocked_64kib_alignment_us(iv.lo, 5_242_880, 0xA2800).selected_dma_us
        < c65.selected_dma_us
        < al.hbm_kblocked_64kib_alignment_us(iv.hi, 5_242_880, 0xA2800).selected_dma_us
    )
    assert (
        ratchet.Pair(
            "kblocked_64chunk_beats_65chunk_r256",
            ratchet.Arm("kblocked_64chunk", 746.17, r256_64.total_us),
            ratchet.Arm("kblocked_65chunk", 748.13, r256_65.total_us),
            noise=0.5,
        ).status()
        == ratchet.RankStatus.OK
    )


def test_cross_pe_dm_tx_wall_and_direct_bypass_red_to_green() -> None:
    """Cross-PE DM-to-DM below 256 B is tx-count bound: 96 B FP8 equals 192 B BF16 (~20.3 us)."""
    m = Machine(chips=2)
    iv = m.interval_pair()

    dm_bf16 = al.dm_cross_pe_tx_wall_us(m, transfers_per_cluster=2048, bytes_per_transfer=192)
    dm_fp8 = al.dm_cross_pe_tx_wall_us(
        m, transfers_per_cluster=2048, bytes_per_transfer=96, quant_overhead_us=0.80
    )
    direct = al.dm_cross_pe_tx_wall_us(
        m,
        transfers_per_cluster=2048,
        bytes_per_transfer=192,
        direct_bypass=True,
        base_layer_us=983.69,
    )
    staged = al.dm_cross_pe_tx_wall_us(
        m,
        transfers_per_cluster=2048,
        bytes_per_transfer=96,
        direct_bypass=False,
        quant_overhead_us=5.27,
        base_layer_us=983.69,
    )

    assert dm_bf16.tx_bound and dm_fp8.tx_bound
    assert dm_bf16.tx_floor_us == pytest.approx(dm_fp8.tx_floor_us, abs=1e-9)
    assert dm_bf16.stage_us == pytest.approx(20.28, abs=0.05)
    assert dm_fp8.stage_us == pytest.approx(21.08, abs=0.05)
    assert direct.total_us == pytest.approx(983.69, abs=0.05)
    assert staged.total_us == pytest.approx(1009.24, abs=0.1)
    assert direct.total_us < staged.total_us
    assert (
        al.dm_cross_pe_tx_wall_us(iv.lo, 2048, 96, quant_overhead_us=0.80).stage_us
        < dm_fp8.stage_us
        < al.dm_cross_pe_tx_wall_us(iv.hi, 2048, 96, quant_overhead_us=0.80).stage_us
    )


def test_rolled_vs_unrolled_trf_db_and_burst_store_order_red_to_green() -> None:
    """Unrolled TRF-db fixes -326.9/-168.1 us flips; store-before-contract stalls +7.94 us/blk."""
    m = Machine(chips=2)
    iv = m.interval_pair()

    # RED: RLIR under-pricing rolled pass barriers + scale VRF contention flips R=1024 layers.
    red_rec = ratchet.Pair(
        "rlir_rolled_flip_recurrent_r1024",
        ratchet.Arm("unrolled_trf_db", 2674.33, 2815.777),
        ratchet.Arm("rolled_pass", 3001.20, 2438.788),
        noise=8.0,
    )
    red_attn = ratchet.Pair(
        "rlir_rolled_flip_attn_r1024",
        ratchet.Arm("unrolled_trf_db", 3807.10, 5150.527),
        ratchet.Arm("rolled_pass", 3975.20, 4775.983),
        noise=8.0,
    )
    assert red_rec.status() == ratchet.RankStatus.FLIPPED
    assert red_attn.status() == ratchet.RankStatus.FLIPPED

    # GREEN: rolled pays +15.4 us/pass + 8.9 us/block VRF contention; unrolled TRF-db pays 0.
    rec_unrolled = al.rolled_trf_db_w8a8_us(
        m, passes=12, blocks=16, unrolled_trf_db=True, base_layer_us=2674.33
    )
    rec_rolled = al.rolled_trf_db_w8a8_us(
        m, passes=12, blocks=16, unrolled_trf_db=False, base_layer_us=2674.33
    )
    attn_unrolled = al.rolled_trf_db_w8a8_us(
        m, passes=4, blocks=12, unrolled_trf_db=True, base_layer_us=3807.10
    )
    attn_rolled = al.rolled_trf_db_w8a8_us(
        m, passes=4, blocks=12, unrolled_trf_db=False, base_layer_us=3807.10
    )
    assert rec_unrolled.penalty_us == 0.0 and attn_unrolled.penalty_us == 0.0
    assert rec_rolled.total_us == pytest.approx(3001.53, abs=0.5)
    assert attn_rolled.total_us == pytest.approx(3975.50, abs=0.5)
    assert rec_unrolled.total_us < rec_rolled.total_us
    assert attn_unrolled.total_us < attn_rolled.total_us
    assert (
        al.rolled_trf_db_w8a8_us(
            iv.lo, 12, 16, unrolled_trf_db=False, base_layer_us=2674.33
        ).total_us
        < rec_rolled.total_us
        < al.rolled_trf_db_w8a8_us(
            iv.hi, 12, 16, unrolled_trf_db=False, base_layer_us=2674.33
        ).total_us
    )

    # BurstDm store before contract under source-graph ordering: +7.94 us/block (+492.3 us/62 blks).
    st_blk = al.burst_store_contract_order_us(m, blocks=1, store_before_contract=True)
    st_r1024 = al.burst_store_contract_order_us(
        m, blocks=62, store_before_contract=True, base_layer_us=2182.05
    )
    reordered = al.burst_store_contract_order_us(
        m, blocks=62, store_before_contract=False, base_layer_us=2182.05
    )
    assert st_blk.serialized and not reordered.serialized
    assert st_blk.exposed_per_block_us == pytest.approx(7.94, abs=0.01)
    assert st_r1024.total_stall_us == pytest.approx(492.28, abs=0.5)
    assert reordered.total_us < st_r1024.total_us


def test_sp2_fp8_allgather_and_rsnorm_fusion_red_to_green() -> None:
    """SP2 FP8 AllGather scales 2.0x faster than BF16; scales AG pays 5.33 us PDMA floor."""
    m = Machine(chips=2)
    iv = m.interval_pair()

    fp8_256 = al.sp2_fp8_allgather_rsnorm_us(
        m, 1_310_720, rows=256, fp8_allgather=True, separate_scales_ag=True, fused_rsnorm=True
    )
    bf16_256 = al.sp2_fp8_allgather_rsnorm_us(
        m, 1_310_720, rows=256, fp8_allgather=False, separate_scales_ag=False, fused_rsnorm=False
    )
    fp8_1024 = al.sp2_fp8_allgather_rsnorm_us(
        m, 5_242_880, rows=1024, fp8_allgather=True, separate_scales_ag=True, fused_rsnorm=True
    )
    bf16_1024 = al.sp2_fp8_allgather_rsnorm_us(
        m, 5_242_880, rows=1024, fp8_allgather=False, separate_scales_ag=False, fused_rsnorm=False
    )

    assert fp8_256.bf16_speedup_ratio == pytest.approx(2.0, abs=1e-6)
    assert fp8_1024.bf16_speedup_ratio == pytest.approx(2.0, abs=1e-6)
    assert fp8_256.ag_us == pytest.approx(18.625, abs=0.1)
    assert bf16_256.ag_us == pytest.approx(37.25, abs=0.1)
    assert fp8_256.scales_ag_us == pytest.approx(6.73, abs=0.05)
    assert fp8_256.rsnorm_roundtrip_us == 0.0
    assert bf16_256.rsnorm_roundtrip_us == pytest.approx(16.0, abs=0.05)
    assert bf16_1024.rsnorm_roundtrip_us == pytest.approx(50.0, abs=0.05)
    assert fp8_256.total_us < bf16_256.total_us
    assert fp8_1024.total_us < bf16_1024.total_us
    assert (
        al.sp2_fp8_allgather_rsnorm_us(iv.lo, 1_310_720, rows=256).total_us
        < fp8_256.total_us
        < al.sp2_fp8_allgather_rsnorm_us(iv.hi, 1_310_720, rows=256).total_us
    )


def test_dma_gather_affine_floor_and_sub128b_scatter_cliff_red_to_green() -> None:
    """Gather has 4,246 cy fixed floor (-22.5% not -50%); 64-B scatter incurs +40% sector cliff."""
    m = Machine(chips=4)
    iv = m.interval_pair()

    # RED: linear byte scaling ignores 64-B scatter cliff when Main-bound on prefill ctx12k.
    red_ctx12k = ratchet.Pair(
        "naive_64b_scatter_prefill_flip",
        ratchet.Arm("fp8_128b_key_record", 144_485.0, 144_485.0),
        ratchet.Arm("e2m1_64b_key_record", 144_509.0, 143_900.0),
        noise=8.0,
    )
    assert red_ctx12k.status() == ratchet.RankStatus.FLIPPED

    # GREEN: affine DmaCommandGather floor (4246 cy + 1741 cy*(B/2048)) + zero-cost table lookup.
    g4k = al.dma_gather_affine_floor_us(m, elem_bytes=4096)
    g2k = al.dma_gather_affine_floor_us(m, elem_bytes=2048)
    assert g4k.gather_cy == pytest.approx(7728.0, abs=0.5)
    assert g2k.gather_cy == pytest.approx(5987.0, abs=0.5)
    assert g2k.gather_cy / g4k.gather_cy == pytest.approx(0.7747, abs=0.001)
    assert g4k.fixed_share == pytest.approx(0.5494, abs=0.001)
    assert g2k.table_lookup_overhead_cy == 0.0

    # SW2 Main 18.5 us/tile crossover: clamped when tile DMA drops below 18.5 us.
    sw2_hi = al.dma_gather_affine_floor_us(
        m, elem_bytes=4096, silicon_tile_scale=6.923, main_tile_floor_us=al.SW2_MAIN_TILE_FLOOR_US
    )
    sw2_lo = al.dma_gather_affine_floor_us(
        m, elem_bytes=2048, silicon_tile_scale=6.923, main_tile_floor_us=al.SW2_MAIN_TILE_FLOOR_US
    )
    sw2_clamped = al.dma_gather_affine_floor_us(
        m, elem_bytes=2048, silicon_tile_scale=4.5, main_tile_floor_us=al.SW2_MAIN_TILE_FLOOR_US
    )
    assert not sw2_hi.main_bound and not sw2_lo.main_bound and sw2_clamped.main_bound
    assert sw2_hi.tile_wall_us == pytest.approx(26.75, abs=0.05)
    assert sw2_lo.tile_wall_us == pytest.approx(20.72, abs=0.05)
    assert sw2_clamped.tile_wall_us == pytest.approx(18.5, abs=0.01)

    # Sub-128-B HBM DmaCommandScatter +40.44% cliff: 5,673->7,967 cy; ctx12k +24 vs live -286 us.
    sc128 = al.sub_128b_scatter_cliff_us(m, record_bytes=128)
    sc64 = al.sub_128b_scatter_cliff_us(m, record_bytes=64)
    assert not sc128.sub_sector_cliff and sc64.sub_sector_cliff
    assert sc128.scatter_cy == pytest.approx(5673.0, abs=0.5)
    assert sc64.scatter_cy == pytest.approx(7967.0, abs=0.5)
    assert sc64.cliff_ratio == pytest.approx(1.4044, abs=0.001)

    p_ctx_128 = al.sub_128b_scatter_cliff_us(
        m, 128, exposed_gather_save_us=0.0, layers=21, base_step_us=144_485.0
    )
    p_ctx_64 = al.sub_128b_scatter_cliff_us(
        m, 64, exposed_gather_save_us=0.0, layers=21, base_step_us=144_485.0
    )
    p_live_128 = al.sub_128b_scatter_cliff_us(
        m, 128, exposed_gather_save_us=14.77, layers=21, base_step_us=146_487.0
    )
    p_live_64 = al.sub_128b_scatter_cliff_us(
        m, 64, exposed_gather_save_us=14.77, layers=21, base_step_us=146_487.0
    )
    assert p_ctx_128.total_us < p_ctx_64.total_us
    assert p_ctx_64.total_us == pytest.approx(144_509.1, abs=0.5)
    assert p_live_64.total_us < p_live_128.total_us
    assert p_live_64.total_us == pytest.approx(146_200.9, abs=0.5)
    assert (
        al.sub_128b_scatter_cliff_us(iv.lo, 64).scatter_us
        < sc64.scatter_us
        < al.sub_128b_scatter_cliff_us(iv.hi, 64).scatter_us
    )
    assert (
        ratchet.Pair(
            "prefill_ctx12k_128b_beats_64b_scatter_cliff",
            ratchet.Arm("fp8_128b", 144_485.0, p_ctx_128.total_us),
            ratchet.Arm("e2m1_64b", 144_509.0, p_ctx_64.total_us),
            noise=8.0,
        ).status()
        == ratchet.RankStatus.OK
    )
    assert (
        ratchet.Pair(
            "prefill_live_mix_64b_beats_128b",
            ratchet.Arm("e2m1_64b", 146_201.0, p_live_64.total_us),
            ratchet.Arm("fp8_128b", 146_487.0, p_live_128.total_us),
            noise=25.0,
        ).status()
        == ratchet.RankStatus.OK
    )

    # Input validation guards reject invalid arguments.
    with pytest.raises(ValueError):
        al.hbm_kblocked_64kib_alignment_us(m, payload_bytes=0)
    with pytest.raises(ValueError):
        al.dm_cross_pe_tx_wall_us(m, transfers_per_cluster=10, bytes_per_transfer=0)
    with pytest.raises(ValueError):
        al.rolled_trf_db_w8a8_us(m, passes=-1, blocks=1)
    with pytest.raises(ValueError):
        al.burst_store_contract_order_us(m, blocks=0)
    with pytest.raises(ValueError):
        al.sp2_fp8_allgather_rsnorm_us(m, bf16_payload_bytes=0)
    with pytest.raises(ValueError):
        al.dma_gather_affine_floor_us(m, elem_bytes=0)
    with pytest.raises(ValueError):
        al.sub_128b_scatter_cliff_us(m, record_bytes=0)
