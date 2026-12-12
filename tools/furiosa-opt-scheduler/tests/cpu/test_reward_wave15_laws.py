"""TDD RED->GREEN tests for weight gather crossover, per-PE HBM3, ISR, indirect gather, ChunkWy."""

from __future__ import annotations

import pytest

from furiosa_opt_scheduler import Machine, ratchet
from furiosa_opt_scheduler.machine import port_laws as pl


def test_weight_gather_dequant_crossover_red_to_green() -> None:
    """Expanding packed 4-bit weights to FP8 regresses: gather cost exceeds OutPacket=8 restore."""
    m = Machine(chips=4)
    iv = m.interval_pair()

    # RED: naive restore-savings estimate flips 2-proj and 3-proj FP8 ahead of packed 4-bit ctrl.
    red_2proj = ratchet.Pair(
        "naive_fp8_predequant_2proj_flip",
        ratchet.Arm("packed_4bit_ctrl", 144_031.0, 144_031.0),
        ratchet.Arm("expanded_fp8_2proj", 147_247.0, 139_200.0),
        noise=50.0,
    )
    red_3proj = ratchet.Pair(
        "naive_fp8_predequant_3proj_flip",
        ratchet.Arm("packed_4bit_ctrl", 144_031.0, 144_031.0),
        ratchet.Arm("expanded_fp8_3proj", 154_654.0, 136_500.0),
        noise=50.0,
    )
    assert red_2proj.status() == ratchet.RankStatus.FLIPPED
    assert red_3proj.status() == ratchet.RankStatus.FLIPPED

    # GREEN: +7.34 MB/grp/proj at <=1,056 GB/s costs 6.95..8.05 us > 4.30 us restore savings.
    ctrl = pl.weight_gather_dequant_crossover_us(
        m, expanded_projs=0, groups=640, base_step_us=144_031.0
    )
    fp8_2_top = pl.weight_gather_dequant_crossover_us(
        m, expanded_projs=2, groups=640, placement="loop_top", base_step_us=144_031.0
    )
    fp8_2_post = pl.weight_gather_dequant_crossover_us(
        m, expanded_projs=2, groups=640, placement="after_first_proj", base_step_us=144_031.0
    )
    fp8_3_ring = pl.weight_gather_dequant_crossover_us(
        m, expanded_projs=3, groups=640, placement="ring_3buf", base_step_us=144_031.0
    )
    fp8_3_act = pl.weight_gather_dequant_crossover_us(
        m, expanded_projs=3, groups=640, placement="after_activation", base_step_us=144_031.0
    )
    tail_2 = pl.weight_gather_dequant_crossover_us(
        m,
        expanded_projs=2,
        groups=160,
        gather_bw_gbps=912.0,
        restore_us_per_proj=4.10,
        base_step_us=32_590.0,
    )

    assert fp8_2_top.select_packed_4bit
    assert fp8_2_top.delta_bytes_per_group == 2 * 14 * 1024 * 512
    assert fp8_2_top.crossover_bw_gbps == pytest.approx(1706.98, abs=1.0)
    assert tail_2.net_per_group_us == pytest.approx(7.90, abs=0.1)
    assert tail_2.total_us == pytest.approx(33_853.5, abs=20.0)
    assert ctrl.total_us < fp8_2_top.total_us < fp8_2_post.total_us
    assert fp8_2_post.total_us < fp8_3_ring.total_us < fp8_3_act.total_us
    assert fp8_2_top.total_us == pytest.approx(147_424.0, abs=20.0)
    assert fp8_2_post.total_us == pytest.approx(152_570.0, abs=20.0)
    assert fp8_3_ring.total_us == pytest.approx(154_656.5, abs=20.0)
    assert fp8_3_act.total_us == pytest.approx(159_207.0, abs=20.0)
    assert (
        pl.weight_gather_dequant_crossover_us(iv.lo, 2, groups=640, base_step_us=144_031.0).total_us
        < fp8_2_top.total_us
        < pl.weight_gather_dequant_crossover_us(
            iv.hi, 2, groups=640, base_step_us=144_031.0
        ).total_us
    )
    assert (
        ratchet.Pair(
            "packed4_beats_2proj_fp8",
            ratchet.Arm("packed_4bit_ctrl", 144_031.0, ctrl.total_us),
            ratchet.Arm("expanded_fp8_2proj", 147_247.0, fp8_2_top.total_us),
            noise=50.0,
        ).status()
        == ratchet.RankStatus.OK
    )
    assert (
        ratchet.Pair(
            "fp8_2proj_beats_3proj_ring",
            ratchet.Arm("expanded_fp8_2proj", 147_247.0, fp8_2_top.total_us),
            ratchet.Arm("expanded_fp8_3proj", 154_654.0, fp8_3_ring.total_us),
            noise=50.0,
        ).status()
        == ratchet.RankStatus.OK
    )


def test_per_pe_hbm_port_partitioning_red_to_green() -> None:
    """Bottom-padded 4/8 active PEs caps at ~761 GB/s vs 8/8 PEs ~1,190 GB/s and 1-cl 652 GB/s."""
    m = Machine(chips=4)
    iv = m.interval_pair()

    dual_4pe = pl.per_pe_hbm_port_us(m, 15_728_640, active_clusters=2, active_pes_per_cluster=2)
    single_4pe = pl.per_pe_hbm_port_us(m, 15_728_640, active_clusters=1, active_pes_per_cluster=4)
    dual_8pe_15m = pl.per_pe_hbm_port_us(m, 15_728_640, active_clusters=2, active_pes_per_cluster=4)
    dual_8pe_31m = pl.per_pe_hbm_port_us(m, 31_457_280, active_clusters=2, active_pes_per_cluster=4)

    assert dual_4pe.pe_underutilized and single_4pe.pe_underutilized
    assert not dual_8pe_15m.pe_underutilized and not dual_8pe_31m.pe_underutilized
    assert dual_4pe.active_pes == 4 and dual_8pe_31m.active_pes == 8
    assert dual_4pe.effective_gbps == pytest.approx(761.3, abs=0.5)
    assert dual_4pe.latency_us == pytest.approx(20.66, abs=0.05)
    assert single_4pe.effective_gbps == pytest.approx(652.4, abs=0.5)
    assert single_4pe.latency_us == pytest.approx(24.11, abs=0.05)
    assert dual_8pe_31m.effective_gbps == pytest.approx(1190.0, abs=1.0)
    assert dual_8pe_31m.latency_us == pytest.approx(26.44, abs=0.05)
    assert dual_4pe.slowdown_ratio == pytest.approx(1.563, abs=0.01)
    assert dual_8pe_15m.latency_us < dual_4pe.latency_us < single_4pe.latency_us
    assert (
        pl.per_pe_hbm_port_us(
            iv.lo, 15_728_640, active_clusters=2, active_pes_per_cluster=2
        ).latency_us
        < dual_4pe.latency_us
        < pl.per_pe_hbm_port_us(
            iv.hi, 15_728_640, active_clusters=2, active_pes_per_cluster=2
        ).latency_us
    )


def test_inter_slice_reduce_linear_payload_red_to_green() -> None:
    """256-slice InterSliceReduce scales linearly at ~25 ns/FP32 elem across 192/768/1536 elems."""
    m = Machine(chips=4)
    iv = m.interval_pair()

    r192 = pl.inter_slice_reduce_linear_us(m, reduced_f32_elements=192, slices=256)
    r768 = pl.inter_slice_reduce_linear_us(m, reduced_f32_elements=768, slices=256)
    r1536 = pl.inter_slice_reduce_linear_us(m, reduced_f32_elements=1536, slices=256)
    unbatched = pl.inter_slice_reduce_linear_us(
        m, reduced_f32_elements=192, slices=256, calls=6, unbatched_call_overhead_us=10.16
    )

    assert r192.reduce_us == pytest.approx(4.98, abs=0.02)
    assert r768.reduce_us == pytest.approx(19.38, abs=0.02)
    assert r1536.reduce_us == pytest.approx(38.58, abs=0.02)
    assert r1536.ns_per_element == pytest.approx(25.12, abs=0.05)
    assert r1536.reduce_us / r192.reduce_us == pytest.approx(7.75, abs=0.05)
    assert r192.total_us < unbatched.total_us
    assert (
        pl.inter_slice_reduce_linear_us(iv.lo, 768, slices=256).reduce_us
        < r768.reduce_us
        < pl.inter_slice_reduce_linear_us(iv.hi, 768, slices=256).reduce_us
    )


def test_indirect_token_gather_cliff_vs_block_pool_red_to_green() -> None:
    """Per-token indirect HBM gather stalls 160-6000x behind contiguous block pools."""
    m = Machine(chips=4)
    iv = m.interval_pair()

    # RED: ignoring per-token indirect gather flips sparse attention ahead of recurrent layer.
    red_sparse = ratchet.Pair(
        "contiguous_floor_indirect_gather_flip",
        ratchet.Arm("recurrent_chunk_wy_b64", 780.39, 341.25),
        ratchet.Arm("indirect_sparse_b64", 364_469.35, 333.59),
        noise=50.0,
    )
    assert red_sparse.status() == ratchet.RankStatus.FLIPPED

    # GREEN: 256 B (318..1292 ns/entry) and 512 B (68..95 ns/entry) indirect cliffs vs block pool.
    g256_b1 = pl.indirect_token_gather_cliff_us(m, entry_bytes=256, entries=4096, concurrent_rows=1)
    g256_b64 = pl.indirect_token_gather_cliff_us(
        m, entry_bytes=256, entries=262_144, concurrent_rows=64
    )
    g512_b1 = pl.indirect_token_gather_cliff_us(m, entry_bytes=512, entries=256, concurrent_rows=1)
    g512_b64 = pl.indirect_token_gather_cliff_us(
        m, entry_bytes=512, entries=16_384, concurrent_rows=64
    )
    pooled = pl.indirect_token_gather_cliff_us(
        m, entry_bytes=256, entries=262_144, concurrent_rows=64, contiguous_block_pool=True
    )

    assert g256_b1.requires_block_pool and g256_b64.requires_block_pool
    assert g512_b1.requires_block_pool and not pooled.requires_block_pool
    assert g256_b1.gather_us == pytest.approx(1303.81, abs=1.0)
    assert g256_b1.effective_gbps == pytest.approx(0.80, abs=0.02)
    assert g256_b64.gather_us == pytest.approx(338_712.13, abs=20.0)
    assert g256_b64.effective_gbps == pytest.approx(0.20, abs=0.02)
    assert g256_b64.cliff_ratio > 5000.0
    assert g512_b1.gather_us == pytest.approx(17.50, abs=0.1)
    assert g512_b64.gather_us == pytest.approx(1550.39, abs=2.0)
    assert g512_b64.cliff_ratio > 160.0
    assert pooled.gather_us == pytest.approx(pooled.contiguous_us, abs=1e-9)
    assert pooled.cliff_ratio == pytest.approx(1.0, abs=1e-9)
    assert (
        pl.indirect_token_gather_cliff_us(iv.lo, 256, 262_144, concurrent_rows=64).gather_us
        < g256_b64.gather_us
        < pl.indirect_token_gather_cliff_us(iv.hi, 256, 262_144, concurrent_rows=64).gather_us
    )


def test_chunk_wy_recurrence_and_validation_guards_red_to_green() -> None:
    """Fused 4-chip ChunkWy adds +25..32 us/L net and strictly beats indirect-gather sparse attn."""
    m = Machine(chips=4)
    iv = m.interval_pair()

    rec_b1 = pl.chunk_wy_recurrence_us(m, live_rows=1, include_chunk_wy=True, base_layer_us=551.62)
    rec_b8 = pl.chunk_wy_recurrence_us(m, live_rows=8, include_chunk_wy=True, base_layer_us=545.28)
    rec_b64 = pl.chunk_wy_recurrence_us(
        m, live_rows=64, include_chunk_wy=True, base_layer_us=750.49
    )
    rec_b128 = pl.chunk_wy_recurrence_us(
        m, live_rows=128, include_chunk_wy=True, base_layer_us=937.87
    )
    sparse_b64 = pl.chunk_wy_recurrence_us(
        m,
        live_rows=64,
        include_chunk_wy=False,
        indirect_entry_bytes=256,
        indirect_entries=262_144,
        aux_sparse_us=24_800.0,
        base_layer_us=957.22,
    )

    assert rec_b1.total_us == pytest.approx(583.56, abs=0.2)
    assert rec_b8.total_us == pytest.approx(576.89, abs=0.2)
    assert rec_b64.total_us == pytest.approx(780.39, abs=2.0)
    assert rec_b128.total_us == pytest.approx(962.56, abs=0.2)
    assert 24.0 <= rec_b128.net_delta_us <= rec_b1.net_delta_us <= 32.5
    assert rec_b64.total_us < sparse_b64.total_us
    assert (
        pl.chunk_wy_recurrence_us(iv.lo, 64, include_chunk_wy=True, base_layer_us=750.49).total_us
        < rec_b64.total_us
        < pl.chunk_wy_recurrence_us(iv.hi, 64, include_chunk_wy=True, base_layer_us=750.49).total_us
    )
    assert (
        ratchet.Pair(
            "recurrent_chunk_wy_beats_indirect_sparse_b64",
            ratchet.Arm("recurrent_chunk_wy_b64", 780.39, rec_b64.total_us),
            ratchet.Arm("indirect_sparse_b64", 364_469.35, sparse_b64.total_us),
            noise=50.0,
        ).status()
        == ratchet.RankStatus.OK
    )

    # Batched 2-cluster hybrid strictly beats unbatched 1-cluster across B1/B64/B128.
    for rows, base_u, unb_u, dm_pref in (
        (1, 551.62, 613.26, False),
        (64, 750.49, 770.48, True),
        (128, 937.87, 967.50, True),
    ):
        opt = pl.chunk_wy_recurrence_us(
            m, live_rows=rows, include_chunk_wy=False, base_layer_us=base_u
        )
        old = pl.chunk_wy_recurrence_us(
            m,
            live_rows=rows,
            include_chunk_wy=False,
            batched_coeff=False,
            dual_cluster_w8a8=False,
            dm_live_prefix=dm_pref,
            base_layer_us=base_u,
        )
        assert opt.total_us < old.total_us
        assert old.total_us == pytest.approx(unb_u, abs=0.2)

    # Input validation guards reject invalid arguments.
    with pytest.raises(ValueError):
        pl.weight_gather_dequant_crossover_us(m, expanded_projs=-1)
    with pytest.raises(ValueError):
        pl.weight_gather_dequant_crossover_us(m, expanded_projs=1, gather_bw_gbps=0.0)
    with pytest.raises(ValueError):
        pl.per_pe_hbm_port_us(m, 1024, active_clusters=3)
    with pytest.raises(ValueError):
        pl.per_pe_hbm_port_us(m, 1024, active_pes_per_cluster=5)
    with pytest.raises(ValueError):
        pl.inter_slice_reduce_linear_us(m, reduced_f32_elements=-1)
    with pytest.raises(ValueError):
        pl.indirect_token_gather_cliff_us(m, entry_bytes=0, entries=16)
    with pytest.raises(ValueError):
        pl.chunk_wy_recurrence_us(m, live_rows=0)
