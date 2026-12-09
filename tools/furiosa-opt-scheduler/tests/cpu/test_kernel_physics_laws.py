"""Unit tests for general RNGD hardware physics laws and SRAM page-slot compilability."""

from __future__ import annotations

from furiosa_opt_scheduler.api import SearchSpec, solve
from furiosa_opt_scheduler.ir.program import (
    Engine,
    FrozenMapping,
    Op,
    OpRole,
    Program,
    ShapeTemplate,
    Space,
    TensorSpec,
)
from furiosa_opt_scheduler.machine import kernel_laws as kl, laws
from furiosa_opt_scheduler.machine.spec import Machine
from furiosa_opt_scheduler.search.proof.replay import replay_program_primal
from furiosa_opt_scheduler.search.space.cuts import CutCandidate, Step


def test_tdma_slice_replication_charges_n_hbm_reads_not_1x_multicast() -> None:
    """TDMA m![N] slice replication prices N independent HBM reads, not 1x multicast."""
    m = Machine()
    single = kl.tdma_slice_repl_read_us(m, 262_144, 1)
    assert single == laws.gather(m, 262_144)
    repl256 = kl.tdma_slice_repl_read_us(m, 262_144, 256)
    assert 115.0 <= repl256 <= 145.0
    assert repl256 > single * 50.0


def test_dmn_128_slice_boundary_distinguishes_intra_from_cross_dmn() -> None:
    """Crossing the 128-slice DMN boundary incurs cross-DMN ring stall over Broadcast1(32, 4)."""
    m = Machine()
    intra = kl.dmn_broadcast_us(m, 65_536, 128, tiles=4)
    cross = kl.dmn_broadcast_us(m, 65_536, 256, tiles=4)
    assert cross > intra * 1.25


def test_reduction_axis_innermost_beats_outer_broadcast_and_transpose() -> None:
    """Keeping reduction axis innermost avoids strided outer Broadcast1 and narrow DM transpose."""
    m = Machine()
    inner = kl.reduction_axis_placement_us(m, 1_310_720, 16, outer_stride=1, waves=2)
    outer = kl.reduction_axis_placement_us(m, 1_310_720, 16, outer_stride=4, waves=2)
    assert outer > inner + 10.0


def test_moe_dynamic_compaction_fold_and_256b_scatter_alignment_penalty() -> None:
    """Grouped MoE dynamic routing prices compaction, Fold, and 256-B scatter misalignment."""
    m = Machine()
    aligned = kl.moe_dynamic_routing_us(m, 1024, 128, 2560, per_slice_scatter_bytes=1280)
    unaligned = kl.moe_dynamic_routing_us(m, 1024, 128, 2560, per_slice_scatter_bytes=640)
    assert 250.0 <= aligned.compaction_us <= 560.0
    assert 120.0 <= aligned.fold_us <= 220.0
    assert aligned.scatter_align_penalty_us == 0.0
    assert unaligned.scatter_align_penalty_us >= 100.0
    assert unaligned.total_us > aligned.total_us + 100.0


def test_compact_blockwise_moe_routing_and_contiguous_weight_streaming() -> None:
    """Compact <=1 MiB 256-B-aligned grouped experts avoid large-bank compaction and stream fast."""
    m = Machine()
    assert kl.is_compact_blockwise(256, 2048, 512, 1.0)
    assert kl.is_compact_blockwise(256, 256, 2048, 1.0)
    assert not kl.is_compact_blockwise(128, 2560, 1280, 1.0)

    c64 = kl.moe_dynamic_routing_us(
        m,
        64,
        222,
        2048,
        per_slice_scatter_bytes=512,
        tile_k_bytes=2048,
        expert_inner_dim=512,
    )
    c256 = kl.moe_dynamic_routing_us(
        m,
        256,
        256,
        2048,
        per_slice_scatter_bytes=512,
        tile_k_bytes=2048,
        expert_inner_dim=512,
    )
    c512 = kl.moe_dynamic_routing_us(
        m,
        512,
        256,
        2048,
        per_slice_scatter_bytes=512,
        tile_k_bytes=2048,
        expert_inner_dim=512,
    )
    large = kl.moe_dynamic_routing_us(m, 256, 256, 2560, per_slice_scatter_bytes=1280)
    assert c64.total_us < 15.0
    assert c64.total_us < c256.total_us < c512.total_us
    assert c256.compaction_us < large.compaction_us * 0.5

    skewed = kl.moe_dynamic_routing_us(
        m, 1024, 128, 2560, per_slice_scatter_bytes=1280, routing_skew=4.5
    )
    balanced = kl.moe_dynamic_routing_us(
        m, 1024, 128, 2560, per_slice_scatter_bytes=1280, routing_skew=1.0
    )
    assert skewed.compaction_us > balanced.compaction_us + 150.0

    w_compact = kl.grouped_weight_us(m, 268_435_456, groups=256, kc=2048, nc=512, web=1.0)
    w_large = kl.grouped_weight_us(m, 268_435_456, groups=128, kc=2560, nc=1280, web=1.0)
    assert w_compact < w_large < laws.gather(m, 268_435_456)


def test_causal_gqa_prefill_includes_softmax_ve_and_broadcast1() -> None:
    """Grouped-query prefill attention prices VE/SFU softmax and intra-DMN Broadcast1."""
    m = Machine()
    ts = {
        0: TensorSpec(
            0, "q", Space.DM, "bf16", FrozenMapping({"Rows": 256, "Q": 3072}), 256 * 3072 * 2
        ),
        1: TensorSpec(
            1,
            "kv",
            Space.HBM,
            "bf16",
            FrozenMapping({"Rows": 256, "Ctx": 256, "KV": 1024}),
            524_288,
        ),
        2: TensorSpec(
            2, "o", Space.DM, "bf16", FrozenMapping({"Rows": 256, "O": 3072}), 256 * 3072 * 2
        ),
    }
    prog = Program(
        "causal_gqa_p256",
        (0, 1),
        (2,),
        (Op("attn.core", "attend", OpRole.ATTEND, (0, 1), (2,)),),
        FrozenMapping(ts),
    )
    sol = solve(prog, SearchSpec(machine=m))
    assert sol.verdict.verified
    assert 50.0 <= sol.upper_bound_us <= 75.0


def test_sram_page_slots_enforces_1page_min_and_rejects_infeasible_rot_b3() -> None:
    """Each distinct DmTensor reserves >= 1 full 32 KiB page; infeasible rot_b3 fails replay."""
    m = Machine()
    assert kl.dm_tensor_pages(m, 0) == 0
    assert kl.dm_tensor_pages(m, 64) == 1
    assert kl.dm_tensor_pages(m, 32_768) == 1
    assert kl.dm_tensor_pages(m, 32_769) == 2

    ok = kl.sram_page_slots(m, (16_384, 16_384), buffering=2, back_edge_pages=2)
    assert ok.working_pages == 4 and ok.total_pages == 6 and ok.fits
    bad = kl.sram_page_slots(
        m,
        (65_536, 65_536, 65_536),
        buffering=3,
        static_per_slice_bytes=(32_768,),
        back_edge_pages=2,
    )
    assert not bad.fits and bad.total_pages > m.sram_pages

    dm = ShapeTemplate(Space.DM, "bf16", (("Rows", 64), ("D", 256)), (), 512, 256, False, 32_768)
    ts = {
        0: TensorSpec(0, "a", Space.DM, "bf16", FrozenMapping({"Rows": 64, "D": 256}), 32_768),
        1: TensorSpec(1, "b", Space.DM, "bf16", FrozenMapping({"Rows": 64, "D": 256}), 32_768),
        2: TensorSpec(2, "c", Space.DM, "bf16", FrozenMapping({"Rows": 64, "D": 256}), 32_768),
        3: TensorSpec(3, "d", Space.DM, "bf16", FrozenMapping({"Rows": 64, "D": 256}), 32_768),
        4: TensorSpec(4, "e", Space.DM, "bf16", FrozenMapping({"Rows": 64, "D": 256}), 32_768),
        5: TensorSpec(5, "y", Space.DM, "bf16", FrozenMapping({"Rows": 64, "D": 256}), 32_768),
    }
    op = Op("rot_op", "ve", OpRole.VE, (0, 1, 2, 3, 4), (5,))
    prog = Program("rot_cap", (0, 1, 2, 3, 4), (5,), (op,), FrozenMapping(ts))
    cand = CutCandidate(
        "bad_rot_b3",
        "rot_op",
        (dm, dm, dm, dm, dm),
        (dm,),
        (Step("ve", Engine.MAIN, 2.0, (), (0, 1, 2, 3, 4)),),
        (0,),
        6,
        0.0,
        2.0,
        64,
        3,
        "bad_rot_b3",
        "",
        "generated",
        "rotated_pipe",
    )
    res = replay_program_primal(prog, {"rot_op": "bad_rot_b3"}, {"rot_op": (cand,)}, m)
    assert any("rotated SRAM slot cap" in e for e in res.errors)


def test_interval_monotonicity_for_kernel_physics_laws() -> None:
    """Every kernel physics law is monotone across Machine.interval_pair() endpoints."""
    mid = Machine()
    iv = mid.interval_pair()
    checks = (
        lambda x: kl.tdma_slice_repl_read_us(x, 262_144, 64),
        lambda x: kl.dmn_broadcast_us(x, 32_768, 128, tiles=4),
        lambda x: kl.dmn_broadcast_us(x, 32_768, 256, tiles=4),
        lambda x: kl.reduction_axis_placement_us(x, 655_360, 16, outer_stride=1, waves=2),
        lambda x: kl.reduction_axis_placement_us(x, 655_360, 16, outer_stride=4, waves=2),
        lambda x: (
            kl.moe_dynamic_routing_us(x, 1024, 128, 2560, per_slice_scatter_bytes=640).total_us
        ),
        lambda x: (
            kl.moe_dynamic_routing_us(
                x,
                512,
                256,
                2048,
                per_slice_scatter_bytes=512,
                tile_k_bytes=2048,
                expert_inner_dim=512,
            ).total_us
        ),
        lambda x: kl.grouped_weight_us(x, 268_435_456, groups=256, kc=2048, nc=512, web=1.0),
        lambda x: kl.grouped_weight_us(x, 419_430_400, groups=128, kc=2560, nc=1280, web=1.0),
        lambda x: kl.attend_softmax_bcast_us(x, 256, 3072, 256, 1024, 4, causal=False),
        lambda x: kl.narrow_proj_dmn_us(x, 40_960, 1_310_720, 320, 10_240, 32, 2),
        lambda x: laws.chunk_dma_us(x, 7_500_000, 16),
        lambda x: laws.slice_tdma_us(x, 786_432, 31, branches=8),
        lambda x: kl.paired_wy_us(x, 256, 16, head_dim=128, chunk_size=32),
        lambda x: kl.fp8_mlp_us(
            x,
            256,
            5120,
            9216,
            gu_bytes=95_551_488,
            dn_bytes=48_365_568,
            gu_panels=10,
            dn_panels=9,
        ),
    )
    for fn in checks:
        lo_v, mid_v, hi_v = fn(iv.lo), fn(mid), fn(iv.hi)
        assert lo_v <= mid_v + 1e-9 <= hi_v + 2e-9


def test_wy_calibration() -> None:
    """Chunked WY recurrence matches T=32 silicon within 10% across head counts and seq lengths."""
    m = Machine()
    iv = m.interval_pair()
    receipts = (
        (256, 16, 112.33),
        (512, 16, 201.62),
        (256, 24, 170.42),
        (512, 24, 282.27),
        (1024, 24, 572.30),
        (1024, 12, 560.11),
    )
    for seq, heads, meas in receipts:
        lo, nom, hi = (
            laws.wy_chunk_recurrence(iv.lo, seq, heads, chunk_size=32),
            laws.wy_chunk_recurrence(m, seq, heads, chunk_size=32),
            laws.wy_chunk_recurrence(iv.hi, seq, heads, chunk_size=32),
        )
        assert lo <= nom <= hi
        assert abs(nom - meas) / meas <= 0.10
        assert lo <= meas <= hi
