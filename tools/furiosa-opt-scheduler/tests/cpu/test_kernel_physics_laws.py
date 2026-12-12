"""Unit tests for general RNGD hardware physics laws and SRAM page-slot compilability."""

from __future__ import annotations

import pytest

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
        lambda x: (
            (r := kl.weight_repl_fetch_us(x, 33_554_432, 33_554_432, 16, 1, 16, 512))[1] + r[2]
        ),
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
        lambda x: kl.InterReduce(8, 256).cost(x),
        lambda x: kl.QueueBreak(bcast_breaks=1, strided_bytes=196_608).cost(x),
        lambda x: kl.SubQueue(serial_ops=4).stall_us(x),
        lambda x: kl.SubQueue(free_ops=3).saved_us(x),
        lambda x: kl.PrefixStore(8, 4096, 64).cost(x),
        lambda x: kl.PrefixStore(8, 4096, 1024).cost(x),
        lambda x: (
            kl.SmallMoe.price(
                x,
                p1_launches=22,
                shared_launches=14,
                routed_launches=27,
                gather_bytes=12_582_912,
                sub=kl.SubQueue(free_ops=3),
            ).total_us
        ),
        lambda x: (
            kl.SmallMoe.price(
                x,
                p1_launches=22,
                shared_launches=14,
                routed_launches=27,
                gather_bytes=96_000_000,
                routed_bytes=100_663_296,
                aux_hbm_bytes=9_580_000,
                dm_copy_us=19.75,
                store=kl.PrefixStore(8, 4096, 1024),
            ).total_us
        ),
        lambda x: kl.WideDecode(128, 1025, 268_697_600, layers=16).cost(x),
        lambda x: kl.WideDecode(32, 1025, 67_174_400, layers=16, hoist_pages=4, seam_pages=5).cost(
            x
        ),
        lambda x: kl.SpTransfer(32, 5120, layers=64).ar_us(x),
        lambda x: kl.SpTransfer(32, 5120, layers=64).sp_us(x),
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


def test_small_moe() -> None:
    """Small-batch MoE prices Main launch floor (~0.43 us) above gather when Main saturates."""
    m = Machine()
    assert 7.0 <= kl.SmallMoe.launch_us(m, 17) <= 7.6
    r1 = kl.SmallMoe.price(
        m,
        p1_launches=22,
        shared_launches=14,
        routed_launches=27,
        gather_bytes=12_582_912,
        active_slices=512,
        dm_syncs=3,
    )
    r8 = kl.SmallMoe.price(
        m,
        p1_launches=22,
        shared_launches=14,
        routed_launches=27,
        gather_bytes=12_582_912,
        active_slices=64,
        dm_syncs=3,
    )
    assert r1.main_bound and r8.main_bound
    assert 41.0 <= r1.total_us <= 44.0
    assert 52.0 <= r8.total_us <= 55.0
    assert r8.total_us - r1.total_us >= 9.0


def test_moe_saturation() -> None:
    """SmallMoe switches from Main-launch-bound to HBM-gather-bound when gather bytes dominate."""
    m = Machine()
    dma_heavy = kl.SmallMoe.price(
        m,
        p1_launches=22,
        shared_launches=14,
        routed_launches=27,
        gather_bytes=80_000_000,
        active_slices=512,
    )
    assert not dma_heavy.main_bound
    assert dma_heavy.total_us > dma_heavy.main_us + dma_heavy.sync_us
    with pytest.raises(ValueError, match="nonnegative"):
        kl.SmallMoe.launch_us(m, -1)


def test_inter_reduce() -> None:
    """Cross-PE 256-slice InterReduce costs ~2.4 us/op while 1-slice intra-reduce costs zero."""
    m = Machine()
    assert kl.InterReduce(8, 1).cost(m) == 0.0
    intra16 = kl.InterReduce(3, 16).cost(m)
    cross256 = kl.InterReduce(8, 256).cost(m)
    assert 1.5 <= intra16 <= 3.0
    assert 18.0 <= cross256 <= 20.5
    assert cross256 > intra16 * 6.0


def test_queue_break() -> None:
    """Interleaved DM->DM broadcasts (+7.3 us barrier) and strided DM copies penalize TDMA."""
    m = Machine()
    assert kl.QueueBreak().cost(m) == 0.0
    bcast = kl.QueueBreak(bcast_breaks=1).cost(m)
    strided = kl.QueueBreak(strided_bytes=196_608).cost(m)
    assert 6.5 <= bcast <= 8.5
    assert 2.0 <= strided <= 4.5
    assert bcast > strided


def test_wide_decode() -> None:
    """WideDecode penalizes 1-buf Key128 serialization over 2-buf Key64 and prices hoisted meta."""
    m = Machine()
    kv = 128 * 1025 * 2 * 2 * 256 * 2
    k64 = kl.WideDecode(
        128, 1025, kv, row_tile=32, key_tile=64, buffering=2, hoisted_meta=False, layers=16
    )
    k128 = kl.WideDecode(
        128, 1025, kv, row_tile=32, key_tile=128, buffering=1, hoisted_meta=False, layers=16
    )
    g16_loop = kl.WideDecode(
        128, 1025, kv, row_tile=16, key_tile=64, buffering=2, hoisted_meta=False, layers=16
    )
    g16_hoist = kl.WideDecode(
        128, 1025, kv, row_tile=16, key_tile=64, buffering=2, hoisted_meta=True, layers=16
    )
    assert k128.cost(m) > k64.cost(m) + 500.0
    assert g16_hoist.cost(m) + 600.0 < g16_loop.cost(m)


def test_sp_transfer() -> None:
    """Two-chip SP loses to AR at B=32/64 from 3 extra PCIe barriers and wins at B=128/256."""
    m = Machine()
    b32 = kl.SpTransfer(32, 5120, layers=64)
    b64 = kl.SpTransfer(64, 5120, layers=64)
    b128 = kl.SpTransfer(128, 5120, layers=64)
    b256 = kl.SpTransfer(256, 5120, layers=64)
    assert not b32.prefer_sp(m) and (b32.sp_us(m) - b32.ar_us(m)) >= 600.0
    assert not b64.prefer_sp(m)
    assert b128.prefer_sp(m) and b256.prefer_sp(m)


def test_decode_zero() -> None:
    """WideDecode and SpTransfer return zero on empty rows and reject invalid dimensions."""
    m = Machine()
    assert kl.WideDecode(0, 1025, 0).cost(m) == 0.0
    assert kl.SpTransfer(0, 5120).ar_us(m) == 0.0
    assert kl.SpTransfer(0, 5120).sp_us(m) == 0.0
    with pytest.raises(ValueError, match="nonnegative"):
        kl.WideDecode(16, 1025, 0, row_tile=0)
    with pytest.raises(ValueError, match="nonnegative"):
        kl.SpTransfer(32, 0)


def test_reduce_bounds() -> None:
    """InterReduce and QueueBreak reject invalid slice counts, negative ops, and zero chunks."""
    with pytest.raises(ValueError, match="nonnegative"):
        kl.InterReduce(1, 0)
    with pytest.raises(ValueError, match="nonnegative"):
        kl.InterReduce(-1, 16)
    with pytest.raises(ValueError, match="nonnegative"):
        kl.QueueBreak(bcast_breaks=-1)
    with pytest.raises(ValueError, match="nonnegative"):
        kl.QueueBreak(chunk_bytes=0)


def test_wy_large() -> None:
    """REP=3 R=1024 WY chunk recurrence stays within 3% of silicon for V=24 and V=12."""
    m = Machine()
    v24 = laws.wy_chunk_recurrence(m, 1024, 24, chunk_size=32)
    v12 = laws.wy_chunk_recurrence(m, 1024, 12, chunk_size=32)
    assert abs(v24 - 572.30) / 572.30 <= 0.02
    assert abs(v12 - 560.11) / 560.11 <= 0.03


def test_moe_dma() -> None:
    """Full DMA busy sum prices B=8 near 118 us and proves slice-splitting regresses when bound."""
    m = Machine()
    b8 = kl.SmallMoe.price(
        m,
        p1_launches=22,
        shared_launches=14,
        routed_launches=27,
        gather_bytes=96_000_000,
        active_slices=512,
        routed_bytes=100_663_296,
        aux_hbm_bytes=9_580_000,
        dm_copy_us=19.75,
        store=kl.PrefixStore(8, 4096, 1024),
    )
    assert not b8.main_bound
    assert 116.5 <= b8.dma_us <= 119.5
    assert 119.0 <= b8.total_us <= 121.5

    b4_base = kl.SmallMoe.price(
        m,
        p1_launches=22,
        shared_launches=14,
        routed_launches=27,
        gather_bytes=48_000_000,
        active_slices=256,
        routed_bytes=50_331_648,
        aux_hbm_bytes=9_580_000,
        dm_copy_us=20.25,
        store=kl.PrefixStore(4, 4096, 1024),
    )
    b4_split = kl.SmallMoe.price(
        m,
        p1_launches=22,
        shared_launches=14,
        routed_launches=27,
        gather_bytes=48_000_000,
        active_slices=512,
        routed_bytes=50_331_648,
        aux_hbm_bytes=9_580_000,
        dm_copy_us=21.25,
        store=kl.PrefixStore(4, 4096, 1024),
    )
    assert not b4_base.main_bound and not b4_split.main_bound
    assert b4_base.total_us < b4_split.total_us


def test_sub_queue() -> None:
    """Sub vector offload serializes Main behind VRF/TRF fetches unless paired with VRF-free ops."""
    m = Machine()
    win = kl.SmallMoe.price(
        m,
        p1_launches=22,
        shared_launches=14,
        routed_launches=27,
        epilogue_launches=6,
        gather_bytes=12_582_912,
        sub=kl.SubQueue(free_ops=3),
    )
    base = kl.SmallMoe.price(
        m,
        p1_launches=22,
        shared_launches=14,
        routed_launches=27,
        epilogue_launches=7,
        gather_bytes=12_582_912,
    )
    naive = kl.SmallMoe.price(
        m,
        p1_launches=22,
        shared_launches=14,
        routed_launches=27,
        epilogue_launches=7,
        gather_bytes=12_582_912,
        sub=kl.SubQueue(serial_ops=4),
    )
    assert win.total_us < base.total_us < naive.total_us
    assert 0.35 <= naive.total_us - base.total_us <= 0.45
    assert 0.60 <= base.total_us - win.total_us <= 0.80
    with pytest.raises(ValueError, match="nonnegative"):
        kl.SubQueue(serial_ops=-1)


def test_prefix_store() -> None:
    """Strided 64 B/row/slice prefix store adds +5.38 us at B=8 and crosses over near live_r=4."""
    m = Machine()
    assert kl.PrefixStore(0, 4096, 64).cost(m) == 0.0
    contig = kl.PrefixStore(8, 4096, 1024).cost(m)
    strided8 = kl.PrefixStore(8, 4096, 64).cost(m)
    strided2 = kl.PrefixStore(2, 4096, 64).cost(m)
    assert 0.45 <= contig <= 0.55
    assert 5.60 <= strided8 <= 6.10
    assert 5.20 <= strided8 - contig <= 5.60
    assert strided2 - contig < 2.12 < strided8 - contig
    with pytest.raises(ValueError, match="nonnegative"):
        kl.PrefixStore(8, 4096, 0)


def test_moe_epilogue() -> None:
    """At B=8, contiguous epilogue beats baseline and strided 64 B store regresses past baseline."""
    m = Machine()
    win = kl.SmallMoe.price(
        m,
        p1_launches=22,
        shared_launches=14,
        routed_launches=27,
        gather_bytes=96_000_000,
        routed_bytes=100_663_296,
        aux_hbm_bytes=9_580_000,
        dm_copy_us=18.70,
        store=kl.PrefixStore(8, 4096, 1024),
    )
    base = kl.SmallMoe.price(
        m,
        p1_launches=22,
        shared_launches=14,
        routed_launches=27,
        gather_bytes=96_000_000,
        routed_bytes=100_663_296,
        aux_hbm_bytes=9_580_000,
        dm_copy_us=19.75,
        store=kl.PrefixStore(8, 4096, 1024),
    )
    strided = kl.SmallMoe.price(
        m,
        p1_launches=22,
        shared_launches=14,
        routed_launches=27,
        gather_bytes=96_000_000,
        routed_bytes=100_663_296,
        aux_hbm_bytes=9_580_000,
        dm_copy_us=14.55,
        store=kl.PrefixStore(8, 4096, 64),
    )
    assert win.total_us < base.total_us < strided.total_us


def test_wide_seam() -> None:
    """Hoisting 4 pages on a shared decode+prefill seam spills SRAM while 1-page ping-pong fits."""
    m = Machine()
    kv = 32 * 1025 * 2 * 2 * 256 * 2
    pure = kl.WideDecode(32, 1025, kv, layers=16, hoist_pages=4, seam_pages=0)
    pingpong = kl.WideDecode(32, 1025, kv, layers=16, hoist_pages=1, seam_pages=5)
    hoist4 = kl.WideDecode(32, 1025, kv, layers=16, hoist_pages=4, seam_pages=5)

    assert pure.seam_spill_us(m) == 0.0
    assert pingpong.seam_spill_us(m) == 0.0
    assert 2_000.0 <= hoist4.seam_spill_us(m) <= 2_600.0
    assert pingpong.cost(m) + 2_000.0 < hoist4.cost(m)
    with pytest.raises(ValueError, match="nonnegative"):
        kl.WideDecode(32, 1025, kv, hoist_pages=-1)


def test_moe_stage_costs_skips_pre_compaction_on_already_expanded_down_projections() -> None:
    """Rounded-up per-group row counts on routed down projections must not charge pre-compaction."""
    m = Machine(chips=4)
    in_4032 = 4032 * 1024 * 2
    out_336 = 336 * 4096 * 2
    pre_55, post_55 = kl.moe_stage_costs(
        m, 55, 73, 1024, 4096, in_4032, out_336, 2.0, 2.0, 16, 1.2, web=0.5
    )
    pre_58, post_58 = kl.moe_stage_costs(
        m, 58, 70, 1024, 4096, in_4032, out_336, 2.0, 2.0, 16, 1.2, web=0.5
    )
    pre_256, post_256 = kl.moe_stage_costs(
        m, 256, 32, 512, 4096, 8064 * 512 * 2, out_336, 2.0, 2.0, 16, 1.0, web=0.5
    )
    assert pre_55 == 0.0 and post_55 > 0.0
    assert pre_58 == 0.0 and post_58 == pytest.approx(post_55)
    assert pre_256 == 0.0 and post_256 > 0.0

    pre_gu, post_gu = kl.moe_stage_costs(
        m, 58, 70, 4096, 2048, 336 * 4096 * 2, 4032 * 2048 * 2, 2.0, 2.0, 16, 1.2, web=0.5
    )
    assert pre_gu > 0.0 and post_gu == 0.0
    pre_gu_m1, post_gu_m1 = kl.moe_stage_costs(
        m, 57, 1, 2048, 512, 8 * 2048 * 2, 57 * 512 * 2, 2.0, 2.0, 16, 1.0, web=1.0
    )
    assert pre_gu_m1 > 0.0 and post_gu_m1 == 0.0


def test_weight_repl_uses_onchip_broadcast_when_cheaper_and_narrow_proj_skips_reductions() -> None:
    """Large replicated weights use 1x gather + on-chip DMN broadcast; narrow_proj skips K>>N."""
    m = Machine()
    wdb, dma_u, bc_u = kl.weight_repl_fetch_us(m, 33_554_432, 33_554_432, 16, 1, 16, 512)
    assert wdb == 33_554_432
    assert bc_u > 0.0
    assert dma_u + bc_u < kl.tdma_slice_repl_read_us(m, 33_554_432, 16) * 0.25

    tiny_b, tiny_dma, tiny_bc = kl.weight_repl_fetch_us(m, 4096, 4096, 2, 1, 1, 512)
    assert tiny_b == 8192 and tiny_bc == 0.0 and tiny_dma > 0.0

    assert kl.narrow_proj_dmn_us(m, 11_010_048, 32_256, 16_384, 24, 1, 4) == 0.0
    assert kl.narrow_proj_dmn_us(m, 40_960, 1_310_720, 320, 10_240, 32, 2) > 10.0
