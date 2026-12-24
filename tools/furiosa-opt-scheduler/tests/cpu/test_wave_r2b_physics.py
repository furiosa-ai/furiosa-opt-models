"""RED-to-GREEN tests for Silicon Hardware Physics Laws (`A1–A20`) in production pricing."""

from __future__ import annotations

from types import MappingProxyType

from furiosa_opt_scheduler.cost.duration import duration
from furiosa_opt_scheduler.cost.events import Shape
from furiosa_opt_scheduler.cost.transfer_synth import synth_op_items, synth_transfer_items
from furiosa_opt_scheduler.ir import mapping as mp
from furiosa_opt_scheduler.ir import work
from furiosa_opt_scheduler.ir.schedule import ir as sc
from furiosa_opt_scheduler.ir.schedule import method as mt
from furiosa_opt_scheduler.ir.visa.ir import VisaIr
from furiosa_opt_scheduler.machine import Compiler, Duration, Machine, MemoryContention
from furiosa_opt_scheduler.optimization.csp import Optimal, solve_program
from furiosa_opt_scheduler.search.program import (
    EdgeDomain,
    EdgeId,
    MethodVars,
    Objective,
    ObjectiveMetric,
    Parameters,
    Precedence,
    Program,
    ResourceId,
    SegmentSpec,
    SequenceVars,
    ShiftScope,
    TensorVars,
    TilePriceCtx,
    Variables,
    price_edge,
    price_op,
)
from furiosa_opt_scheduler.search.space.operand import LayoutChoice
from furiosa_opt_scheduler.search.space.transfer import (
    TransferKind,
    TransferPlan,
    transfer_alternatives,
)

ONE = mp.Broadcast(size=1)
CL2 = mp.Broadcast(size=2)
BF16 = mp.Scalar.BF16


def sum_us(items: tuple[work.Item, ...], mach: Machine) -> float:
    """Sums uncontended midpoint microseconds across `items`."""
    return sum(duration(x, MemoryContention.UNCONTENDED, mach).midpoint.microseconds for x in items)


def test_law_a1_a12_a14_dm_to_hbm_256b_burst_alignment_cliff() -> None:
    """Only standalone sub-sector writes pay the calibrated small-write cliff."""
    mach, comp = Machine(), Compiler()
    aligned_2048 = work.Hbm(
        "aligned_2048", 2048 * 512, 2048, work.HbmDirection.WRITE, work.Engine.TDMA, 2, 8, 512
    )
    unaligned_2176 = work.Hbm(
        "unaligned_2176", 2176 * 512, 2176, work.HbmDirection.WRITE, work.Engine.TDMA, 2, 8, 512
    )
    d_aligned = duration(aligned_2048, MemoryContention.UNCONTENDED, mach).midpoint.microseconds
    d_2176 = duration(unaligned_2176, MemoryContention.UNCONTENDED, mach).midpoint.microseconds
    assert 0.8 <= d_aligned <= 2.5, f"expected 2048B aligned ~1-2 us, got {d_aligned:.2f}"
    rate = mach.chip.hbm.sequential.capped(mach.chip.hbm.peak)
    tail = (2 * mach.chip.hbm.write_sector / rate).midpoint.microseconds
    assert abs(d_2176 - d_aligned - 512 * tail) < 1e-9

    for burst, slices in ((80, 512), (136, 512), (64, 512), (8, 256)):
        cl = 2 if slices == 512 else 1
        pe = 8 if slices == 512 else 4
        bad = work.Hbm(
            f"bad_{burst}",
            burst * slices,
            burst,
            work.HbmDirection.WRITE,
            work.Engine.TDMA,
            cl,
            pe,
            slices,
        )
        good = work.Hbm(
            f"good_{burst}",
            256 * slices,
            256,
            work.HbmDirection.WRITE,
            work.Engine.TDMA,
            cl,
            pe,
            slices,
        )
        d_bad = duration(bad, MemoryContention.UNCONTENDED, mach).midpoint.microseconds
        d_good = duration(good, MemoryContention.UNCONTENDED, mach).midpoint.microseconds
        assert d_bad / d_good >= 10.0, f"burst={burst}B cliff too weak: {d_bad:.2f} vs {d_good:.2f}"

    s256, c1088, c1024 = (
        mp.Symbol(symbol="S", size=256),
        mp.Symbol(symbol="C", size=1088),
        mp.Symbol(symbol="C", size=1024),
    )
    dm_bad = sc.Dm(scalar=BF16, chip=ONE, cluster=CL2, slice=s256, element=c1088)
    hbm_bad = sc.Hbm(scalar=BF16, chip=ONE, element=mp.Pair(left=s256, right=c1088))
    dm_good = sc.Dm(scalar=BF16, chip=ONE, cluster=CL2, slice=s256, element=c1024)
    hbm_good = sc.Hbm(scalar=BF16, chip=ONE, element=mp.Pair(left=s256, right=c1024))
    ctx = TilePriceCtx(0, 0, "", 1, Shape(()), mach, comp)
    it_bad = synth_transfer_items(dm_bad, hbm_bad, mt.TdmaMethod(), "w", ({}, mach))
    it_good = synth_transfer_items(dm_good, hbm_good, mt.TdmaMethod(), "w", ({}, mach))
    p_bad = TransferPlan(TransferKind.DMA_COPY, None, it_bad)
    p_good = TransferPlan(TransferKind.DMA_COPY, None, it_good)
    c_bad = price_edge(p_bad, hbm_bad, ctx).duration.midpoint.microseconds
    c_good = price_edge(p_good, hbm_good, ctx).duration.midpoint.microseconds
    assert abs(c_bad - c_good - 256 * tail) < 1e-9


def test_law_a2_a17_a19_tdma_vs_switch_and_fanout_vs_hbm_multicast() -> None:
    """Laws A2/A17/A19: TDMA beats Switch<Sub,16,16>; high-fanout TDMA loses to HBM multicast."""
    mach, comp = Machine(), Compiler.rngd()
    sl_b = 2560
    sram_1to1 = work.Sram("tdma_1to1", sl_b * 256, 4, False, active_slices=256, cross_pe=True)
    sw_sub = work.Switch(
        "sw_sub",
        sl_b * 256,
        256,
        "Broadcast1",
        slice0=16,
        slice_bytes=sl_b,
        unit=work.ComputeUnit.SUB,
        slice1=16,
    )
    d_tdma = duration(sram_1to1, MemoryContention.UNCONTENDED, mach, comp).midpoint.microseconds
    d_sw = duration(sw_sub, MemoryContention.UNCONTENDED, mach, comp).midpoint.microseconds
    assert d_sw / d_tdma >= 5.0, f"A2 expected Switch/TDMA >=5x, got {d_sw:.2f}/{d_tdma:.2f}"

    e32k = mp.Symbol(symbol="E", size=32768)
    e2k = mp.Symbol(symbol="E", size=2048)
    dm_1 = sc.Dm(scalar=BF16, chip=ONE, cluster=ONE, slice=ONE, element=e32k)
    dm_4 = sc.Dm(scalar=BF16, chip=ONE, cluster=ONE, slice=mp.Broadcast(size=4), element=e32k)
    dm_1_small = sc.Dm(scalar=BF16, chip=ONE, cluster=ONE, slice=ONE, element=e2k)
    dm_64 = sc.Dm(scalar=BF16, chip=ONE, cluster=ONE, slice=mp.Broadcast(size=64), element=e2k)
    d_1to4 = sum_us(synth_transfer_items(dm_1, dm_4, mt.TdmaMethod(), "f4", ({}, mach)), mach)
    d_1to64 = sum_us(
        synth_transfer_items(dm_1_small, dm_64, mt.TdmaMethod(), "f64", ({}, mach)), mach
    )
    assert d_1to64 >= 2.2 * d_1to4, (
        f"A17 1->64 bank contention missing vs equal-output 1->4: {d_1to64:.2f} vs {d_1to4:.2f}"
    )

    s32 = mp.Symbol(symbol="S", size=32)
    dm_src16 = sc.Dm(scalar=BF16, chip=ONE, cluster=ONE, slice=s32, element=e2k)
    dm_dst16 = sc.Dm(
        scalar=BF16,
        chip=ONE,
        cluster=CL2,
        slice=mp.Pair(left=mp.Broadcast(size=8), right=s32),
        element=e2k,
    )
    d_t16 = sum_us(
        synth_transfer_items(dm_src16, dm_dst16, mt.TdmaMethod(), "b16", ({}, mach)), mach
    )
    d_m16 = sum_us(
        synth_transfer_items(dm_src16, dm_dst16, mt.HbmMulticastMethod(), "mc16", ({}, mach)), mach
    )
    assert d_t16 / d_m16 >= 4.0, f"A17 16x TDMA vs HbmMulticast: {d_t16:.2f}/{d_m16:.2f}"

    p64 = mp.Symbol(symbol="P", size=64)
    hbm_w = sc.Hbm(scalar=BF16, chip=ONE, element=mp.Pair(left=p64, right=e2k))
    dm_1pe = sc.Dm(scalar=BF16, chip=ONE, cluster=ONE, slice=p64, element=e2k)
    dm_4pe = sc.Dm(
        scalar=BF16,
        chip=ONE,
        cluster=ONE,
        slice=mp.Pair(left=mp.Broadcast(size=4), right=p64),
        element=e2k,
    )
    d_direct = sum_us(synth_transfer_items(hbm_w, dm_4pe, mt.TdmaMethod(), "dir", ({}, mach)), mach)
    it_load = synth_transfer_items(hbm_w, dm_1pe, mt.TdmaMethod(), "ld", ({}, mach))
    it_fan = synth_transfer_items(dm_1pe, dm_4pe, mt.TdmaMethod(), "fan", ({}, mach))
    d_two = sum_us((*it_load, *it_fan), mach)
    assert d_two / d_direct >= 3.0, f"A19 1->4 direct vs 2-step: {d_two:.2f}/{d_direct:.2f}"


def test_law_a3_replicated_dm_gather_rx_traffic_multiplier() -> None:
    """Law A3: Gather into R-broadcast DM multiplies HBM read bytes and requests by R."""
    mach, comp = Machine(), Compiler()
    g1 = work.Hbm(
        "g1",
        256 * 1024,
        256,
        work.HbmDirection.GATHER,
        work.Engine.TDMA,
        2,
        8,
        512,
        replicas=1,
        requests=512,
    )
    g32 = work.Hbm(
        "g32",
        256 * 1024,
        256,
        work.HbmDirection.GATHER,
        work.Engine.TDMA,
        2,
        8,
        512,
        replicas=32,
        requests=512,
    )
    d1 = duration(g1, MemoryContention.UNCONTENDED, mach).midpoint.microseconds
    d32 = duration(g32, MemoryContention.UNCONTENDED, mach).midpoint.microseconds
    assert d32 / d1 >= 8.0, f"A3 32x gather duration ratio too low: {d32:.2f} vs {d1:.2f}"

    hbm_src = sc.Hbm(
        scalar=BF16,
        chip=ONE,
        element=mp.Pair(
            left=mp.Symbol(symbol="I", size=128), right=mp.Symbol(symbol="D", size=1024)
        ),
    )
    elem_g = mp.Pair(left=mp.Symbol(symbol="I", size=16), right=mp.Symbol(symbol="D", size=512))
    s16 = mp.Symbol(symbol="S", size=16)
    dm_r1 = sc.Dm(scalar=BF16, chip=ONE, cluster=ONE, slice=s16, element=elem_g)
    dm_r32 = sc.Dm(
        scalar=BF16,
        chip=ONE,
        cluster=CL2,
        slice=mp.Pair(left=mp.Broadcast(size=16), right=s16),
        element=elem_g,
    )
    op = sc.Op(
        id=sc.OpId(0),
        op="Gather",
        method=mt.TdmaMethod(),
        args=(sc.Val(val=sc.ValId(0)),),
        outs=(sc.ValId(1),),
    )
    ctx = TilePriceCtx(0, 0, "", 1, Shape(()), mach, comp)
    visa = VisaIr("gather", 1, {})
    c1 = price_op(op, LayoutChoice({sc.ValId(0): hbm_src}, dm_r1), mt.TdmaMethod(), visa, ctx)
    c32 = price_op(op, LayoutChoice({sc.ValId(0): hbm_src}, dm_r32), mt.TdmaMethod(), visa, ctx)
    assert c32.duration.midpoint.microseconds / c1.duration.midpoint.microseconds >= 8.0
    it32 = synth_op_items(op, {sc.ValId(0): hbm_src}, dm_r32, mt.TdmaMethod(), ({}, mach))
    assert any(isinstance(it, work.Hbm) and it.replicas == 32 for it in it32)


def test_law_a5_a20_peer_tdma_vs_peer_pdma_and_4chip_hops() -> None:
    """Laws A5/A20: 2-chip DM Peer<Tdma> beats HBM Peer<Pdma> (~5.7 GB/s) + 37.5us/hop."""
    mach2 = Machine(chips=2)
    mach4 = Machine(chips=4)
    assert mach2.chip.dma.pdma_small_swap_bw.nominal <= 6.5e9
    assert 30.0 <= mach2.chip.dma.pdma_hop_overhead_us.nominal.microseconds <= 45.0

    tdma_640k = work.Link("p_tdma", 640_000, 2, work.LinkKind.CHIP_SYNC, channel=work.Engine.TDMA)
    tdma_512b = work.Link("p_tdma_s", 512, 2, work.LinkKind.CHIP_SYNC, channel=work.Engine.TDMA)
    pdma_640k = work.Link("p_pdma2", 640_000, 2, work.LinkKind.PCIE, channel=work.Engine.PDMA)
    pdma_4c = work.Link("p_pdma4", 640_000, 4, work.LinkKind.PCIE, channel=work.Engine.PDMA)
    hbm_pdma2 = work.Hbm("h_pdma2", 640_000, 256, work.HbmDirection.RW, work.Engine.PDMA)
    hbm_pdma4 = work.Hbm("h_pdma4", 640_000, 256, work.HbmDirection.RW, work.Engine.PDMA)

    d_t640 = duration(tdma_640k, MemoryContention.UNCONTENDED, mach2).midpoint.microseconds
    d_t512 = duration(tdma_512b, MemoryContention.UNCONTENDED, mach2).midpoint.microseconds
    d_p2 = duration(pdma_640k, MemoryContention.UNCONTENDED, mach2).midpoint.microseconds
    d_p4 = duration(pdma_4c, MemoryContention.UNCONTENDED, mach4).midpoint.microseconds
    d_hp2 = duration(hbm_pdma2, MemoryContention.UNCONTENDED, mach2).midpoint.microseconds
    d_hp4 = duration(hbm_pdma4, MemoryContention.UNCONTENDED, mach4).midpoint.microseconds

    assert 15.0 <= d_t640 <= 21.0, f"expected Peer<Tdma> 640KB ~17.5us, got {d_t640:.2f}"
    assert 10.0 <= d_t512 <= 14.0, f"expected Peer<Tdma> 512B ~12us, got {d_t512:.2f}"
    assert 95.0 <= d_p2 <= 130.0, f"expected Peer<Pdma> 640KB ~112.3us, got {d_p2:.2f}"
    assert d_p2 / d_t640 >= 5.5, f"expected Peer<Pdma>/Peer<Tdma> ~6.4x, got {d_p2 / d_t640:.2f}x"
    assert 60.0 <= (d_p4 - d_p2) <= 90.0, f"expected 4-chip hop delta ~75us, got {d_p4 - d_p2:.2f}"
    assert 95.0 <= d_hp2 <= 130.0 and 60.0 <= (d_hp4 - d_hp2) <= 90.0

    dm_c0 = sc.Dm(
        scalar=BF16,
        chip=mp.Symbol(symbol="C", size=2),
        cluster=CL2,
        slice=mp.Broadcast(size=32),
        element=mp.Symbol(symbol="E", size=5000),
    )
    dm_c1 = sc.Dm(
        scalar=BF16,
        chip=mp.Broadcast(size=2),
        cluster=CL2,
        slice=mp.Broadcast(size=32),
        element=mp.Symbol(symbol="E", size=5000),
    )
    sp = transfer_alternatives(dm_c0, dm_c1, Shape(()), mach2)
    assert any(p.kind is TransferKind.DMA_COPY for p in sp.items)


def test_law_a7_a9_a10_hbm_to_dm_strided_read_cliffs() -> None:
    """Laws A7/A9/A10: double-padded (~9GB/s), HbmChunk>DmKSlice (~4.8x), order mismatch (8B)."""
    mach, comp = Machine(), Compiler()
    ctx = TilePriceCtx(0, 0, "", 1, Shape(()), mach, comp)

    a12, b48, e1k = (
        mp.Symbol(symbol="A", size=12),
        mp.Symbol(symbol="B", size=48),
        mp.Symbol(symbol="E", size=1024),
    )
    hbm_dp = sc.Hbm(
        scalar=BF16,
        chip=ONE,
        element=mp.Pair(left=a12, right=mp.Pair(left=b48, right=e1k)),
    )
    dm_clean = sc.Dm(
        scalar=BF16,
        chip=ONE,
        cluster=mp.Stride(inner=a12, stride=6),
        slice=mp.Pair(left=mp.Modulo(inner=a12, modulo=6), right=b48),
        element=e1k,
    )
    dm_double_pad = sc.Dm(
        scalar=BF16,
        chip=ONE,
        cluster=mp.Padding(inner=a12, padding=16),
        slice=mp.Padding(inner=b48, padding=64),
        element=e1k,
    )
    p_clean = TransferPlan(
        TransferKind.DMA_COPY,
        None,
        synth_transfer_items(hbm_dp, dm_clean, mt.TdmaMethod(), "cl", ({}, mach)),
    )
    p_dp = TransferPlan(
        TransferKind.DMA_COPY,
        None,
        synth_transfer_items(hbm_dp, dm_double_pad, mt.TdmaMethod(), "dp", ({}, mach)),
    )
    d_clean = price_edge(p_clean, dm_clean, ctx).duration.midpoint.microseconds
    d_dp = price_edge(p_dp, dm_double_pad, ctx).duration.midpoint.microseconds
    assert d_dp / d_clean >= 30.0, f"A7 double-padded cliff missing: {d_dp:.2f} vs {d_clean:.2f}"

    k_sym = mp.Symbol(symbol="K", size=8192)
    r_sym = mp.Symbol(symbol="R", size=256)
    hbm_chunk128 = sc.Hbm(
        scalar=BF16,
        chip=ONE,
        element=mp.Pair(
            left=mp.Stride(inner=k_sym, stride=128),
            right=mp.Pair(left=r_sym, right=mp.Modulo(inner=k_sym, modulo=128)),
        ),
    )
    hbm_chunk512 = sc.Hbm(
        scalar=BF16,
        chip=ONE,
        element=mp.Pair(
            left=mp.Stride(inner=k_sym, stride=512),
            right=mp.Pair(left=r_sym, right=mp.Modulo(inner=k_sym, modulo=512)),
        ),
    )
    dm_k128 = sc.Dm(
        scalar=BF16,
        chip=ONE,
        cluster=mp.Stride(inner=k_sym, stride=4096),
        slice=mp.Modulo(inner=mp.Stride(inner=k_sym, stride=128), modulo=32),
        element=mp.Pair(left=r_sym, right=mp.Modulo(inner=k_sym, modulo=128)),
    )
    p_c128 = TransferPlan(
        TransferKind.DMA_COPY,
        None,
        synth_transfer_items(hbm_chunk128, dm_k128, mt.TdmaMethod(), "c128", ({}, mach)),
    )
    p_c512 = TransferPlan(
        TransferKind.DMA_COPY,
        None,
        synth_transfer_items(hbm_chunk512, dm_k128, mt.TdmaMethod(), "c512", ({}, mach)),
    )
    d_128 = price_edge(p_c128, dm_k128, ctx).duration.midpoint.microseconds
    d_512 = price_edge(p_c512, dm_k128, ctx).duration.midpoint.microseconds
    assert 3.0 <= (d_512 / d_128) <= 6.5, f"A9 strided chunk penalty: {d_512:.2f} vs {d_128:.2f}"

    m32, n64, s32 = (
        mp.Symbol(symbol="M", size=32),
        mp.Symbol(symbol="N", size=64),
        mp.Symbol(symbol="S", size=32),
    )
    dm_src = sc.Dm(
        scalar=BF16, chip=ONE, cluster=ONE, slice=s32, element=mp.Pair(left=m32, right=n64)
    )
    dm_match = sc.Dm(
        scalar=BF16,
        chip=ONE,
        cluster=CL2,
        slice=mp.Pair(left=mp.Broadcast(size=4), right=s32),
        element=mp.Pair(left=m32, right=n64),
    )
    dm_mismatch = sc.Dm(
        scalar=BF16,
        chip=ONE,
        cluster=CL2,
        slice=mp.Pair(left=mp.Broadcast(size=4), right=s32),
        element=mp.Pair(left=n64, right=m32),
    )
    p_ok = TransferPlan(
        TransferKind.HBM_MULTICAST,
        None,
        synth_transfer_items(dm_src, dm_match, mt.HbmMulticastMethod(), "ok", ({}, mach)),
    )
    p_mm = TransferPlan(
        TransferKind.HBM_MULTICAST,
        None,
        synth_transfer_items(dm_src, dm_mismatch, mt.HbmMulticastMethod(), "mm", ({}, mach)),
    )
    d_ok = price_edge(p_ok, dm_match, ctx).duration.midpoint.microseconds
    d_mm = price_edge(p_mm, dm_mismatch, ctx).duration.midpoint.microseconds
    assert d_mm / d_ok >= 8.0, f"A10 HbmMulticast order mismatch cliff: {d_mm:.2f} vs {d_ok:.2f}"


def test_law_a16_custom_broadcast_linear_ring_size_packets_and_solver_selection() -> None:
    """Law A16: CustomBroadcast scales linearly in ring_size * packets; solver avoids cliffs."""
    mach, comp = Machine(), Compiler()
    cb64 = work.Switch("cb64", 8192 * 64, 64, "CustomBroadcast", slice_bytes=8192)
    cb16 = work.Switch("cb16", 8192 * 64, 16, "CustomBroadcast", slice_bytes=8192)
    cb16_half = work.Switch("cb16_h", 4096 * 64, 16, "CustomBroadcast", slice_bytes=4096)

    d64 = duration(cb64, MemoryContention.UNCONTENDED, mach).midpoint.microseconds
    d16 = duration(cb16, MemoryContention.UNCONTENDED, mach).midpoint.microseconds
    d16_h = duration(cb16_half, MemoryContention.UNCONTENDED, mach).midpoint.microseconds
    assert 15.0 <= d64 <= 18.0, f"A16 CustomBroadcast ring=64 8KiB expected ~16.66us, got {d64:.2f}"
    assert 3.0 <= (d64 / d16) <= 4.5, f"A16 ring=64/16 expected ~4x, got {d64:.2f}/{d16:.2f}"
    assert 1.5 <= (d16 / d16_h) <= 2.3, f"A16 8KiB/4KiB expected ~2x, got {d16:.2f}/{d16_h:.2f}"

    ctx = TilePriceCtx(0, 0, "", 1, Shape(()), mach, comp)
    s256, c1088, c1024 = (
        mp.Symbol(symbol="S", size=256),
        mp.Symbol(symbol="C", size=1088),
        mp.Symbol(symbol="C", size=1024),
    )
    dm_bad = sc.Dm(scalar=BF16, chip=ONE, cluster=CL2, slice=s256, element=c1088)
    hbm_bad = sc.Hbm(scalar=BF16, chip=ONE, element=mp.Pair(left=s256, right=c1088))
    dm_good = sc.Dm(scalar=BF16, chip=ONE, cluster=CL2, slice=s256, element=c1024)
    hbm_good = sc.Hbm(scalar=BF16, chip=ONE, element=mp.Pair(left=s256, right=c1024))
    plan_bad = TransferPlan(
        TransferKind.DMA_COPY,
        None,
        synth_transfer_items(dm_bad, hbm_bad, mt.TdmaMethod(), "e_bad", ({}, mach)),
    )
    plan_good = TransferPlan(
        TransferKind.DMA_COPY,
        None,
        synth_transfer_items(dm_good, hbm_good, mt.TdmaMethod(), "e_good", ({}, mach)),
    )
    c_bad = price_edge(plan_bad, hbm_bad, ctx)
    c_good = price_edge(plan_good, hbm_good, ctx)

    op_ids = (sc.OpId(0), sc.OpId(1))
    seq_v = SequenceVars(
        folds=MappingProxyType({}),
        hoistable=frozenset(),
        shift_max=MappingProxyType({o: 0 for o in op_ids}),
        fold_of=MappingProxyType({o: None for o in op_ids}),
        segments=(SegmentSpec((), "", (0, 1), None),),
    )
    ed = EdgeDomain(
        EdgeId(0),
        sc.OpId(0),
        sc.OpId(1),
        sc.ValId(0),
        {(0, 0): (plan_bad, plan_good)},
        0,
        ShiftScope.NONE,
    )
    ten_v = TensorVars(
        MappingProxyType({o: (LayoutChoice({}, dm_good),) for o in op_ids}),
        (ed,),
    )
    meth_v = MethodVars(MappingProxyType({o: (mt.TdmaMethod(),) for o in op_ids}))
    zero_cost = price_edge(TransferPlan(TransferKind.DIRECT, None, ()), dm_good, ctx)
    prog = Program(
        Variables(op_ids, seq_v, ten_v, meth_v),
        Parameters(
            shapes=(Shape(()),),
            op_costs={o: {(0, 0, 0, False): (zero_cost,)} for o in op_ids},
            edge_costs={EdgeId(0): {(0, 0, 0, 0): (c_bad,), (0, 0, 0, 1): (c_good,)}},
            horizons=(c_bad.duration_ticks + 100,),
            resource_limits={int(r): 1_000_000_000 for r in ResourceId},
        ),
        (Precedence(0, 1, 0, 0, ShiftScope.NONE),),
        Objective(ObjectiveMetric.STEADY_STATE_PERIOD, (Duration.from_ticks(1),), scale=1),
    )
    out = solve_program(prog, budget=2.0)
    assert isinstance(out, Optimal)
    assert out.solution.tensor.edges[0] == 1
