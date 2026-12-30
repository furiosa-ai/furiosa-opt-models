"""TDD tests for conserved-work fluid fabric contention (`cost/fabric.py`)."""

from __future__ import annotations

from dataclasses import replace

import pytest

from furiosa_opt_scheduler.cost import (
    Event,
    EventGraph,
    Fabric,
    duration,
    simulate_fluid,
)
from furiosa_opt_scheduler.ir import OpId, work
from furiosa_opt_scheduler.ir import mapping as mp
from furiosa_opt_scheduler.ir.work import ComputeUnit, Engine, HbmDirection, LinkKind
from furiosa_opt_scheduler.machine import (
    Duration,
    Interconnect,
    Interval,
    Machine,
    MemoryContention,
    Overhead,
    Rate,
)
from furiosa_opt_scheduler.result import Ok

BF16 = mp.Scalar.BF16
FP8 = mp.Scalar.F8E4M3
ONE = mp.Broadcast(size=1)
CL2 = mp.Broadcast(size=2)


def make_graph(
    items: tuple[work.Item, ...],
    edges: tuple[tuple[int, int], ...] = (),
) -> EventGraph:
    """Builds an `EventGraph` from a tuple of hardware items and directed edges."""
    events = tuple(Event(OpId(i), (), it) for i, it in enumerate(items))
    return EventGraph(events=events, edges=edges, memory=work.Memory())


def fast_link_machine() -> Machine:
    """Returns a `Machine` whose PDMA link rate matches HBM sequential rate for stress tests."""
    mach = Machine(chips=2)
    seq = mach.chip.hbm.sequential
    fast_ic = Interconnect(
        rate=Rate(seq.nominal, seq.tolerance, mach.chip.hbm.peak),
        peak=mach.chip.hbm.peak,
        sync=Overhead(Duration.ZERO, Duration.ZERO),
    )
    fast_dma = replace(
        mach.chip.dma,
        pdma_small_swap_threshold=0,
        pdma_hop_overhead_us=Overhead(Duration.ZERO, Duration.ZERO),
    )
    return replace(mach, chip=replace(mach.chip, dma=fast_dma), interconnect=fast_ic)


def assert_interval_close(got: Interval, want: Interval, tol_us: float = 1e-6) -> None:
    """Asserts two microsecond `Interval` values agree within `tol_us` on both endpoints."""
    assert abs(got.lower.microseconds - want.lower.microseconds) <= tol_us, (
        f"lower mismatch: {got.lower.microseconds} vs {want.lower.microseconds}"
    )
    assert abs(got.upper.microseconds - want.upper.microseconds) <= tol_us, (
        f"upper mismatch: {got.upper.microseconds} vs {want.upper.microseconds}"
    )


def test_fabric_engines() -> None:
    assert len(Engine) == 5
    assert {e.value for e in Engine} == {"Main", "Sub", "Tdma", "Pdma", "Pcie"}
    assert set(Fabric) == {Fabric.HBM3, Fabric.DM_PORT, Fabric.VE}


def test_empty_graph() -> None:
    """Empty `EventGraph` simulates cleanly to empty spans and zero total."""
    res = simulate_fluid(EventGraph((), ()), Machine())
    assert isinstance(res, Ok)
    spans, total = res.value
    assert spans == ()
    assert total == Interval.ZERO


@pytest.mark.parametrize(
    "item",
    [
        work.Dpe("dpe_fp8", 256_000_000, FP8, ComputeUnit.MAIN, rows=64),
        work.Dpe("dpe_bf16", 128_000_000, BF16, ComputeUnit.MAIN, rows=64, uses_ve=False),
        work.Dpe("dpe_half", 128_000_000, FP8, ComputeUnit.MAIN, rows=64, active_slices=256),
        work.Dpe(
            "dpe_fetch",
            256_000_000,
            FP8,
            ComputeUnit.MAIN,
            rows=64,
            fetch=work.Switch(
                "sw", 1_048_576, 8, "Broadcast1", 8, 2048, ComputeUnit.MAIN, slice1=2
            ),
        ),
        work.Ve("ve_main", 50_000_000, 2, ComputeUnit.MAIN, dtype=BF16),
        work.Ve("ve_sub", 50_000_000, 4, ComputeUnit.SUB, inter_slice=True, sfu_ops=2),
        work.Te("te_chip", 8_388_608, 8, BF16),
        work.Te("te_slice", 1_572_864, 1, BF16, slice_bytes=768),
        work.Hbm("hbm_rd", 16_777_216, 256, HbmDirection.READ, Engine.TDMA),
        work.Hbm("hbm_wr", 16_777_216, 256, HbmDirection.WRITE, Engine.TDMA),
        work.Hbm("hbm_gath", 4_194_304, 256, HbmDirection.GATHER, Engine.TDMA, requests=2048),
        work.Hbm("hbm_gath_cp", 65_536, 256, HbmDirection.GATHER, Engine.TDMA, requests=50_000),
        work.Hbm("hbm_mcast", 4_194_304, 256, HbmDirection.READ, Engine.TDMA, replicas=4),
        work.Hbm("hbm_pdma", 8_388_608, 256, HbmDirection.WRITE, Engine.PDMA),
        work.Sram("sram_fill", 1_048_576, 4, False, slice_bytes=2048, unit=ComputeUnit.SUB),
        work.Sram("sram_tdma", 4_194_304, 4, True, fanout=4),
        work.Switch("sw_b1", 2_097_152, 8, "Broadcast1", 8, 4096, ComputeUnit.MAIN, slice1=2),
        work.Switch("sw_cb", 1_048_576, 4, "CustomBroadcast", None, 2048, ComputeUnit.SUB),
        work.Link("link_pdma", 8_388_608, 4, LinkKind.PCIE, Engine.PDMA),
        work.Link("link_tdma", 655_360, 2, LinkKind.CHIP_SYNC, Engine.TDMA),
    ],
)
def test_solo_duration(item: work.Item) -> None:
    """Invariant (a): every lone non-RW item matches exact uncontended solo duration."""
    mach = Machine(chips=4)
    res = simulate_fluid(make_graph((item,)), mach)
    assert isinstance(res, Ok)
    spans, total = res.value
    solo = duration(item, MemoryContention.UNCONTENDED, mach)

    assert len(spans) == 1
    assert spans[0].start == Interval.ZERO
    assert_interval_close(spans[0].end, solo)
    assert_interval_close(total, solo)


def test_rw_cap() -> None:
    mach = Machine()
    rw_item = work.Hbm("rw", 33_554_432, 256, HbmDirection.RW, Engine.TDMA)
    res = simulate_fluid(make_graph((rw_item,)), mach)
    assert isinstance(res, Ok)
    _, total = res.value
    want_rw = duration(rw_item, MemoryContention.CONTENDED, mach)
    assert_interval_close(total, want_rw, tol_us=1e-4)


@pytest.mark.parametrize("reduce", [True, False])
def test_shared_vector(reduce: bool) -> None:
    """A contraction blocks independent Sub vector work only while using the shared VE."""
    array = work.Dpe("a", 2**31, BF16, ComputeUnit.MAIN, inter_slice=reduce, uses_ve=False)
    vector = work.Ve("b", 2**24, 1, ComputeUnit.SUB)
    result = simulate_fluid(make_graph((array, vector)), Machine())
    assert isinstance(result, Ok)
    (first, second), _ = result.value
    assert (first.end.midpoint <= second.start.midpoint) == reduce


def test_issue_cursor() -> None:
    """Separate CP cursor serializes launch and gather requests without double-counting."""
    mach = Machine()
    hbm_a = work.Hbm("a", 67_108_864, 256, HbmDirection.READ, Engine.TDMA)
    ve_b = work.Ve("b", 50_000_000, 2, ComputeUnit.SUB, dtype=BF16)
    res = simulate_fluid(make_graph((hbm_a, ve_b)), mach)
    assert isinstance(res, Ok)
    spans, _ = res.value
    assert spans[0].start == Interval.ZERO
    assert_interval_close(spans[1].start, mach.chip.dma.launch.interval)

    big_gather = work.Hbm("g", 65_536, 256, HbmDirection.GATHER, Engine.TDMA, requests=20_000)
    dpe_c = work.Dpe("c", 64_000_000, BF16, ComputeUnit.MAIN, rows=64, uses_ve=False)
    res_g = simulate_fluid(make_graph((big_gather, dpe_c)), mach)
    assert isinstance(res_g, Ok)
    g_spans, _ = res_g.value
    reqs_per_cl = 20_000 / mach.chip.clusters
    want_hold = mach.chip.dma.gather_base.interval + mach.chip.dma.gather_per_req * reqs_per_cl
    assert_interval_close(g_spans[1].start, want_hold, tol_us=1e-4)


def test_independent_engines() -> None:
    """Invariant (b): disjoint items run at full solo rate and hide the shorter item 100%."""
    mach = Machine()
    long_hbm = work.Hbm("h", 128 * 1024 * 1024, 256, HbmDirection.READ, Engine.TDMA)
    short_ve = work.Ve("v", 200_000_000, 2, ComputeUnit.SUB, dtype=BF16)
    solo_h = duration(long_hbm, MemoryContention.UNCONTENDED, mach)
    solo_v = duration(short_ve, MemoryContention.UNCONTENDED, mach)
    assert solo_h.lower > solo_v.upper + mach.chip.dma.launch.interval.upper

    res = simulate_fluid(make_graph((long_hbm, short_ve)), mach)
    assert isinstance(res, Ok)
    spans, total = res.value
    assert_interval_close(total, solo_h)
    assert_interval_close(spans[0].end - spans[0].start, solo_h)
    assert_interval_close(
        Interval(
            Duration(spans[1].end.lower.microseconds - spans[1].start.lower.microseconds),
            Duration(spans[1].end.upper.microseconds - spans[1].start.upper.microseconds),
        ),
        solo_v,
    )

    dpe = work.Dpe("d", 10_000_000_000, BF16, ComputeUnit.MAIN, rows=64, uses_ve=False)
    ve = work.Ve("v2", 100_000_000, 2, ComputeUnit.SUB, dtype=BF16)
    solo_d = duration(dpe, MemoryContention.UNCONTENDED, mach)
    res_dv = simulate_fluid(make_graph((dpe, ve)), mach)
    assert isinstance(res_dv, Ok)
    assert_interval_close(res_dv.value[1], solo_d)


def test_shared_hbm() -> None:
    """Invariant (c): concurrent HBM streams respect sequential/RW caps and conserve bytes."""
    mach = fast_link_machine()
    size_b = 128 * 1024 * 1024
    tdma_rd = work.Hbm("td_r", size_b, 256, HbmDirection.READ, Engine.TDMA)
    pdma_rd = work.Hbm("pd_r", size_b, 256, HbmDirection.READ, Engine.PDMA)
    pdma_wr = work.Hbm("pd_w", size_b, 256, HbmDirection.WRITE, Engine.PDMA)

    res_rr = simulate_fluid(make_graph((tdma_rd, pdma_rd)), mach)
    res_rw = simulate_fluid(make_graph((tdma_rd, pdma_wr)), mach)
    assert isinstance(res_rr, Ok) and isinstance(res_rw, Ok)
    tot_rr = res_rr.value[1]
    tot_rw = res_rw.value[1]

    hbm = mach.chip.hbm
    seq_hi = min(hbm.sequential.nominal * (1.0 + hbm.sequential.tolerance), hbm.peak)
    seq_lo = hbm.sequential.nominal * (1.0 - hbm.sequential.tolerance)
    assert tot_rr.lower.microseconds >= (2 * size_b / seq_hi) * 1e6 - 1e-6
    assert tot_rr.upper.microseconds >= (2 * size_b / seq_lo) * 1e6 - 1e-6

    solo_rd = duration(tdma_rd, MemoryContention.UNCONTENDED, mach)
    assert tot_rr.midpoint > solo_rd.midpoint * 1.8
    assert tot_rw.midpoint > tot_rr.midpoint * 1.6

    rw_hi = min(hbm.read_write.nominal * (1.0 + hbm.read_write.tolerance), hbm.peak)
    launch_slack = mach.chip.dma.launch.interval.upper.microseconds * 2.0
    assert tot_rw.lower.microseconds >= (2 * size_b / rw_hi) * 1e6 - launch_slack


def test_link_overlap() -> None:
    """Short PCIe `Link` slows a long `Hbm` only during overlap, not for its full lifetime."""
    mach = Machine(chips=4)
    long_rd = work.Hbm("rd", 256 * 1024 * 1024, 256, HbmDirection.READ, Engine.TDMA)
    short_link = work.Link("lk", 1_048_576, 4, LinkKind.PCIE, Engine.PDMA)
    solo_rd = duration(long_rd, MemoryContention.UNCONTENDED, mach)
    full_contended = duration(long_rd, MemoryContention.CONTENDED, mach)

    res = simulate_fluid(make_graph((long_rd, short_link)), mach)
    assert isinstance(res, Ok)
    _, total = res.value
    assert solo_rd.midpoint < total.midpoint < full_contended.midpoint

    hbm = mach.chip.hbm
    seq_hi = min(hbm.sequential.nominal * (1.0 + hbm.sequential.tolerance), hbm.peak)
    rw_hi = min(hbm.read_write.nominal * (1.0 + hbm.read_write.tolerance), hbm.peak)
    t_lk = duration(short_link, MemoryContention.UNCONTENDED, mach).lower.microseconds
    t_ln = mach.chip.dma.launch.interval.lower.microseconds
    lk_rate = short_link.bytes_count / (t_lk * 1e-6)
    bytes_during_overlap = (rw_hi - lk_rate) * (t_lk * 1e-6)
    rem_bytes = long_rd.bytes_count - bytes_during_overlap
    want_lo = t_ln + t_lk + (rem_bytes / seq_hi) * 1e6
    assert abs(total.lower.microseconds - want_lo) < 0.05


def test_large_flat_gather_overlaps_main_while_prefix_list_holds() -> None:
    """A 33.5 MB flat gather overlaps with concurrent Main; multi-list prefix gathers hold issue."""
    mach = Machine()
    main = work.Ve("main_8us", 512 * 16_384, 0, ComputeUnit.MAIN, dtype=BF16, linear_stages=2)
    flat_a = work.Hbm("g_flat0", 33_554_432, 16384, HbmDirection.GATHER, Engine.TDMA, lists=0)
    flat_b = work.Hbm(
        "g_flat1", 33_554_432, 16384, HbmDirection.GATHER, Engine.TDMA, requests=1, lists=1
    )
    multi = work.Hbm(
        "g_list", 8_388_608, 16384, HbmDirection.GATHER, Engine.TDMA, requests=512, lists=16
    )

    for flat in (flat_a, flat_b):
        res = simulate_fluid(make_graph((flat, main)), mach)
        assert isinstance(res, Ok)
        (g_span, m_span), _ = res.value
        assert m_span.start.midpoint.microseconds < 1.5
        assert m_span.end.midpoint < g_span.end.midpoint

    res_multi = simulate_fluid(make_graph((multi, main)), mach)
    assert isinstance(res_multi, Ok)
    _, m_held = res_multi.value[0]
    assert 24.5 <= m_held.start.midpoint.microseconds <= 27.0
