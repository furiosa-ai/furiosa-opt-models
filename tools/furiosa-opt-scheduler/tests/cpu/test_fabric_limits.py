from __future__ import annotations

import time

import pytest
from test_fluid_contention import BF16, FP8, assert_interval_close, fast_link_machine, make_graph

from furiosa_opt_scheduler.cost import CycleError, duration, simulate_fluid
from furiosa_opt_scheduler.cost.fabric_profile import Banks
from furiosa_opt_scheduler.ir import work
from furiosa_opt_scheduler.ir.work import ComputeUnit, Engine, HbmDirection, LinkKind, MemorySpace
from furiosa_opt_scheduler.machine import Machine, MemoryContention
from furiosa_opt_scheduler.result import Err, Ok


def test_dm_contention() -> None:
    """Full-chip `Dpe` + `Hbm`/`Te` contend on `DM_PORT`; half-chip `Dpe` + `Hbm` has headroom."""
    mach = Machine()
    full_dpe = work.Dpe("d_full", 256_000_000_000, FP8, ComputeUnit.MAIN, rows=64, uses_ve=False)
    half_dpe = work.Dpe(
        "d_half", 128_000_000_000, FP8, ComputeUnit.MAIN, rows=64, active_slices=256, uses_ve=False
    )
    hbm_rd = work.Hbm("h_rd", 512 * 1024 * 1024, 256, HbmDirection.READ, Engine.TDMA)
    sub_te = work.Te("t_sub", 1024 * 1024 * 1024, 8, BF16, unit=ComputeUnit.SUB)

    solo_full = duration(full_dpe, MemoryContention.UNCONTENDED, mach)
    solo_half = duration(half_dpe, MemoryContention.UNCONTENDED, mach)

    res_full = simulate_fluid(make_graph((full_dpe, hbm_rd)), mach)
    res_half = simulate_fluid(make_graph((half_dpe, hbm_rd)), mach)
    res_te = simulate_fluid(make_graph((full_dpe, sub_te)), mach)
    assert isinstance(res_full, Ok) and isinstance(res_half, Ok) and isinstance(res_te, Ok)

    assert res_full.value[1].midpoint > solo_full.midpoint * 1.02
    assert_interval_close(res_half.value[1], solo_half)
    assert_interval_close(res_te.value[0][0].end, solo_full)


@pytest.mark.parametrize("dwell,cycles", [(1, 1690), (4, 878), (32, 4462)])
def test_stride_stalls(dwell: int, cycles: int) -> None:
    assert 2 * Banks(4, 2048, dwell, 4).stall(8192) + 870 == cycles


@pytest.mark.parametrize("width,cycles", [(32, 1040), (16, 2616)])
def test_bank_priority(width: int, cycles: int) -> None:
    machine = Machine()
    main = work.Dpe(
        "dot",
        2_684_354_560,
        BF16,
        ComputeUnit.MAIN,
        fetch=work.Switch("x", 512 * 10240, 32, "Broadcast01", 1, 10240, slice1=32),
        commit_bytes=5120 * width,
    ).mapped(machine.chip, 8)
    sub = work.Ve("max", 512 * 65536, 1, ComputeUnit.SUB, True, fetch_bytes=262144)
    result = simulate_fluid(make_graph((sub, main)), machine)
    assert isinstance(result, Ok)
    reader, writer = result.value[0]
    for item, span, extra in ((main, writer, 0), (sub, reader, cycles)):
        solo = duration(item, MemoryContention.UNCONTENDED, machine)
        assert span.end.lower.microseconds - span.start.lower.microseconds == pytest.approx(
            solo.lower.microseconds
        )
        assert span.end.upper.microseconds - span.start.upper.microseconds == pytest.approx(
            solo.upper.microseconds + extra * 1e6 / machine.chip.core_clock
        )


def test_parallel_ports() -> None:
    machine = Machine()
    product = work.Dpe(
        "product", 2_852_126_720, BF16, ComputeUnit.MAIN, inter_slice=True, read_bytes=713_031_680
    )
    load = work.Hbm("load", 1_310_720, 20_480, HbmDirection.READ, Engine.TDMA, replicas=8)
    result = simulate_fluid(make_graph((product, load)), machine)
    assert isinstance(result, Ok)
    assert_interval_close(result.value[1], duration(product, MemoryContention.UNCONTENDED, machine))


def test_independent_networks() -> None:
    mach = Machine(chips=2)
    pairs: tuple[tuple[work.Item, work.Item], ...] = (
        (
            work.Switch("s0", 4_194_304, 8, "Broadcast1", 8, 8192, ComputeUnit.MAIN, slice1=2),
            work.Switch("s1", 4_194_304, 8, "Broadcast1", 8, 8192, ComputeUnit.SUB, slice1=2),
        ),
        (
            work.Dpe(
                "d_sw",
                256_000_000,
                FP8,
                ComputeUnit.MAIN,
                rows=64,
                fetch=work.Switch("f", 2_097_152, 8, "Broadcast1", 8, 4096, ComputeUnit.MAIN),
            ),
            work.Switch("s_tdma", 2_097_152, 8, "Broadcast1", 8, 4096, None),
        ),
        (
            work.Ve("v_inter", 50_000_000, 2, ComputeUnit.MAIN, inter_slice=True),
            work.Switch("s_sub", 2_097_152, 8, "Broadcast1", 8, 4096, ComputeUnit.SUB),
        ),
    )
    for first, second in pairs:
        res = simulate_fluid(make_graph((first, second)), mach)
        assert isinstance(res, Ok)
        s0, s1 = res.value[0]
        assert s1.start.lower < s0.end.lower
        assert s1.start.upper < s0.end.upper


def test_exclusive_resources() -> None:
    mach = Machine(chips=2)
    pairs: tuple[tuple[work.Item, work.Item], ...] = (
        (
            work.Dpe("d_ve", 256_000_000, FP8, ComputeUnit.MAIN, rows=64),
            work.Ve("v_sub", 50_000_000, 2, ComputeUnit.SUB, dtype=BF16),
        ),
        (
            work.Link("l_tdma", 2_097_152, 2, LinkKind.CHIP_SYNC, Engine.TDMA),
            work.Dpe("d_main", 256_000_000, BF16, ComputeUnit.MAIN, rows=64, uses_ve=False),
        ),
    )
    for first, second in pairs:
        res = simulate_fluid(make_graph((first, second)), mach)
        assert isinstance(res, Ok)
        s0, s1 = res.value[0]
        assert s1.start.lower >= s0.end.lower
        assert s1.start.upper >= s0.end.upper


def test_monotonicity() -> None:
    """Invariant (d): adding work or extra overlapping items never decreases total latency."""
    mach = fast_link_machine()
    base_items = (
        work.Hbm("a0", 32 * 1024 * 1024, 256, HbmDirection.READ, Engine.TDMA),
        work.Dpe("a1", 5_000_000_000, BF16, ComputeUnit.MAIN, rows=64, uses_ve=False),
    )
    base_res = simulate_fluid(make_graph(base_items), mach)
    assert isinstance(base_res, Ok)
    base_tot = base_res.value[1]

    extras: tuple[work.Item, ...] = (
        work.Hbm("b_hbm_rd", 32 * 1024 * 1024, 256, HbmDirection.READ, Engine.PDMA),
        work.Hbm("b_hbm_wr", 16 * 1024 * 1024, 256, HbmDirection.WRITE, Engine.PDMA),
        work.Hbm("b_same_eng", 8 * 1024 * 1024, 256, HbmDirection.READ, Engine.TDMA),
        work.Te("b_dm", 256 * 1024 * 1024, 8, BF16, unit=ComputeUnit.SUB),
        work.Ve("b_ve", 50_000_000, 2, ComputeUnit.SUB, dtype=BF16),
        work.Link("b_link", 4 * 1024 * 1024, 2, LinkKind.PCIE, Engine.PDMA),
    )
    for extra in extras:
        plus = simulate_fluid(make_graph((*base_items, extra)), mach)
        assert isinstance(plus, Ok)
        tot = plus.value[1]
        assert tot.lower >= base_tot.lower
        assert tot.midpoint >= base_tot.midpoint
        assert tot.upper >= base_tot.upper

    heavier = (
        work.Hbm("a0", 64 * 1024 * 1024, 256, HbmDirection.READ, Engine.TDMA),
        base_items[1],
    )
    heavy_res = simulate_fluid(make_graph(heavier), mach)
    assert isinstance(heavy_res, Ok)
    assert heavy_res.value[1].lower >= base_tot.lower
    assert heavy_res.value[1].upper >= base_tot.upper


def test_graph_precedence() -> None:
    """All `EventGraph.edges` are strictly respected; cycles return explicit `Err(CycleError)`."""
    mach = Machine()
    items = (
        work.Hbm("e0", 16 * 1024 * 1024, 256, HbmDirection.READ, Engine.TDMA),
        work.Dpe("e1", 5_000_000_000, BF16, ComputeUnit.MAIN, rows=64, uses_ve=False),
        work.Ve("e2", 100_000_000, 2, ComputeUnit.SUB, dtype=BF16),
        work.Hbm("e3", 16 * 1024 * 1024, 256, HbmDirection.WRITE, Engine.TDMA),
    )
    diamond_edges = ((0, 1), (0, 2), (1, 3), (2, 3))
    res = simulate_fluid(make_graph(items, diamond_edges), mach)
    assert isinstance(res, Ok)
    spans = res.value[0]
    for src, dst in diamond_edges:
        assert spans[dst].start.lower >= spans[src].end.lower
        assert spans[dst].start.upper >= spans[src].end.upper

    for bad_edges in (((0, 0),), ((0, 1), (1, 0)), ((0, 1), (1, 2), (2, 0))):
        cyc = simulate_fluid(make_graph(items[:3], bad_edges), mach)
        assert isinstance(cyc, Err)
        assert isinstance(cyc.error, CycleError)
        assert cyc.error.nodes


def test_event_scaling() -> None:
    """`simulate_fluid` handles 2048 same-engine and 2048 mixed-pipeline events in `< 0.5s`."""
    mach = Machine()
    rd = work.Hbm("r", 65_536, 256, HbmDirection.READ, Engine.TDMA)
    same_graph = make_graph(tuple(rd for _ in range(2048)))

    t0 = time.monotonic()
    res_same = simulate_fluid(same_graph, mach)
    dt_same = time.monotonic() - t0
    assert isinstance(res_same, Ok)
    assert len(res_same.value[0]) == 2048
    assert dt_same < 0.5, f"same-engine 2048 took {dt_same:.4f}s"

    dpe = work.Dpe("d", 100_000_000, BF16, ComputeUnit.MAIN, rows=64, uses_ve=False)
    ve = work.Ve("v", 20_000_000, 2, ComputeUnit.SUB, dtype=BF16)
    wr = work.Hbm("w", 65_536, 256, HbmDirection.WRITE, Engine.PDMA)
    mixed_items = tuple((rd, dpe, ve, wr)[i % 4] for i in range(2048))
    mixed_edges = tuple(
        edge
        for base in range(0, 2048, 4)
        for edge in ((base, base + 1), (base + 1, base + 2), (base + 2, base + 3))
    )
    t1 = time.monotonic()
    res_mixed = simulate_fluid(make_graph(mixed_items, mixed_edges), mach)
    dt_mixed = time.monotonic() - t1
    assert isinstance(res_mixed, Ok)
    assert len(res_mixed.value[0]) == 2048
    assert dt_mixed < 0.5, f"mixed-pipeline 2048 took {dt_mixed:.4f}s"


def test_vrf_write_serialization() -> None:
    """A two-stream DM Ve pass holds the register write path and serializes Sub register fills."""
    mach = Machine()
    ve = work.Ve("acc", 262_144, 2, ComputeUnit.MAIN, run=7, slice_ops=512, packets=64)
    fills: tuple[work.Item, ...] = (
        work.Sram("sram_fill", 1_048_576, 8, False, slice_bytes=2048, unit=ComputeUnit.SUB),
        work.Switch("sw_fill", 32_768, 32, "Broadcast01", 1, 64, ComputeUnit.SUB, slice1=32),
    )
    for fill in fills:
        res = simulate_fluid(make_graph((ve, fill)), mach)
        assert isinstance(res, Ok)
        s0, s1 = res.value[0]
        assert s1.start.lower >= s0.end.lower and s1.start.upper >= s0.end.upper


def test_same_slice_landing_stall() -> None:
    """DM-reading Main/Sub ops cannot complete ahead of an overlapping page-sized HBM landing."""
    mach = Machine()
    landing = work.Hbm(
        "wt", 44_040_192, 5376, HbmDirection.READ, Engine.TDMA, 2, 8, 512, pe_mask=0xFF
    )
    fill = work.Sram("fill", 5_505_024, 8, False, slice_bytes=10_752, unit=ComputeUnit.SUB)
    gelu = work.Ve("gelu", 4_194_304, 1, ComputeUnit.MAIN, fetch_bytes=16_128, commit_bytes=64_512)
    for op in (fill, gelu):
        res = simulate_fluid(make_graph((landing, op)), mach)
        assert isinstance(res, Ok)
        assert res.value[0][1].end.upper >= res.value[0][0].end.upper
    d_land = work.Hbm(
        "lo", 22_020_096, 5376, HbmDirection.READ, Engine.TDMA, 1, 4, 256, pe_mask=0x0F
    )
    d_fill = work.Sram(
        "hi", 2_752_512, 4, False, slice_bytes=10_752, unit=ComputeUnit.SUB, pe_mask=0xF0
    )
    res_d = simulate_fluid(make_graph((d_land, d_fill)), mach)
    assert isinstance(res_d, Ok) and res_d.value[0][1].end.upper < res_d.value[0][0].end.upper


def test_trf_bank_conflict_stall() -> None:
    """Main 64-B TRF reads across >4 rows/bank stall Sub to_trf; <=4 rows or 32 B do not."""
    mach = Machine()

    def fill(mask: int = 0) -> work.Sram:
        return work.Sram(
            "f", 16_777_216, 8, False, slice_bytes=32_768, unit=ComputeUnit.SUB,
            pe_mask=mask, target=MemorySpace.TRF,
        )  # fmt: skip

    def dpe(rows: int, width: int, mask: int = 0) -> work.Dpe:
        return work.Dpe(
            "d", 1_073_741_824, FP8, ComputeUnit.MAIN, uses_ve=False,
            trf_rows_per_bank=rows, trf_read_bytes=width, pe_mask=mask,
        )  # fmt: skip

    solo = duration(fill(), MemoryContention.UNCONTENDED, mach)
    bad = dpe(16, 64)
    res_bad = simulate_fluid(make_graph((fill(), bad)), mach)
    assert isinstance(res_bad, Ok)
    s0 = res_bad.value[0][0]
    stall = s0.end.lower.microseconds - s0.start.lower.microseconds - solo.lower.microseconds
    assert stall == pytest.approx(
        duration(bad, MemoryContention.UNCONTENDED, mach).lower.microseconds - 0.2, rel=0.1
    )
    for ok_dpe in (dpe(4, 64), dpe(16, 32), dpe(16, 64, 0x0F)):
        res_ok = simulate_fluid(make_graph((ok_dpe, fill(0xF0 if ok_dpe.pe_mask else 0))), mach)
        assert isinstance(res_ok, Ok)
        s1 = res_ok.value[0][1]
        assert s1.end.lower.microseconds - s1.start.lower.microseconds == pytest.approx(
            solo.lower.microseconds
        ) and s1.end.upper.microseconds - s1.start.upper.microseconds == pytest.approx(
            solo.upper.microseconds
        )
