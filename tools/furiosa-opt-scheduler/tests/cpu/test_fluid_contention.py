"""TDD tests for conserved-work fluid fabric contention (`cost/fabric.py`)."""

from __future__ import annotations

import time
from dataclasses import replace

import pytest

from furiosa_opt_scheduler.cost import (
    Convergence,
    CycleError,
    Event,
    EventGraph,
    Fabric,
    Shape,
    duration,
    estimate_fluid,
    expand,
    floor,
    simulate_fluid,
)
from furiosa_opt_scheduler.ir import mapping as mp
from furiosa_opt_scheduler.ir import work
from furiosa_opt_scheduler.ir.rl import RlIr
from furiosa_opt_scheduler.ir.rl.schema import RlSchema
from furiosa_opt_scheduler.ir.schedule import ir as sc
from furiosa_opt_scheduler.ir.schedule import method as mt
from furiosa_opt_scheduler.ir.visa.ir import OpWork, VisaIr
from furiosa_opt_scheduler.ir.work import ComputeUnit, Engine, HbmDirection, LinkKind
from furiosa_opt_scheduler.machine import (
    Compiler,
    Duration,
    Interconnect,
    Interval,
    Machine,
    MemoryContention,
    Overhead,
    Rate,
)
from furiosa_opt_scheduler.result import Err, Ok

BF16 = mp.Scalar.BF16
FP8 = mp.Scalar.F8E4M3
ONE = mp.Broadcast(size=1)
CL2 = mp.Broadcast(size=2)


def make_graph(
    items: tuple[work.Item, ...],
    edges: tuple[tuple[int, int], ...] = (),
) -> EventGraph:
    """Builds an `EventGraph` from a tuple of hardware items and directed edges."""
    events = tuple(Event(sc.OpId(i), (), it) for i, it in enumerate(items))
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


def test_engine_enum_unchanged_and_four_fabrics_exposed() -> None:
    """CP stays a separate cursor outside `Engine`; all four shared fabrics are typed."""
    assert len(Engine) == 5
    assert {e.value for e in Engine} == {"Main", "Sub", "Tdma", "Pdma", "Pcie"}
    assert {f for f in Fabric} == {Fabric.HBM3, Fabric.DM_PORT, Fabric.SWITCH, Fabric.VE}


def test_empty_graph_returns_zero_converged() -> None:
    """Empty `EventGraph` simulates cleanly to empty spans and zero total."""
    res = simulate_fluid(EventGraph((), ()), Machine(), Interval.ZERO)
    assert isinstance(res, Ok)
    spans, total, conv = res.value
    assert spans == ()
    assert total == Interval.ZERO
    assert conv is Convergence.CONVERGED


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
def test_lone_item_matches_exact_uncontended_solo_duration(item: work.Item) -> None:
    """Invariant (a): every lone non-RW item matches exact uncontended solo duration."""
    mach, comp = Machine(chips=4), Compiler.ideal()
    res = simulate_fluid(make_graph((item,)), mach, Interval.ZERO, comp)
    assert isinstance(res, Ok)
    spans, total, conv = res.value
    solo = duration(item, MemoryContention.UNCONTENDED, mach, comp)
    assert conv is Convergence.CONVERGED
    assert len(spans) == 1
    assert spans[0].start == Interval.ZERO
    assert_interval_close(spans[0].end, solo)
    assert_interval_close(total, solo)


def test_lone_hbm_rw_item_uses_read_write_cap_and_extra_sync_adds_linearly() -> None:
    """Lone DRAM->DRAM `RW` item runs at `hbm.read_write`; `extra_sync` adds without scaling."""
    mach = Machine()
    rw_item = work.Hbm("rw", 33_554_432, 256, HbmDirection.RW, Engine.TDMA)
    res = simulate_fluid(make_graph((rw_item,)), mach, Interval.ZERO)
    assert isinstance(res, Ok)
    _, total, _ = res.value
    want_rw = duration(rw_item, MemoryContention.CONTENDED, mach)
    assert_interval_close(total, want_rw, tol_us=1e-4)

    rd_item = work.Hbm("rd", 16_777_216, 256, HbmDirection.READ, Engine.TDMA)
    sync = Interval(Duration(2.0), Duration(3.0))
    res_sync = simulate_fluid(make_graph((rd_item,)), mach, sync)
    assert isinstance(res_sync, Ok)
    want_sync = duration(rd_item, MemoryContention.UNCONTENDED, mach) + sync
    assert_interval_close(res_sync.value[1], want_sync)


def test_cp_issue_cursor_serializes_launch_and_gather_hold() -> None:
    """Separate CP cursor serializes launch and gather requests without double-counting."""
    mach = Machine()
    hbm_a = work.Hbm("a", 67_108_864, 256, HbmDirection.READ, Engine.TDMA)
    ve_b = work.Ve("b", 50_000_000, 2, ComputeUnit.SUB, dtype=BF16)
    res = simulate_fluid(make_graph((hbm_a, ve_b)), mach, Interval.ZERO)
    assert isinstance(res, Ok)
    spans, _, _ = res.value
    assert spans[0].start == Interval.ZERO
    assert_interval_close(spans[1].start, mach.chip.dma.launch.interval)

    big_gather = work.Hbm("g", 65_536, 256, HbmDirection.GATHER, Engine.TDMA, requests=20_000)
    dpe_c = work.Dpe("c", 64_000_000, BF16, ComputeUnit.MAIN, rows=64, uses_ve=False)
    res_g = simulate_fluid(make_graph((big_gather, dpe_c)), mach, Interval.ZERO)
    assert isinstance(res_g, Ok)
    g_spans, _, _ = res_g.value
    reqs_per_cl = 20_000 / mach.chip.clusters
    want_hold = mach.chip.dma.gather_base.interval + mach.chip.dma.gather_per_req * reqs_per_cl
    assert_interval_close(g_spans[1].start, want_hold, tol_us=1e-4)


def test_disjoint_engines_and_fabrics_overlap_fully() -> None:
    """Invariant (b): disjoint items run at full solo rate and hide the shorter item 100%."""
    mach, comp = Machine(), Compiler.ideal()
    long_hbm = work.Hbm("h", 128 * 1024 * 1024, 256, HbmDirection.READ, Engine.TDMA)
    short_ve = work.Ve("v", 200_000_000, 2, ComputeUnit.SUB, dtype=BF16)
    solo_h = duration(long_hbm, MemoryContention.UNCONTENDED, mach, comp)
    solo_v = duration(short_ve, MemoryContention.UNCONTENDED, mach, comp)
    assert solo_h.lower > solo_v.upper + mach.chip.dma.launch.interval.upper

    res = simulate_fluid(make_graph((long_hbm, short_ve)), mach, Interval.ZERO, comp)
    assert isinstance(res, Ok)
    spans, total, _ = res.value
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
    solo_d = duration(dpe, MemoryContention.UNCONTENDED, mach, comp)
    res_dv = simulate_fluid(make_graph((dpe, ve)), mach, Interval.ZERO, comp)
    assert isinstance(res_dv, Ok)
    assert_interval_close(res_dv.value[1], solo_d)


def test_hbm3_fluid_sharing_conserves_work_same_dir_and_rw_mix() -> None:
    """Invariant (c): concurrent HBM streams respect sequential/RW caps and conserve bytes."""
    mach = fast_link_machine()
    size_b = 128 * 1024 * 1024
    tdma_rd = work.Hbm("td_r", size_b, 256, HbmDirection.READ, Engine.TDMA)
    pdma_rd = work.Hbm("pd_r", size_b, 256, HbmDirection.READ, Engine.PDMA)
    pdma_wr = work.Hbm("pd_w", size_b, 256, HbmDirection.WRITE, Engine.PDMA)

    res_rr = simulate_fluid(make_graph((tdma_rd, pdma_rd)), mach, Interval.ZERO)
    res_rw = simulate_fluid(make_graph((tdma_rd, pdma_wr)), mach, Interval.ZERO)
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


def test_hbm3_time_localized_overlap_with_pcie_link() -> None:
    """Short PCIe `Link` slows a long `Hbm` only during overlap, not for its full lifetime."""
    mach = Machine(chips=4)
    long_rd = work.Hbm("rd", 256 * 1024 * 1024, 256, HbmDirection.READ, Engine.TDMA)
    short_link = work.Link("lk", 1_048_576, 4, LinkKind.PCIE, Engine.PDMA)
    solo_rd = duration(long_rd, MemoryContention.UNCONTENDED, mach)
    full_contended = duration(long_rd, MemoryContention.CONTENDED, mach)

    res = simulate_fluid(make_graph((long_rd, short_link)), mach, Interval.ZERO)
    assert isinstance(res, Ok)
    _, total, _ = res.value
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


def test_estimate_fluid_supports_visa_rl_and_compiler_debt() -> None:
    """`estimate_fluid` evaluates `VisaIr`, `RlIr`, and `Compiler.rngd()` debt cleanly."""
    mach, comp = Machine(), Compiler.rngd()
    ve_sub = work.Ve("op:0", 50_000_000, 2, ComputeUnit.SUB, dtype=BF16)
    visa = VisaIr(function="test::visa", chips=1, ops={sc.OpId(0): OpWork(items=(ve_sub,))})
    res_ideal = estimate_fluid(visa, Shape(()), mach, compiler=Compiler.ideal())
    res_rngd = estimate_fluid(visa, Shape(()), mach, compiler=comp)
    assert isinstance(res_ideal, Ok) and isinstance(res_rngd, Ok)
    assert res_rngd.value.total.midpoint > res_ideal.value.total.midpoint
    assert res_rngd.value.compiler_gap > Duration.ZERO

    cyc_graph = work.Graph(
        items=(
            work.Hbm("op:0", 65_536, 256, HbmDirection.READ, Engine.TDMA),
            work.Hbm("op:1", 65_536, 256, HbmDirection.WRITE, Engine.TDMA),
        ),
        edges=(work.Edge("op:0", "op:1", "raw"), work.Edge("op:1", "op:0", "war")),
    )
    rl = RlIr(
        schema=RlSchema.V1, function="test::cyc", chips=1, graph=cyc_graph, pe_text=(0,), tasks=1
    )
    res_cyc = estimate_fluid(rl, Shape(()), mach)
    assert isinstance(res_cyc, Err)
    assert isinstance(res_cyc.error, CycleError)


def test_dm_port_fluid_contention_and_slice_headroom() -> None:
    """Full-chip `Dpe` + `Hbm`/`Te` contend on `DM_PORT`; half-chip `Dpe` + `Hbm` has headroom."""
    mach, comp = Machine(), Compiler.ideal()
    full_dpe = work.Dpe("d_full", 256_000_000_000, FP8, ComputeUnit.MAIN, rows=64, uses_ve=False)
    half_dpe = work.Dpe(
        "d_half", 128_000_000_000, FP8, ComputeUnit.MAIN, rows=64, active_slices=256, uses_ve=False
    )
    hbm_rd = work.Hbm("h_rd", 512 * 1024 * 1024, 256, HbmDirection.READ, Engine.TDMA)
    sub_te = work.Te("t_sub", 1024 * 1024 * 1024, 8, BF16, unit=ComputeUnit.SUB)

    solo_full = duration(full_dpe, MemoryContention.UNCONTENDED, mach, comp)
    solo_half = duration(half_dpe, MemoryContention.UNCONTENDED, mach, comp)

    res_full = simulate_fluid(make_graph((full_dpe, hbm_rd)), mach, Interval.ZERO, comp)
    res_half = simulate_fluid(make_graph((half_dpe, hbm_rd)), mach, Interval.ZERO, comp)
    res_te = simulate_fluid(make_graph((full_dpe, sub_te)), mach, Interval.ZERO, comp)
    assert isinstance(res_full, Ok) and isinstance(res_half, Ok) and isinstance(res_te, Ok)

    assert res_full.value[1].midpoint > solo_full.midpoint * 1.02
    assert_interval_close(res_half.value[1], solo_half)
    assert res_te.value[1].midpoint > solo_full.midpoint * 1.05


def test_exclusive_switch_ve_dpe_and_tdma_link_occupancy() -> None:
    """`SWITCH`, `VE`, `DPE`, and TDMA-link `MAIN` enforce strict non-overlap."""
    mach = Machine(chips=2)
    pairs: tuple[tuple[work.Item, work.Item], ...] = (
        (
            work.Switch("s0", 4_194_304, 8, "Broadcast1", 8, 8192, ComputeUnit.MAIN, slice1=2),
            work.Switch("s1", 4_194_304, 8, "Broadcast1", 8, 8192, ComputeUnit.SUB, slice1=2),
        ),
        (
            work.Dpe("d_ve", 256_000_000, FP8, ComputeUnit.MAIN, rows=64),
            work.Ve("v_sub", 50_000_000, 2, ComputeUnit.SUB, dtype=BF16),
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
        (
            work.Link("l_tdma", 2_097_152, 2, LinkKind.CHIP_SYNC, Engine.TDMA),
            work.Dpe("d_main", 256_000_000, BF16, ComputeUnit.MAIN, rows=64, uses_ve=False),
        ),
    )
    for first, second in pairs:
        res = simulate_fluid(make_graph((first, second)), mach, Interval.ZERO)
        assert isinstance(res, Ok)
        s0, s1 = res.value[0]
        assert s1.start.lower >= s0.end.lower
        assert s1.start.upper >= s0.end.upper


def test_monotonicity_under_added_load() -> None:
    """Invariant (d): adding work or extra overlapping items never decreases total latency."""
    mach = fast_link_machine()
    base_items = (
        work.Hbm("a0", 32 * 1024 * 1024, 256, HbmDirection.READ, Engine.TDMA),
        work.Dpe("a1", 5_000_000_000, BF16, ComputeUnit.MAIN, rows=64, uses_ve=False),
    )
    base_res = simulate_fluid(make_graph(base_items), mach, Interval.ZERO)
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
        plus = simulate_fluid(make_graph((*base_items, extra)), mach, Interval.ZERO)
        assert isinstance(plus, Ok)
        tot = plus.value[1]
        assert tot.lower >= base_tot.lower
        assert tot.midpoint >= base_tot.midpoint
        assert tot.upper >= base_tot.upper

    heavier = (
        work.Hbm("a0", 64 * 1024 * 1024, 256, HbmDirection.READ, Engine.TDMA),
        base_items[1],
    )
    heavy_res = simulate_fluid(make_graph(heavier), mach, Interval.ZERO)
    assert isinstance(heavy_res, Ok)
    assert heavy_res.value[1].lower >= base_tot.lower
    assert heavy_res.value[1].upper >= base_tot.upper


def test_total_always_at_least_physical_floor() -> None:
    """Invariant (e): `simulate_fluid` and `estimate_fluid` always satisfy `total >= floor()`."""
    mach, comp = Machine(chips=2), Compiler.ideal()
    dm = sc.Dm(
        scalar=BF16,
        chip=ONE,
        cluster=CL2,
        slice=mp.Broadcast(size=8),
        element=mp.Pair(
            left=mp.Symbol(symbol="RowTile", size=64), right=mp.Symbol(symbol="H", size=128)
        ),
    )
    hbm = sc.Hbm(
        scalar=BF16,
        chip=ONE,
        element=mp.Pair(
            left=mp.Symbol(symbol="Row", size=256), right=mp.Symbol(symbol="H", size=128)
        ),
    )
    shape = Shape((("Row", 256),))
    items_cases: tuple[tuple[work.Item, ...], ...] = (
        (work.Hbm("op:0", 64 * 1024 * 1024, 256, HbmDirection.READ, Engine.TDMA),),
        (work.Dpe("op:0", 50_000_000_000, FP8, ComputeUnit.MAIN, rows=64),),
        (work.Ve("op:0", 2_000_000_000, 2, ComputeUnit.MAIN, dtype=BF16),),
        (work.Te("op:0", 512 * 1024 * 1024, 8, BF16),),
        (work.Link("op:0", 32 * 1024 * 1024, 2, LinkKind.PCIE, Engine.PDMA),),
        (
            work.Hbm("op:0", 32 * 1024 * 1024, 256, HbmDirection.READ, Engine.TDMA),
            work.Dpe("op:0", 20_000_000_000, FP8, ComputeUnit.MAIN, rows=64),
            work.Te("op:0", 64 * 1024 * 1024, 8, BF16, unit=ComputeUnit.SUB),
        ),
    )
    for leaves in items_cases:
        sched = sc.ScheduleIr(
            family="test::floor",
            chips=2,
            inputs=(sc.ValId(0),),
            outputs=(sc.ValId(1),),
            values={sc.ValId(0): hbm, sc.ValId(1): dm},
            body=(
                sc.Op(
                    id=sc.OpId(0),
                    op="Contract",
                    method=mt.DirectMethod(tu=ComputeUnit.MAIN),
                    args=(sc.Val(val=sc.ValId(0)),),
                    outs=(sc.ValId(1),),
                ),
            ),
        )
        visa = VisaIr(function="test::floor", chips=2, ops={sc.OpId(0): OpWork(items=leaves)})
        fl = floor(sched, visa, shape, mach)
        graph = expand(sched, visa, shape, machine=mach)
        sim_res = simulate_fluid(graph, mach, Interval.ZERO, comp)
        est_res = estimate_fluid(sched, shape, mach, visa=visa, compiler=comp)
        assert isinstance(sim_res, Ok) and isinstance(est_res, Ok)
        assert sim_res.value[1].lower >= fl.duration
        assert est_res.value.total.lower >= fl.duration


def test_dag_precedence_respected_and_cycles_rejected_with_err() -> None:
    """All `EventGraph.edges` are strictly respected; cycles return explicit `Err(CycleError)`."""
    mach = Machine()
    items = (
        work.Hbm("e0", 16 * 1024 * 1024, 256, HbmDirection.READ, Engine.TDMA),
        work.Dpe("e1", 5_000_000_000, BF16, ComputeUnit.MAIN, rows=64, uses_ve=False),
        work.Ve("e2", 100_000_000, 2, ComputeUnit.SUB, dtype=BF16),
        work.Hbm("e3", 16 * 1024 * 1024, 256, HbmDirection.WRITE, Engine.TDMA),
    )
    diamond_edges = ((0, 1), (0, 2), (1, 3), (2, 3))
    res = simulate_fluid(make_graph(items, diamond_edges), mach, Interval.ZERO)
    assert isinstance(res, Ok)
    spans = res.value[0]
    for src, dst in diamond_edges:
        assert spans[dst].start.lower >= spans[src].end.lower
        assert spans[dst].start.upper >= spans[src].end.upper

    for bad_edges in (((0, 0),), ((0, 1), (1, 0)), ((0, 1), (1, 2), (2, 0))):
        cyc = simulate_fluid(make_graph(items[:3], bad_edges), mach, Interval.ZERO)
        assert isinstance(cyc, Err)
        assert isinstance(cyc.error, CycleError)
        assert cyc.error.nodes


def test_scaling_2048_events_under_half_second() -> None:
    """`simulate_fluid` handles 2048 same-engine and 2048 mixed-pipeline events in `< 0.5s`."""
    mach = Machine()
    rd = work.Hbm("r", 65_536, 256, HbmDirection.READ, Engine.TDMA)
    same_graph = make_graph(tuple(rd for _ in range(2048)))

    t0 = time.monotonic()
    res_same = simulate_fluid(same_graph, mach, Interval.ZERO)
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
    res_mixed = simulate_fluid(make_graph(mixed_items, mixed_edges), mach, Interval.ZERO)
    dt_mixed = time.monotonic() - t1
    assert isinstance(res_mixed, Ok)
    assert len(res_mixed.value[0]) == 2048
    assert dt_mixed < 0.5, f"mixed-pipeline 2048 took {dt_mixed:.4f}s"
