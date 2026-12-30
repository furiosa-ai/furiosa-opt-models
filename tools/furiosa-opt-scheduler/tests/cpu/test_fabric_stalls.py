"""Fabric serialization and bank-conflict stall tests for fluid simulation."""

from __future__ import annotations

import pytest
from test_fluid_contention import FP8, make_graph

from furiosa_opt_scheduler.cost import duration, simulate_fluid
from furiosa_opt_scheduler.ir import work
from furiosa_opt_scheduler.ir.work import ComputeUnit, Engine, HbmDirection, MemorySpace
from furiosa_opt_scheduler.machine import Machine, MemoryContention
from furiosa_opt_scheduler.result import Ok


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
