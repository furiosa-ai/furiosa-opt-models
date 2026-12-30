"""HBM service and fluid traffic must account for the same sector transactions."""

import pytest
from test_fluid_contention import make_graph

from furiosa_opt_scheduler.cost.duration import duration
from furiosa_opt_scheduler.cost.fabric import simulate_fluid
from furiosa_opt_scheduler.cost.fabric_profile import ItemProfile
from furiosa_opt_scheduler.ir.mapping import Broadcast, Modulo, Pair, Stride, Symbol, contiguous_run
from furiosa_opt_scheduler.ir.visa.arms import write_burst
from furiosa_opt_scheduler.ir.visa.dma import lower_dma
from furiosa_opt_scheduler.ir.visa.schema import RawTensorOp, RawVisaShape
from furiosa_opt_scheduler.ir.visa.tu import lower_tu
from furiosa_opt_scheduler.ir.work import (
    ComputeUnit,
    Engine,
    Hbm,
    HbmDirection,
    Link,
    LinkKind,
    Sram,
    Ve,
)
from furiosa_opt_scheduler.machine import Machine, MemoryContention
from furiosa_opt_scheduler.result import Ok


def test_multicast_issue() -> None:
    machine = Machine()
    read = Hbm("read", 4096, 256, HbmDirection.READ, Engine.TDMA, replicas=32)
    profile = ItemProfile.of(read, machine)
    assert profile.dm_bytes == 131072
    assert profile.launch == profile.hold == machine.chip.dma.launch.interval
    assert duration(read, MemoryContention.UNCONTENDED, machine) == (
        profile.dm_bytes / machine.chip.hbm.multicast_rate + profile.launch
    )


def test_dm_fanout_linear() -> None:
    """DM->DM fanout scales linearly in written DM bytes rather than quadratically in fanout."""
    machine = Machine()
    f32 = Sram("f32", 5_505_024, 6, True, active_slices=336, fanout=32)
    f128 = Sram("f128", 22_020_096, 6, True, active_slices=336, fanout=128)
    d32 = duration(f32, MemoryContention.UNCONTENDED, machine).midpoint.microseconds
    d128 = duration(f128, MemoryContention.UNCONTENDED, machine).midpoint.microseconds
    assert 55.0 <= d32 <= 80.0
    assert 200.0 <= d128 <= 260.0
    assert 3.5 <= d128 / d32 <= 4.5


def test_hbm_multicast_written_bytes() -> None:
    """HBM->DM multicast follows DM bytes written and per-cluster fanout stream saturation."""
    machine = Machine()
    m64_small = Hbm("m1", 86_016, 1344, HbmDirection.READ, Engine.TDMA, 2, 8, 512, replicas=64)
    m256 = Hbm("m2", 86_016, 5376, HbmDirection.READ, Engine.TDMA, 2, 8, 512, replicas=256)
    m64_big = Hbm("m3", 344_064, 5376, HbmDirection.READ, Engine.TDMA, 2, 8, 512, replicas=64)
    d1 = duration(m64_small, MemoryContention.UNCONTENDED, machine).midpoint.microseconds
    d2 = duration(m256, MemoryContention.UNCONTENDED, machine).midpoint.microseconds
    d3 = duration(m64_big, MemoryContention.UNCONTENDED, machine).midpoint.microseconds
    assert 8.0 <= d1 <= 11.0
    assert 35.0 <= d2 <= 48.0
    assert 22.0 <= d3 <= 30.0


def test_strided_read() -> None:
    machine = Machine()
    read = Hbm("tile", 1 << 20, 32, HbmDirection.READ, Engine.TDMA)
    profile = ItemProfile.of(read, machine)
    assert profile.hbm_bytes == 4 << 20
    assert profile.hold == machine.chip.dma.launch.interval
    assert duration(read, MemoryContention.UNCONTENDED, machine) == (
        profile.hbm_bytes / machine.chip.hbm.gather + profile.launch
    )


@pytest.mark.parametrize("burst, sectors", [(256, 1), (320, 3), (704, 4), (1008, 5), (1344, 7)])
@pytest.mark.parametrize("contention", [MemoryContention.UNCONTENDED, MemoryContention.CONTENDED])
def test_write_sectors(burst: int, sectors: int, contention: MemoryContention) -> None:
    """A tail replaces one sector with a read and a write, regardless of prefix length."""
    machine = Machine()
    chip = machine.chip
    item = Hbm("store", burst * chip.slices, burst, HbmDirection.WRITE, Engine.TDMA)
    volume = sectors * chip.hbm.write_sector * chip.slices
    rate = chip.hbm.read_write if contention is MemoryContention.CONTENDED else chip.hbm.sequential
    expected = volume / rate.capped(chip.hbm.peak) + chip.dma.launch.interval
    assert duration(item, contention, machine) == expected
    assert ItemProfile.of(item, machine).hbm_bytes == volume


def test_split_burst() -> None:
    """A packed suffix spans all local rows but stops at a reordered axis."""
    row = Symbol(symbol="R", size=256)
    col = Symbol(symbol="C", size=5120)
    lane = Modulo(inner=col, modulo=80)
    block = Pair(left=row, right=lane)
    packed = Pair(left=Stride(inner=col, stride=80), right=block)
    src = Pair(left=Modulo(inner=row, modulo=16), right=lane)
    dst = Pair(
        left=Stride(inner=Modulo(inner=col, modulo=2560), stride=80),
        right=Modulo(inner=packed, modulo=block.allocated()),
    )
    burst = write_burst(
        RawVisaShape(mappings={"InSlice": src}),
        RawVisaShape(mappings={"InSlice": dst}),
        "Float8e4m3",
        1280,
    )
    assert burst == 1280
    assert contiguous_run(lane, Modulo(inner=packed, modulo=40)) == 40
    assert contiguous_run(block, Pair(left=lane, right=row)) == 1
    assert contiguous_run(Stride(inner=packed, stride=80), row) == 256


@pytest.mark.parametrize("source, channel", [("Sram", Engine.TDMA), ("Dram", Engine.PDMA)])
def test_gather_egress(source: str, channel: Engine) -> None:
    """Replicating shards sends only remote bytes and does not perform a peer swap."""
    chip = Symbol(symbol="C", size=2)
    lane = Symbol(symbol="X", size=655360)
    src = RawVisaShape(mappings={"Chip": chip, "InSlice": lane})
    dst = RawVisaShape(mappings={"Chip": Broadcast(size=2), "InSlice": Pair(left=chip, right=lane)})
    op = RawTensorOp.model_validate(
        {
            "dma_engine_type": channel.value,
            "args": {
                "input_buffer_type": source,
                "output_buffer_type": "Dram",
                "input_shape": src,
                "output_shape": dst,
                "input_element_type": "Int8",
            },
        }
    )
    items = lower_dma(op, "gather", 2)
    assert sum(isinstance(it, Hbm) for it in items) == int(source == "Sram")
    (link,) = [it for it in items if isinstance(it, Link)]
    assert (link.bytes_count, link.channel) == (lane.size, channel)
    if channel is Engine.TDMA:
        local = ItemProfile.of(items[0], Machine(chips=2))
        assert ItemProfile.of(link, Machine(chips=2)).locks & local.locks
    if channel is Engine.PDMA:
        machine = Machine(chips=2)
        bus = machine.interconnect
        assert duration(link, MemoryContention.UNCONTENDED, machine) == (
            lane.size / bus.collective_rate.capped(bus.peak) + bus.sync.interval
        )


def test_commit_bandwidth() -> None:
    """A Sub pass cannot commit more than eight bytes per slice per TCP cycle."""
    shape = RawVisaShape(region="Sram", mappings={"InSlice": Symbol(symbol="X", size=8192)})
    op = RawTensorOp.model_validate(
        {
            "args": {
                "output_element_type": "Float32",
                "output_shape": shape,
                "is_main_context": False,
                "ve_args": {"vau": {}},
            }
        }
    )
    (item,) = lower_tu(op, "store")
    assert isinstance(item, Ve)
    machine = Machine()
    cost = duration(item, MemoryContention.UNCONTENDED, machine)
    assert cost.lower.microseconds >= 8192 * 4 / (8 * machine.chip.tcp_clock) * 1e6


def test_collective_switch_hops() -> None:
    """Four-chip PCIe collectives use bidirectional switch rate and multi-hop sync overhead."""
    ag4 = Link("ag4", 8_257_536, 4, LinkKind.ALL_GATHER, Engine.PDMA)
    iv = duration(ag4, MemoryContention.UNCONTENDED, Machine(chips=4))
    assert 265.0 <= iv.lower.microseconds <= iv.upper.microseconds <= 300.0
    d2 = duration(
        Link("a2", 2_752_512, 2, LinkKind.ALL_TO_ALL),
        MemoryContention.UNCONTENDED,
        Machine(chips=2),
    )
    d4 = duration(
        Link("a4", 2_752_512, 4, LinkKind.ALL_TO_ALL),
        MemoryContention.UNCONTENDED,
        Machine(chips=4),
    )
    assert d4.lower > d2.lower and d4.upper > d2.upper


def test_gather_scatter_bank_contention() -> None:
    """Concurrent HBM Gather + Write incurs heavier bank contention than sequential Read + Write."""
    mach, size = Machine(), 32 * 1024 * 1024
    gather = Hbm("g", size, 256, HbmDirection.GATHER, Engine.TDMA, 1, 4, 256, pe_mask=0x0F)
    seq_rd = Hbm("r", size, 256, HbmDirection.READ, Engine.TDMA, 1, 4, 256, pe_mask=0x0F)
    scatter = Hbm("w", size, 256, HbmDirection.WRITE, Engine.TDMA, 1, 4, 256, pe_mask=0xF0)
    assert (
        duration(gather, MemoryContention.CONTENDED, mach).midpoint
        > duration(seq_rd, MemoryContention.CONTENDED, mach).midpoint
    )
    gw = simulate_fluid(make_graph((gather, scatter)), mach)
    rw = simulate_fluid(make_graph((seq_rd, scatter)), mach)
    assert isinstance(gw, Ok) and isinstance(rw, Ok)
    assert gw.value[1].midpoint > rw.value[1].midpoint * 1.35


def test_prefix_gather_list_cost_and_hold() -> None:
    """Prefix-list gathers price per-list plus per-entry walk and hold command issue."""
    mach = Machine()
    g16x32 = Hbm(
        "g1", 8_388_608, 16384, HbmDirection.GATHER, Engine.TDMA, 2, 8, 512, requests=512, lists=16
    )
    g16x1 = Hbm(
        "g2", 262_144, 16384, HbmDirection.GATHER, Engine.TDMA, 2, 8, 512, requests=16, lists=16
    )
    g1x32 = Hbm(
        "g3", 524_288, 16384, HbmDirection.GATHER, Engine.TDMA, 1, 1, 32, requests=32, lists=1
    )
    assert (
        24.0 <= duration(g16x32, MemoryContention.UNCONTENDED, mach).midpoint.microseconds <= 27.0
    )
    assert 13.5 <= duration(g16x1, MemoryContention.UNCONTENDED, mach).midpoint.microseconds <= 16.0
    assert 1.5 <= ItemProfile.of(g1x32, mach).hold.midpoint.microseconds <= 2.2
    ve = Ve("v", 1_000_000, 1, ComputeUnit.MAIN)
    res = simulate_fluid(make_graph((g16x32, ve)), mach)
    assert isinstance(res, Ok)
    assert res.value[0][1].start == ItemProfile.of(g16x32, mach).hold


def test_short_run_read_write_asymmetry() -> None:
    """Sub-beat reads use sub256 read rate; short writes scale without a 17.5 us floor."""
    mach = Machine()
    rd8 = Hbm("r8", 1_038_336, 8, HbmDirection.READ, Engine.TDMA, 2, 8, 416)
    rd_d = duration(rd8, MemoryContention.UNCONTENDED, mach).midpoint.microseconds
    assert 35.0 <= rd_d <= 45.0
    wr_small = Hbm("ws", 4096, 32, HbmDirection.WRITE, Engine.TDMA, 2, 2, 16)
    wr_med = Hbm("wm", 86_016, 64, HbmDirection.WRITE, Engine.TDMA, 2, 6, 336)
    assert (
        1.5 <= duration(wr_small, MemoryContention.UNCONTENDED, mach).midpoint.microseconds <= 5.5
    )
    assert (
        10.5 <= duration(wr_med, MemoryContention.UNCONTENDED, mach).midpoint.microseconds <= 12.5
    )


def test_read_run_length_monotonicity() -> None:
    """Straddling HBM reads scale monotonically with run length toward 256-byte aligned peak."""
    mach, vol = Machine(), 32 * 1024 * 1024
    eff: dict[int, float] = {}
    for burst in (48, 384, 1344, 5376):
        item = Hbm(f"r{burst}", vol, burst, HbmDirection.READ, Engine.TDMA)
        us = duration(item, MemoryContention.UNCONTENDED, mach).midpoint.microseconds
        eff[burst] = vol / (us * 1e-6) / 1e9
    assert eff[48] < eff[384] < eff[1344] < eff[5376]
    assert 870.0 <= eff[1344] <= 960.0
    assert 1180.0 <= eff[5376] <= 1280.0
