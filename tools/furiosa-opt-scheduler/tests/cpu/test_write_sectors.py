"""HBM service and fluid traffic must account for the same sector transactions."""

import pytest

from furiosa_opt_scheduler.cost.duration import duration
from furiosa_opt_scheduler.cost.fabric_profile import ItemProfile
from furiosa_opt_scheduler.ir.mapping import Broadcast, Modulo, Pair, Stride, Symbol, contiguous_run
from furiosa_opt_scheduler.ir.visa.arms import write_burst
from furiosa_opt_scheduler.ir.visa.dma import lower_dma
from furiosa_opt_scheduler.ir.visa.schema import RawTensorOp, RawVisaShape
from furiosa_opt_scheduler.ir.visa.tu import lower_tu
from furiosa_opt_scheduler.ir.work import Engine, Hbm, HbmDirection, Link, Ve
from furiosa_opt_scheduler.machine import Machine, MemoryContention


def test_multicast_issue() -> None:
    machine = Machine()
    read = Hbm("read", 4096, 256, HbmDirection.READ, Engine.TDMA, replicas=32)
    profile = ItemProfile.of(read, machine)
    assert profile.dm_bytes == 131072
    assert profile.launch == profile.hold == machine.chip.dma.launch.interval
    assert duration(read, MemoryContention.UNCONTENDED, machine) == (
        profile.dm_bytes / machine.chip.hbm.sequential + profile.launch
    )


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
            lane.size / bus.rate.capped(bus.peak) + bus.sync.interval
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
