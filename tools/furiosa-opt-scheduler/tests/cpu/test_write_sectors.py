"""HBM service and fluid traffic must account for the same sector transactions."""

import pytest

from furiosa_opt_scheduler.cost.duration import duration
from furiosa_opt_scheduler.cost.fabric_profile import ItemProfile
from furiosa_opt_scheduler.ir.mapping import Modulo, Pair, Stride, Symbol, contiguous_run
from furiosa_opt_scheduler.ir.visa.arms import write_burst
from furiosa_opt_scheduler.ir.visa.schema import RawVisaShape
from furiosa_opt_scheduler.ir.work import Engine, Hbm, HbmDirection
from furiosa_opt_scheduler.machine import Machine, MemoryContention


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
