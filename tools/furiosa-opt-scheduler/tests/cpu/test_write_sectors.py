"""HBM service and fluid traffic must account for the same sector transactions."""

import pytest

from furiosa_opt_scheduler.cost.duration import duration
from furiosa_opt_scheduler.cost.fabric_profile import ItemProfile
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
