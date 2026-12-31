"""RNGD device memory as a dma-buf, which an RDMA NIC registers and then reads and writes
directly.

The kernel driver exposes a chip's DRAM in BAR4 from `DRAM` on, and exports a range of that BAR as
a dma-buf. A buffer the engine allocates is `engine.HbmBuffer.addr` bytes into the chip's DRAM, the
offset the runtime's own host stores use.
"""

from __future__ import annotations

import fcntl
import os
import struct
from dataclasses import dataclass
from typing import Final

# Where a chip's DRAM starts in its BAR4: the driver's own region precedes it.
DRAM: Final = 256 << 20
PAGE: Final = 4096
# `_IOWR('N', 1, struct { u64 offset; u64 size; s32 fd; } __packed)`: export a range of the BAR.
_REGION: Final = struct.Struct("<QQi")
_EXPORT: Final = (3 << 30) | (_REGION.size << 16) | (ord("N") << 8) | 1


@dataclass(frozen=True)
class Exported:
    """A dma-buf of whole pages around a range of a chip's memory."""

    dmabuf: int
    """The dma-buf's descriptor, which its owner closes."""
    offset: int
    """Where the range starts in the dma-buf."""
    length: int
    """Bytes the dma-buf spans."""


def export(chip: int, address: int, size: int) -> Exported:
    """The `size` bytes at `address` of `chip`'s DRAM as a dma-buf, rounded out to whole pages.

    Raises `OSError` when the driver refuses the range.
    """
    if address < 0 or size <= 0:
        raise ValueError("a range of device memory has a start and bytes")
    start = address - address % PAGE
    end = -(-(address + size) // PAGE) * PAGE
    bar = os.open(f"/dev/rngd/npu{chip}bar4", os.O_RDWR)
    try:
        reply = fcntl.ioctl(bar, _EXPORT, _REGION.pack(DRAM + start, end - start, -1))
    finally:
        os.close(bar)
    dmabuf: int = _REGION.unpack(reply)[2]
    if dmabuf < 0:
        raise OSError("the driver exported no dma-buf")
    return Exported(dmabuf, address - start, end - start)
