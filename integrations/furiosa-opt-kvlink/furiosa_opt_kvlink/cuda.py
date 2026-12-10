"""GPU memory as a dma-buf, through the CUDA driver API.

`cuMemGetHandleForAddressRange` exports a range of a CUDA allocation as a dma-buf on the open
NVIDIA kernel modules. The range starts and ends on `ALIGNMENT` boundaries. The call needs a
current CUDA context, which a thread has only once it called into CUDA: a framework that hands a
thread memory from its own pool makes none current, so `export` makes the device's primary
context current, the one frameworks allocate in.
"""

from __future__ import annotations

import ctypes as C
from typing import Final

# The granularity the driver exports at.
ALIGNMENT: Final = 2 << 20
_DMA_BUF_FD: Final = 1


def export(device: int, pointer: int, size: int) -> int:
    """The dma-buf of the `size` bytes at `pointer` in the memory of the CUDA device `device`; its
    owner closes it.

    Raises `ValueError` for a range off `ALIGNMENT` boundaries and `RuntimeError` when the driver
    refuses the export.
    """
    if pointer % ALIGNMENT or size % ALIGNMENT or size <= 0:
        raise ValueError(f"GPU memory is exported in whole {ALIGNMENT} byte units")
    driver = C.CDLL("libcuda.so.1")
    current = C.c_void_p()
    if driver.cuCtxGetCurrent(C.byref(current)) or not current:
        handle, primary = C.c_int(), C.c_void_p()
        code = (
            driver.cuInit(0)
            or driver.cuDeviceGet(C.byref(handle), device)
            or driver.cuDevicePrimaryCtxRetain(C.byref(primary), handle)
            or driver.cuCtxSetCurrent(primary)
        )
        if code:
            raise RuntimeError(f"making the context of CUDA device {device} current: error {code}")
    driver.cuMemGetHandleForAddressRange.argtypes = [
        C.c_void_p,
        C.c_uint64,
        C.c_size_t,
        C.c_int,
        C.c_ulonglong,
    ]
    dmabuf = C.c_int(-1)
    code: int = driver.cuMemGetHandleForAddressRange(
        C.byref(dmabuf), pointer, size, _DMA_BUF_FD, 0
    )
    if code or dmabuf.value < 0:
        raise RuntimeError(f"exporting GPU memory as a dma-buf failed with CUDA error {code}")
    return dmabuf.value
