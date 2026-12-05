from __future__ import annotations

import os
from dataclasses import dataclass

from mooncake.store import MooncakeDistributedStore

import furiosa_opt_engine as engine

PAGE_BYTES = 64
GLOBAL_SEGMENT_BYTES = 64 * 1024 * 1024
LOCAL_BUFFER_BYTES = 16 * 1024 * 1024


@dataclass
class PinnedPage:
    """Real engine-pinned host pages and their corresponding HBM buffers."""

    device_pages: tuple[engine.HbmBuffer, ...]
    host_cache: engine.HostBufferPool

    @property
    def slots(self) -> int:
        return len(self.host_cache)


def open_device(pes: range) -> engine.Device:
    visible_chips = os.environ.get("FURIOSA_VISIBLE_CHIPS", "0")
    chip = int(visible_chips.split(",", maxsplit=1)[0])
    return engine.Device(engine.Placement([chip], pes))


def pinned_page(device: engine.Device, slots: int = 1) -> PinnedPage:
    return PinnedPage(
        device_pages=tuple(engine.HbmBuffer(device, PAGE_BYTES) for _ in range(slots)),
        host_cache=engine.HostBufferPool(PAGE_BYTES, slots),
    )


def fill(page: PinnedPage, value: int) -> None:
    fill_slot(page, 0, value)


def fill_slot(page: PinnedPage, index: int, value: int) -> None:
    view = page.host_cache.buffer(index).access()
    try:
        view[:] = bytes([value]) * PAGE_BYTES
    finally:
        view.release()


def contents(page: PinnedPage) -> bytes:
    return contents_slot(page, 0)


def contents_slot(page: PinnedPage, index: int) -> bytes:
    view = page.host_cache.buffer(index).access()
    try:
        return bytes(view)
    finally:
        view.release()


def host_to_device(page: PinnedPage, index: int) -> None:
    page.host_cache.buffer(index).to_hbm(page.device_pages[index]).wait()


def device_to_host(page: PinnedPage, index: int) -> None:
    page.device_pages[index].to_host(page.host_cache.buffer(index)).wait()


def open_store(master_address: str) -> MooncakeDistributedStore:
    """Connect a non-CUDA TCP client to the per-job metadata service."""
    store = MooncakeDistributedStore()
    try:
        result = store.setup(
            "127.0.0.1",
            "P2PHANDSHAKE",
            GLOBAL_SEGMENT_BYTES,
            LOCAL_BUFFER_BYTES,
            "tcp",
            "",
            master_address,
        )
        if result != 0:
            raise RuntimeError(f"Mooncake Store setup failed: {result}")
    except BaseException as setup_error:
        try:
            close_result = store.close()
            if close_result not in (None, 0):
                setup_error.add_note(f"Mooncake Store close failed: {close_result}")
        except BaseException as cleanup_error:
            setup_error.add_note(f"Mooncake Store close raised: {cleanup_error!r}")
        raise
    return store
