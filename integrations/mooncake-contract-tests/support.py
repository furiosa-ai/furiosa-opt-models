from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

import furiosa_opt_engine as engine

PAGE_BYTES = 64
GLOBAL_SEGMENT_BYTES = 64 * 1024 * 1024


@dataclass
class PinnedPage:
    """Real engine pinned host pages and their corresponding HBM buffers."""

    device_pages: tuple[engine.HbmBuffer, ...]
    host_cache: engine.HostBufferPool

    @property
    def slots(self) -> int:
        return len(self.host_cache)


def open_device(pes: range) -> engine.Device:
    visible_chips = os.environ.get("FURIOSA_VISIBLE_CHIPS", "0")
    chip = int(visible_chips.split(",", maxsplit=1)[0])
    return engine.Device(engine.Placement([chip], pes))


def pinned_page(device: engine.Device, slots: int) -> PinnedPage:
    return PinnedPage(
        device_pages=tuple(engine.HbmBuffer(device, PAGE_BYTES) for _ in range(slots)),
        host_cache=engine.HostBufferPool(PAGE_BYTES, slots),
    )


def fill_slot(page: PinnedPage, index: int, value: int) -> None:
    view = page.host_cache.buffer(index).access()
    try:
        view[:] = bytes([value]) * PAGE_BYTES
    finally:
        view.release()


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


def write_vllm_mooncake_config(path: Path, master_address: str) -> None:
    path.write_text(
        json.dumps(
            {
                "metadata_server": "P2PHANDSHAKE",
                "master_server_address": master_address,
                "protocol": "tcp",
                "device_name": "",
                "mode": "embedded",
                "global_segment_size": GLOBAL_SEGMENT_BYTES,
                "local_buffer_size": 16 * 1024 * 1024,
                "tenant_id": "default",
            }
        )
    )
