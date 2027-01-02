from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import furiosa_opt_models as engine
from furiosa_opt_models.cache_transfer import PagePool

PAGE_BYTES = 64
GLOBAL_SEGMENT_BYTES = 64 * 1024 * 1024


@dataclass
class PinnedPage:
    """Real engine pinned host pages and their corresponding HBM buffers."""

    device: engine.Device
    device_pages: tuple[engine.Tensor[engine.device.Dram], ...]
    host_cache: PagePool

    @property
    def slots(self) -> int:
        return len(self.host_cache)


def pinned_page(device: engine.Device, slots: int) -> PinnedPage:
    return PinnedPage(
        device=device,
        device_pages=tuple(
            engine.Tensor.empty([PAGE_BYTES], "uint8", device=device) for _ in range(slots)
        ),
        host_cache=PagePool(PAGE_BYTES, slots),
    )


def fill_slot(page: PinnedPage, index: int, value: int) -> None:
    with page.host_cache.buffer(index).access() as view:
        view[:] = bytes([value]) * PAGE_BYTES


def contents_slot(page: PinnedPage, index: int) -> bytes:
    with page.host_cache.buffer(index).access() as view:
        return bytes(view)


def host_to_device(page: PinnedPage, index: int) -> None:
    page.device.to_device([(page.host_cache.buffer(index).tensor, page.device_pages[index])]).wait()


def device_to_host(page: PinnedPage, index: int) -> None:
    page.device.to_host([(page.device_pages[index], page.host_cache.buffer(index).tensor)]).wait()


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
