"""An SGLang plugin that a test server loads to watch the host pages of the plugin's hierarchical
cache: each backup waits behind 1 GiB of scratch copies, so its pages stay in flight, and each
host-pool allocation logs how many of its pages held a copy and how many of those copies still
run, as a line of `allocations.jsonl` beside this file.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Final, TypeAlias, final

import furiosa_opt_models as engine

if TYPE_CHECKING:
    from collections.abc import Sequence

    import torch

    from furiosa_opt_sglang.decoder.cache import Cache

    # Each view of host pages, kept so that its key, its identity, names no other, and its pages.
    Views: TypeAlias = dict[int, tuple[engine.Tensor[engine.host.Dram], range]]

SCRATCH: Final = 1 << 30


@final
class Buffer:
    """A layer's host pages, which note in `views` the pages of each view taken of them."""

    def __init__(self, held: engine.Tensor[engine.host.Dram], views: Views) -> None:
        self.held = held
        self.views = views

    def __getitem__(self, pages: slice) -> engine.Tensor[engine.host.Dram]:
        view = self.held[pages]
        self.views[id(view)] = view, range(*pages.indices(self.held.shape[0]))
        return view


@final
class Recorder:
    """A device whose copies into `views` record their transfers in `written`, under the pages each
    writes."""

    def __init__(
        self, device: engine.Device, views: Views, written: dict[int, list[engine.Submitted]]
    ) -> None:
        self.device = device
        self.views = views
        self.written = written

    def to_host(
        self,
        pairs: Sequence[tuple[engine.Tensor[engine.device.Dram], engine.Tensor[engine.host.Dram]]],
    ) -> engine.Submitted:
        transfer = self.device.to_host(pairs)
        for _, target in pairs:
            _, pages = self.views[id(target)]
            for page in pages:
                self.written.setdefault(page, []).append(transfer)
        return transfer


def register() -> None:
    from furiosa_opt_sglang.decoder.cache import offload

    log = Path(__file__).with_name("allocations.jsonl")
    # Host page -> the transfers of the copies into it since it was last allocated.
    written: dict[int, list[engine.Submitted]] = {}
    scratch: list[tuple[engine.Tensor[engine.device.Dram], engine.Tensor[engine.host.Dram]]] = []
    host = offload.Host
    init, alloc, backup = host.__init__, host.alloc, host.backup_from_device_all_layer

    def initialize(
        self: offload.Host, cache: Cache, ratio: float, size: int, page_size: int
    ) -> None:
        init(self, cache, ratio, size, page_size)
        source = engine.Tensor.empty([SCRATCH], "uint8", device=cache.accelerator)
        scratch.append((source, engine.Tensor.empty([SCRATCH * cache.pages.chips], "uint8")))

    def watched(
        self: offload.Host,
        device_pool: Cache,
        host_indices: torch.Tensor,
        device_indices: torch.Tensor,
        io_backend: str,
    ) -> None:
        # The device runs copies in submission order, so this backup's pages wait behind it.
        device = self.accelerator
        _ = device.to_host(scratch[:1])
        held = self.kv_buffer
        views: Views = {}
        self.accelerator = Recorder(device, views, written)  # pyright: ignore[reportAttributeAccessIssue]
        self.kv_buffer = [Buffer(layer, views) for layer in held]
        try:
            backup(self, device_pool, host_indices, device_indices, io_backend)
        finally:
            self.accelerator, self.kv_buffer = device, held

    def allocate(self: offload.Host, need_size: int) -> torch.Tensor | None:
        indices = alloc(self, need_size)
        if indices is not None:
            pages = {slot // self.page_size for slot in indices.tolist()}
            earlier = [written.pop(page, []) for page in pages]
            allocation = {
                "reused": sum(1 for transfers in earlier if transfers),
                "running": sum(1 for transfers in earlier if not all(t.done() for t in transfers)),
            }
            with log.open("a") as lines:
                print(json.dumps(allocation), file=lines)
        return indices

    host.__init__ = initialize
    host.alloc = allocate
    host.backup_from_device_all_layer = watched
