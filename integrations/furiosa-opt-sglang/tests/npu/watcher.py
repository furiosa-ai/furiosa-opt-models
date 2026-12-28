"""An SGLang plugin that a test server loads to watch the host pages of the plugin's hierarchical
cache: each backup waits behind 1 GiB of scratch copies, so its pages stay in flight, and each
host-pool allocation logs how many of its pages held a copy and how many of those copies still
run, as a line of `allocations.jsonl` beside this file.
"""

from __future__ import annotations

import json
from itertools import cycle
from pathlib import Path
from typing import TYPE_CHECKING, Final, final

import furiosa_opt_models as engine

if TYPE_CHECKING:
    from collections.abc import Sequence

    import torch

    from furiosa_opt_sglang.cache import Cache, Pages
    from furiosa_opt_sglang.decoder import Decoder
    from furiosa_opt_sglang.paging import Limits
    from furiosa_opt_sglang.runner import Runner

SCRATCH: Final = 1 << 30


@final
class Recorder:
    """A device whose copies to host pages record their transfers, in submission order."""

    def __init__(self, device: engine.Device) -> None:
        self.device = device
        self.transfers: list[engine.Submitted] = []

    def to_host(
        self,
        pairs: Sequence[tuple[engine.Tensor[engine.device.Dram], engine.Tensor[engine.host.Dram]]],
    ) -> engine.Submitted:
        transfer = self.device.to_host(pairs)
        self.transfers.append(transfer)
        return transfer


def register() -> None:
    from furiosa_opt_sglang import offload, paging

    log = Path(__file__).with_name("allocations.jsonl")
    # Host page -> the transfers of the copies into it since it was last allocated.
    written: dict[int, list[engine.Submitted]] = {}
    # The device of each token pool lent, which its host tier's scratch copies run on.
    devices: list[engine.Device] = []
    scratch: list[tuple[engine.Tensor[engine.device.Dram], engine.Tensor[engine.host.Dram]]] = []
    host, tokens = offload.Host, paging.tokens
    init, alloc, backup = host.__init__, host.alloc, host.backup_from_device_all_layer

    def lend(runner: Runner, limits: Limits, decoder: Decoder, pages: Pages) -> Cache:
        devices.append(decoder.device)
        return tokens(runner, limits, decoder, pages)

    def initialize(
        self: offload.Host, cache: Cache, ratio: float, size: int, page_size: int
    ) -> None:
        init(self, cache, ratio, size, page_size)
        source = engine.Tensor.empty([SCRATCH], "uint8", device=devices[-1])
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
        recorder = Recorder(device)
        self.accelerator = recorder  # pyright: ignore[reportAttributeAccessIssue]
        try:
            backup(self, device_pool, host_indices, device_indices, io_backend)
        finally:
            self.accelerator = device
        # The backup copies the same runs of pages for each layer in turn.
        moved = offload.runs(
            offload.pages(device_indices, self.page_size),
            offload.pages(host_indices, self.page_size),
            self.chips,
        )
        assert len(recorder.transfers) == len(moved) * len(self.layers)
        for (_, first, length), transfer in zip(cycle(moved), recorder.transfers, strict=False):
            for page in range(first, first + length):
                written.setdefault(page, []).append(transfer)

    def allocate(self: offload.Host, need_size: int) -> torch.Tensor | None:
        indices = alloc(self, need_size)
        if indices is not None:
            earlier = [written.pop(page, []) for page in offload.pages(indices, self.page_size)]
            allocation = {
                "reused": sum(1 for transfers in earlier if transfers),
                "running": sum(1 for transfers in earlier if not all(t.done() for t in transfers)),
            }
            with log.open("a") as lines:
                print(json.dumps(allocation), file=lines)
        return indices

    paging.tokens = lend
    host.__init__ = initialize
    host.alloc = allocate
    host.backup_from_device_all_layer = watched
