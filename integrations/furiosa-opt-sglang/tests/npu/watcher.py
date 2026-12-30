"""Record host-page reuse after the hierarchical cache waits for earlier backups."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Final

import furiosa_opt_models as engine

if TYPE_CHECKING:
    import torch

    from furiosa_opt_sglang.decoder.cache import Cache

SCRATCH: Final = 1 << 30


def register() -> None:
    from furiosa_opt_sglang.decoder.cache.offload import adapter

    log = Path(__file__).with_name("allocations.jsonl")
    written = {}
    host = adapter.Host
    init, alloc = host.__init__, host.alloc

    def initialize(
        self: adapter.Host,
        cache: Cache,
        ratio: float,
        size: int,
        page_size: int,
        *,
        coalescing: bool = False,
    ) -> None:
        init(self, cache, ratio, size, page_size, coalescing=coalescing)
        device = cache.accelerator
        source = engine.Tensor.empty([SCRATCH], "uint8", device=device)
        target = engine.Tensor.empty([SCRATCH * cache.pages.chips], "uint8")
        submit = self.copier.copy_out

        def backup(pages, pool, **options):
            # Keep scratch owners in the closure until all the watched copies finish.
            device.to_host([(source, target)])
            copy = submit(pages, pool, **options)
            for page, _ in pages:
                written.setdefault(page, []).append(copy)
            return copy

        self.copier.copy_out = backup

    def allocate(self: adapter.Host, need_size: int) -> torch.Tensor | None:
        indices = alloc(self, need_size)
        if indices is not None:
            pages = {slot // self.page_size for slot in indices.tolist()}
            earlier = [written.pop(page, []) for page in pages]
            allocation = {
                "reused": sum(bool(copies) for copies in earlier),
                "running": sum(not all(copy.done() for copy in copies) for copies in earlier),
            }
            with log.open("a") as lines:
                print(json.dumps(allocation), file=lines)
        return indices

    host.__init__ = initialize
    host.alloc = allocate
