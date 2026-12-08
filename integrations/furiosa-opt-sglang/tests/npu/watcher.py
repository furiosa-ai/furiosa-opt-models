"""Watch whether the test server reallocates host pages while their backups are still in flight."""

from __future__ import annotations

import json
from pathlib import Path
from threading import Lock
from typing import TYPE_CHECKING, cast

from furiosa_opt_sglang import offload

if TYPE_CHECKING:
    import furiosa_opt_engine as engine
    from furiosa_opt_sglang.cache import Cache


class WatchedCopier:
    """Hold a host view until reallocation observes its pending backup."""

    def __init__(self, copier: engine.Copier, written: dict[int, engine.Copy]) -> None:
        self.copier = copier
        self.written = written
        self.held_views: dict[int, memoryview] = {}
        self.state_lock = Lock()
        self.copy_in = copier.copy_in

    def release_views(self, copy_ids: set[int] | None = None) -> None:
        with self.state_lock:
            if copy_ids is None:
                views = tuple(self.held_views.values())
                self.held_views.clear()
            else:
                views = tuple(
                    view
                    for copy_id in copy_ids
                    if (view := self.held_views.pop(copy_id, None)) is not None
                )
        for view in views:
            view.release()

    def shutdown(self) -> None:
        self.release_views()
        self.copier.shutdown()

    def copy_out(
        self,
        pages: list[tuple[int, list[tuple[int, int]]]],
        host: engine.HostBufferPool,
        *,
        coalesce: bool = False,
    ) -> engine.Copy:
        if not pages:
            return self.copier.copy_out(pages, host, coalesce=coalesce)
        view = host.buffer(pages[0][0]).access()
        try:
            copy = self.copier.copy_out(pages, host, coalesce=coalesce)
            with self.state_lock:
                self.held_views[id(copy)] = view
                for buffer_index, _ in pages:
                    self.written[buffer_index] = copy
        except BaseException:
            view.release()
            raise
        return copy


def register() -> None:
    log = Path(__file__).with_name("allocations.jsonl")
    written: dict[int, engine.Copy] = {}
    host = offload.Host
    init, destroy, wait_host_pages_locked = (
        host.__init__,
        host.destroy,
        host._wait_host_pages_locked,
    )

    def initialize(
        self: offload.Host,
        cache: Cache,
        ratio: float,
        size: int,
        page_size: int,
        *,
        coalescing: bool = False,
    ) -> None:
        init(self, cache, ratio, size, page_size, coalescing=coalescing)
        watcher = WatchedCopier(self.copier, written)
        self._watcher_copier = watcher
        self.copier = cast("engine.Copier", watcher)

    def destroy_and_release(self: offload.Host) -> None:
        watcher = getattr(self, "_watcher_copier", None)
        if watcher is not None:
            watcher.release_views()
        destroy(self)

    def wait(self: offload.Host, page_ids: tuple[int, ...]) -> None:
        watcher = self._watcher_copier
        with watcher.state_lock:
            earlier = [written.get(page) for page in page_ids]
            observed = [copy for copy in earlier if copy is not None]
            pending = sum(not copy.done() for copy in observed)
            copy_ids = {id(copy) for copy in observed}
        watcher.release_views(copy_ids)

        def record(phase: str) -> None:
            allocation = {
                "phase": phase,
                "reused": len(observed),
                "pending": pending,
                "running": sum(not copy.done() for copy in observed),
            }
            with log.open("a") as lines:
                print(json.dumps(allocation), file=lines, flush=True)

        record("waiting")
        try:
            wait_host_pages_locked(self, page_ids)
        except BaseException:
            record("failed")
            raise
        record("finished")
        with watcher.state_lock:
            for page in page_ids:
                written.pop(page, None)

    host.__init__ = initialize
    host.destroy = destroy_and_release
    host._wait_host_pages_locked = wait
