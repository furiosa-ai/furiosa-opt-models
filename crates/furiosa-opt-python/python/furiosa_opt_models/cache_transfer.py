"""Compatibility facade over native cache plans and batched copies.

Layout, validation, tensor slicing and entry claims live in opt-models/Rust. Python keeps
framework I/O scopes and forwards each complete route batch through one native call.
"""

from __future__ import annotations

from collections.abc import Iterable
from threading import RLock
from typing import final

import furiosa_opt_models as models
from furiosa_opt_models.decoder.cache import PageCopies as _NativePageCopies
from furiosa_opt_models.decoder.cache import PageLayout, PagePlan, PageTransfer
from furiosa_opt_models.serving.cache_io import (
    PagePool,
    PageRoutes,
    PendingTransfer,
    settle,
    submit,
)

__all__ = [
    "PageCopies",
    "PageLayout",
    "PagePlan",
    "PagePool",
    "PageRoutes",
    "PageTransfer",
    "PendingTransfer",
    "settle",
    "submit",
]


@final
class PageCopies:
    """Serialize framework I/O scopes around the native cache batch interface."""

    def __init__(
        self,
        caches: Iterable[models.decoder.Cache],
        device: models.Device,
        *,
        layout: PageLayout | None = None,
    ) -> None:
        self._copies: _NativePageCopies | None = _NativePageCopies(
            list(caches), device, layout=layout
        )
        self.layout: PageLayout = self._copies.layout
        self.device: models.Device = device
        self._guard: RLock = RLock()

    def copy_in(
        self,
        pages: PageRoutes,
        host: PagePool,
        *,
        layer_id: int | None = None,
    ) -> PageTransfer:
        return self._submit(pages, host, layer_id, True)

    def copy_out(
        self,
        pages: PageRoutes,
        host: PagePool,
        *,
        layer_id: int | None = None,
    ) -> PageTransfer:
        return self._submit(pages, host, layer_id, False)

    def _submit(
        self, pages: PageRoutes, host: PagePool, layer_id: int | None, loading: bool
    ) -> PageTransfer:
        with self._guard, host.storage_access() as storage:
            copies = self._copies
            if copies is None:
                raise RuntimeError("cache page copies are shut down")
            operation = copies.copy_in if loading else copies.copy_out
            return operation(self.device, storage, len(host), list(pages), host, layer_id=layer_id)

    def shutdown(self) -> None:
        with self._guard:
            copies = self._copies
            if copies is None:
                return
            copies.shutdown()
            self._copies = None
