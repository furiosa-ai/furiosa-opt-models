"""Compatibility facade over native cache plans and batched copies.

Layout, validation, tensor slicing and entry claims live in opt-models/Rust. Python keeps
framework I/O scopes and forwards each complete route batch through one native call.
"""

from __future__ import annotations

from collections.abc import Iterable
from threading import RLock

import furiosa_opt_models as models
from furiosa_opt_models.decoder.cache import PageCopies as _NativePageCopies
from furiosa_opt_models.decoder.cache import PageLayout, PageTransfer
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
    "PagePool",
    "PageRoutes",
    "PageTransfer",
    "PendingTransfer",
    "settle",
    "submit",
]


class PageCopies:
    """Serialize framework I/O scopes around the native cache batch interface."""

    def __init__(
        self,
        caches: Iterable[models.decoder.Cache],
        device: models.Device,
        *,
        layout: PageLayout | None = None,
    ) -> None:
        self._copies = _NativePageCopies(list(caches), device, layout=layout)
        self.layout = self._copies.layout
        self.device = device
        self._guard = RLock()

    def copy_in(
        self,
        pages: PageRoutes,
        host: PagePool,
        *,
        coalesce: bool = False,
        layer_id: int | None = None,
    ) -> PageTransfer:
        return self._submit(pages, host, coalesce, layer_id, True)

    def copy_out(
        self,
        pages: PageRoutes,
        host: PagePool,
        *,
        coalesce: bool = False,
        layer_id: int | None = None,
    ) -> PageTransfer:
        return self._submit(pages, host, coalesce, layer_id, False)

    def _submit(
        self, pages: PageRoutes, host: PagePool, coalesce: bool, layer_id: int | None, loading: bool
    ) -> PageTransfer:
        if type(coalesce) is not bool:
            raise ValueError("coalescing must be a boolean")
        operation = self._copies.copy_in if loading else self._copies.copy_out
        with self._guard, host.storage_access():
            return operation(
                self.device, host._storage, len(host), list(pages), host, layer_id=layer_id
            )

    def shutdown(self) -> None:
        with self._guard:
            self._copies.shutdown()
