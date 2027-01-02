"""Worker host buffers shared with vLLM storage tiers."""

from __future__ import annotations

from dataclasses import dataclass
from threading import Lock

from furiosa_opt_models.cache_transfer import PagePool


@dataclass(frozen=True, slots=True)
class FilePageSegment:
    """One layer page's location in an engine host buffer and vLLM chunk file."""

    host_offset: int
    page_bytes: int


@dataclass(frozen=True, slots=True)
class _Registration:
    cache: PagePool
    file_layout: tuple[FilePageSegment, ...]
    layout_fingerprint: str


_LOCK = Lock()
_POOLS: dict[str, _Registration] = {}


def register(
    engine_id: str,
    host: PagePool,
    file_layout: tuple[FilePageSegment, ...],
    layout_fingerprint: str,
) -> None:
    with _LOCK:
        if engine_id in _POOLS:
            raise RuntimeError(f"host cache is already registered for engine {engine_id!r}")
        if not file_layout:
            raise ValueError("vLLM filesystem layout needs at least one layer page")
        _POOLS[engine_id] = _Registration(host, file_layout, layout_fingerprint)


def get(engine_id: str) -> _Registration:
    with _LOCK:
        try:
            return _POOLS[engine_id]
        except KeyError as error:
            raise RuntimeError(
                f"engine host cache {engine_id!r} has not been registered"
            ) from error


def unregister(engine_id: str, host: PagePool) -> None:
    with _LOCK:
        registration = _POOLS.get(engine_id)
        if registration is not None and registration.cache is host:
            del _POOLS[engine_id]
