"""SGLang Mooncake tests cover adapter pointers/config, not RNGD DMA execution."""

from __future__ import annotations

import ctypes
from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import torch
from sglang.srt.mem_cache.storage.mooncake_store.mooncake_store import MooncakeStore

from furiosa_opt_sglang.mooncake import FuriosaHiCacheMooncake


class _Page:
    def __init__(self, size: int) -> None:
        self.bytes = bytearray(size)

    @contextmanager
    def access(self):
        yield memoryview(self.bytes)


class _Pages:
    buffer_bytes = 8

    def __init__(self, count: int) -> None:
        self.pages = [_Page(self.buffer_bytes) for _ in range(count)]

    def __len__(self) -> int:
        return len(self.pages)

    def buffer(self, index: int) -> _Page:
        return self.pages[index]


class _HostPool:
    page_size = 2
    page_num = 4

    def __init__(self) -> None:
        self.host_cache = _Pages(self.page_num)

    def _page_index(self, token_index: int) -> int:
        if token_index < 0 or token_index % self.page_size:
            raise ValueError("unaligned page")
        page = token_index // self.page_size
        if page >= self.page_num:
            raise ValueError("page outside pool")
        return page


class _Store:
    def __init__(self) -> None:
        self.put: tuple[list[str], list[int], list[int]] | None = None
        self.get: tuple[list[str], list[int], list[int]] | None = None

    def batch_is_exist(self, keys: list[str]) -> list[int]:
        return [0] * len(keys)

    def batch_put_from(self, keys: list[str], addresses: list[int], sizes: list[int]) -> list[int]:
        self.put = (keys, addresses, sizes)
        return [0] * len(keys)

    def batch_get_into(self, keys: list[str], addresses: list[int], sizes: list[int]) -> list[int]:
        self.get = (keys, addresses, sizes)
        return sizes


def _backend() -> tuple[FuriosaHiCacheMooncake, _HostPool, _Store]:
    backend = FuriosaHiCacheMooncake.__new__(FuriosaHiCacheMooncake)
    host_pool = _HostPool()
    store = _Store()
    backend._engine_host_pool = host_pool
    backend._page_format = "format"
    backend._registered_regions = []
    backend.config_prefix = None
    backend.mha_suffix = "2_1"
    backend.mla_suffix = "1"
    backend.is_mla_backend = False
    backend.should_split_heads = False
    backend._use_group_semantics = False
    backend.store = store
    return backend, host_pool, store


@pytest.mark.parametrize("is_set", [False, True])
def test_store_uses_the_registered_host_pages_directly(is_set: bool) -> None:
    backend, host_pool, store = _backend()
    keys = ["key-0", "key-1"]
    indices = torch.tensor([0, 1, 2, 3], dtype=torch.int64)

    succeeded = backend._transfer(keys, indices, is_set=is_set)

    assert succeeded == [True, True]
    recorded = store.put if is_set else store.get
    assert recorded is not None
    recorded_keys, addresses, sizes = recorded
    expected_addresses = [
        ctypes.addressof(ctypes.c_ubyte.from_buffer(page.bytes))
        for page in host_pool.host_cache.pages[:2]
    ]
    assert recorded_keys == ["key-0_2_1_rngd_format", "key-1_2_1_rngd_format"]
    assert addresses == expected_addresses
    assert sizes == [8, 8]


def test_store_key_uses_upstream_rank_namespace() -> None:
    backend, _, _ = _backend()
    backend.mha_suffix = "3_0"

    assert backend._keys(["prefix"]) == ["prefix_3_0_rngd_format"]


def test_store_rejects_non_page_shaped_host_indices() -> None:
    backend, _, _ = _backend()

    with pytest.raises(ValueError, match="consecutive token slots"):
        backend._host_page_indices(["key"], torch.tensor([0, 2], dtype=torch.int64))


def test_close_unregisters_every_region_and_retains_failures_for_retry() -> None:
    class Store:
        def __init__(self) -> None:
            self.calls: list[int] = []
            self.fail_address = 20

        def unregister_buffer(self, address: int) -> int:
            self.calls.append(address)
            return -1 if address == self.fail_address else 0

    backend, _, _ = _backend()
    store = Store()
    backend.store = store
    backend._registered_regions = [10, 20, 30]

    with pytest.raises(RuntimeError, match="unregister pinned host region"):
        backend.close()

    assert store.calls == [30, 20, 10]
    assert backend._registered_regions == [20]

    store.fail_address = -1
    backend.close()

    assert store.calls == [30, 20, 10, 20]
    assert backend._registered_regions == []


@pytest.mark.parametrize(
    ("protocol", "standalone", "error"),
    [("tcp", False, None), ("rdma", False, "protocol='tcp'"), ("tcp", True, "embedded")],
)
def test_mooncake_config_requires_tcp_embedded_storage(
    monkeypatch: pytest.MonkeyPatch, protocol: str, standalone: bool, error: str | None
) -> None:
    config = SimpleNamespace(protocol=protocol, standalone_storage=standalone)
    monkeypatch.setattr(MooncakeStore, "_load_config", lambda self, storage_config=None: config)
    backend = FuriosaHiCacheMooncake.__new__(FuriosaHiCacheMooncake)

    if error is None:
        assert backend._load_config() is config
    else:
        with pytest.raises(ValueError, match=error):
            backend._load_config()
