"""SGLang Mooncake tests cover adapter pointers/config, not RNGD DMA execution."""

from __future__ import annotations

import ctypes
from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import torch
from sglang.srt.mem_cache.storage.mooncake_store.mooncake_store import MooncakeStore

import furiosa_opt_models as engine
from furiosa_opt_models.cache_transfer import PageLayout
from furiosa_opt_sglang.mooncake import FuriosaHiCacheMooncake


class _Page:
    def __init__(self, size: int) -> None:
        self.bytes = bytearray(size)
        self.active = 0

    @contextmanager
    def access(self):
        self.active += 1
        try:
            yield memoryview(self.bytes)
        finally:
            self.active -= 1


class _Pages:
    buffer_bytes = 8

    def __init__(self, count: int) -> None:
        self.pages = [_Page(self.buffer_bytes) for _ in range(count)]

    def __len__(self) -> int:
        return len(self.pages)

    def buffer(self, index: int) -> _Page:
        return self.pages[index]

    def regions(self) -> list[tuple[int, int]]:
        return [(0x1000, 16), (0x3000, 16)]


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
        self.values: dict[str, bytes] = {}
        self.host_cache: _Pages | None = None
        self.registered: list[tuple[int, int]] = []
        self.unregistered: list[int] = []
        self.fail_registration: int | None = None
        self.fail_unregistration: int | None = None

    def register_buffer(self, address: int, size: int) -> int:
        self.registered.append((address, size))
        return -1 if address == self.fail_registration else 0

    def unregister_buffer(self, address: int) -> int:
        self.unregistered.append(address)
        return -1 if address == self.fail_unregistration else 0

    def close(self) -> None:
        pass

    def _check_guards(self, addresses: list[int]) -> None:
        if self.host_cache is None:
            return
        pages = {
            ctypes.addressof(ctypes.c_ubyte.from_buffer(page.bytes)): page
            for page in self.host_cache.pages
        }
        assert all(pages[address].active > 0 for address in addresses)

    def batch_is_exist(self, keys: list[str]) -> list[int]:
        return [int(key in self.values) for key in keys]

    def batch_put_from(self, keys: list[str], addresses: list[int], sizes: list[int]) -> list[int]:
        self._check_guards(addresses)
        self.put = (keys, addresses, sizes)
        self.values.update(
            (key, ctypes.string_at(address, size))
            for key, address, size in zip(keys, addresses, sizes, strict=True)
        )
        return [0] * len(keys)

    def batch_get_into(self, keys: list[str], addresses: list[int], sizes: list[int]) -> list[int]:
        self._check_guards(addresses)
        self.get = (keys, addresses, sizes)
        for key, address, size in zip(keys, addresses, sizes, strict=True):
            ctypes.memmove(address, self.values[key], size)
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
    store.host_cache = host_pool.host_cache
    return backend, host_pool, store


def test_store_round_trips_registered_pages_while_holding_page_guards() -> None:
    backend, host_pool, store = _backend()
    keys = ["key-0", "key-1"]
    indices = torch.tensor([0, 1, 2, 3], dtype=torch.int64)
    expected = [bytes(range(1, 9)), bytes(range(11, 19))]
    for page, payload in zip(host_pool.host_cache.pages[:2], expected, strict=True):
        page.bytes[:] = payload

    assert backend._transfer(keys, indices, writing=True) == [True, True]
    put = store.put
    assert put is not None
    storage_keys, addresses, sizes = put
    expected_addresses = [
        ctypes.addressof(ctypes.c_ubyte.from_buffer(page.bytes))
        for page in host_pool.host_cache.pages[:2]
    ]
    assert storage_keys == ["key-0_2_1_rngd_format", "key-1_2_1_rngd_format"]
    assert addresses == expected_addresses
    assert sizes == [8, 8]
    assert [store.values[key] for key in storage_keys] == expected

    for page in host_pool.host_cache.pages[:2]:
        page.bytes[:] = bytes(8)
    assert backend._transfer(keys, indices, writing=False) == [True, True]
    assert [bytes(page.bytes) for page in host_pool.host_cache.pages[:2]] == expected
    assert store.get is not None
    assert store.get[1] == expected_addresses
    assert all(page.active == 0 for page in host_pool.host_cache.pages)


def test_failed_get_releases_page_guards() -> None:
    import torch
    from sglang.srt.mem_cache.hicache_storage import PoolName, PoolTransfer

    backend, host_pool, store = _backend()

    def short_get(_keys: list[str], addresses: list[int], _sizes: list[int]) -> list[int]:
        store._check_guards(addresses)
        return [0]

    store.batch_get_into = short_get
    transfer = PoolTransfer(
        name=PoolName.KV,
        keys=["key"],
        host_indices=torch.tensor([0, 1], dtype=torch.int64),
    )

    assert backend.batch_get_v2([transfer]) == {PoolName.KV: [False]}
    assert all(page.active == 0 for page in host_pool.host_cache.pages)


def _registration_backend() -> tuple[FuriosaHiCacheMooncake, _HostPool, _Store]:
    backend, host_pool, store = _backend()
    backend._engine_host_pool = None
    backend._page_format = None
    backend.storage_config = SimpleNamespace(tp_size=1, pp_size=1, attn_cp_size=1)
    host_pool.layout = "page_first"
    host_pool.storage_layout = PageLayout.of(
        [SimpleNamespace(spec=engine.decoder.cache.Spec.Paged([0], 2, 8), count=4)], 1
    )
    host_pool.layer_num = 1
    host_pool.dtype = "bf16"
    host_pool.start_layer = 0
    host_pool.end_layer = 0
    return backend, host_pool, store


def test_registers_and_unregisters_every_pinned_allocation() -> None:
    backend, host_pool, store = _registration_backend()

    backend._register_host_pool(host_pool)

    assert store.registered == [(0x1000, 16), (0x3000, 16)]
    assert backend._registered_regions == [0x1000, 0x3000]
    backend.close()
    assert store.unregistered == [0x3000, 0x1000]


def test_registration_keys_distinguish_equal_size_layer_order():
    first, first_pool, store = _registration_backend()
    second, second_pool, _ = _registration_backend()
    for backend, pool, layers in ((first, first_pool, [0, 2, 1]), (second, second_pool, [0, 1, 2])):
        pool.host_cache.buffer_bytes = 24
        pool.layer_num = 3
        pool.end_layer = 2
        pool.storage_layout = PageLayout.of(
            [SimpleNamespace(spec=engine.decoder.cache.Spec.Paged(layers, 2, 8), count=4)], 1
        )
        backend._register_host_pool(pool)
    key = first._keys(["same-model-and-block"])[0]
    store.values[key] = b"first-layout-page"
    second.store = store
    assert second._keys(["same-model-and-block"]) != [key]
    assert not second.exists("same-model-and-block")
    first.close()
    second.close()


def test_partial_registration_rolls_back_all_regions_and_preserves_failures() -> None:
    backend, host_pool, store = _registration_backend()
    store.fail_registration = 0x3000
    store.fail_unregistration = 0x1000

    with pytest.raises(RuntimeError, match="failed to register pinned host region 0x3000") as error:
        backend._register_host_pool(host_pool)

    assert store.registered == [(0x1000, 16), (0x3000, 16)]
    assert store.unregistered == [0x1000]
    assert backend._engine_host_pool is host_pool
    assert backend._registered_regions == [0x1000]
    assert any("rollback failed" in note for note in error.value.__notes__)

    store.fail_unregistration = None
    backend.close()
    assert store.unregistered == [0x1000, 0x1000]
    assert backend._registered_regions == []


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
