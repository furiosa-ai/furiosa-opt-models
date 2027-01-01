from __future__ import annotations

import threading
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest


def test_page_leases_cannot_be_reused_until_local_copy_finishes() -> None:
    from furiosa_opt_models.serving.staging import PageLeasePool

    leases = PageLeasePool(2)
    lease = leases.reserve([1])
    assert leases.try_acquire(2) is None
    leases.begin(lease, transport=False)
    with pytest.raises(RuntimeError, match="active"):
        leases.release(lease)
    leases.finish(lease, transport=False)
    leases.release(lease)
    assert leases.idle()


def test_manager_staging_release_is_atomic_when_a_ring_is_active() -> None:
    from furiosa_opt_sglang.disaggregation.staging import release_manager_staging

    buffers = [SimpleNamespace(idle=Mock(return_value=True), detach_cache=Mock()) for _ in range(2)]
    buffers[1].idle.return_value = False
    group = SimpleNamespace(close=Mock())
    manager = SimpleNamespace(
        _staging_group=group,
        _staging_ctx=SimpleNamespace(buffers=buffers, allocator=None),
    )

    with pytest.raises(RuntimeError, match="active page leases"):
        release_manager_staging(manager)

    for buffer in buffers:
        buffer.detach_cache.assert_not_called()
    group.close.assert_not_called()
    assert manager._staging_group is group


def test_manager_staging_release_closes_native_copy_bridge() -> None:
    from furiosa_opt_sglang.disaggregation.staging import release_manager_staging

    buffers = [SimpleNamespace(idle=Mock(return_value=True), detach_cache=Mock()) for _ in range(2)]
    group = SimpleNamespace(close=Mock())
    manager = SimpleNamespace(
        _staging_group=group,
        _staging_ctx=SimpleNamespace(buffers=buffers, allocator=None),
    )

    release_manager_staging(manager)

    for buffer in buffers:
        buffer.detach_cache.assert_called_once_with()
    group.close.assert_called_once_with()
    assert manager._staging_group is None


def test_cache_storage_lifecycle_releases_and_rebinds_transfer_manager(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import furiosa_opt_sglang.decoder.cache as cache_module

    class Storage:
        def __init__(self, spec, _device, count):
            self.spec = spec
            self.count = count
            self.layers = (object(),)

    monkeypatch.setattr(cache_module.engine.decoder, "Cache", Storage)
    spec = SimpleNamespace(layers=(0,))
    cache = object.__new__(cache_module.Cache)
    cache.pages = SimpleNamespace(specs=(spec,), spec=spec)
    cache.page_size = 4
    cache.size = 8
    cache.accelerator = object()
    old_storage = Storage(spec, cache.accelerator, 3)
    cache._storages = [old_storage]
    cache._layer_indices = {0: 0}
    cache._layers = ()
    observed: list[tuple[str, tuple[Storage, ...]]] = []
    manager = SimpleNamespace(
        release_cache=lambda pool: observed.append(("release", pool.storages)),
        attach_cache=lambda pool: observed.append(("attach", pool.storages)),
    )
    cache._transfer_manager = manager

    cache.storage = None
    assert observed == [("release", (old_storage,))]
    assert not cache.storages

    cache.allocate()
    assert observed[-1][0] == "attach"
    assert len(observed[-1][1]) == 1
    assert observed[-1][1][0] is not old_storage


def test_cache_refuses_to_drop_storage_when_transfer_release_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import furiosa_opt_sglang.decoder.cache as cache_module

    cache = object.__new__(cache_module.Cache)
    old_storage = object()
    cache._storages = [old_storage]
    cache._layer_indices = {}
    cache._layers = ()
    cache._transfer_manager = SimpleNamespace(
        release_cache=Mock(side_effect=RuntimeError("active transfer"))
    )

    with pytest.raises(RuntimeError, match="active transfer"):
        cache.storage = None

    assert cache.storages == (old_storage,)


def test_shared_staging_routes_page_copies_through_the_native_bridge(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import furiosa_opt_models.serving.staging as staging_module
    from furiosa_opt_models.serving.staging import LayerPageRoutes, PageStaging

    class HostPool:
        buffer_bytes = 16

        def __len__(self) -> int:
            return 2

        def regions(self) -> tuple[tuple[int, int], ...]:
            return ((0x1000, 32),)

    class Copies:
        def __init__(self, *_args: object, **_kwargs: object) -> None:
            self.submitted: list[tuple[list[tuple[int, list[tuple[int, int]]]], bool]] = []

        def copy_out(self, routes, _host):
            self.submitted.append((routes, True))
            return object()

        def copy_in(self, routes, _host):
            self.submitted.append((routes, False))
            return object()

    monkeypatch.setattr(staging_module, "PagePool", lambda *_args: HostPool())
    monkeypatch.setattr(staging_module, "PageCopies", Copies)
    cache = SimpleNamespace(spec=SimpleNamespace(layers=[0, 1]), count=4)
    layout = SimpleNamespace(
        buffer_bytes=16,
        layer_ranges=[[(0, 8), (8, 8)]],
    )
    device = SimpleNamespace(placement=SimpleNamespace(chips=(0,)))
    staging = PageStaging([cache], device, 2, layout=layout)
    routes = {layer: LayerPageRoutes([1, 2], [0, 1]) for layer in (0, 1)}

    _ = staging.copy_pages(routes, to_host=True)
    assert staging.copies.submitted == [([(0, [(0, 1)]), (1, [(0, 2)])], True)]
    _ = staging.copy_pages(routes, to_host=False)
    assert staging.copies.submitted[-1] == ([(0, [(0, 1)]), (1, [(0, 2)])], False)


@pytest.mark.parametrize(
    ("start", "size", "count", "page_bytes", "indices", "expected"),
    [
        (0x1000, 32, 2, 8, None, (0x1000, 0x1008)),
        (0x2000, 40, 2, 8, (3, 1), (0x2018, 0x2008)),
    ],
)
def test_staging_addresses_use_one_contiguous_region(
    start: int,
    size: int,
    count: int,
    page_bytes: int,
    indices: tuple[int, ...] | None,
    expected: tuple[int, ...],
) -> None:
    from furiosa_opt_sglang.disaggregation.staging import staging_page_addresses

    assert staging_page_addresses(start, size, count, page_bytes, indices) == expected


def test_staging_addresses_reject_pages_outside_the_registered_region() -> None:
    from furiosa_opt_sglang.disaggregation.staging import staging_page_addresses

    with pytest.raises(ValueError, match="exceed the registered region"):
        staging_page_addresses(0x1000, 16, 3, 8)
    with pytest.raises(ValueError, match="page IDs exceed"):
        staging_page_addresses(0x1000, 16, 1, 8, (2,))


def test_decode_scatter_keeps_the_host_page_until_dma_completes() -> None:
    from furiosa_opt_models.serving.staging import PageLeasePool
    from furiosa_opt_sglang.disaggregation.staging import submit_packed_cache_pages

    class Copy:
        finished = False
        waited = False

        def done(self) -> bool:
            return self.finished

        def wait(self) -> None:
            self.waited = True

    copy = Copy()
    leases = PageLeasePool(2)
    cache = SimpleNamespace(storages=[SimpleNamespace(spec=SimpleNamespace(layers=[1, 2]))])
    routes: list[tuple[dict[int, object], bool]] = []
    staging = SimpleNamespace(
        copy_pages=lambda pages, *, to_host: routes.append((pages, to_host)) or copy
    )
    handler = SimpleNamespace(_transfer_lock=threading.Lock(), _transfer_batches=set())
    request = SimpleNamespace(
        _staging_failed=False,
        req=SimpleNamespace(bootstrap_room="room"),
    )
    batch = submit_packed_cache_pages(
        handler, request, staging, cache, [7], [1], leases, to_host=False
    )
    handler._transfer_batches.add(batch)

    assert len(routes) == 1
    mapped, to_host = routes[0]
    assert not to_host
    assert set(mapped) == {1, 2}
    assert all(route.device_pages == (7,) for route in mapped.values())
    assert all(route.host_pages == (1,) for route in mapped.values())
    assert not batch.query()
    with pytest.raises(RuntimeError, match="active transfer"):
        leases.release(batch._reservation)
    copy.finished = True
    assert batch.query()
    assert copy.waited
    assert leases.idle()


def test_nixl_pages_remain_leased_until_remote_transfer_settles(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import furiosa_opt_sglang.disaggregation.nixl as nixl
    from furiosa_opt_models.serving.staging import PageLeasePool

    handle = object()
    cache = SimpleNamespace(
        storages=[SimpleNamespace(spec=SimpleNamespace(layers=[0, 1]))],
        pages=SimpleNamespace(chips=1, heads=2),
        page_size=16,
    )
    leases = PageLeasePool(2)
    copy = Mock()
    copy.wait.return_value = None
    staging = SimpleNamespace(
        page_bytes=16,
        capacity_pages=2,
        copy_pages=Mock(return_value=copy),
    )
    buffer = SimpleNamespace(
        attach_cache=Mock(return_value=staging),
        get_size=Mock(return_value=32),
        get_ptr=Mock(return_value=0x1000),
        lease_pool=leases,
    )
    agent = Mock()
    agent.get_xfer_descs.side_effect = lambda requests, _kind: requests.tolist()
    agent.initialize_xfer.return_value = handle
    agent.transfer.return_value = "DONE"
    manager = object.__new__(nixl.FuriosaNixlKVManager)
    manager.engine_cache = cache
    manager._staging_group = object()
    manager._staging_handles = {}
    manager._staging_handle_lock = threading.Lock()
    manager.decode_kv_args_table = {"peer": object()}
    manager.agent = agent

    settled = iter(((False, False), (True, False)))
    monkeypatch.setattr(
        nixl.NixlKVManager,
        "_await_handles",
        lambda _self, _handles, *, failure_seen: next(settled),
    )
    returned = manager.send_kvcache_staged(
        "peer", np.asarray([3]), 0x3000, 16, 0, 0, 1, 8, "done", buffer
    )

    assert returned is handle
    routes = staging.copy_pages.call_args.args[0]
    assert set(routes) == {0, 1}
    assert all(route.device_pages == (3,) for route in routes.values())
    assert not leases.idle()
    assert manager._await_handles([handle], failure_seen=False) == (False, False)
    assert not leases.idle()
    assert manager._await_handles([handle], failure_seen=False) == (True, False)
    assert leases.idle()


def test_mooncake_releases_pages_after_native_transfer_completion() -> None:
    import furiosa_opt_sglang.disaggregation.mooncake as mooncake
    from furiosa_opt_models.serving.staging import PageLeasePool

    cache = SimpleNamespace(
        storages=[SimpleNamespace(spec=SimpleNamespace(layers=[0, 1]))],
        pages=SimpleNamespace(chips=1, heads=2),
        page_size=16,
    )
    leases = PageLeasePool(2)
    copy = Mock()
    copy.wait.return_value = None
    staging = SimpleNamespace(page_bytes=16, copy_pages=Mock(return_value=copy))
    buffer = SimpleNamespace(
        attach_cache=Mock(return_value=staging),
        get_size=Mock(return_value=32),
        get_ptr=Mock(return_value=0x1000),
        lease_pool=leases,
    )
    manager = object.__new__(mooncake.FuriosaMooncakeKVManager)
    manager.engine_cache = cache
    manager._staging_group = object()
    manager.decode_kv_args_table = {"session": object()}
    manager._transfer_data = Mock(return_value=0)

    assert (
        manager.send_kvcache_staged("session", np.asarray([4]), 0x3000, 16, 0, 1, 8, [0, 1], buffer)
        == 0
    )

    manager._transfer_data.assert_called_once_with("session", [(0x1000, 0x3000, 16)])
    assert set(staging.copy_pages.call_args.args[0]) == {0, 1}
    assert leases.idle()
