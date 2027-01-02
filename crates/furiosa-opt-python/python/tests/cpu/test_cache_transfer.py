"""CPU contracts exercise native layout plans without allocating an NPU cache."""

from __future__ import annotations

import hashlib
import json
from contextlib import contextmanager
from types import SimpleNamespace

import pytest

import furiosa_opt_models as engine
from furiosa_opt_models import cache_transfer as bridge


def layout(specs=None, counts=None, chips=2):
    if specs is None:
        specs = [
            engine.decoder.cache.Spec.Paged([3, 0], 2, 8),
            engine.decoder.cache.Spec.Recurrent([2], 16),
        ]
    return bridge.PageLayout.from_specs(specs, counts or [4] * len(specs), chips)


def plan_fields(plans):
    return [
        {
            "group": plan.group,
            "layer_index": plan.layer_index,
            "layer_id": plan.layer_id,
            "entry": plan.entry,
            "host_offset": plan.host_offset,
            "byte_length": plan.byte_length,
        }
        for plan in plans
    ]


def test_native_layout_and_routes_preserve_group_layer_chip_page_order():
    held = layout(counts=[2, 4])
    assert held.buffer_bytes == 64
    assert held.layer_ranges == (((0, 16), (16, 16)), ((32, 32),))
    assert plan_fields(held.plan([(1, [(1, 3), (0, 1)])], 2)) == [
        {
            "group": 1,
            "layer_index": 0,
            "layer_id": 2,
            "entry": 3,
            "host_offset": 96,
            "byte_length": 32,
        },
        {
            "group": 0,
            "layer_index": 0,
            "layer_id": 3,
            "entry": 1,
            "host_offset": 64,
            "byte_length": 16,
        },
        {
            "group": 0,
            "layer_index": 1,
            "layer_id": 0,
            "entry": 1,
            "host_offset": 80,
            "byte_length": 16,
        },
    ]
    assert plan_fields(held.plan([(1, [(1, 3), (0, 1)])], 2, layer_id=0)) == [
        {
            "group": 0,
            "layer_index": 1,
            "layer_id": 0,
            "entry": 1,
            "host_offset": 80,
            "byte_length": 16,
        }
    ]
    with pytest.raises(ValueError, match="entry outside"):
        held.plan([(0, [(0, 2)])], 2)


@pytest.mark.parametrize(
    "window",
    [
        engine.decoder.cache.Window.Full(),
        engine.decoder.cache.Window.Sliding(3),
        engine.decoder.cache.Window.Chunked(3),
    ],
)
def test_each_paged_window_and_recurrent_entry_has_the_same_route_contract(window):
    held = layout(
        [
            engine.decoder.cache.Spec.Paged([3], 2, 8, window),
            engine.decoder.cache.Spec.Recurrent([0], 8),
        ],
        [2, 4],
        1,
    )
    assert plan_fields(held.plan([(1, [(1, 3), (0, 1)])], 2)) == [
        {
            "group": 1,
            "layer_index": 0,
            "layer_id": 0,
            "entry": 3,
            "host_offset": 24,
            "byte_length": 8,
        },
        {
            "group": 0,
            "layer_index": 0,
            "layer_id": 3,
            "entry": 1,
            "host_offset": 16,
            "byte_length": 8,
        },
    ]


@pytest.mark.parametrize(
    "pages,loading,layer",
    [
        ([(-1, [(0, 0)])], True, None),
        ([(2, [(0, 0)])], True, None),
        ([(0, [(-1, 0)])], True, None),
        ([(0, [(1, 0)])], True, None),
        ([(0, [(0, -1)])], True, None),
        ([(0, [(0, 4)])], True, None),
        ([(0, [])], True, None),
        ([(0, [(0, 0), (0, 1)])], True, None),
        ([(0, [(0, 1)]), (1, [(0, 1)])], True, None),
        ([(0, [(0, 0)]), (0, [(0, 1)])], False, None),
        ([(0, [(0, 0)])], True, 9),
    ],
    ids=[
        "negative-page",
        "outside-page",
        "negative-group",
        "unknown-group",
        "negative-entry",
        "outside-entry",
        "empty-routes",
        "repeated-group",
        "repeated-device-write",
        "repeated-host-write",
        "unknown-layer",
    ],
)
def test_invalid_routes_are_rejected_by_the_native_plan(pages, loading, layer):
    held = layout([engine.decoder.cache.Spec.Paged([0], 2, 8)], [4])
    with pytest.raises(ValueError):
        held.plan(pages, 2, loading=loading, layer_id=layer)


def test_different_groups_can_name_the_same_model_layer():
    held = layout(
        [engine.decoder.cache.Spec.Paged([0], 2, 8), engine.decoder.cache.Spec.Recurrent([0], 16)],
        [2, 4],
        1,
    )
    assert plan_fields(held.plan([(0, [(0, 1), (1, 3)])], 1, layer_id=0)) == [
        {
            "group": 0,
            "layer_index": 0,
            "layer_id": 0,
            "entry": 1,
            "host_offset": 0,
            "byte_length": 8,
        },
        {
            "group": 1,
            "layer_index": 0,
            "layer_id": 0,
            "entry": 3,
            "host_offset": 8,
            "byte_length": 16,
        },
    ]


@pytest.mark.parametrize(
    "specs",
    [
        [engine.decoder.cache.Spec.Paged([1, 0], 2, 8)],
        [engine.decoder.cache.Spec.Paged([0], 2, 8), engine.decoder.cache.Spec.Paged([1], 2, 8)],
        [engine.decoder.cache.Spec.Paged([0, 1], 4, 8)],
        [engine.decoder.cache.Spec.Paged([0, 1], 2, 8, engine.decoder.cache.Window.Sliding(4))],
        [engine.decoder.cache.Spec.Paged([0, 1], 2, 8, engine.decoder.cache.Window.Chunked(4))],
        [engine.decoder.cache.Spec.Recurrent([0, 1], 8)],
    ],
    ids=["layer-order", "groups", "block-size", "sliding", "chunked", "recurrent"],
)
def test_fingerprint_distinguishes_equal_size_page_meanings(specs):
    original = layout([engine.decoder.cache.Spec.Paged([0, 1], 2, 8)], [4], 1)
    different = layout(specs, chips=1)
    assert original.buffer_bytes == different.buffer_bytes
    assert original.fingerprint != different.fingerprint


def test_native_fingerprint_preserves_the_documented_v1_storage_encoding():
    held = layout()
    signature = {
        "format": 1,
        "chips": 2,
        "groups": [
            {
                "block_size": 2,
                "entry_bytes": 8,
                "window": "Full",
                "window_width": None,
                "layers": [(3, (0, 16)), (0, (16, 16))],
            },
            {
                "block_size": None,
                "entry_bytes": 16,
                "window": None,
                "window_width": None,
                "layers": [(2, (32, 32))],
            },
        ],
    }
    assert (
        held.fingerprint
        == hashlib.sha256(
            json.dumps(signature, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()[:24]
    )
    assert held.fingerprint == layout(counts=[2, 8]).fingerprint
    assert held.fingerprint != layout(chips=1).fingerprint


def test_page_storage_uses_one_native_buffer_batch_and_caches_regions(monkeypatch):
    from furiosa_opt_models.serving import cache_io

    calls = []

    class Allocation:
        tensor = object()

        def __init__(self, *_args):
            pass

        def buffers(self, indices):
            calls.append(("buffers", indices))
            return [object() for _ in indices]

        def regions(self):
            calls.append(("regions",))
            return [(100, 16), (116, 16)]

    monkeypatch.setattr(cache_io, "_NativePagePool", Allocation)
    host = bridge.PagePool(16, 2)
    with pytest.raises(AttributeError):
        host.buffer_bytes = 32
    assert len(host.page_buffers([1, 0])) == 2
    assert host.regions() == host.regions() == ((100, 16), (116, 16))
    assert calls == [("buffers", [1, 0]), ("regions",)]


def test_page_storage_reads_one_native_region_without_listing_the_pool(monkeypatch):
    from furiosa_opt_models.serving import cache_io

    calls = []

    class Allocation:
        tensor = object()

        def __init__(self, *_args):
            pass

        def region(self, index):
            calls.append(index)
            return (100 + index * 16, 16)

        def regions(self):
            pytest.fail("indexed page metadata should not enumerate the pool")

    monkeypatch.setattr(cache_io, "_NativePagePool", Allocation)
    host = bridge.PagePool(16, 4)
    assert host.region(2) == (132, 16)
    assert calls == [2]


def test_page_staging_rebinds_cache_without_replacing_registered_host_pool(monkeypatch):
    from furiosa_opt_models.serving import staging

    class Layout:
        fingerprint = "same-pages"
        buffer_bytes = 16
        layer_ranges = (((0, 16),),)

        @staticmethod
        def of(_caches, _chips):
            return Layout()

        @staticmethod
        def from_specs(_specs, _counts, _chips):
            return Layout()

    class HostPool:
        buffer_bytes = 16

        def __len__(self):
            return 2

        def regions(self):
            return ((0x1000, 32),)

    class Copies:
        created = []

        def __init__(self, caches, _device, *, layout):
            self.caches = tuple(caches)
            self.layout = layout
            self.closed = False
            self.created.append(self)

        def shutdown(self):
            self.closed = True

    monkeypatch.setattr(staging, "PageLayout", Layout)
    monkeypatch.setattr(staging, "PagePool", lambda *_args: HostPool())
    monkeypatch.setattr(staging, "PageCopies", Copies)

    cache = SimpleNamespace(spec=SimpleNamespace(layers=[0]), count=4)
    replacement = SimpleNamespace(spec=cache.spec, count=4)
    device = SimpleNamespace(placement=SimpleNamespace(chips=(0,)))
    pages = staging.PageStaging([cache], device, 2)
    host_pool = pages.host
    original_copies = pages.copies

    pages.release_caches([cache])

    assert original_copies.closed
    assert pages.host is host_pool
    assert pages.caches == ()
    assert pages.copies is None
    with pytest.raises(RuntimeError, match="cache staging is released"):
        pages.copy_pages({}, to_host=True)

    pages.restore_caches([replacement])

    assert pages.host is host_pool
    assert pages.caches == (replacement,)
    assert pages.copies is Copies.created[-1]
    assert pages.copies is not original_copies


def test_page_staging_caches_region_validation_per_host_allocation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from furiosa_opt_models.serving import staging

    class Layout:
        fingerprint = "same-pages"
        buffer_bytes = 16
        layer_ranges = (((0, 16),),)

        @staticmethod
        def of(_caches, _chips):
            return Layout()

        @staticmethod
        def from_specs(_specs, _counts, _chips):
            return Layout()

    class HostPool:
        buffer_bytes = 16

        def __init__(self, base: int) -> None:
            self.base = base
            self.region_calls = 0

        def __len__(self) -> int:
            return 2

        def regions(self) -> tuple[tuple[int, int], ...]:
            self.region_calls += 1
            return ((self.base, 16), (self.base + 16, 16))

    class Copies:
        def __init__(self, *_args: object, **_kwargs: object) -> None:
            pass

    first_host = HostPool(0x1000)
    monkeypatch.setattr(staging, "PageLayout", Layout)
    monkeypatch.setattr(staging, "PagePool", lambda *_args: first_host)
    monkeypatch.setattr(staging, "PageCopies", Copies)
    cache = SimpleNamespace(spec=SimpleNamespace(layers=[0]), count=4)
    device = SimpleNamespace(placement=SimpleNamespace(chips=(0,)))
    pages = staging.PageStaging([cache], device, 2)

    assert pages.region() == (0x1000, 32)
    assert pages.region() == (0x1000, 32)
    assert first_host.region_calls == 1

    replacement_host = HostPool(0x2000)
    pages.host = replacement_host
    assert pages.region() == (0x2000, 32)
    assert replacement_host.region_calls == 1


@pytest.mark.parametrize("operation", ["copy_in", "copy_out"])
def test_page_copy_submits_one_complete_batch_within_the_storage_scope(monkeypatch, operation):
    calls = []
    active = False
    copied = object()
    held = layout()
    device = object()
    cache = object()

    class NativeCopies:
        def __init__(self, caches, accelerator, *, layout):
            assert caches == [cache]
            assert accelerator is device
            self.layout = layout

        def copy_in(self, *args, layer_id):
            assert active
            calls.append(("copy_in", args, layer_id))
            return copied

        def copy_out(self, *args, layer_id):
            assert active
            calls.append(("copy_out", args, layer_id))
            return copied

    class Host:
        storage = object()

        def __len__(self):
            return 2

        @contextmanager
        def storage_access(self):
            nonlocal active
            active = True
            try:
                yield self.storage
            finally:
                active = False

    monkeypatch.setattr(bridge, "_NativePageCopies", NativeCopies)
    copies = bridge.PageCopies([cache], device, layout=held)
    host = Host()
    pages = [(1, [(0, 2), (1, 3)]), (0, [(0, 1)])]
    assert getattr(copies, operation)(pages, host, layer_id=3) is copied
    assert copies.layout is held
    assert calls == [(operation, (device, host.storage, 2, pages, host), 3)]
    assert not active


@pytest.mark.parametrize("fail", [False, True])
def test_page_leases_acquire_once_in_order_and_roll_back(fail: bool) -> None:
    entered = []
    active = set()

    class Pool:
        def page_buffers(self, pages):
            return [self.buffer(page) for page in pages]

        def buffer(self, page):
            @contextmanager
            def access():
                entered.append(page)
                if fail and page == 1:
                    raise RuntimeError("export failed")
                active.add(page)
                try:
                    yield
                finally:
                    active.remove(page)

            return SimpleNamespace(access=access)

    pool = Pool()
    if fail:
        with pytest.raises(RuntimeError, match="export failed"):
            with bridge.PagePool.access_pages([(pool, 1), (pool, 0), (pool, 0)]):
                pytest.fail("failed lease reached storage I/O")
    else:
        with bridge.PagePool.access_pages([(pool, 1), (pool, 0), (pool, 0)]):
            assert active == {0, 1}
    assert entered == [0, 1]
    assert active == set()
