"""The storage bridge maps framework page routes onto the stable batched tensor API."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from threading import RLock
from types import SimpleNamespace

import numpy as np
import pytest

import furiosa_opt_models as engine
from furiosa_opt_models import cache_transfer as bridge


def cache(layers: list[int], size: int, count: int = 4):
    return SimpleNamespace(
        spec=SimpleNamespace(layers=layers, entry_bytes=size),
        count=count,
        layers=[Span(f"layer.{layer}", 0, count) for layer in layers],
    )


@dataclass(frozen=True)
class Span:
    name: str
    start: int
    stop: int

    def __getitem__(self, part: slice) -> Span:
        return Span(self.name, self.start + part.start, self.start + part.stop)


class Copy:
    def __init__(self) -> None:
        self.ready = False

    def done(self) -> bool:
        return self.ready

    def wait(self) -> None:
        self.ready = True


class Device:
    placement = SimpleNamespace(chips=[0, 1])

    def __init__(self) -> None:
        self.submitted = []

    def to_device(self, pairs):
        copy = Copy()
        self.submitted.append(("load", pairs, copy))
        return copy

    def to_host(self, pairs):
        copy = Copy()
        self.submitted.append(("store", pairs, copy))
        return copy


class Pool:
    def __init__(self, page_bytes: int) -> None:
        self.buffer_bytes = page_bytes
        self._guard = RLock()

    @contextmanager
    def storage_access(self):
        with self._guard:
            yield

    def buffer(self, index: int):
        return SimpleNamespace(tensor=Span(f"host.{index}", 0, self.buffer_bytes))


def test_layout_preserves_cache_layer_and_chip_order() -> None:
    layout = bridge.PageLayout.of([cache([3, 0], 8), cache([2], 16)], 2)
    assert layout.buffer_bytes == 64
    assert layout.layer_ranges == (((0, 16), (16, 16)), ((32, 32),))


@pytest.mark.parametrize("caches", [[cache([0, 0], 8)], [cache([0], 8), cache([1], 8, count=2)]])
def test_layout_rejects_repeated_layers_and_different_counts(caches) -> None:
    with pytest.raises(ValueError):
        bridge.PageLayout.of(caches, 2)


def test_layer_load_batches_routes_without_extra_workers() -> None:
    device = Device()
    copies = bridge.PageCopies([cache([3, 0], 8), cache([2], 16)], device)
    host = Pool(64)
    copy = copies.copy_in([(1, [(1, 2), (0, 3)])], host, coalesce=True, layer_id=2)
    assert len(device.submitted) == 1
    assert device.submitted[0][:2] == ("load", [(Span("host.1", 32, 64), Span("layer.2", 2, 3))])
    copy.wait()
    copies.shutdown()


def test_same_device_entry_waits_for_previous_transfer() -> None:
    device = Device()
    copies = bridge.PageCopies([cache([0], 8)], device)
    host = Pool(16)
    previous = copies.copy_out([(0, [(0, 2)])], host)
    with pytest.raises(BlockingIOError):
        copies.copy_in([(1, [(0, 2)])], host)
    assert len(device.submitted) == 1
    previous.wait()
    restored = copies.copy_in([(1, [(0, 2)])], host)
    restored.wait()
    copies.shutdown()


def test_duplicate_load_destination_is_rejected_before_submission() -> None:
    device = Device()
    copies = bridge.PageCopies([cache([0], 8)], device)
    with pytest.raises(ValueError, match="same layer entry twice"):
        copies.copy_in([(0, [(0, 1)]), (1, [(0, 1)])], Pool(16))
    assert device.submitted == []
    copies.shutdown()


def test_host_pages_share_one_continuous_tensor(monkeypatch) -> None:
    class Memory(np.ndarray):
        is_pinned = True

    tensor = SimpleNamespace(empty=lambda shape, _dtype: np.zeros(shape, np.uint8).view(Memory))
    monkeypatch.setattr(bridge.models, "Tensor", tensor)
    pool = bridge.PagePool(16, 3)
    with pytest.raises(AttributeError):
        pool.buffer_bytes = 32
    regions = pool.regions()
    assert list(regions) == [(regions[0][0] + page * 16, 16) for page in range(3)]
    with pool.buffer(1).access() as page:
        page[:] = bytes(range(16))
    assert pool._storage[16:32].tolist() == list(range(16))
    assert pool._storage[:16].tolist() == [0] * 16


def test_supplied_layout_cannot_swap_model_layers() -> None:
    caches = [cache([0, 1], 8)]
    malformed = bridge.PageLayout(tuple(caches), (((16, 16), (0, 16)),), 32, 2)
    device = Device()
    with pytest.raises(ValueError, match="differs from cache geometry"):
        bridge.PageCopies(caches, device, layout=malformed)
    assert device.submitted == []


def test_different_cache_groups_can_name_the_same_model_layer() -> None:
    device = Device()
    copies = bridge.PageCopies([cache([0], 8), cache([0], 16)], device)
    host = Pool(48)
    copy = copies.copy_in([(0, [(0, 1), (1, 2)])], host, layer_id=0)
    assert len(device.submitted) == 1
    assert device.submitted[0][1] == [
        (Span("host.0", 0, 16), Span("layer.0", 1, 2)),
        (Span("host.0", 16, 48), Span("layer.0", 2, 3)),
    ]
    copy.wait()
    copies.shutdown()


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
def test_layout_fingerprint_distinguishes_equal_size_page_meanings(specs) -> None:
    original = bridge.PageLayout.of(
        [SimpleNamespace(spec=engine.decoder.cache.Spec.Paged([0, 1], 2, 8), count=4)], 1
    )
    different = bridge.PageLayout.of([SimpleNamespace(spec=spec, count=4) for spec in specs], 1)
    assert original.buffer_bytes == different.buffer_bytes
    assert original.fingerprint != different.fingerprint


def test_layout_fingerprint_is_stable_across_allocations_and_counts() -> None:
    spec = engine.decoder.cache.Spec.Paged([0, 1], 2, 8)
    first = bridge.PageLayout.of([SimpleNamespace(spec=spec, count=4)], 1)
    second = bridge.PageLayout.of([SimpleNamespace(spec=spec, count=12)], 1)
    assert first.fingerprint == second.fingerprint
    assert (
        first.fingerprint
        != bridge.PageLayout.of([SimpleNamespace(spec=spec, count=4)], 2).fingerprint
    )


@pytest.mark.parametrize("fail", [False, True])
def test_page_leases_acquire_once_in_order_and_roll_back(fail: bool) -> None:
    entered = []
    active = set()

    class Pool:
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
