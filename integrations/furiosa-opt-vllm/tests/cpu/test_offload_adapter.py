"""Host-only vLLM storage adapter and transfer contracts."""

from __future__ import annotations

from collections.abc import Iterable
from types import SimpleNamespace

import pytest
import torch
from vllm.v1.kv_cache_interface import FullAttentionSpec, KVCacheConfig, KVCacheGroupSpec

from furiosa_opt_models.decoder.cache import PageLayout, Spec
from furiosa_opt_vllm.decoder.cache.offload import worker


def _metadata_page_layout(caches: list[SimpleNamespace], chips: int) -> SimpleNamespace:
    """Compute native geometry for framework tests whose device caches are metadata doubles."""
    geometry = PageLayout.from_specs(
        [cache.spec for cache in caches], [cache.count for cache in caches], chips
    )
    return SimpleNamespace(
        caches=tuple(caches),
        buffer_bytes=geometry.buffer_bytes,
        layer_ranges=geometry.layer_ranges,
        fingerprint=geometry.fingerprint,
    )


def test_vllm_routes_preserve_transfer_page_order() -> None:
    """The engine groups consecutive page pairs before sorting slots within each DMA batch."""
    host = worker.Host.__new__(worker.Host)
    host.blocks = 8
    host.group_indices = {4: (0,)}
    groups = [
        worker.GroupWork(
            group_id=4,
            chunks=(
                worker.ChunkWork(
                    chunk_id=1,
                    device_blocks=(9, 3, 7),
                    host_slots=(2, 0, 1),
                ),
            ),
        )
    ]

    assert host.routed_pages(groups) == [
        (10, [(0, 9)]),
        (8, [(0, 3)]),
        (9, [(0, 7)]),
    ]


def test_coalesced_loads_submit_once_in_order_and_record_requests() -> None:
    from vllm.v1.kv_offload.base import GPULoadStoreSpec

    class Host:
        def __init__(self) -> None:
            self.submissions: list[list[tuple[int, object, object]]] = []

        def submit_loads(self, jobs: Iterable[tuple[int, object, object]]) -> None:
            self.submissions.append(list(jobs))

        def submit_load(self, *_args: object) -> None:
            pytest.fail("coalescing should submit all step loads together")

    host = Host()
    offloader = worker.Worker(host, coalescing=True)
    source_a, source_b = object(), object()
    destination_a = GPULoadStoreSpec(block_ids=[1], group_sizes=[1], block_indices=[0])
    destination_b = GPULoadStoreSpec(block_ids=[2], group_sizes=[1], block_indices=[0])
    loads = {
        7: SimpleNamespace(src_spec=source_a, dst_spec=destination_a, req_id="request-a"),
        3: SimpleNamespace(src_spec=source_b, dst_spec=destination_b, req_id="request-b"),
    }

    offloader.start(SimpleNamespace(load_jobs=loads, store_jobs={}))

    assert host.submissions == [
        [
            (7, source_a, destination_a),
            (3, source_b, destination_b),
        ]
    ]
    assert offloader.loads == {7: "request-a", 3: "request-b"}


def test_offloader_rebinds_copies_across_cache_generations(monkeypatch: pytest.MonkeyPatch) -> None:
    class Copier:
        def __init__(self, caches, _device, *, layout):
            self.caches = tuple(caches)
            self.layout = layout
            self.closed = False

        def shutdown(self) -> None:
            self.closed = True

    old = SimpleNamespace(fingerprint="same")
    new = SimpleNamespace(fingerprint="same")
    host = worker.Host.__new__(worker.Host)
    host._cache_generation = (id(old),)
    host._cache_count = 1
    host._device = object()
    host._chips = 1
    host._selected_logical_groups = (0,)
    host.layout = SimpleNamespace(fingerprint="same")
    old_copier = Copier((old,), host._device, layout=host.layout)
    host.copier = old_copier

    monkeypatch.setattr(
        worker,
        "PageLayout",
        SimpleNamespace(
            of=lambda caches, _chips: SimpleNamespace(fingerprint=caches[0].fingerprint)
        ),
    )
    monkeypatch.setattr(worker, "PageCopies", Copier)

    host.release_caches((old,))
    assert old_copier.closed
    assert host.copier is None
    host.restore_caches((new,))
    assert host.copier is not None and host.copier.caches == (new,)

    host.release_caches((new,))
    with pytest.raises(ValueError, match="differs from the registered layout"):
        host.restore_caches((SimpleNamespace(fingerprint="changed"),))
    assert host.copier is None


def test_offloader_drains_jobs_before_releasing_cache_generation() -> None:
    events: list[object] = []

    class Host:
        jobs = SimpleNamespace(running={7: object()})

        def wait(self, job_ids: set[int]) -> None:
            events.append(("wait", job_ids))

        def get_finished(self) -> list[object]:
            events.append("finished")
            self.jobs.running.clear()
            return []

        def release_caches(self, caches: Iterable[object]) -> None:
            events.append(("release", tuple(caches)))

    cache = object()
    offloader = worker.Worker(Host())
    offloader.release_caches((cache,))

    assert events == [("wait", {7}), "finished", ("release", (cache,))]


def test_canonical_mapping_uses_stable_cache_metadata() -> None:
    cache = SimpleNamespace(spec=SimpleNamespace(layers=[0], entry_bytes=8))
    spec = FullAttentionSpec(block_size=2, num_kv_heads=1, head_size=2, dtype=torch.uint8)
    config = KVCacheConfig(
        num_blocks=4,
        kv_cache_tensors=[],
        kv_cache_groups=[KVCacheGroupSpec(layer_names=["layers.0"], kv_cache_spec=spec)],
    )
    view = worker._metadata_cache_views([cache], config, {0: (0, 0)})["layers.0"]
    assert view.device.type == "meta"
    assert tuple(view.shape) == (4, 2, 2, 1, 2)
    assert tuple(view.stride()) == (8, 2, 4, 2, 1)
    cache.spec.entry_bytes = 16
    with pytest.raises(ValueError, match="differs from vLLM's attention page"):
        worker._metadata_cache_views([cache], config, {0: (0, 0)})


def test_canonical_layout_requires_an_identity_page_mapping(monkeypatch) -> None:
    class FakeCopier:
        def __init__(
            self, _cache: object, _device: object, *, layout: object | None = None
        ) -> None:
            pass

        def shutdown(self) -> None:
            pass

    class FakeHostBufferPool:
        @staticmethod
        def buffer_count_for_budget(buffer_bytes: int, budget_bytes: int) -> int:
            return budget_bytes // buffer_bytes

        def __init__(self, _buffer_bytes: int, _buffer_count: int) -> None:
            pass

    monkeypatch.setattr(worker, "PageCopies", FakeCopier)
    monkeypatch.setattr(worker, "PagePool", FakeHostBufferPool)
    monkeypatch.setattr(
        worker,
        "PageLayout",
        SimpleNamespace(of=_metadata_page_layout, from_specs=PageLayout.from_specs),
    )
    monkeypatch.setattr(worker.host_pool, "register", lambda *_args: None)
    monkeypatch.setattr(worker.host_pool, "unregister", lambda *_args: None)

    group = KVCacheGroupSpec(
        layer_names=["layers.0"],
        kv_cache_spec=FullAttentionSpec(
            block_size=2,
            num_kv_heads=1,
            head_size=2,
            dtype=torch.uint8,
        ),
    )
    cache_config = KVCacheConfig(num_blocks=4, kv_cache_tensors=[], kv_cache_groups=[group])
    cache = SimpleNamespace(
        count=4,
        layers=[bytearray(32)],
        spec=Spec.Paged([0], 2, 8),
    )
    spec = SimpleNamespace(
        blocks_per_chunk=2,
        num_chunks=2,
        kv_bytes_per_chunk=16,
        extra_config={"cpu_bytes_to_use": 256 << 20},
        config=SimpleNamespace(
            canonical_layout=True,
            parallel=SimpleNamespace(is_parallelism_agnostic=False),
            engine_id="canonical-layout-test",
        ),
    )

    def canonical_mapping(canonical_offset: int) -> SimpleNamespace:
        return SimpleNamespace(
            local_page_size_bytes=8,
            canonical_page_size_bytes=8,
            num_writers=1,
            writer_index=0,
            runs=[
                SimpleNamespace(
                    local_offset=0,
                    canonical_offset=canonical_offset,
                    local_stride=1,
                    canonical_stride=1,
                )
            ],
        )

    monkeypatch.setattr(
        worker,
        "derive_canonical_mappings",
        lambda *_args: {"layers.0": canonical_mapping(0)},
    )
    host = worker.Host([cache], object(), 1, spec, SimpleNamespace(), cache_config, (0,))
    host.shutdown()

    monkeypatch.setattr(
        worker,
        "derive_canonical_mappings",
        lambda *_args: {"layers.0": canonical_mapping(1)},
    )
    with pytest.raises(ValueError, match="not the engine page byte-for-byte"):
        worker.Host([cache], object(), 1, spec, SimpleNamespace(), cache_config, (0,))


@pytest.mark.parametrize(
    ("budget_bytes", "fits"),
    [
        pytest.param(32, True, id="exact-fit"),
        pytest.param(31, False, id="one-byte-short"),
    ],
)
def test_vllm_host_requires_budget_for_every_offload_page(
    monkeypatch, budget_bytes: int, fits: bool
) -> None:
    allocations: list[tuple[int, int]] = []
    shutdowns: list[str] = []

    class Copier:
        def __init__(self, _cache: object, _device: object, *, layout: object) -> None:
            self.layout = layout

        def shutdown(self) -> None:
            shutdowns.append("copier")

    class HostBufferPool:
        @staticmethod
        def buffer_count_for_budget(buffer_bytes: int, budget: int) -> int:
            return budget // buffer_bytes

        def __init__(self, buffer_bytes: int, buffer_count: int) -> None:
            allocations.append((buffer_bytes, buffer_count))

    monkeypatch.setattr(worker, "PageCopies", Copier, raising=False)
    monkeypatch.setattr(worker, "PagePool", HostBufferPool, raising=False)
    monkeypatch.setattr(
        worker,
        "PageLayout",
        SimpleNamespace(of=_metadata_page_layout, from_specs=PageLayout.from_specs),
    )
    monkeypatch.setattr(worker.host_pool, "register", lambda *_args: None)
    monkeypatch.setattr(worker.host_pool, "unregister", lambda *_args: None)

    group = KVCacheGroupSpec(
        layer_names=["layers.0"],
        kv_cache_spec=FullAttentionSpec(
            block_size=2,
            num_kv_heads=1,
            head_size=2,
            dtype=torch.uint8,
        ),
    )
    cache_config = KVCacheConfig(num_blocks=4, kv_cache_tensors=[], kv_cache_groups=[group])
    cache = SimpleNamespace(
        count=4,
        layers=[bytearray(32)],
        spec=Spec.Paged([0], 2, 8),
    )
    config = SimpleNamespace(
        canonical_layout=False,
        parallel=SimpleNamespace(is_parallelism_agnostic=False),
        engine_id="host-budget-test",
    )
    spec = SimpleNamespace(
        blocks_per_chunk=2,
        num_chunks=2,
        kv_bytes_per_chunk=16,
        extra_config={"cpu_bytes_to_use": budget_bytes},
        config=config,
    )

    if fits:
        host = worker.Host([cache], object(), 1, spec, SimpleNamespace(), cache_config, (0,))
        assert allocations == [(8, 4)]
        host.shutdown()
    else:
        with pytest.raises(ValueError, match="exceed the host page budget"):
            worker.Host([cache], object(), 1, spec, SimpleNamespace(), cache_config, (0,))
        assert allocations == []
        assert shutdowns == ["copier"]


def test_vllm_tiering_uses_engine_owned_primary_layout(tmp_path, monkeypatch) -> None:
    from pathlib import Path

    from vllm.v1.kv_offload.base import OffloadKey, ReqContext
    from vllm.v1.kv_offload.tiering.manager import TieringOffloadingManager

    from furiosa_opt_vllm.decoder.cache.offload.spec import _PinnedPrimaryTier
    from furiosa_opt_vllm.decoder.cache.offload.storage import FuriosaFileSystemTierManager

    monkeypatch.setattr(
        worker.host_pool, "get", lambda _engine: SimpleNamespace(layout_fingerprint="a")
    )

    config = SimpleNamespace(
        canonical_layout=False,
        replicated_layout=False,
        model=SimpleNamespace(name="engine-cache-test", dtype="bfloat16"),
        cache=SimpleNamespace(tokens_per_hash=16),
        groups=[],
        parallel=SimpleNamespace(
            tp_size=1,
            pp_size=1,
            pcp_size=1,
            dcp_size=1,
            rank=0,
            is_parallelism_agnostic=False,
        ),
        engine_id="engine-cache-test",
    )
    spec = SimpleNamespace(
        num_chunks=2,
        kv_bytes_per_chunk=4096,
        eviction_policy="lru",
        cache_policy_module_path=None,
        kv_events_config=SimpleNamespace(enable_kv_cache_events=False),
        blocks_per_chunk=2,
        config=config,
    )
    primary = _PinnedPrimaryTier(spec)
    storage = None
    try:
        view = primary.get_kv_memoryview()
        assert view.strides == (4096, 1)

        storage = FuriosaFileSystemTierManager(
            spec,
            view,
            "fs",
            root_dir=str(tmp_path),
            n_read_threads=1,
            n_write_threads=1,
        )
        manager = TieringOffloadingManager(primary, [storage])

        assert manager.primary_tier is primary
        assert storage._primary_kv_view is view
        assert storage.block_size_bytes == 4096
        assert storage._file_io._use_direct is storage._use_o_direct
        key = OffloadKey(b"same-cache-block" + bytes(4))
        old_path = Path(storage.file_mapper.get_file_name(key))
        old_path.parent.mkdir(parents=True)
        old_path.write_bytes(b"other-layout")
        monkeypatch.setattr(
            worker.host_pool, "get", lambda _engine: SimpleNamespace(layout_fingerprint="b")
        )
        second = FuriosaFileSystemTierManager(
            spec, view, "fs", root_dir=str(tmp_path), n_read_threads=1, n_write_threads=1
        )
        try:
            assert second.file_mapper.get_file_name(key) != str(old_path)
            assert list(
                second._lookup_manager.batch_lookup([key], ReqContext(req_id="lookup"))
            ) == [False]
        finally:
            second.shutdown()
    finally:
        if storage is not None:
            storage.shutdown()
        primary.shutdown()


@pytest.mark.parametrize(
    ("payloads", "segments", "expected", "file_bytes"),
    [
        ([b"abcWXYZ", b"def1234"], [(0, 3), (3, 4)], b"abcdefWXYZ1234", 16),
        ([b"acbd"], [(0, 1), (2, 1), (1, 1), (3, 1)], b"abcd", 12),
        ([b"acbd", b"ACBD"], [(0, 1), (2, 1), (1, 1), (3, 1)], b"aAbBcCdD", 12),
    ],
    ids=["unequal-layers", "reordered-one-page", "merged-two-pages"],
)
def test_vllm_chunk_store_round_trips_layer_major_pages(
    tmp_path, payloads, segments, expected, file_bytes
) -> None:
    from furiosa_opt_vllm.decoder.cache.offload.file_io import CacheFileIO
    from furiosa_opt_vllm.decoder.cache.offload.pool import FilePageSegment
    from furiosa_opt_vllm.decoder.cache.offload.storage import (
        FuriosaFileSystemTierManager,
        _ChunkStore,
        _LoadProgress,
    )

    class HostBufferPool:
        def __init__(self, *pages: bytes) -> None:
            self.buffer_bytes = len(pages[0])
            self.pages = [bytearray(page) for page in pages]

        def buffer(self, index: int) -> object:
            class Buffer:
                def __init__(self, page: bytearray) -> None:
                    self.page = page

                def access(self) -> memoryview:
                    return memoryview(self.page)

            return Buffer(self.pages[index])

    file_io = CacheFileIO()
    path = tmp_path / "cache" / "chunk.bin"
    layout = tuple(FilePageSegment(offset, size) for offset, size in segments)
    pages, page_bytes = len(payloads), len(payloads[0])
    cache = HostBufferPool(*payloads)
    chunk = _ChunkStore(file_io, str(path), page_bytes, pages, file_bytes, layout)

    chunk.write(cache, range(pages))

    assert path.read_bytes() == expected.ljust(file_bytes, b"\0")
    restored = HostBufferPool(*(bytes(page_bytes) for _ in range(pages)))
    manager = FuriosaFileSystemTierManager.__new__(FuriosaFileSystemTierManager)
    manager._file_io = file_io
    manager._load_progress = {}
    progress = _LoadProgress(job_id=9, files=1)
    manager._load_chunk(str(path), 0, restored, range(pages), layout, progress)
    assert [bytes(page) for page in restored.pages] == payloads
    assert manager._load_progress == {9: 1}


@pytest.mark.parametrize(
    "module", [None, "furiosa_opt_vllm.decoder.cache.offload.spec", "other.spec"]
)
def test_spec_admission_matches_connector_normalization(module: str | None) -> None:
    from furiosa_opt_vllm.decoder.offloading import prepare_spec, supported_spec

    extra = {"spec_name": "FuriosaOffloadingSpec", "spec_module_path": module}
    admitted = supported_spec(extra)
    if module == "other.spec":
        assert not admitted
        with pytest.raises(ValueError, match="unsupported"):
            prepare_spec(extra)
    else:
        assert admitted
        prepare_spec(extra)
        assert extra["spec_module_path"] == "furiosa_opt_vllm.decoder.cache.offload.spec"


def test_merged_native_group_routes_each_model_cache() -> None:
    host = worker.Host.__new__(worker.Host)
    host.blocks = 2
    host.group_indices = {0: (0, 1)}
    groups = [worker.GroupWork(0, (worker.ChunkWork(1, (3,), (0,)),))]
    assert host.routed_pages(groups) == [(2, [(0, 3), (1, 3)])]
