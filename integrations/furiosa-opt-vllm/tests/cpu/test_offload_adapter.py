"""Host-only vLLM storage adapter and transfer contracts."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from types import SimpleNamespace

import pytest
import torch
from vllm.v1.kv_cache_interface import FullAttentionSpec, KVCacheConfig, KVCacheGroupSpec

from furiosa_opt_engine.cache_transfer import submit as submit_transfers
from furiosa_opt_vllm.offload import worker


def test_vllm_routes_preserve_transfer_page_order() -> None:
    """The engine groups consecutive page pairs before sorting slots within each DMA batch."""
    host = worker.Host.__new__(worker.Host)
    host.blocks = 8
    host.group_indices = {4: 0}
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


class Copies:
    """A stand-in for the engine's `Transfer` whose copies end, or fail, when the test says."""

    def __init__(self, failure: RuntimeError | None = None) -> None:
        self.ended = False
        self.waited = False
        self.failure = failure

    def done(self) -> bool:
        if self.failure is not None:
            raise self.failure
        return self.ended

    def wait(self) -> None:
        self.waited = True
        if self.failure is not None:
            raise self.failure
        self.ended = True


def jobs(*copies: Copies) -> worker.Jobs:
    """Jobs 0, 1, ... each running one of `copies`, of 64 bytes."""
    running = worker.Jobs()
    for job_id, transfer in enumerate(copies):
        running.submit(job_id, [transfer], 64)
    return running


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


def test_shared_core_submission_drains_copies_on_failure() -> None:
    first = Copies(RuntimeError("copy failed"))

    def submitted() -> Iterator[Copies]:
        yield first
        raise RuntimeError("submission failed")

    with pytest.raises(RuntimeError, match="submission failed") as error:
        _ = submit_transfers(submitted())
    assert first.waited
    assert isinstance(error.value.__cause__, RuntimeError)
    assert str(error.value.__cause__) == "copy failed"


def test_poll_drains_every_copy_of_a_failed_job() -> None:
    """A poll that finds one failed copy waits for every submitted copy before it raises."""
    copies = (Copies(), Copies(RuntimeError("copy failed")), Copies())
    copies[0].ended = True
    running = worker.Jobs()
    running.submit(0, copies, 192)

    with pytest.raises(RuntimeError, match="copy failed"):
        _ = running.finished()

    assert all(transfer.waited for transfer in copies)


@pytest.mark.parametrize(
    ("strides", "portable"),
    [
        pytest.param((2, 4, 2, 1), True, id="nhd"),
        pytest.param((2, 4, 4, 1), True, id="hnd"),
        pytest.param((2, 4, 3, 1), False, id="opaque-fallback"),
    ],
)
def test_canonical_mapping_uses_metadata_views_and_fails_closed(
    strides: tuple[int, int, int, int], portable: bool
) -> None:
    """Canonical mapping consumes a meta view of the exact page strides, then certifies or falls
    back through vLLM's own tiling check."""
    pool = SimpleNamespace(
        bytes=8,
        element_bytes=1,
        shape=[2, 2, 1, 2],
        strides=list(strides),
    )
    engine_group = SimpleNamespace(pool=0, layers=[0], logical_group=0)
    cache_spec = SimpleNamespace(pools=[pool], groups=[engine_group])
    layer_spec = FullAttentionSpec(block_size=2, num_kv_heads=1, head_size=2, dtype=torch.uint8)
    cache_config = KVCacheConfig(
        num_blocks=4,
        kv_cache_tensors=[],
        kv_cache_groups=[KVCacheGroupSpec(layer_names=["layers.0"], kv_cache_spec=layer_spec)],
    )
    layer_owner = {0: (0, 0)}
    view = worker._metadata_cache_views(cache_spec, cache_config, layer_owner)["layers.0"]
    assert view.device.type == "meta"
    assert tuple(view.shape) == (4, 2, 2, 1, 2)
    assert tuple(view.stride()) == (8, strides[1], strides[0], strides[2], strides[3])

    config = SimpleNamespace(
        parallel_config=SimpleNamespace(
            tensor_parallel_size=1,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
            world_size=1,
            cp_kv_cache_interleave_size=1,
            rank=0,
        ),
        model_config=SimpleNamespace(get_total_num_kv_heads=lambda: 1),
    )
    mappings = worker.derive_canonical_mappings(config, cache_config, {"layers.0": view})
    mapping = mappings["layers.0"]
    assert (mapping.local_page_size_bytes, mapping.canonical_page_size_bytes) == (8, 8)
    assert mapping.parallelism_agnostic is portable


def test_canonical_layout_requires_an_identity_page_mapping(monkeypatch) -> None:
    class FakeCopier:
        buffer_bytes = 8
        layer_ranges = [[(0, 8)]]

        def __init__(self, _cache: object, *, layout: object | None = None) -> None:
            pass

        def shutdown(self) -> None:
            pass

    class FakeHostBufferPool:
        @staticmethod
        def buffer_count_for_budget(buffer_bytes: int, budget_bytes: int) -> int:
            return budget_bytes // buffer_bytes

        def __init__(self, _buffer_bytes: int, _buffer_count: int) -> None:
            pass

    monkeypatch.setattr(worker.engine, "Copier", FakeCopier)
    monkeypatch.setattr(worker.engine, "HostBufferPool", FakeHostBufferPool)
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
    pool = SimpleNamespace(
        block=2,
        bytes=8,
        element_bytes=1,
        shape=[2, 2, 1, 2],
        strides=[4, 2, 2, 1],
    )
    cache = SimpleNamespace(
        blocks=4,
        layers=[bytearray(32)],
        layout=lambda logical_groups=None: SimpleNamespace(
            buffer_bytes=8,
            layer_ranges=[[(0, 8)]],
        ),
        spec=SimpleNamespace(
            pools=[pool],
            groups=[SimpleNamespace(pool=0, layers=[0], logical_group=0)],
        ),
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
    host = worker.Host(cache, 1, spec, SimpleNamespace(), cache_config, (0,))
    host.shutdown()

    monkeypatch.setattr(
        worker,
        "derive_canonical_mappings",
        lambda *_args: {"layers.0": canonical_mapping(1)},
    )
    with pytest.raises(ValueError, match="not the engine page byte-for-byte"):
        worker.Host(cache, 1, spec, SimpleNamespace(), cache_config, (0,))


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
        def __init__(self, _cache: object, *, layout: object) -> None:
            self.layout = layout

        def shutdown(self) -> None:
            shutdowns.append("copier")

    class HostBufferPool:
        @staticmethod
        def buffer_count_for_budget(buffer_bytes: int, budget: int) -> int:
            return budget // buffer_bytes

        def __init__(self, buffer_bytes: int, buffer_count: int) -> None:
            allocations.append((buffer_bytes, buffer_count))

    monkeypatch.setattr(worker.engine, "Copier", Copier, raising=False)
    monkeypatch.setattr(worker.engine, "HostBufferPool", HostBufferPool, raising=False)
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
    cache_spec = SimpleNamespace(
        pools=[SimpleNamespace(bytes=8)],
        groups=[SimpleNamespace(pool=0, layers=[0], logical_group=0)],
    )
    layout = SimpleNamespace(buffer_bytes=8, layer_ranges=[[(0, 8)]])
    cache = SimpleNamespace(
        blocks=4,
        layers=[bytearray(32)],
        spec=cache_spec,
        layout=lambda _groups: layout,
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
        host = worker.Host(cache, 1, spec, SimpleNamespace(), cache_config, (0,))
        assert allocations == [(8, 4)]
        host.shutdown()
    else:
        with pytest.raises(ValueError, match="exceed the host page budget"):
            worker.Host(cache, 1, spec, SimpleNamespace(), cache_config, (0,))
        assert allocations == []
        assert shutdowns == ["copier"]


def test_vllm_tiering_uses_engine_owned_primary_layout(tmp_path) -> None:
    from vllm.v1.kv_offload.tiering.manager import TieringOffloadingManager

    from furiosa_opt_vllm.offload.spec import _PinnedPrimaryTier
    from furiosa_opt_vllm.offload.storage import FuriosaFileSystemTierManager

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
        )
        manager = TieringOffloadingManager(primary, [storage])

        assert manager.primary_tier is primary
        assert storage._primary_kv_view is view
        assert storage.block_size_bytes == 4096
        assert storage._file_io._use_direct is storage._use_o_direct
    finally:
        if storage is not None:
            storage.shutdown()
        primary.shutdown()


def test_vllm_chunk_store_round_trips_layer_major_pages(tmp_path) -> None:
    from furiosa_opt_vllm.offload.file_io import CacheFileIO
    from furiosa_opt_vllm.offload.pool import FilePageSegment
    from furiosa_opt_vllm.offload.storage import (
        FuriosaFileSystemTierManager,
        _ChunkStore,
        _LoadProgress,
    )

    class HostBufferPool:
        buffer_bytes = 7

        def __init__(self, *pages: bytes) -> None:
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
    layout = (FilePageSegment(0, 3), FilePageSegment(3, 4))
    cache = HostBufferPool(b"abcWXYZ", b"def1234")
    chunk = _ChunkStore(file_io, str(path), 7, 2, 16, layout)

    chunk.write(cache, range(2))

    assert path.read_bytes() == b"abcdefWXYZ1234\0\0"
    restored = HostBufferPool(bytes(7), bytes(7))
    manager = FuriosaFileSystemTierManager.__new__(FuriosaFileSystemTierManager)
    manager._file_io = file_io
    manager._load_progress = {}
    progress = _LoadProgress(job_id=9, files=1)
    manager._load_chunk(str(path), 0, restored, range(2), layout, progress)
    assert [bytes(page) for page in restored.pages] == [b"abcWXYZ", b"def1234"]
    assert manager._load_progress == {9: 1}
