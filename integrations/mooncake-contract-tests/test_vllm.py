from __future__ import annotations

from contextlib import ExitStack
from dataclasses import replace
from types import SimpleNamespace
from uuid import uuid4

from mooncake.store import ReplicateConfig

from furiosa_opt_engine.host_region import HostRegionGroup
from furiosa_opt_engine.mooncake import MooncakeIOGuard
from furiosa_opt_vllm._staging import staging_page_addresses
from furiosa_opt_vllm.mooncake_store import FuriosaMooncakeStoreWorker, _PageOperation
from support import (
    PAGE_BYTES,
    PinnedPage,
    contents_slot,
    device_to_host,
    fill_slot,
    host_to_device,
    open_device,
    open_store,
    pinned_page,
)


def _worker(
    page: PinnedPage,
    store: object,
    key: str,
) -> tuple[FuriosaMooncakeStoreWorker, _PageOperation]:
    worker = object.__new__(FuriosaMooncakeStoreWorker)
    worker._cache = object()
    worker._staging = SimpleNamespace(
        layout=SimpleNamespace(
            capacity_pages=page.slots,
            layers=[SimpleNamespace(byte_offset=0, page_bytes=PAGE_BYTES)],
        ),
        begin_transport=lambda _reservation: None,
        complete_transport=lambda _reservation: None,
    )
    regions = tuple(page.host_cache.regions())
    worker._page_addresses = staging_page_addresses(regions, PAGE_BYTES, page.slots)
    worker._region_group = HostRegionGroup(
        worker._register_mooncake_region, worker._unregister_mooncake_region
    )
    worker._region_group.register(regions, page.host_cache)
    worker._pointer_io = MooncakeIOGuard()
    worker._max_batch_pages = page.slots
    worker._disk_oversized_groups = frozenset()
    worker._kv_cache_groups = [SimpleNamespace(layer_names=("layers.0",))]
    worker.store = store
    worker.store_replicate_config = ReplicateConfig()
    worker.enable_group_semantics = False
    worker._supports_group_ids = False
    worker.disk_offload_buffer_budget_bytes = None
    worker._closed = False
    worker._closing = False
    worker._record_operation = lambda *_args, **_kwargs: None
    worker._report_load_errors = lambda _block_ids: None
    operation = _PageOperation(
        group=0,
        block_id=0,
        key=key,
        start=0,
        end=1,
        block_hash=b"contract",
    )
    return worker, operation


def test_vllm_native_store_moves_engine_pages_between_instances(
    mooncake_master: str,
) -> None:
    """Exercise HBM, pinned HostBufferPool pages, and Mooncake's native multi-buffer API."""
    from furiosa_opt_vllm.decoder import PES

    with ExitStack() as stack:
        device = open_device(PES)
        writer_page = pinned_page(device, slots=2)
        reader_page = pinned_page(device, slots=2)
        writer_store = open_store(mooncake_master)
        stack.callback(writer_store.close)
        reader_store = open_store(mooncake_master)
        stack.callback(reader_store.close)

        namespace = f"ci-vllm-store-{uuid4().hex}"
        writer, write_operation = _worker(writer_page, writer_store, f"{namespace}@prompt-0")
        stack.callback(writer._region_group.close)
        reader, read_operation = _worker(reader_page, reader_store, f"{namespace}@prompt-0")
        stack.callback(reader._region_group.close)
        write_operations = [
            write_operation,
            replace(
                write_operation,
                block_id=1,
                key=f"{namespace}@prompt-1",
                block_hash=b"contract-1",
            ),
        ]
        read_operations = [
            read_operation,
            replace(
                read_operation,
                block_id=1,
                key=f"{namespace}@prompt-1",
                block_hash=b"contract-1",
            ),
        ]

        for index, value in enumerate((37, 38)):
            fill_slot(writer_page, index, value)
            host_to_device(writer_page, index)
            fill_slot(writer_page, index, 0)
            device_to_host(writer_page, index)
            assert contents_slot(writer_page, index) == bytes([value]) * PAGE_BYTES

        writer_addresses = [[writer._page_addresses[index]] for index in range(2)]
        assert writer._put_batch(
            write_operations,
            writer_addresses,
            [[PAGE_BYTES], [PAGE_BYTES]],
        )

        reservation = SimpleNamespace(indices=(0, 1))
        loaded, slots, succeeded = reader._get_batch(
            "contract-request", read_operations, reservation
        )
        assert succeeded
        assert loaded == read_operations
        assert slots == [0, 1]

        for index, value in enumerate((37, 38)):
            host_to_device(reader_page, index)
            fill_slot(reader_page, index, 0)
            device_to_host(reader_page, index)
            assert contents_slot(reader_page, index) == bytes([value]) * PAGE_BYTES
