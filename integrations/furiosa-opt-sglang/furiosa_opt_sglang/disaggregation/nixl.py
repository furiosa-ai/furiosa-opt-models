"""Adapt SGLang's NIXL prefill/decode path to native pinned pages."""

from __future__ import annotations

import threading
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
from sglang.srt.disaggregation.base import KVPoll
from sglang.srt.disaggregation.nixl.conn import NixlKVManager, NixlKVReceiver
from sglang.srt.disaggregation.utils import DisaggregationMode
from sglang.srt.environ import envs
from sglang.srt.runtime_context import get_schedule

from furiosa_opt_models.cache_transfer import PageLayout
from furiosa_opt_models.serving.staging import (
    LayerPageRoutes,
    PageLease,
    TransferKind,
)
from furiosa_opt_sglang.decoder.cache import Cache

from .staging import (
    STAGING_BRANCH_TP_SENTINEL,
    StagingBuffer,
    attach_manager_staging,
    init_decode_staging_allocator,
    init_prefill_staging_buffers,
    manager_staging_group,
    staging_page_addresses,
)


@dataclass(slots=True)
class _StagingHandle:
    buffer: StagingBuffer
    reservation: PageLease


class FuriosaNixlKVManager(NixlKVManager):
    """Keep SGLang's NIXL control protocol and route KV through bounded host staging."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        self.engine_cache: Cache | None = None
        self._staging_handles: dict[int, _StagingHandle] = {}
        self._uncertain_staging_handles: dict[int, Any] = {}
        self._staging_handle_lock = threading.Lock()
        super().__init__(*args, **kwargs)

    def _add_remote_peer(self, decode_kv_args: Any) -> None:
        """Select SGLang's staging branch even when both sides use the same attention TP."""
        if (
            self.disaggregation_mode == DisaggregationMode.PREFILL
            and decode_kv_args.agent_name not in self.decode_kv_args_table
        ):
            if decode_kv_args.decode_tp_size != self.attn_tp_size:
                raise NotImplementedError("engine NIXL staging requires matching attention TP")
            decode_kv_args = replace(decode_kv_args, decode_tp_size=STAGING_BRANCH_TP_SENTINEL)
        super()._add_remote_peer(decode_kv_args)

    def register_buffer_to_engine(self) -> None:
        """Register NIXL auxiliary buffers without treating placeholder KV pointers as device KV."""
        args = self.kv_args
        pointers, lengths, kinds = args.kv_data_ptrs, args.kv_data_lens, args.kv_data_mem_kinds
        args.kv_data_ptrs, args.kv_data_lens, args.kv_data_mem_kinds = [], [], []
        try:
            super().register_buffer_to_engine()
        finally:
            args.kv_data_ptrs, args.kv_data_lens, args.kv_data_mem_kinds = (
                pointers,
                lengths,
                kinds,
            )

    def _register_staging_memory(self, address: int, size: int) -> None:
        descs = self.agent.register_memory([(address, size, 0, "")], "DRAM")
        if not descs:
            raise RuntimeError(
                f"NIXL could not register pinned host staging at 0x{address:x} ({size} bytes)"
            )

    def _await_handles(self, handles: list[Any], *, failure_seen: bool) -> tuple[bool, bool]:
        handles = list(handles)
        with self._staging_handle_lock:
            known = {id(handle) for handle in handles}
            handles.extend(
                handle
                for identifier, handle in self._uncertain_staging_handles.items()
                if identifier not in known
            )
        settled, failed = super()._await_handles(handles, failure_seen=failure_seen)
        if not settled:
            return settled, failed
        cleanup_errors = []
        with self._staging_handle_lock:
            for handle in handles:
                staged = self._staging_handles.get(id(handle))
                if staged is None:
                    continue
                try:
                    staged.buffer.lease_pool.finish(staged.reservation, TransferKind.TRANSPORT)
                    staged.buffer.lease_pool.release(staged.reservation)
                except BaseException as error:
                    cleanup_errors.append(error)
                else:
                    del self._staging_handles[id(handle)]
                    self._uncertain_staging_handles.pop(id(handle), None)
        if cleanup_errors:
            raise BaseExceptionGroup(
                "could not release completed NIXL staging pages", cleanup_errors
            )
        return settled, failed

    def _init_staging_buffers(self, count: int) -> None:
        self._staging_ctx.buffers = init_prefill_staging_buffers(
            self._register_staging_memory,
            self.kv_args,
            count,
            get_schedule().chunked_prefill_size,
            "NIXL",
        )
        if self.engine_cache is not None:
            attach_manager_staging(self, self.engine_cache)

    def _init_staging_allocator(self) -> None:
        size = envs.SGLANG_DISAGG_STAGING_POOL_SIZE_MB.get() * 1024 * 1024
        self._staging_ctx.allocator = init_decode_staging_allocator(
            self._register_staging_memory, size, sum(self.kv_args.kv_item_lens)
        )
        if self.engine_cache is not None:
            attach_manager_staging(self, self.engine_cache)

    def _prepare_payload_xfer(self, peer_info: Any) -> None:
        cache = self.engine_cache
        if cache is None or not cache.storages:
            raise RuntimeError("engine NIXL staging has no allocated cache")
        if self.is_mla_backend or self.is_hybrid_mla_backend:
            raise NotImplementedError("engine NIXL staging requires ordinary attention KV")
        if self.kv_args.state_types:
            raise NotImplementedError("engine NIXL staging transfers attention KV only")
        if peer_info.requires_dcp_relayout:
            raise NotImplementedError("engine NIXL staging does not support DCP relayout")
        if peer_info.decode_tp_size not in (self.attn_tp_size, STAGING_BRANCH_TP_SENTINEL):
            raise NotImplementedError("engine NIXL staging requires matching attention TP")
        if peer_info.dst_kv_item_lens != self.kv_args.kv_item_lens:
            raise ValueError("prefill and decode NIXL page geometry differs")
        if len(peer_info.dst_kv_ptrs) != len(self.kv_args.kv_data_ptrs):
            raise ValueError("prefill and decode NIXL layer counts differ")
        if not peer_info.staging_base_ptr or not peer_info.staging_total_size:
            raise ValueError("decode peer did not register its bounded NIXL staging ring")
        peer_info.dst_homogeneous_mem_kind = "DRAM"

    def send_kvcache_slice(self, *_args: Any, **_kwargs: Any) -> Any:
        """Prevent NIXL's direct path from reading placeholder KV pointers."""
        raise RuntimeError("engine-owned NIXL KV pages require bounded host staging")

    def attach_cache(self, cache: Cache) -> None:
        caches = tuple(cache.storages)
        if not caches:
            raise RuntimeError("SGLang NIXL needs allocated engine KV storage")
        cache.bind_transfer_manager(self)
        layout = PageLayout.of(caches, cache.pages.chips)
        layers = sorted(layer for storage in caches for layer in storage.spec.layers)
        if not layers or layers != list(range(len(layers))):
            raise ValueError("SGLang NIXL cache layers must be unique and contiguous")
        if layout.buffer_bytes % 2:
            raise ValueError("engine KV pages cannot be split into K and V items")
        expected_items = {
            layer: size // 2
            for storage, ranges in zip(caches, layout.layer_ranges, strict=True)
            for layer, (_, size) in zip(storage.spec.layers, ranges, strict=True)
        }
        item_lengths = self.kv_args.kv_item_lens
        data_lengths = self.kv_args.kv_data_lens
        pointers = self.kv_args.kv_data_ptrs
        if not (len(item_lengths) == len(data_lengths) == len(pointers) == 2 * len(layers)):
            raise ValueError("SGLang NIXL metadata count differs from engine KV layers")
        for index, layer in enumerate(layers):
            item_bytes = expected_items[layer]
            if item_lengths[2 * index : 2 * index + 2] != [item_bytes, item_bytes]:
                raise ValueError("SGLang NIXL metadata differs from engine KV page geometry")
            expected_length = item_bytes * caches[0].count
            if data_lengths[2 * index : 2 * index + 2] != [expected_length, expected_length]:
                raise ValueError("SGLang NIXL capacity differs from engine KV storage")
        if self.kv_args.page_size != cache.page_size:
            raise ValueError("SGLang and engine NIXL page sizes differ")
        if any(storage.count != caches[0].count for storage in caches):
            raise ValueError("SGLang NIXL cache groups must have the same page count")

        self.engine_cache = cache
        attach_manager_staging(self, cache)
        self.kv_args.kv_head_num = cache.pages.heads
        self.kv_args.total_kv_head_num = cache.pages.heads
        self.kv_buffer_tensors = {
            "k_buffers": [None] * len(layers),
            "v_buffers": [None] * len(layers),
            "page_size": cache.page_size,
        }

    def release_cache(self, cache: Cache) -> None:
        """Drop local DMA bindings before SGLang releases this cache generation."""
        if self.engine_cache is not cache:
            raise RuntimeError("SGLang NIXL cache release names a different token pool")
        from furiosa_opt_sglang.disaggregation.staging import release_manager_staging

        release_manager_staging(self)

    def set_kv_buffer_tensors(
        self,
        k_buffers: list,
        v_buffers: list,
        page_size: int,
        slot_layer_ids: list[int] | None = None,
    ) -> None:
        """Keep upstream registration placeholders; NIXL moves pages through host staging."""
        _ = (k_buffers, v_buffers, slot_layer_ids)
        if page_size != self.kv_args.page_size:
            raise ValueError("SGLang NIXL and engine cache page sizes differ")

    def send_kvcache_staged(
        self,
        peer_name: str,
        prefill_kv_indices: np.ndarray,
        dst_staging_ptr: int,
        dst_staging_size: int,
        dst_gpu_id: int,
        dst_tp_rank: int,
        dst_attn_tp_size: int,
        dst_kv_item_len: int,
        notif: str,
        staging_buffer: StagingBuffer | None = None,
        **_kwargs: Any,
    ) -> Any:
        _ = (dst_gpu_id, dst_tp_rank, dst_attn_tp_size, dst_kv_item_len)
        cache = self.engine_cache
        if cache is None or staging_buffer is None:
            raise RuntimeError("engine NIXL staging is not initialized")
        group = manager_staging_group(self)
        if group is None:
            raise RuntimeError("SGLang NIXL has no attached staging group")
        page_ids = [int(page) for page in prefill_kv_indices]
        if not page_ids:
            raise ValueError("NIXL staging transfer needs at least one cache page")
        staging = staging_buffer.attach_cache(cache, group)
        page_bytes = staging.page_bytes
        transfer_bytes = len(page_ids) * page_bytes
        if transfer_bytes > min(staging_buffer.get_size(), dst_staging_size):
            raise ValueError("NIXL chunk exceeds the source or destination staging capacity")
        peer_info = self.decode_kv_args_table.get(peer_name)
        if peer_info is None:
            raise RuntimeError(f"NIXL has no registration for staging peer {peer_name}")
        destination_addresses = staging_page_addresses(
            dst_staging_ptr, dst_staging_size, len(page_ids), page_bytes
        )

        leases = staging_buffer.lease_pool
        reservation = leases.try_acquire(len(page_ids))
        if reservation is None:
            raise RuntimeError("SGLang NIXL staging pool is full")
        copy_started = False
        transport_started = False
        uncertain_submission = False
        try:
            host_pages = reservation.pages
            routes = {
                layer: LayerPageRoutes(page_ids, host_pages)
                for storage in cache.storages
                for layer in storage.spec.layers
            }
            leases.begin(reservation, TransferKind.COPY)
            copy_started = True
            staging.copy_pages(routes, to_host=True).wait()
            leases.finish(reservation, TransferKind.COPY)
            copy_started = False
            source_addresses = staging_page_addresses(
                staging_buffer.get_ptr(),
                staging_buffer.get_size(),
                len(host_pages),
                page_bytes,
                host_pages,
            )
            leases.begin(reservation, TransferKind.TRANSPORT)
            transport_started = True
            src_reqs = np.asarray(
                [[address, page_bytes, 0] for address in source_addresses], dtype=np.int64
            )
            dst_reqs = np.asarray(
                [[address, page_bytes, 0] for address in destination_addresses], dtype=np.int64
            )
            src_descs = self.agent.get_xfer_descs(src_reqs, "DRAM")
            dst_descs = self.agent.get_xfer_descs(dst_reqs, "DRAM")
            handle = self.agent.initialize_xfer(
                "WRITE", src_descs, dst_descs, peer_name, notif.encode("ascii")
            )
            if not handle:
                raise RuntimeError("NIXL could not create the staging transfer")
            staged = _StagingHandle(staging_buffer, reservation)
            with self._staging_handle_lock:
                self._staging_handles[id(handle)] = staged
            try:
                status = self.agent.transfer(handle)
            except BaseException:
                with self._staging_handle_lock:
                    self._uncertain_staging_handles[id(handle)] = handle
                uncertain_submission = True
                raise
            if status == "ERR":
                with self._staging_handle_lock:
                    self._uncertain_staging_handles[id(handle)] = handle
                uncertain_submission = True
                raise RuntimeError("NIXL could not post the staging transfer")
            return handle
        except BaseException as transfer_error:
            if uncertain_submission:
                raise
            cleanup_errors = []
            if transport_started:
                try:
                    leases.finish(reservation, TransferKind.TRANSPORT)
                except BaseException as error:
                    cleanup_errors.append(error)
            if not cleanup_errors:
                try:
                    if copy_started:
                        leases.finish(reservation, TransferKind.COPY)
                    leases.release(reservation)
                except BaseException as error:
                    cleanup_errors.append(error)
            if cleanup_errors:
                raise BaseExceptionGroup(
                    "NIXL transfer and staging cleanup failed", [transfer_error, *cleanup_errors]
                ) from None
            raise


class FuriosaNixlKVReceiver(NixlKVReceiver):
    """Always scatter received staging pages into engine HBM, even when TP sizes match."""

    def init(self, *args: Any, **kwargs: Any) -> Any:
        result = super().init(*args, **kwargs)
        if (
            isinstance(self.kv_mgr, FuriosaNixlKVManager)
            and self.kv_mgr.enable_staging
            and self.conclude_state != KVPoll.Failed
        ):
            self.require_staging = True
        return result
