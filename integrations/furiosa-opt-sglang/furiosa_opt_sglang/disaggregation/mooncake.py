"""Adapt SGLang Mooncake's chunked staging path to engine-owned KV pages."""

from __future__ import annotations

import threading
from dataclasses import replace
from typing import Any

import numpy as np
from sglang.srt.disaggregation.base import KVPoll
from sglang.srt.disaggregation.mooncake.conn import MooncakeKVManager, MooncakeKVReceiver
from sglang.srt.environ import envs
from sglang.srt.runtime_context import get_schedule

from furiosa_opt_models.serving.staging import LayerPageRoutes, TransferKind
from furiosa_opt_sglang.decoder.cache import Cache
from furiosa_opt_sglang.disaggregation.staging import (
    STAGING_BRANCH_TP_SENTINEL,
    PointerlessStagingKVDataPointers,
    StagingBuffer,
    attach_manager_staging,
    init_decode_staging_allocator,
    init_prefill_staging_buffers,
    manager_staging_group,
    pause_manager_staging,
    release_manager_staging,
    staging_page_addresses,
)


class FuriosaMooncakeKVManager(MooncakeKVManager):
    """Keep Mooncake's room/chunk lifecycle and stage engine pages through its ring."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        self.engine_cache: Cache | None = None
        self._remote_tp_sizes: dict[str, int] = {}
        self._remote_tp_sizes_lock = threading.Lock()
        super().__init__(*args, **kwargs)

    def _register_staging_memory(self, ptr: int, size: int) -> None:
        result = self.engine.batch_register([ptr], [size])
        if result != 0:
            raise RuntimeError(
                f"Mooncake could not register bounded staging memory at 0x{ptr:x} ({size} bytes)"
            )

    def register_buffer_to_engine(self) -> None:
        """Register only auxiliary buffers; engine KV addresses remain private."""
        if len(self.kv_args.kv_data_ptrs) or len(self.kv_args.kv_data_lens):
            raise RuntimeError("engine-owned Mooncake KV pages must not expose device pointers")
        super().register_buffer_to_engine()

    def teardown(self) -> None:
        """Release local staging only after Mooncake stops using its registrations."""
        pause_manager_staging(self)
        workers = tuple(getattr(self, "_worker_threads", ()))
        super().teardown()
        if any(worker.is_alive() for worker in workers):
            raise RuntimeError("cannot release Mooncake staging while a transfer worker is alive")
        release_manager_staging(self)

    def _init_staging_buffers(self, count: int) -> None:
        self._staging_ctx.buffers = init_prefill_staging_buffers(
            self._register_staging_memory,
            self.kv_args,
            count,
            get_schedule().chunked_prefill_size,
            "Mooncake",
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

    def attach_cache(self, cache: Cache) -> None:
        if self.is_mla_backend or self.is_hybrid_mla_backend:
            raise NotImplementedError(
                "SGLang Mooncake engine staging requires ordinary attention KV"
            )
        caches = tuple(cache.storages)
        if not caches:
            raise RuntimeError("SGLang Mooncake needs resident engine KV storage")
        expected_item_lens = cache.transfer_item_lens()
        layers = len(expected_item_lens) // 2
        if getattr(self.kv_args, "num_draft_entries", 0):
            raise NotImplementedError("SGLang Mooncake does not transfer a separate draft KV pool")
        if len(self.kv_args.kv_data_ptrs) or len(self.kv_args.kv_data_lens):
            raise ValueError("SGLang Mooncake engine cache must not expose device KV pointers")
        if self.kv_args.kv_item_lens != expected_item_lens:
            raise ValueError("SGLang Mooncake item geometry differs from engine KV storage")
        if self.kv_args.page_size != cache.page_size:
            raise ValueError("SGLang and engine Mooncake page sizes differ")
        cache.bind_transfer_manager(self)
        self.engine_cache = cache
        attach_manager_staging(self, cache)
        self.kv_args.kv_head_num = cache.pages.heads
        self.kv_args.total_kv_head_num = cache.pages.heads
        self.kv_buffer_tensors = {
            "k_buffers": [None] * layers,
            "v_buffers": [None] * layers,
            "page_size": cache.page_size,
        }
        self.kv_args.kv_data_ptrs = PointerlessStagingKVDataPointers()

    def send_kvcache(self, *_args: Any, **_kwargs: Any) -> Any:
        """Prevent Mooncake's direct path from reading engine-owned KV pages."""
        raise RuntimeError("engine-owned Mooncake KV pages require bounded host staging")

    def send_kvcache_dcp(self, *_args: Any, **_kwargs: Any) -> Any:
        """DCP packing reads device KV pointers, which the engine cache does not expose."""
        raise RuntimeError("engine-owned Mooncake KV pages do not support direct DCP transfer")

    def send_kvcache_slice(self, *_args: Any, **_kwargs: Any) -> Any:
        """Prevent Mooncake's sliced direct path from reading engine-owned KV pages."""
        raise RuntimeError("engine-owned Mooncake KV pages require bounded host staging")

    def release_cache(self, cache: Cache) -> None:
        """Drop local DMA bindings before SGLang releases this cache generation."""
        if self.engine_cache is not cache:
            raise RuntimeError("SGLang Mooncake cache release names a different token pool")
        release_manager_staging(self)
        self.kv_args.kv_data_ptrs = []

    def _publish_peer_registration(self, mooncake_session_id: str, decode_kv_args: Any):
        """Select SGLang staging without changing the TP used for actual transfer math."""
        tp_size = decode_kv_args.dst_attn_tp_size
        with self._remote_tp_sizes_lock:
            previous_tp_size = self._remote_tp_sizes.get(mooncake_session_id)
            self._remote_tp_sizes[mooncake_session_id] = tp_size

            def restore_tp_size() -> None:
                if previous_tp_size is None:
                    self._remote_tp_sizes.pop(mooncake_session_id, None)
                else:
                    self._remote_tp_sizes[mooncake_session_id] = previous_tp_size

            # SGLang 0.5.22 selects staging when the advertised TP differs from local TP.
            # Furiosa needs staging even when the real TP sizes match. Preserve the real size
            # above and advertise this sentinel only for branch selection; _do_staging_transfer
            # restores the real size before SGLang computes transfer layout and head slicing.
            # Workers can observe registration immediately, so never mutate the input afterward.
            try:
                published_info = replace(
                    decode_kv_args, dst_attn_tp_size=STAGING_BRANCH_TP_SENTINEL
                )
                mismatch = super()._publish_peer_registration(mooncake_session_id, published_info)
            except BaseException:
                restore_tp_size()
                raise
            if mismatch is not None:
                restore_tp_size()
            return mismatch

    def _remote_tp_size(self, mooncake_session_id: str) -> int:
        with self._remote_tp_sizes_lock:
            try:
                return self._remote_tp_sizes[mooncake_session_id]
            except KeyError:
                raise RuntimeError(
                    f"Mooncake has no staging TP size for session {mooncake_session_id}"
                ) from None

    def _do_staging_transfer(
        self,
        staging_strategy: Any,
        kv_chunk: Any,
        req: Any,
        target_info: Any,
        chunked_dst_kv_indice: Any,
        executor: Any,
        queue: Any,
        prefill_unique_rank: int,
    ):
        session_id = req.mooncake_session_id
        staging_target = replace(target_info, dst_attn_tp_size=self._remote_tp_size(session_id))
        return super()._do_staging_transfer(
            staging_strategy,
            kv_chunk,
            req,
            staging_target,
            chunked_dst_kv_indice,
            executor,
            queue,
            prefill_unique_rank,
        )

    def maybe_send_extra(
        self,
        req: Any,
        prefill_state_indices: Any,
        executor: Any,
        target_rank_registration_info: Any = None,
    ) -> int:
        if target_rank_registration_info is not None:
            target_rank_registration_info = replace(
                target_rank_registration_info,
                dst_attn_tp_size=self._remote_tp_size(req.mooncake_session_id),
            )
        return super().maybe_send_extra(
            req,
            prefill_state_indices,
            executor,
            target_rank_registration_info,
        )

    def send_kvcache_staged(
        self,
        mooncake_session_id: str,
        prefill_kv_indices: np.ndarray,
        dst_staging_ptr: int,
        dst_staging_size: int,
        dst_tp_rank: int,
        dst_attn_tp_size: int,
        dst_kv_item_len: int,
        dst_layer_ids: list[int],
        staging_buffer: StagingBuffer | None = None,
        dst_slot_layer_ids: list[int] | None = None,
    ) -> int:
        cache = self.engine_cache
        if cache is None or not cache.storages or staging_buffer is None:
            raise RuntimeError("SGLang Mooncake engine staging is not initialized")
        page_ids = [int(page) for page in prefill_kv_indices]
        if not page_ids:
            return 0
        if self.attn_tp_size != 1 or dst_attn_tp_size != 1 or dst_tp_rank < 0:
            raise NotImplementedError(
                "SGLang Mooncake engine staging requires single-TP cache layouts"
            )
        item_lens = tuple(self.kv_args.kv_item_lens)
        if not item_lens or any(item_len != item_lens[0] for item_len in item_lens):
            raise NotImplementedError(
                "SGLang Mooncake engine staging requires uniform KV item geometry"
            )
        if dst_kv_item_len != item_lens[0]:
            raise ValueError("SGLang Mooncake peer item geometry differs from engine KV storage")
        layer_ids = list(self.kv_args.kv_layer_ids)
        if dst_layer_ids != layer_ids or (dst_slot_layer_ids and dst_slot_layer_ids != layer_ids):
            raise NotImplementedError(
                "SGLang Mooncake engine staging requires identity KV layer mapping"
            )
        group = manager_staging_group(self)
        if group is None:
            raise RuntimeError("SGLang Mooncake has no attached engine staging group")
        pool = staging_buffer.attach_cache(cache, group)
        host_block_bytes = pool.page_bytes
        transfer_bytes = len(page_ids) * host_block_bytes
        if transfer_bytes > staging_buffer.get_size() or transfer_bytes > dst_staging_size:
            raise ValueError(
                f"Mooncake chunk needs {transfer_bytes} staging bytes, source has "
                f"{staging_buffer.get_size()} and destination has {dst_staging_size}"
            )
        peer_info = self.decode_kv_args_table.get(mooncake_session_id)
        if peer_info is None:
            raise RuntimeError(
                f"Mooncake has no registration for staging session {mooncake_session_id}"
            )
        destination_addresses = staging_page_addresses(
            dst_staging_ptr,
            dst_staging_size,
            len(page_ids),
            host_block_bytes,
        )
        leases = staging_buffer.lease_pool
        reservation = leases.try_acquire(len(page_ids))
        if reservation is None:
            raise RuntimeError("SGLang Mooncake staging buffer is already in use")
        copy_started = False
        transport_started = False
        try:
            pages_by_layer = {
                layer: LayerPageRoutes(page_ids, reservation.pages)
                for storage in cache.storages
                for layer in storage.spec.layers
            }
            leases.begin(reservation, TransferKind.COPY)
            copy_started = True
            pool.copy_pages(pages_by_layer, to_host=True).wait()
            leases.finish(reservation, TransferKind.COPY)
            copy_started = False
            source_addresses = staging_page_addresses(
                staging_buffer.get_ptr(),
                staging_buffer.get_size(),
                len(reservation.pages),
                host_block_bytes,
                reservation.pages,
            )
            leases.begin(reservation, TransferKind.TRANSPORT)
            transport_started = True
            transfers = [
                (
                    address,
                    destination_addresses[index],
                    host_block_bytes,
                )
                for index, address in enumerate(source_addresses)
            ]
            result = self._transfer_data(mooncake_session_id, transfers)
            if result != 0:
                raise RuntimeError(f"Mooncake engine staging transfer failed with status {result}")
            leases.finish(reservation, TransferKind.TRANSPORT)
            transport_started = False
            leases.release(reservation)
            return result
        except BaseException as transfer_error:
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
                    "Mooncake transfer and staging cleanup failed",
                    [transfer_error, *cleanup_errors],
                ) from None
            raise


class FuriosaMooncakeKVReceiver(MooncakeKVReceiver):
    """Wait for the engine scatter after SGLang reports a received staging chunk."""

    def init(self, *args: Any, **kwargs: Any) -> Any:
        result = super().init(*args, **kwargs)
        if self.kv_mgr.enable_staging and self.conclude_state != KVPoll.Failed:
            self.require_staging = True
        return result
