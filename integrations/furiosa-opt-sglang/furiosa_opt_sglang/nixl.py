"""NIXL adapters for engine-owned KV pages and HiCache storage."""

from __future__ import annotations

import threading
from contextlib import ExitStack
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
from sglang.srt.disaggregation.base import KVPoll
from sglang.srt.disaggregation.nixl.conn import NixlKVManager, NixlKVReceiver
from sglang.srt.disaggregation.utils import DisaggregationMode
from sglang.srt.environ import envs
from sglang.srt.mem_cache.storage.nixl.hicache_nixl import HiCacheNixl
from sglang.srt.runtime_context import get_schedule
from typing_extensions import override

from furiosa_opt_engine.cache_transfer import HostStaging, HostStagingPages
from furiosa_opt_sglang.cache import Cache
from furiosa_opt_sglang.offload import pages
from furiosa_opt_sglang.staging import (
    _NIXL_REGISTRATION_FRAME_COUNT,
    _NIXL_ROOM_FRAME_INDEX,
    STAGING_BRANCH_TP_SENTINEL,
    StagingBuffer,
    _StagingRegistrationMixin,
    attach_manager_staging,
    init_decode_staging_allocator,
    init_prefill_staging_buffers,
    manager_staging_group,
    staging_page_addresses,
)

if TYPE_CHECKING:
    from sglang.srt.mem_cache.hicache_storage import HiCacheStorageConfig


class FuriosaHiCacheNixl(HiCacheNixl):
    """Keep NIXL's keys and transfer lifecycle while describing opaque pages directly."""

    def __init__(self, storage_config: HiCacheStorageConfig, options: Any = None) -> None:
        del options  # NIXL configuration is read from storage_config.extra_config.
        extra = storage_config.extra_config or {}
        super().__init__(storage_config, extra.get("file_path", "/tmp/hicache_storage"))

    @override
    def register_mem_pool_host(self, mem_pool_host: Any) -> None:
        if not hasattr(mem_pool_host, "host_cache"):
            raise TypeError("Furiosa NIXL requires SGLang's engine-backed host pool")
        if mem_pool_host.layout not in ("page_first", "page_first_direct"):
            raise ValueError("Furiosa NIXL requires page-first engine host pages")

        # Invoke only HiCacheStorage's registration. The native NIXL method assumes one
        # contiguous torch tensor; this adapter registers each independent engine page instead.
        super(HiCacheNixl, self).register_mem_pool_host(mem_pool_host)
        self._logical_anchor = False
        self.is_zero_copy = True
        if self.needs_page_alignment and not mem_pool_host.is_stride_page_aligned(4096):
            raise ValueError(
                "NIXL O_DIRECT requires every engine host page address and size to be "
                "4096-byte aligned"
            )

        try:
            regions = mem_pool_host.host_cache.regions()
            if len(regions) != mem_pool_host.page_num:
                raise ValueError("engine host pool region count differs from its page count")
            for page, (address, size) in enumerate(regions):
                self._pre_register_host(address, size, f"engine_page_{page}")
        except BaseException:
            self.close()
            raise

    @override
    def _get_key_list_from_meta(self, keys: list[str]) -> list[str]:
        # Match NIXL's native flat-page key convention. Its direct MHA path splits a framework
        # tensor into _k/_v objects; engine pages are opaque complete pages, so preserve the
        # native one-object-per-page keys used by its flat-page path.
        return [self._get_suffixed_key(key) for key in keys]

    @override
    def batch_exists(self, keys: list[str], extra_info: Any = None) -> int:
        present = self._query_keys_exist(self._get_key_list_from_meta(keys))
        for index, exists in enumerate(present):
            if not exists:
                return index
        return min(len(keys), len(present))

    @override
    def _batch_get_postprocess(self, host_indices: torch.Tensor, results: list[bool]) -> list[bool]:
        # NIXL has completed its READ before returning from batch_get_v1. The registered engine
        # page was the destination, so no bounce-buffer copy-back is needed.
        del host_indices
        return results

    @override
    def batch_get_v1(
        self, keys: list[str], host_indices: torch.Tensor, extra_info: Any = None
    ) -> list[bool]:
        with self._access_pages(host_indices, len(keys)):
            return super().batch_get_v1(keys, host_indices, extra_info)

    @override
    def batch_set_v1(
        self, keys: list[str], host_indices: torch.Tensor, extra_info: Any = None
    ) -> list[bool]:
        if self.backup_skip:
            return super().batch_set_v1(keys, host_indices, extra_info)
        with self._access_pages(host_indices, len(keys)):
            return super().batch_set_v1(keys, host_indices, extra_info)

    @override
    def batch_get_v2(self, transfers: list[Any], extra_info: Any = None) -> dict[str, list[bool]]:
        with self._access_transfer_pages(transfers):
            return super().batch_get_v2(transfers, extra_info)

    @override
    def batch_set_v2(self, transfers: list[Any], extra_info: Any = None) -> dict[str, list[bool]]:
        with self._access_transfer_pages(transfers):
            return super().batch_set_v2(transfers, extra_info)

    def _access_pages(self, host_indices: torch.Tensor, page_count: int) -> ExitStack:
        if self.mem_pool_host is None:
            raise RuntimeError("NIXL host pages have not been registered")
        page_indices = pages(host_indices, self.mem_pool_host.page_size)
        if len(page_indices) != page_count:
            raise ValueError("NIXL key count differs from the number of engine pages")
        accesses = ExitStack()
        try:
            for page in sorted(set(page_indices)):
                accesses.enter_context(self.mem_pool_host.host_cache.buffer(page).access())
        except BaseException:
            accesses.close()
            raise
        return accesses

    def _access_transfer_pages(self, transfers: list[Any]) -> ExitStack:
        accesses = ExitStack()
        pages_to_access: dict[tuple[int, int], tuple[Any, int]] = {}
        try:
            for transfer in transfers:
                context = self._hybrid_pool_ctx.get(transfer.name)
                host_pool = (
                    context.host_pool
                    if context is not None
                    else getattr(self, "registered_pools", {}).get(transfer.name)
                )
                if (
                    host_pool is None
                    and str(getattr(transfer.name, "value", transfer.name)) == "kv"
                ):
                    host_pool = self.mem_pool_host
                cache = getattr(host_pool, "host_cache", None)
                if cache is None:
                    continue
                keys = transfer.keys or []
                indices = transfer.host_indices
                if not keys or indices is None:
                    continue
                if indices.numel() != len(keys) * host_pool.page_size:
                    continue
                page_indices = pages(indices, host_pool.page_size)
                if len(page_indices) != len(keys):
                    raise ValueError("NIXL v2 key count differs from the number of engine pages")
                for page in page_indices:
                    identity = (id(cache), page)
                    pages_to_access[identity] = (cache, page)
            for _, (cache, page) in sorted(pages_to_access.items()):
                accesses.enter_context(cache.buffer(page).access())
        except BaseException:
            accesses.close()
            raise
        return accesses


@dataclass(slots=True)
class _StagingHandle:
    pool: HostStaging
    reservation: HostStagingPages
    transport_completed: bool = False


class FuriosaNixlKVManager(NixlKVManager):
    """SGLang 0.5.22 NIXL manager with bounded staging for engine-owned KV pages."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        self.engine_cache: Cache | None = None
        self._staging_handles: dict[int, _StagingHandle] = {}
        self._staging_handle_lock = threading.Lock()
        super().__init__(*args, **kwargs)

    def _add_remote_peer(self, decode_kv_args: Any) -> None:
        """Select SGLang's native staging branch for engine-owned KV pages."""
        staging_segments = getattr(decode_kv_args, "_furiosa_staging_segments", None)
        if (
            self.disaggregation_mode == DisaggregationMode.PREFILL
            and decode_kv_args.agent_name not in self.decode_kv_args_table
        ):
            if decode_kv_args.decode_tp_size != self.attn_tp_size:
                raise NotImplementedError(
                    "engine NIXL staging requires matching prefill/decode attention TP"
                )
            # SGLang 0.5.22 selects its NIXL staging path by comparing TP sizes. Furiosa
            # requires staging even at equal TP because the engine owns the KV pages. Validate
            # the real TP size above, then use this sentinel only to select that staging branch;
            # Furiosa's staged sender does not use it as a TP size.
            decode_kv_args = replace(decode_kv_args, decode_tp_size=STAGING_BRANCH_TP_SENTINEL)
            if staging_segments is not None:
                decode_kv_args._furiosa_staging_segments = staging_segments
        super()._add_remote_peer(decode_kv_args)

    def register_buffer_to_engine(self) -> None:
        """Register SGLang aux/state buffers, not protocol-only KV placeholders."""
        args = self.kv_args
        pointers, lengths, kinds = (
            args.kv_data_ptrs,
            args.kv_data_lens,
            args.kv_data_mem_kinds,
        )
        args.kv_data_ptrs, args.kv_data_lens, args.kv_data_mem_kinds = [], [], []
        try:
            super().register_buffer_to_engine()
        finally:
            args.kv_data_ptrs, args.kv_data_lens, args.kv_data_mem_kinds = (
                pointers,
                lengths,
                kinds,
            )

    def _register_staging_memory(self, ptr: int, size: int) -> None:
        descs = self.agent.register_memory([(ptr, size, 0, "")], "DRAM")
        if not descs:
            raise RuntimeError(
                f"NIXL could not register engine-pinned staging memory (ptr=0x{ptr:x}, size={size})"
            )

    def ensure_staging_quiescent(self) -> None:
        """Refuse cache release while a NIXL handle can still access a staging page."""
        with self._staging_handle_lock:
            pending = len(self._staging_handles)
        if pending:
            raise RuntimeError(
                f"cannot release the KV cache with {pending} NIXL staging transfers pending"
            )

    def _await_handles(self, handles: list[Any], *, failure_seen: bool) -> tuple[bool, bool]:
        settled, failed = super()._await_handles(handles, failure_seen=failure_seen)
        if not settled:
            return settled, failed
        cleanup_errors = []
        with self._staging_handle_lock:
            for handle in handles:
                handle_id = id(handle)
                staged = self._staging_handles.get(handle_id)
                if staged is None:
                    continue
                try:
                    if not staged.transport_completed:
                        staged.pool.complete_transport(staged.reservation)
                        staged.transport_completed = True
                    staged.pool.release(staged.reservation)
                except BaseException as error:
                    cleanup_errors.append(error)
                else:
                    del self._staging_handles[handle_id]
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
        if self.engine_cache is not None and self.engine_cache.storage is not None:
            attach_manager_staging(self, self.engine_cache.storage, self.engine_cache.pages.chips)

    def _init_staging_allocator(self) -> None:
        size = envs.SGLANG_DISAGG_STAGING_POOL_SIZE_MB.get() * 1024 * 1024
        self._staging_ctx.allocator = init_decode_staging_allocator(
            self._register_staging_memory, size, sum(self.kv_args.kv_item_lens)
        )
        if self.engine_cache is not None and self.engine_cache.storage is not None:
            attach_manager_staging(self, self.engine_cache.storage, self.engine_cache.pages.chips)

    def _prepare_payload_xfer(self, peer_info: Any) -> None:
        if self.is_mla_backend or self.is_hybrid_mla_backend:
            raise NotImplementedError("engine NIXL staging requires ordinary attention KV")
        if self.kv_args.state_types:
            raise NotImplementedError("engine NIXL staging transfers attention KV only")
        if peer_info.requires_dcp_relayout:
            raise NotImplementedError("engine NIXL staging does not support DCP relayout")
        if peer_info.decode_tp_size not in (
            self.attn_tp_size,
            STAGING_BRANCH_TP_SENTINEL,
        ):
            raise NotImplementedError(
                "engine NIXL staging requires matching prefill/decode attention TP"
            )
        if peer_info.dst_kv_item_lens != self.kv_args.kv_item_lens:
            raise ValueError("prefill and decode engine KV page geometry differs")
        if len(peer_info.dst_kv_ptrs) != len(self.kv_args.kv_data_ptrs):
            raise ValueError("prefill and decode engine KV layer counts differ")
        if not peer_info.staging_base_ptr or not peer_info.staging_total_size:
            raise ValueError("decode peer did not register its bounded NIXL staging ring")
        peer_info.dst_homogeneous_mem_kind = "DRAM"

    def send_kvcache_slice(self, *_args: Any, **_kwargs: Any) -> Any:
        """Never let native NIXL fall back to direct transfer of placeholder pointers."""
        raise RuntimeError("engine-owned NIXL KV pages require a registered bounded staging route")

    def attach_cache(self, cache: Cache) -> None:
        if cache.storage is None:
            raise RuntimeError("SGLang NIXL needs resident engine KV storage")
        page_bytes = cache.pages.pool.bytes * cache.pages.chips
        if page_bytes % 2:
            raise ValueError("engine KV page size cannot split into logical K and V items")
        expected = page_bytes // 2
        entries = 2 * len(cache.storage.layers)
        if not (
            len(self.kv_args.kv_data_ptrs)
            == len(self.kv_args.kv_data_lens)
            == len(self.kv_args.kv_item_lens)
            == entries
        ):
            raise ValueError("SGLang NIXL metadata count differs from engine KV storage")
        if any(item != expected for item in self.kv_args.kv_item_lens):
            raise ValueError("SGLang NIXL metadata differs from engine KV page geometry")
        expected_len = expected * cache.storage.blocks
        if any(length != expected_len for length in self.kv_args.kv_data_lens):
            raise ValueError("SGLang NIXL capacity differs from engine KV storage")
        if self.kv_args.page_size != cache.page_size:
            raise ValueError("SGLang and engine NIXL page sizes differ")
        self.engine_cache = cache
        attach_manager_staging(self, cache.storage, cache.pages.chips)
        self.kv_args.kv_head_num = cache.pages.heads
        self.kv_args.total_kv_head_num = cache.pages.heads
        layers = len(cache.storage.layers)
        self.kv_buffer_tensors = {
            "k_buffers": [None] * layers,
            "v_buffers": [None] * layers,
            "page_size": cache.page_size,
        }

    def set_kv_buffer_tensors(
        self,
        k_buffers: list,
        v_buffers: list,
        page_size: int,
        slot_layer_ids: list[int] | None = None,
    ) -> None:
        """Keep protocol placeholders; engine cache pages are not framework tensors."""
        _ = (k_buffers, v_buffers, slot_layer_ids)
        if page_size != self.kv_args.page_size:
            raise ValueError("SGLang staging and engine cache page sizes differ")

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
        storage = cache.storage if cache is not None else None
        if storage is None or staging_buffer is None:
            raise RuntimeError("engine NIXL staging is not initialized")
        group = manager_staging_group(self)
        if group is None:
            raise RuntimeError("SGLang NIXL has no attached engine staging group")
        page_ids = [int(page) for page in prefill_kv_indices]
        page_count = len(page_ids)
        pool = staging_buffer.attach_cache(storage, cache.pages.chips, group)
        host_page_bytes = pool.layout.page_bytes
        transfer_bytes = page_count * host_page_bytes
        if transfer_bytes > staging_buffer.get_size():
            raise ValueError(
                f"prefill chunk needs {transfer_bytes} staging bytes, "
                f"buffer has {staging_buffer.get_size()}"
            )
        if transfer_bytes > dst_staging_size:
            raise ValueError(
                f"prefill chunk needs {transfer_bytes} decode staging bytes, "
                f"available {dst_staging_size}"
            )
        peer_info = self.decode_kv_args_table.get(peer_name)
        if peer_info is None:
            raise RuntimeError(f"NIXL has no registration for staging peer {peer_name}")
        destination_addresses = staging_page_addresses(
            getattr(peer_info, "_furiosa_staging_segments", None),
            dst_staging_ptr,
            dst_staging_size,
            page_count,
            host_page_bytes,
        )

        reservation = pool.try_acquire(page_count)
        if reservation is None:
            raise RuntimeError("SGLang NIXL staging buffer is already in use")
        transport_started = False
        try:
            pages_by_layer = {index: page_ids for index in range(len(storage.layers))}
            pool.copy_pages(cache, pages_by_layer, reservation, to_host=True).wait()
            source_addresses = pool.begin_transport(reservation)
            transport_started = True
            src_reqs = np.asarray(
                [[address, host_page_bytes, 0] for address in source_addresses],
                dtype=np.int64,
            )
            dst_reqs = np.asarray(
                [[address, host_page_bytes, 0] for address in destination_addresses],
                dtype=np.int64,
            )
            src_descs = self.agent.get_xfer_descs(src_reqs, "DRAM")
            dst_descs = self.agent.get_xfer_descs(dst_reqs, "DRAM")
            handle = self.agent.initialize_xfer(
                "WRITE", src_descs, dst_descs, peer_name, notif.encode("ascii")
            )
            if not handle:
                raise RuntimeError("NIXL could not create the engine staging transfer")
            if self.agent.transfer(handle) == "ERR":
                raise RuntimeError("NIXL could not post the engine staging transfer")
            with self._staging_handle_lock:
                self._staging_handles[id(handle)] = _StagingHandle(pool, reservation)
            return handle
        except BaseException as transfer_error:
            cleanup_errors = []
            if transport_started:
                try:
                    pool.complete_transport(reservation)
                except BaseException as error:
                    cleanup_errors.append(error)
            if not cleanup_errors:
                try:
                    pool.release(reservation)
                except BaseException as error:
                    cleanup_errors.append(error)
            if cleanup_errors:
                raise BaseExceptionGroup(
                    "NIXL transfer and staging cleanup failed",
                    [transfer_error, *cleanup_errors],
                ) from None
            raise


class FuriosaNixlKVReceiver(_StagingRegistrationMixin, NixlKVReceiver):
    """Require scatter/completion tracking for engine pages even when TP matches."""

    _registration_frame_count = _NIXL_REGISTRATION_FRAME_COUNT
    _registration_room_frame_index = _NIXL_ROOM_FRAME_INDEX

    def init(self, *args: Any, **kwargs: Any) -> Any:
        result = super().init(*args, **kwargs)
        if (
            isinstance(self.kv_mgr, FuriosaNixlKVManager)
            and self.kv_mgr.enable_staging
            and self.conclude_state != KVPoll.Failed
        ):
            # SGLang gates this lifecycle on heterogeneous TP; engine pages still need scatter.
            self.require_staging = True
        return result
