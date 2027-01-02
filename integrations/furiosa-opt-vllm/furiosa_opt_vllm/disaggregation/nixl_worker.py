# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# SPDX-FileCopyrightText: Copyright 2027 FuriosaAI, Inc.
"""Furiosa workers for vLLM's NIXL transfer protocol.

The vLLM 0.31 worker constructor selects an executable attention backend even
though this plugin only registers and transfers cache pages. The constructor
boundary below is pinned to vLLM 0.31; all transfer algorithms remain inherited
from vLLM.
"""

import math
import os
import queue
import threading
import uuid
from collections import defaultdict
from concurrent.futures import Future, ThreadPoolExecutor
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import torch
from vllm.distributed.kv_transfer.kv_connector.utils import (
    BlockIds,
    EngineId,
    TransferTopology,
)
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    CopyBlocksOp,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.metadata import (
    NixlHandshakePayload,
    ReqId,
    ReqMeta,
    TransferHandle,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.pull_worker import (
    NixlPullConnectorWorker,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.push_worker import (
    NixlPushConnectorWorker,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.stats import (
    NixlKVConnectorStats,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.tp_mapping import (
    TPMapping,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.utils import (
    _NIXL_SUPPORTED_DEVICE,
    get_representative_spec_type,
)
from vllm.distributed.kv_transfer.kv_connector.v1.ssm_conv_transfer_utils import (
    MambaConvSplitInfo,
    derive_mamba_conv_split,
)
from vllm.distributed.nixl_utils import NixlWrapper, nixl_agent_config
from vllm.distributed.parallel_state import (
    get_pcp_group,
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
)
from vllm.logger import init_logger
from vllm.platforms import current_platform
from vllm.v1.kv_cache_interface import (
    CircularBufferSpec,
    FullAttentionSpec,
    KVCacheLayout,
    KVCacheSpec,
    MambaSpec,
    UniformTypeKVCacheSpecs,
    iter_layer_specs,
)

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.v1.kv_cache_interface import KVCacheConfig

logger = init_logger(__name__)
FURIOSA_NIXL_TRANSFER_LAYOUT = "furiosa-opt-staging-v1"


class _FuriosaNixlWorkerInit:
    """Pinned vLLM worker initialization with a transfer-layout identity."""

    @property
    def backend_name(self) -> str:
        """Provide the legacy NIXL metadata field with our transfer identity."""
        return self.transfer_layout_name

    def _sync_block_size_with_kernel(self) -> None:
        """Keep the cache's validated logical block size for NIXL staging."""
        self._logical_num_blocks = self.num_blocks

    def _validate_nixl_buffer_device(self) -> None:
        """Allow NIXL's CPU staging buffer on Furiosa, never direct NPU memory."""
        supported = (
            self.kv_buffer_device == "cpu"
            if self.device_type == "furiosa"
            else self.kv_buffer_device in _NIXL_SUPPORTED_DEVICE.get(self.device_type, ())
        )
        if not supported:
            raise RuntimeError(
                f"{self.device_type} with {self.kv_buffer_device} kv_buffer is not supported."
            )

    def __init__(
        self,
        vllm_config: "VllmConfig",
        engine_id: str,
        kv_cache_config: "KVCacheConfig",
    ):
        nixl_wrapper_cls = NixlWrapper
        if nixl_wrapper_cls is None:
            logger.error("NIXL is not available")
            raise RuntimeError("NIXL is not available")
        logger.info("Initializing NIXL wrapper")
        logger.info("Initializing NIXL worker %s", engine_id)

        # Config.
        self.vllm_config = vllm_config

        if vllm_config.kv_transfer_config is None:
            raise ValueError("kv_transfer_config must be set for NixlConnector")
        self.kv_transfer_config = vllm_config.kv_transfer_config

        self.nixl_backends = vllm_config.kv_transfer_config.get_from_extra_config(
            "backends", ["UCX"]
        )
        kv_lease_duration: int = vllm_config.kv_transfer_config.get_from_extra_config(
            "kv_lease_duration", 30
        )
        # NOTE (NickLucche): For now we use a hardcoded value for a simpler interface.
        self._lease_extension = kv_lease_duration * 2 // 3

        self._bidirectional_kv_xfer_enabled: bool = (
            vllm_config.kv_transfer_config.get_from_extra_config("bidirectional_kv_xfer", False)
        )

        self.kv_cache_config = kv_cache_config
        transfer_block_sizes = [
            group.kv_cache_spec.block_size
            for group in kv_cache_config.transfer_groups
            if get_representative_spec_type(group.kv_cache_spec)
            not in (MambaSpec, CircularBufferSpec)
        ]
        self.block_size = (
            math.lcm(*transfer_block_sizes)
            if transfer_block_sizes
            else cast(int, vllm_config.cache_config.block_size)
        )
        # Per-layer specs, unwrapping UniformTypeKVCacheSpecs group wrappers.
        self._layer_specs: dict[str, KVCacheSpec] = {}
        for group in kv_cache_config.transfer_groups:
            group_spec = group.kv_cache_spec
            if isinstance(group_spec, UniformTypeKVCacheSpecs):
                self._layer_specs.update(group_spec.kv_cache_specs)
            else:
                self._layer_specs.update(dict.fromkeys(group.layer_names, group_spec))
        self._is_hma_required = (
            not vllm_config.scheduler_config.disable_hybrid_kv_cache_manager
            and any(not isinstance(spec, FullAttentionSpec) for spec in self._layer_specs.values())
        )

        # ---- Model state (derived from model config) ----
        mamba_ssm_size = (0, 0)
        # Conv state sub-projection decomposition (None when no Mamba).
        # The transfer requires DS (dim, state_len) conv layout so that
        # conv sub-projections are contiguous in memory.
        self._conv_decomp: MambaConvSplitInfo | None = None
        self._has_mamba = any(isinstance(spec, MambaSpec) for spec in self._layer_specs.values())
        self._is_csa_linear = any(
            get_representative_spec_type(group.kv_cache_spec) is CircularBufferSpec
            for group in kv_cache_config.kv_cache_groups
        )
        self._ple_group_index: int | None = None
        if self._is_csa_linear:
            ple_groups = [
                (index, group)
                for index, group in enumerate(kv_cache_config.kv_cache_groups)
                if group.layer_names
                and all(
                    isinstance(spec, MambaSpec) and spec.tp_replicated
                    for spec in iter_layer_specs(group.kv_cache_spec)
                )
            ]
            if len(ple_groups) > 1 or any(len(group.layer_names) != 1 for _, group in ple_groups):
                raise ValueError("CSA-linear NIXL requires at most one PLE cache owner.")
            self._ple_group_index = ple_groups[0][0] if ple_groups else None

        if self._has_mamba:
            assert self._is_hma_required
            from vllm.model_executor.layers.mamba.mamba_utils import (
                is_conv_state_dim_first,
            )

            assert is_conv_state_dim_first(), (
                "3-read Mamba conv transfer requires DS conv state layout. "
                "Set VLLM_SSM_CONV_STATE_LAYOUT=DS"
            )
            mamba_spec = next(
                spec
                for spec in self._layer_specs.values()
                if isinstance(spec, MambaSpec)
                and (not self._is_csa_linear or not spec.tp_replicated)
            )
            self._conv_decomp = derive_mamba_conv_split(
                mamba_spec,
                vllm_config.parallel_config.tensor_parallel_size,
            )
            mamba_ssm_size = self._conv_decomp.ssm_sizes
        self._mamba_ssm_size = mamba_ssm_size

        # Agent.
        non_ucx_backends = [b for b in self.nixl_backends if b != "UCX"]
        # Configure NIXL num_threads to avoid UAR exhaustion on Mellanox NICs.
        # Each UCX thread allocates UARs (doorbell pages) via DevX, and
        # excessive NIXL UAR usage can exhaust NIC UAR space. This can cause
        # components like NVSHMEM (used by DeepEP kernels) to fail during RDMA
        # initialization with "mlx5dv_devx_alloc_uar" errors.
        # Ref: https://network.nvidia.com/files/doc-2020/ethernet-adapters-programming-manual.pdf#page=63
        num_threads = vllm_config.kv_transfer_config.get_from_extra_config("num_threads", 4)
        if nixl_agent_config is None:
            config = None
        else:
            # Enable telemetry by default for NIXL 0.7.1 and above.
            config = (
                nixl_agent_config(backends=self.nixl_backends, capture_telemetry=True)
                if len(non_ucx_backends) > 0
                else nixl_agent_config(num_threads=num_threads, capture_telemetry=True)
            )

        self.nixl_wrapper = nixl_wrapper_cls(str(uuid.uuid4()), config)
        # Map of engine_id -> {(pp_rank, tp_rank): agent_name, ...}.
        # non-PP remote uses pp_rank 0, i.e. (0, tp_rank).
        self._remote_agents: dict[EngineId, dict[tuple[int, int], str]] = defaultdict(dict)
        # Map of engine_id -> clock offset.
        self._engine_clock_offset: dict[EngineId, float] = {}

        # Metadata.
        self.engine_id: EngineId = engine_id
        self.tp_rank = get_tensor_model_parallel_rank()
        self.world_size = get_tensor_model_parallel_world_size()
        self.pcp_size = vllm_config.parallel_config.prefill_context_parallel_size
        self.dcp_size = vllm_config.parallel_config.decode_context_parallel_size
        self.pcp_rank = get_pcp_group().rank_in_group if self.pcp_size > 1 else 0

        # TP1 PCP+DCP owns distinct KV shards; replicated PCP uses rank zero.
        self.pcp_dcp_sharded = self.pcp_size > 1 and self.dcp_size > 1
        self.transfer_tp_size = self.pcp_size if self.pcp_dcp_sharded else self.world_size
        self.transfer_tp_rank = self.pcp_rank if self.pcp_dcp_sharded else self.tp_rank

        # MLA is either fully replicated or fully sharded across transfer ranks.
        self.dcp_rank = self.transfer_tp_rank % self.dcp_size

        self.num_blocks = kv_cache_config.num_blocks
        self.enable_permute_local_kv = False
        self.enable_heterogeneous_attn_post_process = False

        # KV Caches and nixl tracking data.
        self.device_type = current_platform.device_type
        self.kv_buffer_device: str = vllm_config.kv_transfer_config.kv_buffer_device
        if self.device_type not in _NIXL_SUPPORTED_DEVICE and self.device_type != "furiosa":
            raise RuntimeError(f"{self.device_type} is not supported.")
        self._validate_nixl_buffer_device()
        self.device_kv_caches: dict[str, torch.Tensor] = {}

        # cpu kv buffer for xfer
        # used when device memory can not be registered under nixl
        self.host_xfer_buffers: dict[str, torch.Tensor] = {}
        if self.device_type == "cpu":
            self.use_host_buffer = False
        else:
            self.use_host_buffer = self.kv_buffer_device == "cpu"

        # reserve different cores for start_load_kv() from model_forward()
        if self.device_type == "cpu":
            numa_core_list = current_platform.discover_numa_topology()
            # setup one last core in each numa for kv transfer.
            rsv_cores_for_kv = [max(each_numa_core_list) for each_numa_core_list in numa_core_list]

            if rsv_cores_for_kv:
                if not hasattr(os, "sched_setaffinity"):
                    raise NotImplementedError(
                        "os.sched_setaffinity is not available on this platform"
                    )
                os.sched_setaffinity(0, rsv_cores_for_kv)

        # support for oot platform which can't register nixl memory
        # type based on kv_buffer_device
        nixl_memory_type = current_platform.get_nixl_memory_type()
        if nixl_memory_type is None:
            if self.kv_buffer_device in ["cuda", "xpu"]:
                nixl_memory_type = "VRAM"
            elif self.kv_buffer_device == "cpu":
                nixl_memory_type = "DRAM"
        if nixl_memory_type is None:
            raise RuntimeError(
                f"{self.device_type} with {self.kv_buffer_device} kv_buffer is not supported."
            )
        self.nixl_memory_type = nixl_memory_type

        # Note: host xfer buffer ops when use_host_buffer is True
        self.copy_blocks: CopyBlocksOp | None = None

        # Map of engine_id -> kv_caches_base_addr. For TP case, each local
        self.device_id: int = 0
        # Current rank may pull from multiple remote TP workers.
        # EngineId, dict[int, list[int]] -> engine_id, tp_rank, base_addr_for_layer
        self.kv_caches_base_addr = defaultdict[EngineId, dict[int, list[int]]](dict)

        # Number of NIXL regions. Currently one region per cache
        # (so 1 per layer for MLA, otherwise 2 per layer)
        self.num_regions = 0
        self.region_mem_types: list[str] = []
        self.region_group_ids: list[int] = []
        self._uses_region_group_mapping = False
        self.region_names: list[str] = []
        self.region_num_blocks: list[int] = []
        self._mixed_mem_types = False
        self._desc_is_dram_by_block_size: dict[int, np.ndarray] = {}
        self._desc_pos_by_block_size: dict[int, np.ndarray] = {}
        self._dram_src_handles_by_block_size: dict[int, int] = {}

        # PP>1 (push mode): this worker holds a contiguous layer slice and
        # transfers into the matching sub-range of a PP=1 remote's regions.
        self.pp_size = vllm_config.parallel_config.pipeline_parallel_size
        self._remote_region_offset = 0
        if self.pp_size > 1:
            if self._is_hma_required and not self._supports_pp_hma:
                raise NotImplementedError(
                    "NixlConnector (pull) does not support pipeline_parallel_size "
                    "> 1 with hybrid KV cache layouts (HMA); use NixlPushConnector "
                    "for PP + HMA."
                )
            # PP push routes HMA (hybrid) attention layouts by layer name;
            # Mamba/SSM hybrids are not yet supported under PP.
            if self._has_mamba:
                raise NotImplementedError(
                    "NixlPushConnector does not support pipeline_parallel_size > 1 "
                    "with Mamba/SSM hybrid KV cache layouts yet."
                )
            # Decode-side PP is unsupported (completions counted per consumer rank).
            if vllm_config.kv_transfer_config.kv_role == "kv_consumer":
                raise NotImplementedError(
                    "NixlPushConnector consumer (decode) does not support "
                    "pipeline_parallel_size > 1."
                )
        # Keep heartbeat handshakes to a PP-sharded producer notif-only.
        self._hb_handshake_notif_only = False

        # nixl_prepped_dlist_handle.
        self.src_xfer_handles_by_block_size: dict[int, int] = {}
        # Local descriptor arrays per remote block size (block_size_ratio>1),
        # kept for building per-tp-ratio splits at the same granularity.
        self.src_blocks_data_by_block_size: dict[int, np.ndarray] = {}
        # Populated dynamically during handshake based on remote configuration.
        # Per-source split handles, keyed by (tp_ratio, remote_block_size).
        self.src_xfer_handles_by_tp_ratio: dict[tuple[int, int], list[int]] = {}
        self._dram_src_handles_by_tp_ratio: dict[tuple[int, int], list[int]] = {}
        # Map of engine_id -> {tp_rank: nixl_prepped_dlist_handle (int)}.
        self.dst_xfer_side_handles = defaultdict[EngineId, dict[int, int]](dict)

        # Map of engine_id -> num_blocks. All ranks in the same deployment will
        # have the same number of blocks.
        self.dst_num_blocks: dict[EngineId, int] = {}
        self.dst_region_num_blocks: dict[EngineId, list[int]] = {}
        self.dst_region_group_ids: dict[EngineId, list[int]] = {}
        self.dst_uses_region_group_mapping: dict[EngineId, bool] = {}
        self.dst_region_mem_types: dict[EngineId, list[str]] = {}
        self._registered_descs: list[Any] = []

        # In progress transfers.
        # [req_id -> list[handle]]
        self._recving_metadata: dict[ReqId, ReqMeta] = {}
        self._recving_transfers = defaultdict[ReqId, list[TransferHandle]](list)
        # Track the expiration time of requests that are waiting to be sent.
        self._reqs_to_send: dict[ReqId, float] = {}
        # Replicated-KV PCP ranks > 0 never transfer; requests they are asked
        # to send are reported finished immediately (see get_finished).
        self._replicated_pcp_done_sending: set[ReqId] = set()
        # Set of requests that have been part of a batch, regardless of status.
        self._reqs_to_process: set[ReqId] = set()

        # Invalid blocks from failed NIXL operations (thread-safe queue of block ids)
        self._invalid_block_ids: queue.Queue[set[int]] = queue.Queue()
        # requests that skipped transfer (handshake or transfer failures)
        # Uses Queue for thread-safe cross-thread coordination with the
        # background handshake thread, matching the _ready_requests pattern.
        self._failed_recv_reqs: queue.Queue[ReqId] = queue.Queue()
        self._recv_failures: set[ReqId] = set()
        self._pending_recv_notifs: dict[ReqId, list[tuple[str, bytes]]] = {}

        # Handshake metadata of this worker for NIXL transfers.
        self.xfer_handshake_metadata: NixlHandshakePayload | None = None
        # Background thread for initializing new NIXL handshakes.
        self._handshake_initiation_executor = ThreadPoolExecutor(
            # NIXL is not guaranteed to be thread-safe, limit 1 worker.
            max_workers=1,
            thread_name_prefix="vllm-nixl-handshake-initiator",
        )
        self._ready_requests = queue.Queue[tuple[ReqId, ReqMeta]]()
        self._handshake_futures: dict[
            EngineId, Future[tuple[dict[tuple[int, int], str], float]]
        ] = {}
        # Protects _handshake_futures and _remote_agents.
        self._handshake_lock = threading.RLock()

        # TTL-based eviction of stale remote engine state.
        self._engine_last_active: dict[EngineId, float] = {}
        self._engine_ttl: float = vllm_config.kv_transfer_config.get_from_extra_config(
            "engine_ttl", 3600.0
        )
        # Map of pull peer (host, port) -> engine_id currently serving it.
        self._engine_by_address: dict[tuple[str, int], EngineId] = {}

        self.model_config = vllm_config.model_config

        self.use_mla = self.model_config.use_mla

        # NIXL registers and transfers engine-owned staging pages; it does not
        # execute or require a vLLM attention backend.
        self.attn_backends = []
        self.transfer_layout_name = FURIOSA_NIXL_TRANSFER_LAYOUT

        self.kv_cache_layout = vllm_config.cache_config.get_resolved_kv_cache_layout().name
        self.host_buffer_kv_cache_layout = self.kv_cache_layout
        logger.debug("NIXL transfer uses %s", self.transfer_layout_name)
        logger.info("Detected kv cache layout %s", self.kv_cache_layout)

        # lazy initialized in register_kv_caches
        self.compat_hash: str | None = None
        self.transfer_topo: TransferTopology | None = None

        # With heterogeneous TP (or DCP), P must wait for all assigned D
        # workers to finish reading before safely freeing the blocks.
        self.consumer_notification_counts_by_req = defaultdict[ReqId, int](int)
        self.expected_consumer_notifications_by_req: dict[ReqId, int] = {}
        self.xfer_stats = NixlKVConnectorStats()

        self._physical_blocks_per_logical_kv_block = 1
        self._sync_block_size_with_kernel()

        # Unwrap UniformTypeKVCacheSpecs to get the representative spec type
        self._group_spec_types = tuple(
            get_representative_spec_type(g.kv_cache_spec)
            for g in self.kv_cache_config.transfer_groups
        )
        # Per-region MLA flag, 1:1 with block_len_per_layer. True -> REPLICATE
        # (MLA), False -> SPLIT (head-sharded full-attn). Mixed only for models
        # combining both (e.g. GQA main + MLA Eagle-3 draft).
        self._region_is_mla = list[bool]()
        self._ssm_region_indices = list[int]()
        # Regions holding a scratch cache (the CSA compressor circular buffer).
        # Tracked explicitly because a scratch page shares its address with the
        # page it overlays, so its regions cannot be recovered from spec type.
        self._scratch_region_indices = list[int]()
        self._ple_region_index: int | None = None

        # Enable different block lengths for different layers *only* when MLA is used.
        # This is not used for SSM layers, which use the counterpart `mamba_ssm_size`.
        self.block_len_per_layer = list[int]()

        # Per-region block stride in bytes. Taken from the registered tensor's
        # stride(0) so it stays correct under layouts that interleave layers
        # within a block (BLHNC/BHLNC), where stride > block_len.
        self.block_stride_per_layer = list[int]()

        # Block-outermost layouts (BLHNC/BHLNC) pack every layer's page into one
        # block row of a shared allocation.
        self._has_packed_cache = KVCacheLayout[self.kv_cache_layout].is_block_outermost
        # Region layer membership is populated for HMA and packed layouts.
        self.region_members = []
        # Local layer order, set by ``_set_region_layers`` only when
        # routing by layer name. Empty means region-index routing.
        self._transfer_layer_names = tuple[str, ...]()
        self._transfer_layer_region_indices = tuple[int, ...]()
        self._transfer_layer_group_ids = tuple[int, ...]()
        # Per-engine TP mappings. Generated during handshake.
        self.tp_mappings: dict[EngineId, TPMapping] = {}

        self.enforce_compat_hash = self.kv_transfer_config.get_from_extra_config(
            "enforce_handshake_compat", True
        )


class FuriosaNixlPullConnectorWorker(_FuriosaNixlWorkerInit, NixlPullConnectorWorker):
    """vLLM's pull protocol over Furiosa's registered staging pages."""


class FuriosaNixlPushConnectorWorker(_FuriosaNixlWorkerInit, NixlPushConnectorWorker):
    """vLLM's push protocol over Furiosa's registered staging pages."""

    # PP packed-cache metadata is outside the one-chip transfer contract.
    _supports_pp_hma = False

    def __init__(
        self,
        vllm_config: "VllmConfig",
        engine_id: str,
        kv_cache_config: "KVCacheConfig",
    ):
        _FuriosaNixlWorkerInit.__init__(self, vllm_config, engine_id, kv_cache_config)

        # Heartbeat handshakes to a PP-sharded producer must be notif-only,
        # like the PUSH_REG path.
        self._hb_handshake_notif_only = True

        # Push-specific state.
        # P-side: outgoing WRITE handles awaiting completion, keyed by
        # request_id. Mutated by writer (submit) and main thread
        # (``_pop_done_transfers``); guarded by
        # ``_sending_transfers_lock``.
        self._sending_transfers = defaultdict[ReqId, list[TransferHandle]](list)
        self._send_failures: set[ReqId] = set()
        self._sending_transfers_lock = threading.Lock()

        # Writer-thread owned matching state.
        # P-side: finished request blocks received from scheduler metadata
        # that have not yet been matched with an incoming D registration.
        self._push_finished_blocks: dict[ReqId, BlockIds] = {}
        # P-side: D registrations received via NIXL notification that have
        # not yet been matched with a finished P request.
        self._pending_d_registrations: dict[ReqId, dict[str, Any]] = {}

        # Cross-thread channels.
        self._reg_send_inbox: queue.Queue[tuple[str, dict[str, Any]]] = queue.Queue()
        self._finished_blocks_inbox: queue.Queue[tuple[str, BlockIds]] = queue.Queue()
        self._pending_completion_notifs: queue.Queue[bytes] = queue.Queue()
        # Main thread → writer: req_ids whose lease has expired or whose
        # WRITE has completed. Writer drops them from
        # ``_push_finished_blocks`` so an unmatched entry doesn't keep the
        # writer busy-polling forever.
        self._evict_finished_inbox: queue.Queue[str] = queue.Queue()
        # Handshakes that have just completed and are ready for the WRITE on wthread
        self._deferred_push_inbox = queue.Queue[tuple[str, BlockIds, dict[str, Any]]]()

        # Wake signal from engine main thread (start_load_kv / get_finished).
        # Writer self-polls at _PUSH_WRITER_POLL_INTERVAL_MS while it has
        # active in-flight state; otherwise it blocks until signalled.
        self._push_writer_wake = threading.Event()

        self._push_writer_stop = threading.Event()
        self._push_writer_thread: threading.Thread | None = None
