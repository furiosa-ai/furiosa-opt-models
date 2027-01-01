"""vLLM's KV cache offloading to host memory on RNGD: `RNGDOffloadingConnector`, the connector the
platform makes `--kv-offloading-size` select.

- It is vLLM's offloading connector over `Spec`, where one process drives every
  rank of a replica: the plugin's scheduler (`Scheduler`) adds the partial records of a
  prefill/decode split, and disk tiers (`Disk`) sit under vLLM's host tier through `Tiering`.
- Its worker side, `Handler`, moves a step's stores and loads as one copy each, after the step's
  launches, over the engine cache that `register` gives it."""

from __future__ import annotations

import collections
import contextlib
import ctypes
import errno
import itertools
import os
import queue
import secrets
import select
import shutil
import struct
import subprocess
import tempfile
import threading
import time
from collections import Counter, OrderedDict
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from itertools import filterfalse, groupby, islice, takewhile
from operator import itemgetter
from pathlib import Path
from time import monotonic
from typing import TYPE_CHECKING, Final, Protocol, cast, final

from typing_extensions import override
from vllm.distributed.kv_transfer.kv_connector.utils import yield_req_data
from vllm.distributed.kv_transfer.kv_connector.v1 import KVConnectorBase_V1, KVConnectorRole
from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorTransferResults
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.common import (
    OffloadingConnectorMetadata,
    TransferJob,
    TransferJobStatus,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.config import build_offloading_config
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.scheduler import (
    OffloadingConnectorScheduler,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.state import RequestOffloadState
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.store_triggers.base import (
    StoreTriggerHandler,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.store_triggers.on_compute import (
    OnComputeStoreHandler,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.worker import OffloadingConnectorWorker
from vllm.distributed.kv_transfer.kv_connector.v1.offloading_connector import OffloadingConnector
from vllm.logger import init_logger
from vllm.utils.math_utils import cdiv, round_up
from vllm.v1.core.kv_cache_utils import is_mamba_group
from vllm.v1.core.single_type_kv_cache_manager import SlidingWindowManager
from vllm.v1.kv_offload.base import (
    CanonicalKVCaches,
    GPULoadStoreSpec,
    LoadStoreSpec,
    LookupResult,
    Medium,
    OffloadingEvent,
    OffloadingSpec,
    OffloadingWorker,
    OffloadKey,
    OffloadPolicy,
    PrepareStoreOutput,
    ReqContext,
    StoreTrigger,
    TransferResult,
    get_offload_group_idx,
    make_offload_key,
)
from vllm.v1.kv_offload.cpu.common import CPULoadStoreSpec, CPUOffloadingInfo
from vllm.v1.kv_offload.cpu.manager import (
    _RequestCacheAccess,  # pyright: ignore[reportPrivateUsage]
)
from vllm.v1.kv_offload.cpu.policies.base import CachePolicy, ChunkStatus, order_request_keys
from vllm.v1.kv_offload.cpu.spec import CPUOffloadingSpec
from vllm.v1.kv_offload.tiering.base import (
    JobResult,
    SecondaryTierManager,
    SecondaryTierRequestContext,
)
from vllm.v1.kv_offload.tiering.base import TieringOffloadingMetrics as Names
from vllm.v1.kv_offload.tiering.base import TransferJob as TierJob
from vllm.v1.kv_offload.tiering.manager import (
    CPUPrimaryTierOffloadingManager,
    PendingPromotion,
    TieringOffloadingManager,
)
from vllm.v1.kv_offload.tiering.metrics import (
    TieringMetricsTracker,
    TierLabel,
    _RequestMetricsState,  # pyright: ignore[reportPrivateUsage]
)
from vllm.v1.request import RequestStatus

import furiosa_opt_models as engine
from furiosa_opt_vllm import Refused
from furiosa_opt_vllm.decoder.cache.manager import DECODER, AlignedManager, handed, published
from furiosa_opt_vllm.decoder.config.offloading import Preset

if TYPE_CHECKING:
    import torch
    from vllm.config import VllmConfig
    from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorMetadata
    from vllm.distributed.kv_transfer.kv_connector.v1.offloading.state import GroupOffloadConfig
    from vllm.distributed.kv_transfer.kv_connector.v1.offloading.store_triggers.base import (
        StoreJobSink,
    )
    from vllm.v1.core.kv_cache_manager import KVCacheBlocks
    from vllm.v1.core.sched.output import SchedulerOutput
    from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheGroup
    from vllm.v1.kv_offload.base import OffloadingManager
    from vllm.v1.kv_offload.config import OffloadingConfig
    from vllm.v1.request import Request

    from furiosa_opt_vllm.decoder.cache import Layout

    Block = tuple[engine.decoder.cache.Pages, int]


@final
class Worker(OffloadingConnectorWorker):
    def __init__(
        self,
        spec: OffloadingSpec,
        vllm_config: VllmConfig,
        kv_cache_config: KVCacheConfig,
    ) -> None:
        super().__init__(spec, vllm_config, kv_cache_config)
        # The requests whose reload failed, until vLLM learns of them: a failed block names no
        # request among several cache groups, whose block IDs repeat.
        self.failed: set[str] = set()

    @override
    def register_kv_caches(self, kv_caches: dict[str, torch.Tensor]) -> None:
        # The engine's layers reach the spec through `RNGDOffloadingConnector.register`.
        self._init_worker(CanonicalKVCaches([], []))

    @override
    def handle_preemptions(self, kv_connector_metadata: OffloadingConnectorMetadata) -> None:
        """Before the step's launches: has every submitted store enter the device queue, and the
        jobs the step flushes end, or enter it where the device's order then protects them."""
        assert isinstance(self.worker, Handler)
        flush = kv_connector_metadata.jobs_to_flush or set()
        self.worker.flush()
        self.worker.stores.started()
        flushed = {job: kv_connector_metadata.store_jobs.pop(job, None) for job in flush}
        jobs = [(job, entry.src_spec, entry.dst_spec) for job, entry in flushed.items() if entry]
        jobs += self._unsubmitted_store_jobs
        self._unsubmitted_store_jobs.clear()
        if isinstance(kv_connector_metadata, Reset):
            self.submit(jobs)
            self.worker.wait(flush)
            return
        self.worker.wait(flush & self._load_jobs.keys())
        # Later zeroing and launches queue behind a store the device already holds; its host slots
        # stay pinned until `get_finished` reports it.
        self.submit(job for job in jobs if job[0] in flush)
        self.worker.flush(store=True)
        self.worker.stores.started()
        self.submit(job for job in jobs if job[0] not in flush)

    def submit(self, jobs: Iterable[tuple[int, LoadStoreSpec, LoadStoreSpec]]) -> None:
        """Holds the stores `jobs` for the worker's next flush."""
        assert isinstance(self.worker, Handler)
        for job, source, target in jobs:
            assert isinstance(source, GPULoadStoreSpec)
            assert self.worker.submit_store(job, source, target)

    @override
    def start_kv_transfers(self, metadata: OffloadingConnectorMetadata) -> None:
        """Holds the step's loads and the stores the last one left until `flush_stores`, after the
        host read the last step's tokens: a bulk load would contend with that read."""
        assert isinstance(self.worker, Handler)
        written = [
            job for job, entry in metadata.store_jobs.items() if isinstance(entry.src_spec, Written)
        ]
        self.submit(self._unsubmitted_store_jobs)
        self._unsubmitted_store_jobs.clear()
        for job in written:
            entry = metadata.store_jobs.pop(job)
            self.submit([(job, entry.src_spec, entry.dst_spec)])
        synced: set[int] = set()
        for job, entry in metadata.load_jobs.items():
            assert isinstance(entry.dst_spec, GPULoadStoreSpec)
            self._load_jobs[job] = None if entry.sync else entry.req_id
            assert self.worker.submit_load(job, entry.src_spec, entry.dst_spec)
            if entry.sync:
                synced.add(job)
        if synced:
            self.worker.wait(synced)

    def flush_stores(self) -> None:
        if isinstance(self.worker, Handler):
            self.worker.flush()

    @override
    def get_finished(self, finished_req_ids: set[str]) -> tuple[set[str], set[str]]:
        assert self.worker is not None
        received: set[str] = set()
        meta = self._connector_worker_meta
        for result in self.worker.get_finished():
            request = self._load_jobs.pop(result.job_id, None)
            if result.success:
                stats = meta.transfer_stats.store if request is None else meta.transfer_stats.load
                if result.transfer_size is not None and result.transfer_time is not None:
                    stats.record(result.transfer_size, result.transfer_time)
            elif request is None:
                raise OSError(f"KV store {result.job_id} failed")
            else:
                self.failed.add(request)
            meta.mark_completed(result.job_id)
            if request is not None:
                received.add(request)
        return set(), received


@final
class RNGDOffloadingConnector(OffloadingConnector):
    def __init__(
        self,
        vllm_config: VllmConfig,
        role: KVConnectorRole,
        kv_cache_config: KVCacheConfig,
    ) -> None:
        # vLLM's connector builds the spec its config names and its own scheduler and worker over
        # it; the plugin's take their place.
        KVConnectorBase_V1.__init__(self, vllm_config, role, kv_cache_config)
        offloading = build_offloading_config(vllm_config, kv_cache_config)
        spec = Spec(offloading, local=published(vllm_config) is not None)
        self.connector_scheduler: OffloadingConnectorScheduler | None = None
        self.connector_worker: OffloadingConnectorWorker | None = None
        if role == KVConnectorRole.SCHEDULER:
            scheduler = Scheduler(spec, vllm_config, kv_cache_config)
            # One process drives every rank, so a job ends on its one report.
            scheduler.config = scheduler.config._replace(num_workers=1)
            self.connector_scheduler = scheduler
        elif role == KVConnectorRole.WORKER:
            self.connector_worker = Worker(spec, vllm_config, kv_cache_config)

    def register(
        self, caches: Sequence[engine.decoder.Cache], layout: Layout, device: engine.Device
    ) -> None:
        """Move the blocks of `caches` on `device`, paged by the vLLM groups `layout` names: vLLM
        registers caches as torch tensors, which the engine's cache layers are not."""
        groups: dict[int, engine.decoder.cache.Pages] = {}
        shared: dict[int, list[engine.decoder.Cache]] = {}
        versions: engine.decoder.Cache | None = None
        for cache, group, roles in zip(caches, layout.groups, layout.roles, strict=True):
            if roles is not None:
                versions = cache
                # Roles that share a group each name the pages of all its records.
                groups |= {paged: cache.pages(role) for role, paged in enumerate(roles)}
            elif group is not None:
                shared.setdefault(group, []).append(cache)
        for group, held in shared.items():
            # A block of a group is one of each cache it pages.
            groups[group] = engine.decoder.cache.Pages(
                [(layer, cache.spec.entry_bytes) for cache in held for layer in cache.layers]
            )
        BINDINGS[self.engine_id] = Binding(groups, device, versions)

    @property
    def engine_id(self) -> str:
        transfer = self._vllm_config.kv_transfer_config
        assert transfer is not None and transfer.engine_id is not None
        return transfer.engine_id

    @override
    def get_transfer_results(self, finished_req_ids: set[str]) -> KVConnectorTransferResults:
        sending, received = self.get_finished(finished_req_ids)
        worker = self.backend
        failed, worker.failed = worker.failed, set()
        return KVConnectorTransferResults(set(sending or ()), set(received or ()), failed)

    @property
    @override
    def supports_transfer_polling(self) -> bool:
        return False

    @override
    def may_load_async(self, request: Request) -> bool:
        # Prefill and decode prompts hit external tiers; keep loads ahead of full batches.
        return handed(request) or request.num_prompt_tokens >= 128

    def flush_stores(self) -> None:
        if isinstance(self.connector_worker, Worker):
            self.connector_worker.flush_stores()

    @property
    def backend(self) -> Worker:
        assert isinstance(self.connector_worker, Worker)
        return self.connector_worker

    @override
    def shutdown(self) -> None:
        super().shutdown()
        if self.connector_worker is not None:
            _ = BINDINGS.pop(self.engine_id, None)
            _ = HOSTS.pop(self.engine_id, None)


# The extra configuration each preset sets, below the keys the server names itself.
KEYS: Final[dict[Preset, dict[str, bool]]] = {
    Preset.PREFILL: {"partial_store": True, "partial_resume": True},
    Preset.DECODE: {"partial_load": True},
}


@dataclass(frozen=True, slots=True)
class Binding:
    """The engine caches' pages on `device` by the vLLM group that pages them, and the partitioned
    cache whose open accumulator blocks carry committed versions."""

    groups: Mapping[int, engine.decoder.cache.Pages]
    device: engine.Device
    versions: engine.decoder.Cache | None = None


BINDINGS: Final[dict[str, Binding]] = {}
HOSTS: Final[dict[str, HostCache]] = {}


@final
class Spec(CPUOffloadingSpec):
    """vLLM's CPU offloading spec over the engine's host slots, which the one-process worker and
    vLLM's scheduler share, with disk tiers under them.

    `kv_connector_extra_config.preset` names a P/D server's role: "prefill" stores each prompt whole
    in its shared tiers with the partial record at the prompt's end and resumes at its own records,
    "decode" loads those records. Without it a server is both, as a replica is. Explicit keys
    override a preset's."""

    def __init__(self, config: OffloadingConfig, *, local: bool = False) -> None:
        super().__init__(config)
        self._local = local
        self.preset = Preset.named(self.extra_config)
        if self.preset is not None:
            object.__setattr__(self, "extra_config", {**KEYS[self.preset], **self.extra_config})
        if config.canonical_layout:
            raise ValueError("offloading keeps the engine's direct cache layout")
        # A spread or partitioned cache keeps each block on one chip, so a host chunk holds one
        # rank's page rather than every rank's.
        if local:
            self._use_local_sizing()
        if self.kv_bytes_per_chunk <= 0:
            raise ValueError("offloading chunks must contain bytes")
        if self.blocks_per_chunk > 1 and any(
            self.extra_config.get(key) for keys in KEYS.values() for key in keys
        ):
            raise ValueError("partial records need offloading chunks of one block")
        self.handler: Handler | None = None

    def _use_local_sizing(self) -> None:
        chunk = self.config.worker_kv_bytes_per_block * self.blocks_per_chunk
        self.kv_bytes_per_chunk = round_up(chunk, self.BLOCK_SIZE_ALIGNMENT)
        self.num_chunks = int(self.extra_config["cpu_bytes_to_use"]) // self.kv_bytes_per_chunk
        self.cpu_info = CPUOffloadingInfo.from_config(
            self.config, self.num_chunks, self.kv_bytes_per_chunk
        )
        self._local = True

    @override
    def get_worker(self, kv_caches: CanonicalKVCaches) -> OffloadingWorker:
        if self.handler is None:
            binding = BINDINGS.get(self.config.engine_id)
            if binding is None:
                raise RuntimeError("the engine cache must register before its offloading worker")
            offloaded = [group.group_id for group in self.config.groups]
            riders = [gid for gid in sorted(binding.groups) if gid not in offloaded]
            order = offloaded + riders
            groups = [binding.groups[gid] for gid in order]
            group_index = {gid: idx for idx, gid in enumerate(order)}
            if binding.versions is not None and not self._local:
                self._use_local_sizing()
            if self.num_chunks == 0:
                raise ValueError("kv_offloading_size must hold at least one chunk of cache blocks")
            host = HostCache(
                groups,
                binding.device,
                self.num_chunks,
                self.blocks_per_chunk,
                self.kv_bytes_per_chunk,
            )
            HOSTS[self.config.engine_id] = host
            self.handler = Handler(
                host, len(offloaded), self.blocks_per_chunk, group_index=group_index
            )
        return self.handler

    @override
    def get_manager(self) -> OffloadingManager:
        if (host := HOSTS.get(self.config.engine_id)) is not None and (
            host.slots != self.num_chunks or host.block != self.kv_bytes_per_chunk
        ):
            raise RuntimeError(
                f"host cache sizing mismatch between worker ({host.slots}x{host.block}) "
                + f"and scheduler ({self.num_chunks}x{self.kv_bytes_per_chunk})"
            )
        tiers = self.extra_config.get("secondary_tiers")
        if self._manager is None and isinstance(tiers, list) and tiers:
            primary = Primary(self)
            self._manager = Tiering(
                primary, [self.disk(at, tier, primary) for at, tier in enumerate(tiers)]
            )
        return super().get_manager()

    def disk(self, at: int, tier: Mapping[str, object], primary: Primary) -> Disk:
        """The disk tier that entry `at` of `secondary_tiers` names. A prefill server keeps each
        prompt whole and owns its shared tier, unless the entry says otherwise."""
        if tier.get("type") != "fs":
            raise ValueError("shared secondary tiers support only fs")
        root = tier.get("root_dir")
        if not isinstance(root, str) or not root:
            key = f"kv_connector_extra_config.secondary_tiers[{at}].root_dir"
            raise Refused(key, f"requires {key}, the directory of the fs tier's files")
        raw_max = tier.get("max_bytes")
        max_bytes = raw_max if isinstance(raw_max, int) else None
        prefills = self.preset is Preset.PREFILL
        return Disk(
            self,
            HOSTS[self.config.engine_id],
            primary.holds,
            root_dir=root,
            max_bytes=max_bytes,
            shared=bool(tier.get("shared", False)),
            whole=bool(tier.get("whole", prefills)),
            preset=self.preset,
            sparse=bool(tier.get("checkpoint_windows", prefills)),
            owns=bool(tier.get("owned", prefills)),
        )


# Seconds a request that names its prefill server waits for that server's record to reach a tier,
# and once the prompt's last chunk reached the shared tier without it.
WAIT: Final = 5.0
SETTLE: Final = 0.1


class Ridden(GPULoadStoreSpec):
    """Device blocks whose entries may belong to rider groups outside vLLM's offloaded groups."""

    def __init__(
        self,
        block_ids: list[int],
        group_sizes: Sequence[int],
        block_indices: Sequence[int],
        owners: Sequence[int],
    ) -> None:
        super().__init__(block_ids, group_sizes=group_sizes, block_indices=block_indices)
        assert len(owners) == len(block_ids)
        self.owners: tuple[int, ...] = tuple(owners)


@final
class Written(Ridden):
    """A store's device blocks, which launches before its step wrote: the worker starts it with
    the step's loads, not a step later as vLLM's stores."""


@final
class Reset(OffloadingConnectorMetadata):  # pyright: ignore[reportUninitializedInstanceVariable]
    """Connector metadata after a cache reset, whose flushed transfers must complete before host
    slots are reused."""


@dataclass(slots=True)
class Wait:
    """A hand-off's wait for its prefill server: its deadline, and the published names that end it
    before, none while its tiers are to be asked again."""

    deadline: float
    names: list[str] = field(default_factory=list)


@final
@dataclass(slots=True)
class State(RequestOffloadState):
    """vLLM's offloading state of a request, which keys its new block hashes only."""

    due: int = field(default=0, init=False)
    capped: bool = field(default=False, init=False)

    @override
    def update_offload_keys(self) -> None:
        hashes = self.req.block_hashes
        if len(hashes) < self.due:
            return
        running = self.req.status is RequestStatus.RUNNING
        if running and self.capped:
            return
        limit = len(hashes)
        if running:
            caps = [self.req.num_prompt_tokens] if self.config.offload_prompt_only else []
            if self.max_offload_tokens is not None:
                caps.append(self.max_offload_tokens)
            if caps:
                limit = min(limit, min(caps) // self.config.tokens_per_hash)
        positions = self.req_context._offload_key_positions  # pyright: ignore[reportPrivateUsage]
        configs = self.config.kv_group_configs
        for config, state in zip(configs, self.group_states, strict=True):
            keys, step = state.offload_keys, config.hashes_per_chunk
            tokens = config.tokens_per_chunk
            first = step * len(keys) + step - 1
            if first >= limit:
                continue
            group = make_offload_key(b"", config.group_idx)
            new = cast("list[OffloadKey]", [block + group for block in hashes[first:limit:step]])
            end = (len(keys) + 1) * tokens
            keys.extend(new)
            positions.update(zip(new, range(end, end + len(new) * tokens, tokens), strict=True))
        self.due = min(
            (
                config.hashes_per_chunk * (len(state.offload_keys) + 1)
                for config, state in zip(configs, self.group_states, strict=True)
            ),
            default=0,
        )
        self.capped = limit < len(hashes) and self.due > limit


@dataclass(frozen=True, slots=True)
class Offers:
    """Subset of a step's output passed to vLLM's ON_COMPUTE store handler."""

    num_scheduled_tokens: dict[str, int]
    finished_req_ids: list[str]


@final
class FilteredOnCompute:
    """Wrap OnComputeStoreHandler so requests with no new storable chunk skip `prepare_store`."""

    trigger = StoreTrigger.ON_COMPUTE

    def __init__(self, inner: OnComputeStoreHandler, scheduler: Scheduler) -> None:
        self._inner = inner
        self._scheduler = scheduler

    # The offloading scheduler reads and advances the wrapped handler's marks.
    @property
    def _next_stored_chunk_idxs(self) -> dict[str, list[int]]:
        return self._inner._next_stored_chunk_idxs  # pyright: ignore[reportPrivateUsage]

    def on_load_scheduled(self, req_status: RequestOffloadState, num_cached_tokens: int) -> None:
        self._inner.on_load_scheduled(req_status, num_cached_tokens)

    def on_request_removed(self, req_id: str) -> None:
        self._inner.on_request_removed(req_id)

    def on_request_restarted(self, req_id: str) -> None:
        self._inner.on_request_restarted(req_id)

    def reset(self) -> None:
        self._inner.reset()

    def first_live_chunk_idx(
        self, req_status: RequestOffloadState, config_group_idx: int
    ) -> int | None:
        return self._inner.first_live_chunk_idx(req_status, config_group_idx)

    def build_store_jobs(
        self,
        scheduler_output: SchedulerOutput,
        req_states: dict[str, RequestOffloadState],
        sink: StoreJobSink,
    ) -> None:
        offered = self._scheduler._filter_store_offers(  # pyright: ignore[reportPrivateUsage]
            scheduler_output,
            req_states,
            self._inner._next_stored_chunk_idxs,  # pyright: ignore[reportPrivateUsage]
        )
        if offered is not None:
            self._inner.build_store_jobs(offered, req_states, sink)


@final
class Records(StoreTriggerHandler):
    """Stores the partial record at the end of each prompt this server computes, in the step after
    the one that computed the prompt's last rows."""

    trigger = StoreTrigger.ON_COMPUTE

    def __init__(self, scheduler: Scheduler) -> None:
        super().__init__(scheduler.config, scheduler._events_tracker)  # pyright: ignore[reportPrivateUsage]
        self.engine = scheduler.engine
        self.specs = scheduler.specs
        self.offloaded = scheduler.offloaded
        self.host = scheduler.host
        self.tables = scheduler.tables
        self.jobs = scheduler._job_statuses  # pyright: ignore[reportPrivateUsage]
        # The record of each prompt the last step completed: a partial and its per-group
        # `(block_id, block_index)` pairs; keys wait for the committed version.
        self.completed: dict[str, tuple[Partial, list[list[tuple[int, int]]]]] = {}

    @override
    def on_load_scheduled(self, req_status: RequestOffloadState, num_cached_tokens: int) -> None:
        pass

    @override
    def on_request_removed(self, req_id: str) -> None:
        _ = self.completed.pop(req_id, None)

    @override
    def on_request_restarted(self, req_id: str) -> None:
        _ = self.completed.pop(req_id, None)

    @override
    def reset(self) -> None:
        self.completed.clear()

    @override
    def first_live_chunk_idx(
        self, req_status: RequestOffloadState, config_group_idx: int
    ) -> int | None:
        return None

    @override
    def build_store_jobs(  # pyright: ignore[reportIncompatibleMethodOverride]
        self,
        scheduler_output: SchedulerOutput,
        req_states: dict[str, RequestOffloadState],
        sink: StoreJobSink,
    ) -> None:
        completed, self.completed = self.completed, {}
        for name, (partial, record) in completed.items():
            state = req_states.get(name)
            if (
                state is not None
                and name not in (scheduler_output.preempted_req_ids or ())
                and state.req.status is not RequestStatus.FINISHED_ABORTED
                and all(self.jobs[job].is_store for job in state.transfer_jobs)
            ):
                self.store(state, partial, record, sink)
        for name, count in scheduler_output.num_scheduled_tokens.items():
            if (state := req_states.get(name)) is None:
                continue
            request, computed = state.req, state.req.num_computed_tokens
            if computed < request.num_prompt_tokens <= computed + count and not handed(request):
                self.complete(state)

    def complete(self, state: RequestOffloadState) -> None:
        """Notes the record of a prompt this step completes, when its end is a boundary."""
        request, aligned = state.req, self._config.alignment_tokens
        hashed, prompt = self._config.tokens_per_hash, request.num_prompt_tokens
        partial = Partial.of(prompt, self.specs, hashed, aligned, end=True) if aligned else None
        if partial is None or len(request.block_hashes) <= partial.anchor:
            return
        tables = self.tables.get(request.request_id)
        if tables is None and len(self.offloaded) == len(self.specs):
            tables = [group.block_ids for group in state.group_states]
        if tables is None or len(tables) < len(partial.blocks):
            return
        blocks = [
            [(tables[group][at] if at < len(tables[group]) else 0, at) for at in rng]
            for group, rng in enumerate(partial.blocks)
        ]
        if all(block for held in blocks for block, _ in held):
            self.completed[request.request_id] = (partial, blocks)

    def store(
        self,
        state: RequestOffloadState,
        partial: Partial,
        blocks: list[list[tuple[int, int]]],
        sink: StoreJobSink,
    ) -> None:
        version = 0
        if partial.versioned:
            binding = BINDINGS.get(self.engine)
            if binding is not None and binding.versions is not None:
                ver_blocks = [
                    block for group in partial.versioned for block, _ in blocks[group] if block != 0
                ]
                if ver_blocks:
                    committed = set(binding.versions.committed(ver_blocks))
                    if len(committed) != 1 or None in committed:
                        return
                    (picked_ver,) = committed
                    assert picked_ver is not None
                    version = picked_ver
        lookup = [{at: bid for bid, at in held} for held in blocks]
        record = [
            [(key, group, lookup[group][at], at) for key, group, at in held]
            for held in partial.places(state.req.block_hashes, self.offloaded, self.host, version)
        ]
        keys = [key for held in record for key, _, _, _ in held]
        for key in keys:
            state.req_context.set_offload_key_position(key, partial.boundary)
        stored = sink.prepare_store(keys, state.req_context)
        if stored is None or not stored.keys_to_store:
            return
        chosen = set(stored.keys_to_store)
        picked = [
            [(group, block, at) for key, group, block, at in held if key in chosen]
            for held in record
        ]
        moved = [block for held in picked for _, block, _ in held]
        owners = [group for held in picked for group, _, _ in held]
        source = Written(
            moved,
            group_sizes=[len(held) for held in picked],
            block_indices=[held[0][2] if held else 0 for held in picked],
            owners=owners,
        )
        # A step that takes one of these blocks flushes the store first.
        fence = "deferred_fence_block_ids" if state.req.is_finished() else "fenced_block_ids"
        sink.add_job(
            state.req.request_id, stored.keys_to_store, source, stored.store_spec, **{fence: moved}
        )


@final
class Scheduler(OffloadingConnectorScheduler):
    """vLLM's offloading connector scheduler, with the partial records of a prefill/decode split.

    - A hit ends at a multiple of vLLM's alignment, so a prompt's last rows past it would be
      computed again. A `Partial` record holds the blocks a resume inside that last aligned block
      reads.
    - With `partial_store`, a prompt's last computed step also stores the record at its end, unless
      another server computed the prompt, and a request that names its decode server computes its
      prompt up to the boundary that server resumes at.
    - With `partial_load`, a request whose cached prefix reaches the last aligned block loads the
      record and computes from its boundary on. One that names its prefill server waits for the
      record until a publish of it or of the prompt's last chunk, at most `WAIT`.
    - With `partial_resume`, a request whose cached prefix ends below the boundary of a record a
      server stored for a prompt it extends loads that record.
    - Requests that stored every chunk they may (`settled`) leave vLLM's store loops."""

    def __init__(
        self, spec: OffloadingSpec, vllm_config: VllmConfig, kv_cache_config: KVCacheConfig
    ) -> None:
        super().__init__(spec, vllm_config, kv_cache_config)
        self.engine = spec.config.engine_id
        self.specs: list[KVCacheGroup] = list(kv_cache_config.kv_cache_groups)
        aligned_windows = [
            group.manager_config.params.sliding_window
            for group in self.specs
            if issubclass(group.manager_cls, AlignedManager)
            and isinstance(group.manager_config.params, SlidingWindowManager.Params)
        ]
        if aligned_windows:
            self._mamba_align_size = max(aligned_windows)
        configs = self.config.kv_group_configs
        self.offloaded: list[int] = [config.group_idx for config in configs]
        self.host: int = next(
            (
                at
                for at, config in enumerate(configs)
                if config.sliding_window_size_in_chunks is not None
            ),
            0,
        )
        # A recurrent state holds no position before its last one, so only keys and values, with
        # every non-offloaded group an aligned accumulator rider, resume within an aligned block.
        recordable = all(
            at in self.offloaded or issubclass(group.manager_cls, AlignedManager)
            for at, group in enumerate(self.specs)
        ) and not any(is_mamba_group(group) for group in self.specs)
        self.partial_store, self.partial_load, self.partial_resume = (
            recordable and bool(spec.extra_config.get(key, False))
            for key in ("partial_store", "partial_load", "partial_resume")
        )
        self.tables: dict[str, list[list[int]]] = {}
        # The record and its committed version each request loads in its next allocation, and each
        # hand-off's wait.
        self.partials: dict[str, tuple[Partial, int]] = {}
        self.waits: dict[str, Wait] = {}
        # The running requests that stored every chunk they may.
        self.settled: set[str] = set()
        on_compute = self._store_handlers[StoreTrigger.ON_COMPUTE]
        assert isinstance(on_compute, OnComputeStoreHandler)
        self.on_compute = on_compute
        self._store_handlers[StoreTrigger.ON_COMPUTE] = FilteredOnCompute(on_compute, self)  # pyright: ignore[reportArgumentType]
        self.records = Records(self) if self.partial_store else None
        if self.records is not None:
            self._store_handlers["records"] = self.records  # pyright: ignore[reportArgumentType]
        self.reset = False
        disks = [t for t in getattr(self.manager, "secondary_tiers", ()) if isinstance(t, Disk)]
        # The names published into the shared tier, which end a hand-off's wait for its record.
        self.published: Published | None = None
        files = next((disk.files for disk in disks if disk.files is not None), None)
        if self.partial_load and files is not None:
            self.published = files.watch = files.watch or Published(files.root)
        # The windowed groups, whose states below each request's `End` a whole tier evicts first.
        self.windowed = (
            frozenset(c.group_idx for c in configs if c.sliding_window_size_in_chunks is not None)
            if any(disk.whole for disk in disks)
            else None
        )

    @override
    def on_new_request(self, request: Request) -> None:
        prompt = request.num_prompt_tokens
        hashed, aligned = self.config.tokens_per_hash, self.config.alignment_tokens
        if self.partial_store and DECODER in (request.kv_transfer_params or {}):
            if (boundary := last(prompt, hashed)) > 0 and (not aligned or boundary % aligned):
                cut(request, boundary, hashed)
        super().on_new_request(request)
        base = self._req_status[request.request_id]
        self._req_status[request.request_id] = State(
            config=base.config,
            req=base.req,
            req_context=base.req_context,
            offloading_context=base.offloading_context,
        )
        if self.windowed is not None and aligned:
            end = End(last(prompt, aligned), self.windowed, aligned, self.config.retention_interval)
            self._req_status[request.request_id].req_context.set_state(end)

    @override
    def _remove_request(self, req_id: str) -> None:
        super()._remove_request(req_id)
        _ = self.partials.pop(req_id, None)
        _ = self.waits.pop(req_id, None)
        _ = self.tables.pop(req_id, None)
        self.settled.discard(req_id)

    @override
    def _reset_cache(self) -> None:
        super()._reset_cache()
        self.reset = bool(self._current_batch_jobs_to_flush)
        # Every request stores from its first chunk again.
        self.settled.clear()

    @override
    def get_num_new_matched_tokens(
        self, request: Request, num_computed_tokens: int, max_num_new_tokens: int | None = None
    ) -> tuple[int | None, bool]:
        """vLLM's new matched tokens, up to a partial record's boundary when the tiers hold the
        record, and none while the hand-off waits for a prompt another server completes."""
        name, aligned = request.request_id, self.config.alignment_tokens
        self.settled.discard(name)
        if self.asleep(request):
            return None, False
        result = super().get_num_new_matched_tokens(
            request, num_computed_tokens, max_num_new_tokens
        )
        hit, state = result[0], self._req_status[name]
        _ = self.partials.pop(name, None)
        if (
            not aligned
            or max_num_new_tokens is not None
            or request.num_tokens != request.num_prompt_tokens
            or request.skip_reading_external_kv
            or state.max_load_tokens is not None
            or state.load_failed
        ):
            return result
        record = self.partial(request) if self.partial_load else None
        if hit is None:
            if record is not None and handed(request):
                # The record's promotion ends in the same step as its prefix's.
                _ = self.find(record, state)
            return result
        end, target = num_computed_tokens + hit, last(request.num_prompt_tokens, aligned)
        candidates = [record] if record is not None and end == target else []
        if self.partial_resume and end < target:
            candidates = self.stored(request, end)
        for partial in candidates:
            match self.find(partial, state):
                case LookupResult.HIT, version:
                    self.partials[name] = (partial, version)
                    state.update_num_hit_chunks(partial.boundary)
                    return partial.boundary - num_computed_tokens, True
                case LookupResult.MISS, _:
                    continue
                case _:
                    # Asked for again, as a pending prefix is.
                    return None, False
        if handed(request) and self.awaits(request, record, target):
            return None, False
        return result

    def partial(self, request: Request) -> Partial | None:
        """The record `request` resumes from as a decode server."""
        aligned = self.config.alignment_tokens
        assert aligned
        hashed = self.config.tokens_per_hash
        return Partial.of(request.num_prompt_tokens, self.specs, hashed, aligned)

    def stored(self, request: Request, end: int) -> list[Partial]:
        """The records a server may have stored for a prefix of `request` that ends past `end`
        within its aligned block, the deepest first."""
        hashed, aligned = self.config.tokens_per_hash, self.config.alignment_tokens
        assert aligned
        top = min(
            end // aligned * aligned + aligned - hashed,
            len(request.block_hashes) * hashed,
            last(request.num_prompt_tokens, hashed),
        )
        found = (
            Partial.of(at, self.specs, hashed, aligned, end=True) for at in range(top, end, -hashed)
        )
        return [partial for partial in found if partial is not None]

    def find(self, partial: Partial, state: RequestOffloadState) -> tuple[LookupResult, int]:
        """Whether every block of `partial` is in a tier under either committed version: a hit, a
        miss, or a pending lookup, and the version found."""
        versions = (0, 1) if partial.versioned else (0,)
        pending = False
        for version in versions:
            found = LookupResult.HIT
            for key in (
                key
                for held in partial.places(
                    state.req.block_hashes, self.offloaded, self.host, version
                )
                for key, _, _ in held
            ):
                state.req_context.set_offload_key_position(key, partial.boundary)
                result = self.manager.lookup(key, state.req_context)
                if result is LookupResult.MISS:
                    found = LookupResult.MISS
                    break
                if result is not LookupResult.HIT:
                    found = LookupResult.HIT_PENDING
            if found is LookupResult.HIT:
                return LookupResult.HIT, version
            if found is LookupResult.HIT_PENDING:
                pending = True
        return (LookupResult.HIT_PENDING if pending else LookupResult.MISS), 0

    def awaits(self, request: Request, record: Partial | None, target: int) -> bool:
        """Whether a hand-off waits on for its prefill server, which may still store its prompt's
        chunks to `target` or its `record`."""
        now = monotonic()
        wait = self.waits.setdefault(request.request_id, Wait(now + WAIT))
        if self.published is not None:
            hashes = request.block_hashes
            if record is None:
                wait.names = []
            else:
                versions = (0, 1) if record.versioned else (0,)
                wait.names = [
                    bytes(key).hex()
                    for version in versions
                    for held in record.places(hashes, self.offloaded, self.host, version)
                    for key, _, _ in held
                ]
            if (chunk := self.chunk(request, target)) is not None:
                if self.published.seen([chunk]):
                    wait.deadline = min(wait.deadline, now + SETTLE)
                else:
                    wait.names.append(chunk)
        return now < wait.deadline

    def chunk(self, request: Request, end: int) -> str | None:
        """The shared tier's name of the full history's chunk of `request` that ends at `end`."""
        for config in self.config.kv_group_configs:
            if config.sliding_window_size_in_chunks is None:
                at = end // config.tokens_per_chunk * config.hashes_per_chunk - 1
                if 0 <= at < len(request.block_hashes):
                    key = make_offload_key(request.block_hashes[at], config.group_idx)
                    return bytes(key).hex()
        return None

    def asleep(self, request: Request) -> bool:
        """Whether `request` is a hand-off that waits on with none of the names it awaits
        published: a publish of one, or its deadline, sends it to the tiers again."""
        wait = self.waits.get(request.request_id)
        if wait is None or not wait.names or monotonic() >= wait.deadline:
            return False
        assert self.published is not None
        if self.published.seen(wait.names):
            wait.names = []
            return False
        return True

    @override
    def update_state_after_alloc(
        self, request: Request, blocks: KVCacheBlocks, num_external_tokens: int
    ) -> None:
        entry = self.partials.pop(request.request_id, None)
        state = self._req_status[request.request_id]
        cached = state.num_locally_computed_tokens + num_external_tokens
        if entry is None or cached != entry[0].boundary:
            super().update_state_after_alloc(request, blocks, num_external_tokens)
            if (
                num_external_tokens == 0
                and state.num_locally_computed_tokens > 0
                and isinstance(self.manager, (Primary, Tiering))
            ):
                holds = self.manager.holds
                local = state.num_locally_computed_tokens
                configs = self.config.kv_group_configs
                next_map = self.on_compute._next_stored_chunk_idxs  # pyright: ignore[reportPrivateUsage]
                idxs = next_map.get(request.request_id)
                if idxs is None:
                    idxs = [0] * len(configs)
                    next_map[request.request_id] = idxs
                for gi, (cfg, grp) in enumerate(zip(configs, state.group_states, strict=True)):
                    cur = idxs[gi]
                    cap = min(local // cfg.tokens_per_chunk, len(grp.offload_keys))
                    while cur < cap and holds(grp.offload_keys[cur]):
                        cur += 1
                    idxs[gi] = cur
        else:
            self.load(request, blocks, entry[0], entry[1], state)

    def load(
        self,
        request: Request,
        blocks: KVCacheBlocks,
        partial: Partial,
        version: int,
        state: RequestOffloadState,
    ) -> None:
        """Starts the load of a request that resumes at `partial`'s boundary: its full history's
        chunks from the device's prefix to the last aligned block, then the record's blocks, with
        any aligned groups' open accumulator states declared committed in `version`."""
        super().update_state_after_alloc(request, blocks, 0)
        self._acquire_step()
        local, aligned = state.num_locally_computed_tokens, self.config.alignment_tokens
        assert aligned
        start = partial.boundary // aligned * aligned
        keys: list[OffloadKey] = []
        targets: list[int] = []
        owners: list[int] = []
        sizes: list[int] = []
        indices: list[int] = []
        versioned: list[int] = []
        for config, group, held in zip(
            self.config.kv_group_configs,
            state.group_states,
            partial.places(request.block_hashes, self.offloaded, self.host, version),
            strict=True,
        ):
            named = [(key, owner, index) for key, owner, index in held]
            if config.sliding_window_size_in_chunks is None:
                fresh = cdiv(local, config.tokens_per_block)
                named = [
                    (group.offload_keys[index], config.group_idx, index)
                    for index in range(fresh, start // config.tokens_per_block)
                ] + named
            # A block of the device's prefix holds its hash; one past the window is null.
            lacking = [
                (key, owner, index)
                for key, owner, index in named
                if not blocks.blocks[owner][index].is_null
                and blocks.blocks[owner][index].block_hash is None
            ]
            keys += [key for key, _, _ in lacking]
            targets += [blocks.blocks[owner][index].block_id for _, owner, index in lacking]
            owners += [owner for _, owner, _ in lacking]
            versioned += [
                blocks.blocks[owner][index].block_id
                for _, owner, index in lacking
                if owner in partial.versioned
            ]
            sizes.append(len(lacking))
            indices.append(lacking[0][2] if lacking else 0)
        for handler in self._store_handlers.values():
            handler.on_load_scheduled(state, partial.boundary)
        job = self._generate_job_id()
        self._current_batch_load_jobs[job] = TransferJob(
            req_id=request.request_id,
            src_spec=self.manager.prepare_load(keys, state.req_context),
            dst_spec=Ridden(targets, group_sizes=sizes, block_indices=indices, owners=owners),
        )
        if versioned:
            binding = BINDINGS.get(self.engine)
            if binding is not None and binding.versions is not None:
                binding.versions.commit(versioned, [version] * len(versioned))
        # A load can only be issued when no other jobs are pending.
        assert not state.transfer_jobs
        state.transfer_jobs.add(job)
        self._job_statuses[job] = TransferJobStatus(
            req_id=request.request_id,
            pending_count=self.config.num_workers,
            keys=tuple(keys),
            is_store=False,
        )
        if self._chunks_being_loaded is not None:
            self._chunks_being_loaded.update(keys)

    @override
    def has_pending_push_work(self) -> bool:
        if self.records is not None and self.records.completed:
            return True
        return super().has_pending_push_work()

    @override
    def _build_connector_meta(self, scheduler_output: SchedulerOutput) -> KVConnectorMetadata:
        """vLLM's, over the requests that may still store a chunk: of a settled one, the new blocks
        only flush the stores that still read them."""
        if self.records is not None:
            for req_id, block_id_groups, is_full_table in yield_req_data(scheduler_output):
                if is_full_table:
                    self.tables[req_id] = (
                        [list(group) for group in block_id_groups] if block_id_groups else []
                    )
                elif block_id_groups and (held := self.tables.get(req_id)) is not None:
                    for existing, added in zip(held, block_id_groups, strict=True):
                        existing.extend(added)
            for req_id in scheduler_output.preempted_req_ids or ():
                _ = self.tables.pop(req_id, None)
        every, cached = self._req_status, scheduler_output.scheduled_cached_reqs
        finished = scheduler_output.finished_req_ids
        preempted = scheduler_output.preempted_req_ids or ()
        completed_records = () if self.records is None else self.records.completed
        new_ids = {new.req_id for new in scheduler_output.scheduled_new_reqs}
        offered = self.on_compute._next_stored_chunk_idxs  # pyright: ignore[reportPrivateUsage]
        num_sched = scheduler_output.num_scheduled_tokens
        configs = self.config.kv_group_configs
        prompt_only = self.config.offload_prompt_only
        has_swa_tails = any(c.sliding_window_size_in_chunks is not None for c in configs)
        skip_ids: set[str] = set()
        for name in cached.req_ids:
            if (
                name in finished
                or name in preempted
                or name in completed_records
                or name in new_ids
            ):
                continue
            if name in self.settled:
                skip_ids.add(name)
                continue
            state = every.get(name)
            if state is None:
                continue
            req = state.req
            if req.status is not RequestStatus.RUNNING:
                continue
            if has_swa_tails and req.is_finished():
                continue
            tokens = req.num_computed_tokens + num_sched.get(name, 0)
            offloadable = state.num_offloadable_tokens(tokens)
            next_idxs = offered.get(name)
            needs_store = False
            for idx, (cfg, grp) in enumerate(zip(configs, state.group_states, strict=True)):
                stored = next_idxs[idx] if next_idxs is not None else 0
                if offloadable >= (stored + 1) * cfg.tokens_per_chunk and (
                    len(grp.offload_keys) > stored
                    or len(req.block_hashes) >= (stored + 1) * cfg.hashes_per_chunk
                ):
                    needs_store = True
                    break
            if not needs_store:
                skip_ids.add(name)
                if prompt_only or state.max_offload_tokens is not None:
                    caps = [req.num_prompt_tokens] if prompt_only else []
                    if state.max_offload_tokens is not None:
                        caps.append(state.max_offload_tokens)
                    if caps and offloadable >= min(caps):
                        self.settled.add(name)
        if skip_ids:
            live: list[tuple[str, tuple[list[int], ...] | None]] = []
            for name, groups in zip(cached.req_ids, cached.new_block_ids, strict=True):
                if name not in skip_ids:
                    live.append((name, groups))
                elif groups:
                    if name not in self.settled:
                        every[name].update_block_id_groups(groups)
                    self._current_batch_allocated_block_ids.update(*groups)
            self._current_batch_allocated_block_ids.discard(0)
            names, groups = [name for name, _ in live], [held for _, held in live]
            cached = replace(cached, req_ids=names, new_block_ids=groups)
            live_num_sched = {k: v for k, v in num_sched.items() if k not in skip_ids}
            scheduler_output = replace(
                scheduler_output,
                scheduled_cached_reqs=cached,
                num_scheduled_tokens=live_num_sched,
            )
            self._req_status = {name: every[name] for name in every.keys() - skip_ids}
        kept = tuple(self._req_status)
        try:
            meta = super()._build_connector_meta(scheduler_output)
        finally:
            remaining, self._req_status = self._req_status, every
        for name in kept:
            if name not in remaining:
                _ = every.pop(name, None)
        self.settle(name for name in cached.req_ids if name in every)
        if self.reset:
            self.reset = False
            assert isinstance(meta, OffloadingConnectorMetadata)
            flush = meta.jobs_to_flush
            return Reset(meta.load_jobs, meta.store_jobs, flush, meta.offloading_enabled)
        return meta

    def _has_storable_chunk(
        self,
        state: RequestOffloadState,
        scheduled: int,
        next_idxs: Sequence[int] | None,
    ) -> bool:
        req = state.req
        if req.status is RequestStatus.FINISHED_ABORTED:
            tokens = req.num_computed_tokens
        elif req.is_finished():
            tokens = max(req.num_prompt_tokens, req.num_tokens - 1)
        else:
            tokens = req.num_computed_tokens + scheduled
        offloadable = state.num_offloadable_tokens(tokens)
        for idx, (cfg, grp) in enumerate(
            zip(self.config.kv_group_configs, state.group_states, strict=True)
        ):
            stored = next_idxs[idx] if next_idxs is not None else 0
            if (
                offloadable >= (stored + 1) * cfg.tokens_per_chunk
                and len(grp.offload_keys) > stored
                and state.storable_chunks(cfg, grp, offloadable) > stored
            ):
                return True
        return False

    def _filter_store_offers(
        self,
        scheduler_output: SchedulerOutput,
        req_states: dict[str, RequestOffloadState],
        next_stored_map: dict[str, list[int]],
    ) -> SchedulerOutput | None:
        configs = self.config.kv_group_configs
        has_swa_tails = any(c.sliding_window_size_in_chunks is not None for c in configs)
        offered_sched: dict[str, int] = {}
        for name, count in scheduler_output.num_scheduled_tokens.items():
            if name in self.settled:
                continue
            state = req_states.get(name)
            if state is None:
                continue
            req = state.req
            if has_swa_tails and req.status is not RequestStatus.RUNNING and req.is_finished():
                offered_sched[name] = count
            elif self._has_storable_chunk(state, count, next_stored_map.get(name)):
                offered_sched[name] = count
        offered_fin = [
            name
            for name in scheduler_output.finished_req_ids or ()
            if (state := req_states.get(name)) is not None
            and (
                (has_swa_tails and state.req.is_finished())
                or (
                    name not in self.settled
                    and self._has_storable_chunk(state, 0, next_stored_map.get(name))
                )
            )
        ]
        if not offered_sched and not offered_fin:
            return None
        return cast("SchedulerOutput", cast("object", Offers(offered_sched, offered_fin)))

    def settle(self, names: Iterable[str]) -> None:
        """Settles each of `names` whose every offloadable chunk was offered to the tiers."""
        offered = self.on_compute._next_stored_chunk_idxs  # pyright: ignore[reportPrivateUsage]
        prompt_only = self.config.offload_prompt_only
        for name in names:
            state = self._req_status[name]
            caps = [state.req.num_prompt_tokens] if prompt_only else []
            if state.max_offload_tokens is not None:
                caps.append(state.max_offload_tokens)
            if not caps:
                continue
            cap = min(caps)
            if state.req.num_computed_tokens < cap:
                continue
            tokens = state.num_offloadable_tokens(cap)
            if tokens == 0 or (
                name in offered
                and all(
                    stored >= tokens // config.tokens_per_chunk
                    for stored, config in zip(
                        offered[name], self.config.kv_group_configs, strict=True
                    )
                )
            ):
                self.settled.add(name)

    @override
    def _maximal_prefix_lookup(
        self,
        keys: Iterable[OffloadKey],
        req_context: ReqContext,
        req: Request,
        group_config: GroupOffloadConfig,
        start_chunk_idx: int,
    ) -> int | None:
        if not isinstance(self.manager, Tiering):
            return super()._maximal_prefix_lookup(
                keys, req_context, req, group_config, start_chunk_idx
            )
        key_list = list(keys)
        results = self.manager.lookup_prefix(key_list, req_context)
        for index, result in enumerate(results):
            if result is LookupResult.HIT:
                chunk = start_chunk_idx + index
                self._events_tracker.record_lookup(req, group_config, chunk, key_list[index])
        if LookupResult.HIT_PENDING in results or LookupResult.RETRY in results:
            return None
        return results.count(LookupResult.HIT)

    @override
    def _sliding_window_lookup(
        self,
        keys: Sequence[OffloadKey],
        sliding_window_size: int,
        req_context: ReqContext,
        initial_window_size: int | None = None,
    ) -> int | None:
        if not isinstance(self.manager, Tiering):
            return super()._sliding_window_lookup(
                keys, sliding_window_size, req_context, initial_window_size
            )
        return self.manager.lookup_window(
            keys, sliding_window_size, req_context, initial_window_size
        )

    @override
    def shutdown(self) -> None:
        if self.published is not None:
            self.published.close()
        super().shutdown()


# The group field of a partial record's offload keys: this flag, the committed version bit of an
# aligned group's open state, the cache group from bit `GROUP` on, and the block's place among the
# group's record blocks.
PARTIAL: Final = 1 << 31
VERSION: Final = 1 << 30
GROUP: Final = 24


def last(prompt: int, hashed: int) -> int:
    """The last multiple of the block hash below a prompt's last token, where a decode server
    resumes a prompt of `prompt` tokens."""
    return (prompt - 1) // hashed * hashed


def cut(request: Request, length: int, hashed: int) -> None:
    """Shortens a request vLLM's scheduler has not scheduled yet to its first `length` prompt
    tokens, a multiple of the block hash."""
    assert request.num_computed_tokens == 0 and request.num_output_tokens == 0
    assert request.prompt_token_ids is not None and request.prompt_is_token_ids is None
    assert length % hashed == 0 and len(request.block_hashes) >= length // hashed
    request.prompt_token_ids = request.prompt_token_ids[:length]
    request.num_prompt_tokens = length
    del request._all_token_ids[length:]  # pyright: ignore[reportPrivateUsage]
    del request.block_hashes[length // hashed :]


@final
@dataclass(frozen=True, slots=True)
class Partial:
    """Where a prompt resumes past its last aligned block, and the blocks of each cache group a
    resume there reads beyond what the aligned prefix holds: `boundary`, a multiple of the block
    hash, the hash it keys under, and each group's block indices, a windowed group's from the first
    block its window keeps and the full history's from the last aligned block."""

    boundary: int
    anchor: int
    blocks: tuple[range, ...]
    versioned: tuple[int, ...] = ()

    @classmethod
    def of(
        cls,
        prompt: int,
        specs: Sequence[KVCacheGroup],
        hashed: int,
        aligned: int,
        *,
        end: bool = False,
    ) -> Partial | None:
        """The partial record a decode server resumes a prompt of `prompt` tokens from, at the
        last multiple of the block hash below its last token, or with `end` the one a prefill
        server stores at the end of its prompt; `None` when the boundary is aligned, where the
        aligned prefix alone resumes, or with `end` no multiple of the block hash."""
        boundary = prompt if end else last(prompt, hashed)
        if boundary % hashed or boundary % aligned == 0:
            return None
        start = boundary // aligned * aligned
        blocks: list[range] = []
        versioned: list[int] = []
        for at, group in enumerate(specs):
            size = group.block_size
            params = group.manager_config.params
            is_aligned = issubclass(group.manager_cls, AlignedManager)
            if is_aligned and isinstance(params, SlidingWindowManager.Params):
                first = boundary // params.sliding_window * params.sliding_window // size
            elif isinstance(params, SlidingWindowManager.Params):
                first = max(0, boundary - params.sliding_window + 1) // size
            else:
                first = start // size
            blocks.append(range(first, cdiv(boundary, size)))
            if is_aligned:
                versioned.append(at)
        return cls(boundary, boundary // hashed - 1, tuple(blocks), tuple(versioned))

    def places(
        self,
        hashes: Sequence[bytes],
        offloaded: Sequence[int] | None = None,
        host: int = 0,
        version: int = 0,
    ) -> list[list[tuple[OffloadKey, int, int]]]:
        """Each offloaded cache group's record blocks as a load or store names them: the key, the
        owner cache group and the block index of each, an aligned group's keyed with `version`.
        Groups outside `offloaded` ride on `offloaded[host]`."""
        anchor = hashes[self.anchor]
        groups = list(range(len(self.blocks))) if offloaded is None else list(offloaded)
        slot = {group: at for at, group in enumerate(groups)}
        placed: list[list[tuple[OffloadKey, int, int]]] = [[] for _ in groups]
        for group, blocks in enumerate(self.blocks):
            target = slot.get(group, host)
            for place, block in enumerate(blocks):
                placed[target].append(
                    (
                        make_offload_key(
                            anchor,
                            PARTIAL
                            | (VERSION if version and group in self.versioned else 0)
                            | group << GROUP
                            | place,
                        ),
                        group,
                        block,
                    )
                )
        return placed


HIT, PENDING, RETRY, MISS = (
    LookupResult.HIT,
    LookupResult.HIT_PENDING,
    LookupResult.RETRY,
    LookupResult.MISS,
)

Lookups = list[tuple[TierLabel, LookupResult, float]]


@final
class Record:
    """Batches `TieringMetricsTracker.on_lookup` calls across one prefix or window scan."""

    def __init__(self, metrics: TieringMetricsTracker, req_context: ReqContext) -> None:
        self.metrics = metrics
        self.req_context = req_context
        self.started = False
        self.lookups: dict[TierLabel, dict[OffloadKey, float | None]] | None = None
        self.ready: set[tuple[TierLabel, bool, bool]] = set()
        self.waiting: dict[TierLabel, tuple[list[int], list[float], list[float]]] = {}

    def __call__(
        self, key: OffloadKey, label: TierLabel, result: LookupResult, took: float
    ) -> None:
        if not self.started:
            self.started = True
            states = self.metrics._request_states  # pyright: ignore[reportPrivateUsage]
            state = states.get(self.req_context.req_id)
            if state is None:
                state = states[self.req_context.req_id] = _RequestMetricsState()
            self.lookups = state.observed_lookups
        lookups = self.lookups
        if lookups is None or result is PENDING:
            return
        observed = lookups.setdefault(label, {})
        if result is RETRY:
            _ = observed.setdefault(key, monotonic() - took)
            return
        start = observed.get(key)
        if key in observed and start is None:
            return
        observed[key] = None
        hit = result is HIT
        delayed = start is not None
        if (label, hit, delayed) not in self.ready and not self.present(label, hit, delayed):
            self.flush()
            self.metrics._observe_resolved_lookup(label, result, took, start)  # pyright: ignore[reportPrivateUsage]
            self.ready.add((label, hit, delayed))
            return
        counts, sync, delays = self.waiting.setdefault(label, ([0, 0], [], []))
        counts[0] += 1
        counts[1] += hit
        sync.append(took)
        if start is not None:
            delays.append(monotonic() - start)

    def present(self, label: TierLabel, hit: bool, delayed: bool) -> bool:
        values = self.metrics._stats._values  # pyright: ignore[reportPrivateUsage]
        found = (
            label in values.get(Names.CHUNK_QUERIES, ())
            and (not hit or label in values.get(Names.CHUNK_HITS, ()))
            and label in values.get(Names.LOOKUP_SYNC_DELAY, ())
            and (not delayed or label in values.get(Names.LOOKUP_ASYNC_DELAY, ()))
        )
        if found:
            self.ready.add((label, hit, delayed))
        return found

    def flush(self) -> None:
        stats = self.metrics._stats  # pyright: ignore[reportPrivateUsage]
        values = stats._values  # pyright: ignore[reportPrivateUsage]
        for label, ((queries, hits), sync, delays) in self.waiting.items():
            stats.increase_counter(Names.CHUNK_QUERIES, queries, label)
            if hits:
                stats.increase_counter(Names.CHUNK_HITS, hits, label)
            cast("list[float]", values[Names.LOOKUP_SYNC_DELAY][label]).extend(sync)
            if delays:
                cast("list[float]", values[Names.LOOKUP_ASYNC_DELAY][label]).extend(delays)
        self.waiting.clear()


def _secondaries(
    key: OffloadKey,
    req_context: ReqContext,
    tiers: list[tuple[int, SecondaryTierManager, TierLabel]],
) -> tuple[Lookups, int | None]:
    """Secondary tier lookups for `key` in tier order up to the first hit."""
    lookups: Lookups = []
    for index, tier, label in tiers:
        start = monotonic()
        result = tier.lookup(key, req_context)
        lookups.append((label, result, monotonic() - start))
        if result is HIT:
            return lookups, index
    return lookups, None


@final
class Tiering(TieringOffloadingManager):
    """vLLM's tiering manager, whose stores skip the host copy of a chunk a whole-prefix tier holds,
    whose prefix lookups promote disk runs in one host allocation, and whose shared tiers start a
    new chunk's file the moment its device-to-host copy ends."""

    def __init__(self, primary: Primary, disks: list[Disk]) -> None:
        super().__init__(primary, list(disks))
        self.holds = primary.holds
        self.shared = [disk for disk in disks if disk.shared]
        self.whole = next((disk for disk in disks if disk.whole), None)

    @override
    def prepare_store(
        self,
        keys: Collection[OffloadKey],
        req_context: ReqContext,
        *,
        trigger: StoreTrigger = StoreTrigger.ON_COMPUTE,
    ) -> PrepareStoreOutput | None:
        if (whole := self.whole) is not None:
            holds = self.holds
            kept = [key for key in keys if not holds(key) and whole.has(key)]
            if kept:
                for key in kept:
                    whole.use(key)
                skipped = set(kept)
                keys = [key for key in keys if key not in skipped]
        if not keys:
            return PrepareStoreOutput(
                keys_to_store=[], store_spec=CPULoadStoreSpec([]), evicted_keys=[]
            )
        result = super().prepare_store(keys, req_context, trigger=trigger)
        if result is not None and result.keys_to_store:
            slots = cast("CPULoadStoreSpec", result.store_spec).chunk_ids.tolist()
            for disk in self.shared:
                disk.early(list(result.keys_to_store), slots, req_context)
        return result

    @override
    def complete_store(
        self,
        keys: Collection[OffloadKey],
        req_context: ReqContext,
        *,
        trigger: StoreTrigger = StoreTrigger.ON_COMPUTE,
        success: bool = True,
    ) -> None:
        super().complete_store(keys, req_context, trigger=trigger, success=success)
        # The early stores vLLM's cascade left.
        for disk in self.shared:
            disk.settle(keys, success)

    def lookup_prefix(
        self, keys: Sequence[OffloadKey], req_context: ReqContext
    ) -> list[LookupResult]:
        """Batched prefix scan up to the first miss with batched disk promotion and metrics."""
        primary = self.primary_tier
        assert isinstance(primary, Primary)
        results: list[LookupResult] = []
        if getattr(primary, "counts", None) is not None or not keys:
            for key in keys:
                results.append(self.lookup(key, req_context))
                if results[-1] is MISS:
                    break
            return results
        self._maybe_process_finished_jobs()
        metrics = self._metrics
        label = metrics.primary_tier_label
        tiers = [
            (index, tier, metrics.tier_label(index))
            for index, tier in enumerate(self.secondary_tiers)
            if req_context.load_tier_filter.allows(tier.medium, tier.locality)
        ]
        policy = primary._policy  # pyright: ignore[reportPrivateUsage]
        get = policy.chunks.get if isinstance(policy, LRU) else policy.get
        record = Record(metrics, req_context)
        at, count = 0, len(keys)
        while at < count:
            key = keys[at]
            start = monotonic()
            chunk = get(key)
            took = monotonic() - start
            if chunk is not None:
                found = HIT if chunk.ref_cnt >= 0 else PENDING
                record(key, label, found, took)
                results.append(found)
                at += 1
                continue
            lookups, holder = _secondaries(key, req_context, tiers)
            if holder is None:
                record(key, label, MISS, took)
                for tier_label, result, duration in lookups:
                    record(key, tier_label, result, duration)
                results.append(RETRY if any(result is RETRY for _, result, _ in lookups) else MISS)
                if results[-1] is MISS:
                    break
                at += 1
                continue
            run, members = [(key, took, lookups)], {key}
            for index in range(at + 1, count):
                key = keys[index]
                if key in members:
                    break
                start = monotonic()
                chunk = get(key)
                took = monotonic() - start
                if chunk is not None:
                    break
                lookups, tier = _secondaries(key, req_context, tiers)
                if tier != holder:
                    break
                run.append((key, took, lookups))
                members.add(key)
            slots = primary.promote([key for key, _, _ in run], req_context)
            for key, took, lookups in run[: len(slots) + 1]:
                record(key, label, MISS, took)
                for tier_label, result, duration in lookups:
                    record(key, tier_label, result, duration)
            if slots:
                pending = self._pending_load_submissions.setdefault(holder, {})
                entry = pending.setdefault(req_context.req_id, PendingPromotion(req_context))
                entry.keys.extend(key for key, _, _ in run[: len(slots)])
                entry.chunk_ids.extend(slots)
            results.extend([PENDING] * len(slots))
            if len(slots) < len(run):
                record.flush()
                metrics.on_promotion_allocation_failure()
                results.append(MISS)
                return results
            at += len(run)
        record.flush()
        return results

    def lookup_window(
        self,
        keys: Sequence[OffloadKey],
        sliding_window_size: int,
        req_context: ReqContext,
        initial_window_size: int | None = None,
    ) -> int | None:
        """Batched suffix scan matching vLLM's `_sliding_window_lookup` with batched metrics."""
        primary = self.primary_tier
        assert isinstance(primary, Primary)
        if getattr(primary, "counts", None) is not None or not keys:
            defer_lookup = False
            pending_in_window = False
            consecutive_hits = 0
            required_window = initial_window_size or sliding_window_size
            for idx in range(len(keys) - 1, -1, -1):
                res = self.lookup(keys[idx], req_context)
                if res is HIT:
                    consecutive_hits += 1
                elif res is PENDING:
                    pending_in_window = True
                    consecutive_hits += 1
                elif res is RETRY:
                    defer_lookup = True
                    consecutive_hits = 0
                    pending_in_window = False
                    required_window = sliding_window_size
                else:
                    consecutive_hits = 0
                    pending_in_window = False
                    required_window = sliding_window_size
                if consecutive_hits == required_window:
                    return None if defer_lookup or pending_in_window else idx + required_window
            return None if defer_lookup or pending_in_window else consecutive_hits

        self._maybe_process_finished_jobs()
        metrics = self._metrics
        label = metrics.primary_tier_label
        tiers = [
            (index, tier, metrics.tier_label(index))
            for index, tier in enumerate(self.secondary_tiers)
            if req_context.load_tier_filter.allows(tier.medium, tier.locality)
        ]
        policy = primary._policy  # pyright: ignore[reportPrivateUsage]
        get = policy.chunks.get if isinstance(policy, LRU) else policy.get
        record = Record(metrics, req_context)
        defer_lookup = False
        pending_in_window = False
        consecutive_hits = 0
        required_window = initial_window_size or sliding_window_size
        for idx in range(len(keys) - 1, -1, -1):
            key = keys[idx]
            start = monotonic()
            chunk = get(key)
            took = monotonic() - start
            if chunk is not None:
                found = HIT if chunk.ref_cnt >= 0 else PENDING
                record(key, label, found, took)
                if found is PENDING:
                    pending_in_window = True
                consecutive_hits += 1
            else:
                lookups, holder = _secondaries(key, req_context, tiers)
                record(key, label, MISS, took)
                for tier_label, result, duration in lookups:
                    record(key, tier_label, result, duration)
                if holder is None:
                    if any(result is RETRY for _, result, _ in lookups):
                        defer_lookup = True
                    consecutive_hits = 0
                    pending_in_window = False
                    required_window = sliding_window_size
                else:
                    slots = primary.promote([key], req_context)
                    if slots:
                        pending = self._pending_load_submissions.setdefault(holder, {})
                        entry = pending.setdefault(
                            req_context.req_id, PendingPromotion(req_context)
                        )
                        entry.keys.append(key)
                        entry.chunk_ids.append(slots[0])
                        pending_in_window = True
                        consecutive_hits += 1
                    else:
                        record.flush()
                        metrics.on_promotion_allocation_failure()
                        consecutive_hits = 0
                        pending_in_window = False
                        required_window = sliding_window_size
            if consecutive_hits == required_window:
                record.flush()
                return None if defer_lookup or pending_in_window else idx + required_window
        record.flush()
        return None if defer_lookup or pending_in_window else consecutive_hits


# An offload key ends with its cache group's index.
SUFFIX: Callable[[OffloadKey], bytes] = itemgetter(slice(-4, None))


@final
class Stride:
    """Stands in for vLLM's shared memory of the tier, of which it reads only a chunk's stride."""

    def __init__(self, chunk: int) -> None:
        self.chunk = chunk

    def create_kv_memoryview(self) -> memoryview:
        return memoryview(bytearray(self.chunk)).cast("B", shape=[1, self.chunk])

    def cleanup(self) -> None:
        pass


@final
class Primary(CPUPrimaryTierOffloadingManager):
    """The host tier under disk tiers: vLLM's, whose bytes lie in the engine's host slots."""

    def __init__(self, spec: CPUOffloadingSpec) -> None:
        super().__init__(
            num_chunks=spec.num_chunks,
            mmap_region=Stride(spec.kv_bytes_per_chunk),  # pyright: ignore[reportArgumentType]
            cache_policy=spec.eviction_policy,
            cache_policy_module_path=spec.cache_policy_module_path,
            enable_events=spec.kv_events_config.enable_kv_cache_events,
            info=None,
        )
        if spec.eviction_policy == "lru":
            self._policy = LRU(spec.num_chunks)

    def holds(self, key: OffloadKey) -> bool:
        return self._policy.get(key) is not None

    @override
    def prepare_read(self, keys: Collection[OffloadKey], req_context: ReqContext) -> LoadStoreSpec:
        return self._prepare_load(keys, req_context, record_access=False)

    def promote(self, keys: Sequence[OffloadKey], req_context: ReqContext) -> list[int]:
        """Batch-allocate host slots for a run of disk-promoted keys with the same effects as
        calling `prepare_write([key], req_context)` for each key in turn."""
        policy = self._policy
        if not isinstance(policy, LRU) or getattr(self, "counts", None) is not None:
            slots: list[int] = []
            for key in keys:
                output = self.prepare_write([key], req_context)
                if output is None:
                    break
                assert isinstance(output.store_spec, CPULoadStoreSpec)
                slots += cast("list[int]", output.store_spec.chunk_ids.tolist())
            return slots
        state = self._get_request_cache_access(req_context)
        fresh = self._num_chunks - self._num_allocated_chunks
        free = self._free_list
        count = min(
            len(keys),
            fresh + len(free) + min(self._num_evictable_cache_chunks, len(policy.evictable)),
        )
        offered = keys[: count + 1]
        misses = [key for key in offered if key not in state.store_miss_keys]
        if misses:
            policy.on_store_miss(misses, req_context)
            state.store_miss_keys.update(misses)
        self._record_request_cache_access(offered, req_context)
        self.allocation_sizes_in_current_batch.extend([1] * len(offered))
        start = self._num_allocated_chunks
        taken = min(count, fresh)
        slots = list(range(start, start + taken))
        self._num_allocated_chunks += taken
        slots += [free.pop() for _ in range(min(count - taken, len(free)))]
        evicted = policy.evict(count - len(slots), set())
        assert evicted is not None
        self._num_evictable_cache_chunks -= len(evicted)
        slots += [chunk.chunk_id for _, chunk in evicted]
        if self.events is not None:
            self.events.extend(
                OffloadingEvent([key], self.medium, removed=True) for key, _ in evicted
            )
        promoted = keys[:count]
        policy.extend(zip(promoted, map(ChunkStatus, slots), strict=True))
        self._num_write_pending_chunks += count
        state.inserted_keys.update(promoted)
        return slots

    @override
    def prepare_store(
        self,
        keys: Collection[OffloadKey],
        req_context: ReqContext,
        *,
        trigger: StoreTrigger = StoreTrigger.ON_COMPUTE,
    ) -> PrepareStoreOutput | None:
        policy = self._policy
        if not isinstance(policy, LRU) or getattr(self, "counts", None) is not None:
            return super().prepare_store(keys, req_context, trigger=trigger)
        keys = list(keys)
        found = list(map(policy.chunks.get, keys))
        keys_to_store = [key for key, chunk in zip(keys, found, strict=True) if chunk is None]
        ready = [
            key
            for key, chunk in zip(keys, found, strict=True)
            if chunk is not None and chunk.ref_cnt >= 0
        ]
        state = self._get_request_cache_access(req_context)
        misses = [key for key in keys_to_store if key not in state.store_miss_keys]
        if misses:
            policy.on_store_miss(misses, req_context)
            state.store_miss_keys.update(misses)
        recorded = {*keys_to_store, *ready}
        self._record_request_cache_access(
            filter(recorded.__contains__, keys), req_context, reused_keys=ready
        )
        if not keys_to_store:
            return PrepareStoreOutput(
                keys_to_store=[], store_spec=CPULoadStoreSpec([]), evicted_keys=[]
            )
        self.allocation_sizes_in_current_batch.append(len(keys_to_store))
        evictions = len(keys_to_store) - self._get_num_free_chunks()
        evicted_keys: list[OffloadKey] = []
        if evictions > 0:
            if evictions > self._num_evictable_cache_chunks:
                return None
            evicted = policy.evict(evictions, set(keys))
            if evicted is None:
                return None
            self._num_evictable_cache_chunks -= len(evicted)
            self._free_list.extend(chunk.chunk_id for _, chunk in evicted)
            evicted_keys = [key for key, _ in evicted]
            if self.events is not None:
                self.events.append(OffloadingEvent(evicted_keys, self.medium, removed=True))
        stored = self._allocate_chunks(keys_to_store)
        policy.extend(zip(keys_to_store, stored, strict=True))
        self._num_write_pending_chunks += len(keys_to_store)
        state.inserted_keys.update(keys_to_store)
        return PrepareStoreOutput(
            keys_to_store=keys_to_store,
            store_spec=CPULoadStoreSpec([chunk.chunk_id for chunk in stored]),
            evicted_keys=evicted_keys,
        )

    @override
    def _prepare_load(
        self, keys: Collection[OffloadKey], req_context: ReqContext, *, record_access: bool
    ) -> LoadStoreSpec:
        policy = self._policy
        if not isinstance(policy, LRU):
            return super()._prepare_load(keys, req_context, record_access=record_access)
        chunks, evictable = policy.chunks, policy.evictable
        slots: list[int] = []
        pinned = 0
        for key in keys:
            chunk = chunks.get(key)
            assert chunk is not None, f"Chunk {key!r} not found in cache"
            count = chunk.ref_cnt
            assert count >= 0, f"Chunk {key!r} is not ready for reading"
            if count == 0:
                evictable.remove(key)
                pinned += 1
            chunk.ref_cnt = count + 1
            slots.append(chunk.chunk_id)
        self._num_evictable_cache_chunks -= pinned
        assert self._num_evictable_cache_chunks >= 0
        if record_access:
            self._record_request_cache_access(keys, req_context, reused_keys=keys)
        return CPULoadStoreSpec(slots)

    @override
    def complete_load(self, keys: Collection[OffloadKey], req_context: ReqContext) -> None:
        policy = self._policy
        if not isinstance(policy, LRU):
            super().complete_load(keys, req_context)
            return
        self._num_evictable_cache_chunks += policy.release(keys)

    @override
    def complete_store(
        self,
        keys: Collection[OffloadKey],
        req_context: ReqContext,
        *,
        trigger: StoreTrigger,
        success: bool = True,
    ) -> None:
        policy = self._policy
        if not isinstance(policy, LRU) or not success:
            super().complete_store(keys, req_context, trigger=trigger, success=success)
            return
        stored = policy.ready(keys)
        self._num_write_pending_chunks -= len(stored)
        self._num_evictable_cache_chunks += len(stored)
        if stored and self.events is not None:
            self.events.append(OffloadingEvent(keys=stored, medium=self.medium, removed=False))

    @override
    def on_request_finished(self, req_context: ReqContext) -> None:
        policy = self._policy
        if not isinstance(policy, LRU):
            super().on_request_finished(req_context)
            return
        state = req_context.get_state(_RequestCacheAccess)
        if (
            state is None
            or state.owner is not self
            or state.cache_generation != self._cache_generation
            or state.finished
        ):
            return
        state.finished = True
        positions = req_context._offload_key_positions  # pyright: ignore[reportPrivateUsage]
        order: list[OffloadKey] = []
        placed = True
        for group in sorted(state.key_groups):
            keys = state.key_groups[group]
            if all(map(positions.__contains__, keys)):
                keys = sorted(keys, key=positions.__getitem__)
            else:
                placed = False
            order += keys
        if placed:
            order.sort(key=positions.__getitem__)
        policy.use(reversed(order))

    @override
    def _record_request_cache_access(
        self,
        keys: Iterable[OffloadKey],
        req_context: ReqContext,
        inserted_keys: Iterable[OffloadKey] = (),
        reused_keys: Iterable[OffloadKey] = (),
    ) -> None:
        if not isinstance(self._policy, LRU):
            super()._record_request_cache_access(
                keys, req_context, inserted_keys=inserted_keys, reused_keys=reused_keys
            )
            return
        state = self._get_request_cache_access(req_context)
        seen = state.seen_keys
        new = [key for key in dict.fromkeys(keys) if key not in seen]
        if new:
            assert not state.finished, "New cache keys observed after request finalization"
            groups = state.key_groups
            for suffix, run in groupby(new, SUFFIX):
                index = get_offload_group_idx(OffloadKey(suffix))
                groups.setdefault(index, []).extend(run)
            seen.update(new)
        state.inserted_keys.update(inserted_keys)
        state.reused_keys.update(filterfalse(state.inserted_keys.__contains__, reused_keys))


@final
class LRU(CachePolicy):
    """vLLM's `LRUCachePolicy`: storing a chunk or a request's use of it makes it the most recent,
    an eviction takes the least recent evictable chunks, and a pinned chunk keeps its place, so it
    leaves in that order once it is evictable again.

    Every chunk sits in one recency order, least recent first: the pinned chunks an eviction has
    passed at its least recent end wait in `front`, the others in `order`. An eviction then
    passes each pinned chunk once, where vLLM's heap rebuilds itself as it fills with stale entries.
    """

    def __init__(self, cache_capacity: int) -> None:
        super().__init__(cache_capacity)
        self.chunks: dict[OffloadKey, ChunkStatus] = {}
        self.evictable: set[OffloadKey] = set()
        self.on_remove: list[Callable[[OffloadKey], None]] = []
        self.front: OrderedDict[OffloadKey, None] = OrderedDict()
        self.order: OrderedDict[OffloadKey, None] = OrderedDict()

    @override
    def get(self, key: OffloadKey) -> ChunkStatus | None:
        return self.chunks.get(key)

    @override
    def insert(self, key: OffloadKey, chunk: ChunkStatus, req_context: ReqContext) -> None:
        del req_context
        self.chunks[key] = chunk
        if key in self.front:
            del self.front[key]
        self.order[key] = None
        self.order.move_to_end(key)
        if chunk.ref_cnt == 0:
            self.evictable.add(key)

    def extend(self, pairs: Iterable[tuple[OffloadKey, ChunkStatus]]) -> None:
        """`insert` of each pair in turn."""
        chunks, front, order, evictable = self.chunks, self.front, self.order, self.evictable
        for key, chunk in pairs:
            chunks[key] = chunk
            if key in front:
                del front[key]
            order[key] = None
            order.move_to_end(key)
            if chunk.ref_cnt == 0:
                evictable.add(key)

    @override
    def remove(self, key: OffloadKey) -> None:
        del self.chunks[key]
        self.evictable.discard(key)
        for notify in self.on_remove:
            notify(key)
        if key in self.front:
            del self.front[key]
        else:
            del self.order[key]

    @override
    def on_request_access(self, keys: Iterable[OffloadKey], req_context: ReqContext) -> None:
        del keys, req_context

    @override
    def on_request_finished(
        self,
        key_groups: Sequence[Sequence[OffloadKey]],
        insertion_only_keys: set[OffloadKey],
        reused_keys: set[OffloadKey],
        req_context: ReqContext,
    ) -> None:
        del insertion_only_keys, reused_keys
        self.use(reversed(order_request_keys(key_groups, req_context)))

    @override
    def evict(
        self, n: int, protected: set[OffloadKey]
    ) -> list[tuple[OffloadKey, ChunkStatus]] | None:
        if n <= 0:
            return []
        evictable, order = self.evictable, self.order
        candidates = filterfalse(protected.__contains__, filter(evictable.__contains__, order))
        selected = list(islice(candidates, n))
        evicted: list[tuple[OffloadKey, ChunkStatus]] | None = None
        if len(selected) == n:
            evicted = [(key, self.chunks[key]) for key in selected]
            assert all(chunk.ref_cnt == 0 for _, chunk in evicted)
            for key in selected:
                del self.chunks[key]
                del order[key]
            evictable.difference_update(selected)
            for notify in self.on_remove:
                for key in selected:
                    notify(key)
        # The pinned chunks the selection passed lead `order` now.
        for key in list(takewhile(lambda key: key not in evictable, order)):
            del order[key]
            self.front[key] = None
        return evicted

    @override
    def clear(self) -> None:
        for notify in self.on_remove:
            for key in self.chunks:
                notify(key)
        self.chunks.clear()
        self.evictable.clear()
        self.front.clear()
        self.order.clear()

    @override
    def mark_evictable(self, key: OffloadKey) -> None:
        if key in self.front:
            # `front` must stay ahead of `order`, so the chunks after `key` leave with it.
            while (last := self.front.popitem()[0]) != key:
                self.order[last] = None
                self.order.move_to_end(last, last=False)
            self.order[key] = None
            self.order.move_to_end(key, last=False)
        elif key not in self.order:
            raise KeyError(key)
        self.evictable.add(key)

    @override
    def mark_non_evictable(self, key: OffloadKey) -> None:
        self.evictable.remove(key)

    def release(self, keys: Iterable[OffloadKey]) -> int:
        """Ends a read of each chunk of `keys` in turn, as vLLM's `complete_load` does; returns
        how many of them became evictable."""
        chunks, front, evictable = self.chunks, self.front, self.evictable
        freed = 0
        for key in keys:
            chunk = chunks.get(key)
            assert chunk is not None, f"Chunk {key!r} not found"
            count = chunk.ref_cnt
            assert count > 0, f"Chunk {key!r} ref_cnt is already 0"
            chunk.ref_cnt = count - 1
            if count == 1:
                freed += 1
                if key in front:
                    self.mark_evictable(key)
                else:
                    evictable.add(key)
        return freed

    def ready(self, keys: Iterable[OffloadKey]) -> list[OffloadKey]:
        """Makes each written chunk of `keys` readable and evictable, as vLLM's successful
        `complete_store` does; returns those keys in order."""
        chunks, front, evictable = self.chunks, self.front, self.evictable
        stored: list[OffloadKey] = []
        for key in keys:
            chunk = chunks.get(key)
            if chunk is None or chunk.ref_cnt >= 0:
                continue
            chunk.ref_cnt = 0
            if key in front:
                self.mark_evictable(key)
            else:
                evictable.add(key)
            stored.append(key)
        return stored

    def use(self, keys: Iterable[OffloadKey]) -> None:
        """Makes each held chunk of `keys`, in turn, the most recent."""
        chunks, front, order = self.chunks, self.front, self.order
        for key in keys:
            if key not in chunks:
                continue
            if key in front:
                del front[key]
                order[key] = None
            else:
                order.move_to_end(key)


# Bytes of one pinned allocation of slots: the driver's copy of a piece takes time in proportion to
# the allocation it lies in, 2.8 us at 64 MiB and 1.8 ms at 64 GiB.
ARENA: Final = 64 << 20
# Bulk load batch target in pieces: bounds per-call device lock hold while saturating DMA.
PACK_TARGET_PIECES: Final = 6144
# Approximate bytes per driver piece when estimating piece count of a block.
ESTIMATED_PIECE_BYTES: Final = 8192
# Each offloaded group's (device block, host row) pairs, in the spec's group order.
Pairs = list[list[tuple[int, int]]]
UNCOVERED: Final = "GPU blocks must cover their CPU chunks, stores cover whole chunks"


class Copy(Protocol):
    """A submitted copy: `done` tells whether it ended, waiting for it with `wait`, and raises
    `OSError` once it failed."""

    def done(self, wait: bool = False) -> bool: ...


class Host(Protocol):
    @property
    def block(self) -> int: ...
    def transfer(self, pairs: Pairs, store: bool) -> Copy: ...


@dataclass(frozen=True, slots=True)
class CopyJob:
    copy: Copy
    started: float
    size: int


@final
class Handler(OffloadingWorker):
    """The offloading worker: vLLM owns the jobs and their eviction; the host cache moves their
    bytes.

    It holds a step's jobs of each kind and moves them as one copy when the connector flushes:
    loads, then the stores, after the step's launches. Each kind starts on a thread of its own
    (`Copies`), apart from the engine thread; a step's stores start before the next step's launches.
    """

    def __init__(
        self,
        host: Host,
        groups: int,
        blocks_per_chunk: int,
        *,
        group_index: Mapping[int, int] | None = None,
    ) -> None:
        self.host = host
        self.groups = groups
        self.group_index: dict[int, int] | None = (
            dict(group_index) if group_index is not None else None
        )
        self.lanes = len(group_index) if group_index is not None else groups
        self.factor = blocks_per_chunk
        self.pending: dict[int, CopyJob] = {}
        # Each copy takes the device for its transfers, so a step's jobs of one kind wait for
        # `flush` and move as one copy.
        self.held: dict[bool, list[tuple[int, Pairs]]] = {True: [], False: []}
        self.loads = Copies(host, store=False)
        self.stores = Copies(host, store=True)

    @override
    def submit_store(  # pyright: ignore[reportIncompatibleMethodOverride]
        self, job_id: int, src_spec: GPULoadStoreSpec, dst_spec: LoadStoreSpec
    ) -> bool:
        return self.transfer(job_id, src_spec, dst_spec, store=True)

    @override
    def submit_load(  # pyright: ignore[reportIncompatibleMethodOverride]
        self, job_id: int, src_spec: LoadStoreSpec, dst_spec: GPULoadStoreSpec
    ) -> bool:
        return self.transfer(job_id, dst_spec, src_spec, store=False)

    def transfer(
        self, job_id: int, gpu: GPULoadStoreSpec, cpu: LoadStoreSpec, *, store: bool
    ) -> bool:
        """Hold job `job_id` until `flush`: each group's blocks of `gpu` beside the rows of its
        chunks in `cpu`, from the row of the group's first block's index in the request on."""
        match cpu:
            case CPULoadStoreSpec():
                given: list[int] = cpu.chunk_ids.tolist()
            case _:
                raise TypeError(f"expected CPU chunk spec, got {cpu!r}")
        if job_id in self.pending:
            raise ValueError(f"job {job_id} is already pending")
        if len(gpu.group_sizes) != self.groups:
            raise ValueError("a job names the blocks of every offloaded group")
        named: list[int] = gpu.block_ids.tolist()
        owners: Sequence[int] | None = getattr(gpu, "owners", None)
        owner_iter = iter(owners) if owners is not None else None
        slots, blocks = iter(given), iter(named)
        pairs: Pairs = [[] for _ in range(self.lanes)]
        for at, (count, index) in enumerate(zip(gpu.group_sizes, gpu.block_indices, strict=True)):
            offset = index % self.factor
            chunks = islice(slots, cdiv(offset + count, self.factor))
            rows = [chunk * self.factor + slot for chunk in chunks for slot in range(self.factor)]
            group = list(islice(blocks, count))
            if (
                len(group) < count
                or len(rows) < offset + count
                or (store and (offset or count % self.factor))
            ):
                raise ValueError(UNCOVERED)
            group_rows = rows[offset : offset + count]
            if owner_iter is None:
                pairs[at].extend(zip(group, group_rows, strict=True))
            else:
                group_owners = list(islice(owner_iter, count))
                if len(group_owners) < count:
                    raise ValueError(UNCOVERED)
                for block, row, owner in zip(group, group_rows, group_owners, strict=True):
                    lane = self.group_index[owner] if self.group_index is not None else owner
                    pairs[lane].append((block, row))
        if next(blocks, None) is not None or next(slots, None) is not None:
            raise ValueError(UNCOVERED)
        self.held[store].append((job_id, pairs))
        return True

    def flush(self, *, store: bool | None = None) -> None:
        """Starts the held jobs of each kind, or only those of `store`, as one copy per kind that
        each of their jobs waits for."""
        for kind in (True, False) if store is None else (store,):
            held, self.held[kind] = self.held[kind], []
            if not held:
                continue
            started = time.monotonic()
            pairs = [
                [pair for _, job in held for pair in job[group]] for group in range(self.lanes)
            ]
            copy = (self.stores if kind else self.loads).submit(pairs)
            for job_id, job in held:
                size = sum(map(len, job)) * self.host.block // self.factor
                self.pending[job_id] = CopyJob(copy, started, size)

    @override
    def get_finished(self) -> list[TransferResult]:
        results: list[TransferResult] = []
        for number, job in self.pending.items():
            try:
                if not job.copy.done():
                    continue
                success = True
            except OSError:
                success = False
            results.append(
                TransferResult(number, success, job.size, time.monotonic() - job.started)
            )
        for result in results:
            del self.pending[result.job_id]
        return results

    @override
    def wait(self, job_ids: set[int]) -> None:
        self.flush()
        for number in job_ids:
            if (job := self.pending.get(number)) is not None:
                try:
                    _ = job.copy.done(True)
                except OSError:
                    # vLLM receives the retained failure through get_finished.
                    continue

    @override
    def shutdown(self) -> None:
        self.flush()
        self.wait(set(self.pending))
        self.loads.close()
        self.stores.close()


@final
class Copies:
    """Starts each flushed copy of one kind (`store`: device to host) on one thread, in flush
    order."""

    def __init__(self, host: Host, *, store: bool) -> None:
        self.host = host
        self.store = store
        self.queue: queue.SimpleQueue[Deferred | None] = queue.SimpleQueue()
        self.last: Deferred | None = None
        name = "offload-stores" if store else "offload-loads"
        self.thread = threading.Thread(target=self.work, name=name, daemon=True)
        self.thread.start()

    def submit(self, pairs: Pairs) -> Deferred:
        """The copy of `pairs`, started on the thread."""
        deferred = Deferred(pairs)
        self.last = deferred
        self.queue.put(deferred)
        return deferred

    def started(self) -> None:
        """Waits until every copy submitted so far is started."""
        if self.last is not None:
            _ = self.last.started.wait()

    def work(self) -> None:
        while (deferred := self.queue.get()) is not None:
            deferred.start(self.host, self.store)

    def close(self) -> None:
        self.queue.put(None)
        self.thread.join()


@final
class Deferred:
    """A copy that `Copies` starts: not done before its submit returned and its copy ended, and
    failing as an `OSError` when its submit raised."""

    def __init__(self, pairs: Pairs) -> None:
        self.pairs: Pairs | None = pairs
        self.copy: Copy | None = None
        self.error: Exception | None = None
        self.started = threading.Event()

    def start(self, host: Host, store: bool) -> None:
        assert self.pairs is not None, "a copy starts once"
        try:
            self.copy = host.transfer(self.pairs, store)
        except Exception as error:
            self.error = error
        finally:
            self.pairs = None
            self.started.set()

    def done(self, wait: bool = False) -> bool:
        if not self.started.is_set():
            if not wait:
                return False
            _ = self.started.wait()
        if self.error is not None:
            raise OSError(str(self.error)) from self.error
        assert self.copy is not None, "a started copy holds its copy or its error"
        return self.copy.done(wait)


@final
class HostCache:
    """`slots` pinned host slots of `block` bytes, each `factor` rows of the blocks of `groups`, the
    offloaded groups' pages on `device`; the slots lie in allocations of `ARENA` bytes.

    - A row holds one block of one offloaded vLLM group: each engine layer the group pages, one
      after another, each layer's part on every chip, chip after chip. A slot spans the largest
      group's row, as vLLM sizes a chunk by its page.
    - A disk tier moves whole slots to and from files (`files`). A store of a slot the step fills
      waits for its device-to-host copy (`expect`) and starts the moment that copy ends.
    - Every role moves files by one rule (`Files`): loads and stores on threads of their own,
      through the engine's file copies, since a view of the host memory would refuse its device
      copies. A stored file's cached pages are dropped once written back."""

    def __init__(
        self,
        groups: Sequence[engine.decoder.cache.Pages],
        device: engine.Device,
        slots: int,
        factor: int,
        block: int,
    ) -> None:
        self.device = device
        self.factor = factor
        self.groups = list(groups)
        # The driver pieces a block of each group takes.
        self.pieces = [max(1, len(pages) // ESTIMATED_PIECE_BYTES) for pages in groups]
        # Bytes a row spans: the largest group's block on its chip, or on every chip.
        self.row = max(map(len, groups), default=0)
        if not 0 < self.row * factor <= block:
            raise ValueError("a host slot must hold one block of every offloaded group")
        self.block = block
        self.slots = slots
        # Slots an allocation holds.
        self.per = max(1, ARENA // block)
        self.arenas = [
            engine.Tensor.empty([min(self.per, slots - first) * block], "uint8")
            for first in range(0, slots, self.per)
        ]
        self.queue = Files()
        # Each slot a store fills this step: its landing until the step's device-to-host copy
        # of it is submitted.
        self.expected: dict[int, Landing] = {}
        self.lock = threading.Lock()
        # Submitted device-to-host copies and the landings they fill, for the thread that waits
        # for each to end and then starts its slots' file stores.
        self.arrivals: queue.SimpleQueue[tuple[engine.Submitted, list[Landing]]] = (
            queue.SimpleQueue()
        )
        threading.Thread(target=self.land, name="kv-landing", daemon=True).start()

    def expect(self, slots: list[int]) -> list[Landing]:
        """A landing of each slot of `slots`, which a store fills this step: file stores given
        one start once the copy that fills its slot ends."""
        landings = [Landing() for _ in slots]
        with self.lock:
            for slot, landing in zip(slots, landings, strict=True):
                if (stale := self.expected.pop(slot, None)) is not None:
                    stale.fail("a later store took its slot")
                self.expected[slot] = landing
        return landings

    def cancel(self, slots: list[int]) -> None:
        """Fails the file stores of each slot of `slots` whose copy was never submitted."""
        with self.lock:
            landings = [landing for slot in slots if (landing := self.expected.pop(slot, None))]
        for landing in landings:
            landing.fail("its store failed")

    def land(self) -> None:
        while True:
            submitted, landings = self.arrivals.get()
            try:
                submitted.wait()
            except RuntimeError as error:
                for landing in landings:
                    landing.fail(str(error))
                continue
            for landing in landings:
                self.queue.submit(landing.take())

    def slot(self, slot: int) -> engine.Tensor[engine.host.Dram]:
        """The bytes of host slot `slot`."""
        offset = slot % self.per * self.block
        return self.arenas[slot // self.per][offset : offset + self.block]

    def placed(
        self, pairs: Pairs
    ) -> list[tuple[tuple[int, int], int, Block, engine.Tensor[engine.host.Dram]]]:
        """Each pair's block beside its bytes in the pair's row, in the order those lie in host
        memory: their arena and offset there, and the driver pieces the block takes."""
        placed: list[tuple[tuple[int, int], int, Block, engine.Tensor[engine.host.Dram]]] = []
        for pages, pieces, group in zip(self.groups, self.pieces, pairs, strict=True):
            size = len(pages)
            for block, row in group:
                arena, slot = divmod(row // self.factor, self.per)
                start = slot * self.block + row % self.factor * self.row
                held = self.arenas[arena][start : start + size]
                placed.append(((arena, start), pieces, (pages, block), held))
        placed.sort(key=itemgetter(0))
        return placed

    def transfer(self, pairs: Pairs, store: bool) -> Copy:
        """Starts one copy of each pair's block of its group between the device and its row,
        device-to-host for `store`, behind the engine's calls, and returns once submitted. A store
        reads the pages as the work submitted before it left them; a load's pages are valid once it
        is done."""
        placed = self.placed(pairs)
        if not store:
            chunks: list[list[tuple[engine.Tensor[engine.host.Dram], Block]]] = []
            chunk: list[tuple[engine.Tensor[engine.host.Dram], Block]] = []
            chunk_pieces = 0
            for _, arena_items in groupby(placed, key=lambda item: item[0][0]):
                for _, pcount, target, host in arena_items:
                    chunk.append((host, target))
                    chunk_pieces += pcount
                if chunk_pieces >= PACK_TARGET_PIECES:
                    chunks.append(chunk)
                    chunk = []
                    chunk_pieces = 0
            if chunk:
                chunks.append(chunk)
            copies: list[engine.Submitted] = []
            try:
                for batch in chunks:
                    copies.append(self.device.to_device(batch, bulk=True))
            except Exception:
                # A failed job frees its memory, so none of its copies may still run.
                for copy in copies:
                    with contextlib.suppress(RuntimeError):
                        copy.wait()
                raise
            return Transfer(copies)
        pieces = [(source, host) for _, _, source, host in placed]
        submitted = self.device.to_host(pieces, bulk=True) if pieces else None
        filled = {row // self.factor for group in pairs for _, row in group}
        with self.lock:
            landings = [landing for slot in filled if (landing := self.expected.pop(slot, None))]
        if landings and submitted is not None:
            self.arrivals.put((submitted, landings))
        return Transfer([] if submitted is None else [submitted])

    def files(
        self,
        slots: list[int],
        paths: list[str],
        store: bool,
        names: list[str] | None = None,
        landings: list[Landing] | None = None,
    ) -> list[Part]:
        """Queues a copy of each slot of `slots` into a new file at the path beside it in `paths`
        (`store`), published at its name in `names` once written, or of that file into the slot, and
        returns at once: a part a file. A store with its slot's landing waits for that landing."""
        if len(slots) != len(paths) or len(paths) != len(names or paths):
            raise ValueError("file copies take one path a slot")
        if landings is not None and (not store or len(landings) != len(slots)):
            raise ValueError("only stores wait for a landing, one a slot")
        parts = [
            Part(self.slot(slot), path, store=store, name=None if names is None else names[at])
            for at, (slot, path) in enumerate(zip(slots, paths, strict=True))
        ]
        if landings is None:
            self.queue.submit(parts)
        else:
            for part, landing in zip(parts, landings, strict=True):
                landing.hold(part)
        return parts


@final
class Transfer:
    """The device copies of one `HostCache.transfer`, empty when it had no piece to move."""

    def __init__(self, submitted: Sequence[engine.Submitted]) -> None:
        self.submitted = list(submitted)
        self.ended = 0

    def done(self, wait: bool = False) -> bool:
        try:
            for item in self.submitted[self.ended :]:
                if wait:
                    item.wait()
                elif not item.done():
                    return False
                self.ended += 1
            return True
        except RuntimeError as error:
            raise OSError(str(error)) from error


logger = init_logger(__name__)

# The share of its filesystem's room a tier takes on each preset's server, and the bytes an
# uncapped tier leaves its filesystem's other writers.
SHARES: Final[dict[Preset | None, float]] = {Preset.PREFILL: 0.94, Preset.DECODE: 0.06, None: 1.0}
KEPT: Final = 75 * 10**9


@final
@dataclass(frozen=True, slots=True)
class End:
    """Where a resume reads a request's prompt back: `at`, the last multiple of `alignment` below
    its last token. The `windowed` groups' states there and at each multiple of vLLM's
    `retention` interval (none at 0, every state at `None`) are the ones later requests resume
    from."""

    at: int
    windowed: frozenset[int]
    alignment: int
    retention: int | None

    def below(self, key: OffloadKey, position: int) -> bool:
        """Whether the chunk of `key`, which ends at `position`, holds a windowed group's state
        below `at` at no retention point."""
        if self.retention is None or get_offload_group_idx(key) not in self.windowed:
            return False
        point = -(-position // self.alignment) * self.alignment
        return point < self.at and not (self.retention and point % self.retention == 0)


def interior(key: OffloadKey, context: ReqContext | None) -> bool:
    """Whether no later request resumes from the chunk of `key` that `context`'s request stores."""
    end = None if context is None else context.get_state(End)
    position = None if context is None else context.get_offload_key_position(key)
    return end is not None and position is not None and end.below(key, position)


@dataclass(frozen=True, slots=True)
class FileJob:
    """A job's file copies, one a key."""

    store: bool
    keys: list[OffloadKey]
    copies: Parts
    context: ReqContext | None
    # Whether every key of the job found a file.
    complete: bool


@final
class Disk(SecondaryTierManager):
    """A disk tier: one file a chunk, written from and read into the host tier's slots.

    - A private tier keeps its files in a directory of its own. A shared one (`shared=True`) keeps
      them where instances that name the same root find each other's (`Directory`): a store lands
      under a temporary name and takes its key's once written, unless a file holds that name
      already.
    - A tier evicts its own files only, least recently stored or read first. Its owner passes over
      the chunks its host tier holds.
    - A `whole` tier keeps each request's whole prefix, and evicts its windowed groups' states below
      each request's `End` first. A `sparse` one never stores those.
    - Unless `max_bytes` caps a tier, it takes its server preset's share of its filesystem's free
      bytes and the bytes the tier already holds, less `KEPT`, as the server starts."""

    medium = Medium.STORAGE

    def __init__(
        self,
        spec: OffloadingSpec,
        host: HostCache,
        holds: Callable[[OffloadKey], bool],
        *,
        root_dir: str,
        max_bytes: int | None = None,
        shared: bool = False,
        whole: bool = False,
        preset: Preset | None = None,
        owns: bool = False,
        sparse: bool = False,
    ) -> None:
        super().__init__(spec, memoryview(b""), "fs")
        root = Path(root_dir)
        if not root.is_dir():
            raise FileNotFoundError(f"disk root is not an existing directory: {root}")
        self.host = host
        # Whether the host tier holds a key.
        self.holds = holds
        self.shared, self.whole = shared, whole
        self.owns = owns or not shared
        self.sparse = sparse and shared and owns and whole
        if max_bytes is None:
            stat = os.statvfs(root)
            held = size(root / SHARED) if shared else 0
            room = stat.f_bavail * stat.f_frsize + held - KEPT
            max_bytes = int(SHARES[preset] * room)
        self.capacity = max_bytes
        logger.info("The fs tier at %s holds at most %.1f GB", root, max_bytes / 1e9)
        if max_bytes <= 0:
            raise ValueError(f"the fs tier at {root} has no room: free its disk or set max_bytes")
        # The path of each file the tier knows, and of them its own, least recently used first.
        self.index: dict[OffloadKey, str] = {}
        self.own: OrderedDict[OffloadKey, Identity | None] = OrderedDict()
        # Its own chunks that no later request resumes from, the first it evicts.
        self.below: OrderedDict[OffloadKey, None] = OrderedDict()
        self.jobs: dict[int, FileJob] = {}
        self.writing: set[OffloadKey] = set()
        self.reading: Counter[OffloadKey] = Counter()
        # Stores whose file writes started before their job (`early`), with their host slots.
        self.started: dict[OffloadKey, tuple[Part, int, ReqContext | None]] = {}
        self.files: Directory | None = None
        self.lease: int | None = None
        if shared:
            self.files = Directory(root, owns=owns, mine=self.mine)
            # What no other instance's temporary file names share.
            self.tag = f"{os.getpid()}-{secrets.token_hex(4)}"
        else:
            self.directory = tempfile.mkdtemp(prefix="kv-", dir=root)
            self.lease = detach('rm -rf -- "$0"', Path(self.directory))
            self.sequence = itertools.count()

    @property
    @override
    def block_size_bytes(self) -> int:
        return self.host.block

    def mine(self, key: OffloadKey) -> bool:
        return key in self.writing or key in self.index

    def trusted(self, key: OffloadKey) -> bool:
        """Whether only this tier removes its file of `key`."""
        return self.owns and key in self.own

    def found(self, key: OffloadKey) -> bool:
        """Whether a shared tier's file of `key` exists, taking a new one from another instance."""
        if self.files is None:
            return False
        if not self.files.holds(key):
            if key in self.index and not self.trusted(key):
                _ = self.forget(key)
            return False
        if key in self.index:
            return True
        if self.owns:
            return self.adopt(key)
        self.index[key] = self.files.name(key)
        return True

    def adopt(self, key: OffloadKey) -> bool:
        """Holds another instance's file of `key` as the owner's; whether it was still there."""
        assert self.files is not None
        if (adopted := self.files.adopt(key)) is None:
            return False
        self.index[key], self.own[key] = adopted
        return True

    def landed(self) -> None:
        """Adopts the files other instances published since the last call."""
        for key in () if self.files is None else self.files.landed():
            _ = self.adopt(key)

    def has(self, key: OffloadKey) -> bool:
        """Whether the tier holds a file of `key` or is writing one."""
        return key in self.writing or key in self.own or self.found(key)

    def use(self, key: OffloadKey) -> None:
        """Marks `key` as just used."""
        for order in (self.own, self.below):
            if key in order:
                order.move_to_end(key)

    def forget(self, key: OffloadKey) -> tuple[Identity | None, str | None]:
        """Takes `key` out of the tier; its file's identity and path."""
        _ = self.below.pop(key, None)
        return self.own.pop(key, None), self.index.pop(key, None)

    def discard(self, key: OffloadKey) -> str | None:
        """Takes `key` and its file out of the tier; the path of a private tier's file, for its
        caller to remove or write anew."""
        made, path = self.forget(key)
        if self.files is None:
            return path
        self.files.discard(key, made, path)
        return None

    @override
    def on_new_request(self, req_context: ReqContext) -> SecondaryTierRequestContext:
        return SecondaryTierRequestContext(
            OffloadPolicy.REQUEST_LEVEL if self.whole else OffloadPolicy.CHUNK_LEVEL
        )

    @override
    def lookup(self, key: OffloadKey, req_context: ReqContext) -> LookupResult:
        if self.trusted(key):
            return LookupResult.HIT
        if key in self.writing:
            return LookupResult.RETRY
        return LookupResult.HIT if self.found(key) else LookupResult.MISS

    def victim(self) -> OffloadKey | None:
        """The first of the tier's own chunks that is not in use. The ones it passes are, so they
        move to the recent end, out of the next eviction's way."""
        passed: list[OffloadKey] = []
        victim = None
        for key in itertools.chain(self.below, (k for k in self.own if k not in self.below)):
            if not self.reading[key] and not (self.owns and self.holds(key)):
                victim = key
                break
            passed.append(key)
        for key in passed:
            _ = self.below.pop(key, None)
            self.own.move_to_end(key)
        return victim

    def admit(self, key: OffloadKey) -> tuple[str, str] | None:
        """The path a new file of `key` takes and its published name, with room made for it; `None`
        when the tier has none."""
        if self.files is not None and self.files.name(key) in self.files.evicting:
            # A new file of `key` waits until a deleter removed the evicted one.
            return None
        # A full private tier writes the new chunk over the evicted file: removing it would wait for
        # the filesystem's journal, on the scheduler's thread.
        reused: str | None = None
        while len(self.own) + len(self.writing) >= self.capacity // self.host.block:
            if (victim := self.victim()) is None:
                if reused is not None:
                    Path(reused).unlink(missing_ok=True)
                return None
            if self.files is not None and not self.owns:
                if not self.files.alone(victim, self.own[victim]):
                    # The owner adopted the file, which is its to evict now.
                    del self.own[victim]
                    _ = self.below.pop(victim, None)
                    continue
            if reused is not None:
                Path(reused).unlink(missing_ok=True)
            reused = self.discard(victim)
        self.writing.add(key)
        if self.files is not None:
            name = self.files.name(key)
            return f"{name}.{self.tag}.tmp", name
        path = reused or f"{self.directory}{os.sep}{next(self.sequence)}"
        return path, path

    def early(self, keys: list[OffloadKey], slots: list[int], context: ReqContext) -> None:
        """Starts file stores of `keys` from host `slots` filled by this step's device-to-host copy;
        each file is written once that copy ends and `submit_store` takes it."""
        self.landed()
        chosen: list[tuple[OffloadKey, int, str, str]] = []
        for key, slot in zip(keys, slots, strict=True):
            if not self.has(key) and not (self.sparse and interior(key, context)):
                if (admitted := self.admit(key)) is not None:
                    chosen.append((key, slot, *admitted))
        taken = [slot for _, slot, _, _ in chosen]
        parts = self.host.files(
            taken,
            [path for _, _, path, _ in chosen],
            True,
            [name for *_, name in chosen],
            self.host.expect(taken),
        )
        for (key, slot, _, _), part in zip(chosen, parts, strict=True):
            self.started[key] = (part, slot, context)

    def settle(self, keys: Iterable[OffloadKey], success: bool) -> None:
        """Ends the early stores of `keys` that no store job took: kept once written when their
        host store succeeded, else cancelled and removed."""
        ended = [(key, *self.started.pop(key)) for key in keys if key in self.started]
        # A slot whose device-to-host copy was never submitted writes nothing.
        self.host.cancel([slot for _, _, slot, _ in ended])
        for key, part, _, context in ended:
            _ = part.ended.wait()
            self.writing.discard(key)
            if part.failure is not None:
                self.lose(key, part)
                continue
            self.land(key, part, context)
            if not success and part.identity is not None:
                _ = self.discard(key)

    @override
    def submit_store(self, job_metadata: TierJob) -> None:
        self.landed()
        context = job_metadata.req_context
        parts: dict[OffloadKey, Part] = {}
        fresh: list[tuple[OffloadKey, int, str, str]] = []
        complete = True
        for key, slot in zip(job_metadata.keys, job_metadata.chunk_ids.tolist(), strict=True):
            if (early := self.started.pop(key, None)) is not None:
                parts[key] = early[0]
            elif self.has(key):
                self.use(key)
            elif not (self.sparse and interior(key, context)):
                if (admitted := self.admit(key)) is None:
                    complete = False
                else:
                    fresh.append((key, slot, *admitted))
        written = self.host.files(
            [slot for _, slot, _, _ in fresh],
            [path for _, _, path, _ in fresh],
            True,
            [name for *_, name in fresh],
        )
        parts.update(zip((key for key, *_ in fresh), written, strict=True))
        self.jobs[job_metadata.job_id] = FileJob(
            True, list(parts), Parts(list(parts.values())), context, complete
        )

    @override
    def submit_load(self, job_metadata: TierJob) -> None:
        given = zip(job_metadata.keys, job_metadata.chunk_ids.tolist(), strict=True)
        held = [(key, slot) for key, slot in given if key in self.index]
        keys = [key for key, _ in held]
        for key in keys:
            self.use(key)
        self.reading.update(keys)
        parts = self.host.files(
            [slot for _, slot in held], [self.index[key] for key in keys], False
        )
        self.jobs[job_metadata.job_id] = FileJob(
            False, keys, Parts(parts), None, len(keys) == len(job_metadata.keys)
        )

    @override
    def get_finished_jobs(self) -> Iterable[JobResult]:
        results: list[JobResult] = []
        for number, job in list(self.jobs.items()):
            if not job.copies.done():
                continue
            del self.jobs[number]
            moved: list[OffloadKey] = []
            for key, part in zip(job.keys, job.copies.parts, strict=True):
                if job.store:
                    self.writing.discard(key)
                else:
                    self.reading[key] -= 1
                if part.failure is not None:
                    self.lose(key, part)
                    continue
                if job.store:
                    self.land(key, part, job.context)
                moved.append(key)
            success = job.complete and len(moved) == len(job.keys)
            results.append(JobResult(number, success, None if job.store else moved))
        self.reading = +self.reading
        return results

    def land(self, key: OffloadKey, part: Part, context: ReqContext | None) -> None:
        """Indexes the file a finished store of `key` wrote, or the one another instance published
        first."""
        if part.taken:
            _ = self.found(key)
            return
        self.index[key], self.own[key] = part.name or part.path, part.identity
        if self.whole and interior(key, context):
            self.below[key] = None

    def lose(self, key: OffloadKey, part: Part) -> None:
        """Ends a failed copy of `key`: a store's file goes, and so does the file a load failed to
        read, unless another instance holds it."""
        number = None if part.failure is None else part.failure.errno
        code = "unknown" if number is None else errno.errorcode.get(number, str(number))
        kind = "store" if part.store else "load"
        logger.warning_once("A file %s of the fs tier failed with %s", kind, code)
        if part.store:
            Path(part.path).unlink(missing_ok=True)
        elif key in self.own and (path := self.discard(key)) is not None:
            Path(path).unlink(missing_ok=True)
        else:
            _ = self.forget(key)

    @override
    def has_pending_work(self) -> bool:
        return bool(self.jobs)

    @override
    def drain_jobs(self) -> None:
        for job in self.jobs.values():
            _ = job.copies.done(wait=True)

    @override
    def shutdown(self) -> None:
        self.drain_jobs()
        if self.files is not None:
            self.files.close()
        if self.lease is not None:
            os.close(self.lease)
            self.lease = None


# The directory under a tier's `root_dir` that holds its files, and the one under it that holds its
# owner's links to the files it adopted.
SHARED: Final = "shared"
ADOPTED: Final = ".adopted"
# Threads removing the owner's evicted files, so that eviction keeps up with writes.
DELETERS: Final = 2

# A file's inode and modification time, which no later file of its name shares.
Identity = tuple[int, int]


@final
class Directory:
    """The directory in which the instances of one shared disk tier find each other's chunks: a file
    a key, named by the key.

    - The instance that owns the tier adopts each file another instance writes by a link of its own,
      as its name appears: the file counts against the owner's capacity and keeps its name for every
      instance, and its writer hands it over when it evicts.
    - An instance removes only a file no other link holds. The owner empties the directory as it
      starts and as it ends, its death too."""

    def __init__(self, root: Path, *, owns: bool, mine: Callable[[OffloadKey], bool]) -> None:
        self.owns = owns
        self.root = root / SHARED
        self.root.mkdir(exist_ok=True)
        # Whether this instance writes or holds a key's file itself.
        self.mine = mine
        # The names evicted but yet to be removed, each gone to this tier already.
        self.evicting: set[str] = set()
        self.doomed: queue.SimpleQueue[tuple[str, Identity | None, str | None]] = (
            queue.SimpleQueue()
        )
        self.lease: int | None = None
        self.watch: Published | None = None
        if owns:
            clear(self.root)
            self.lease = detach('find "$0" -mindepth 1 -delete', self.root)
            (self.root / ADOPTED).mkdir()
            self.watch = Published(self.root, self.link)
        for _ in range(DELETERS if owns else 1):
            threading.Thread(target=self.delete, name="kv-deleter", daemon=True).start()

    def name(self, key: OffloadKey) -> str:
        """The path of `key`'s file."""
        return f"{self.root}{os.sep}{bytes(key).hex()}"

    def holds(self, key: OffloadKey) -> bool:
        path = self.name(key)
        return path not in self.evicting and os.path.exists(path)

    def link(self, name: str) -> None:
        """Links the file another instance published as `name`, on the watch's thread: the engine
        loop may idle."""
        key = keyed(name)
        if key is not None and not self.mine(key) and self.name(key) not in self.evicting:
            with contextlib.suppress(OSError):
                os.link(self.name(key), self.adopted(key))

    def adopted(self, key: OffloadKey) -> str:
        return f"{self.root}{os.sep}{ADOPTED}{os.sep}{bytes(key).hex()}"

    def adopt(self, key: OffloadKey) -> tuple[str, Identity] | None:
        """The owner's link to another instance's file of `key` and the file's identity, `None` for
        one that is gone or going."""
        if self.name(key) in self.evicting:
            return None
        path = self.adopted(key)
        # The watch's thread may have linked it first, its name gone since.
        with contextlib.suppress(FileExistsError, FileNotFoundError):
            os.link(self.name(key), path)
        found = still(path, None)
        return None if found is None else (path, (found.st_ino, found.st_mtime_ns))

    def landed(self) -> list[OffloadKey]:
        """The keys of the files other instances published for the owner to adopt, once each."""
        names = self.watch.fresh() if self.owns and self.watch is not None else []
        return [key for name in names if (key := keyed(name)) is not None and not self.mine(key)]

    def alone(self, key: OffloadKey, made: Identity | None) -> bool:
        """Whether no other link holds this instance's file `made` of `key`."""
        found = still(self.name(key), made)
        return found is not None and found.st_nlink == 1

    def discard(self, key: OffloadKey, made: Identity | None, path: str | None) -> None:
        """Has a deleter thread remove the file of `key`, and the owner's link `path` to it."""
        name = self.name(key)
        self.evicting.add(name)
        self.doomed.put((name, made, None if path == name else path))

    def delete(self) -> None:
        while True:
            name, made, path = self.doomed.get()
            self.remove(name, made, path)
            self.evicting.discard(name)

    def remove(self, name: str, made: Identity | None, path: str | None) -> None:
        """Removes `name` while it names the file `made` that this instance may remove, then the
        owner's link `path` to it."""
        found = still(name, made)
        if found is not None and (self.owns or found.st_nlink == 1):
            Path(name).unlink(missing_ok=True)
        if path is not None:
            Path(path).unlink(missing_ok=True)

    def close(self) -> None:
        if self.watch is not None:
            self.watch.close()
        if self.lease is not None:
            os.close(self.lease)
            self.lease = None


def keyed(name: str) -> OffloadKey | None:
    """The key whose file is named `name`, `None` for a temporary or other file."""
    try:
        return OffloadKey(bytes.fromhex(name))
    except ValueError:
        return None


def still(path: str, made: Identity | None) -> os.stat_result | None:
    """The file at `path` while it is the file `made`, `None` once it went or another file took its
    name."""
    try:
        found = os.stat(path)
    except FileNotFoundError:
        return None
    return found if made is None or (found.st_ino, found.st_mtime_ns) == made else None


def size(root: Path) -> int:
    """The bytes of the files under `root`, a file of several links once."""
    held: dict[int, int] = {}
    for directory, _, names in os.walk(root):
        for name in names:
            if (found := still(os.path.join(directory, name), None)) is not None:
                held[found.st_ino] = found.st_size
    return sum(held.values())


def clear(root: Path) -> None:
    """Removes every file and directory under `root`."""
    for entry in os.scandir(root):
        if entry.is_dir(follow_symlinks=False):
            shutil.rmtree(entry.path, ignore_errors=True)
        else:
            Path(entry.path).unlink(missing_ok=True)


def detach(script: str, directory: Path) -> int:
    """A pipe end whose close, by the holder or its death, runs the shell `script` over `directory`
    (`$0`) in a detached process: vLLM may kill the engine as it shuts down."""
    reader, lease = os.pipe()
    try:
        _ = subprocess.run(
            ["setsid", "--fork", "sh", "-c", f"cat; exec {script}", directory],
            stdin=reader,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=True,
        )
    finally:
        os.close(reader)
    return lease


# Threads that move the files, loads and stores apart.
LOAD_THREADS: Final = 8
STORE_THREADS: Final = 8
# Seconds from a store's end to the start of its file's writeback, and to the drop of its cached
# pages.
WRITEBACK: Final = 2.0
DROP: Final = 4.0
# The C library's sync_file_range, which the standard library lacks, and its flag that starts a
# writeback without waiting for it.
LIBC: Final = ctypes.CDLL(None, use_errno=True)
START: Final = 2


def settle(path: str, act: Callable[[int], object]) -> None:
    """Applies `act` to a descriptor of the file at `path`, unless the file is gone."""
    try:
        fd = os.open(path, os.O_RDONLY)
    except FileNotFoundError:
        return
    try:
        _ = act(fd)
    finally:
        os.close(fd)


@final
class Part:
    """One file copy of a host slot, `store` into a new file at `path` or back, and its outcome
    once a file thread moved it."""

    def __init__(
        self,
        slot: engine.Tensor[engine.host.Dram],
        path: str,
        *,
        store: bool,
        name: str | None = None,
    ) -> None:
        self.slot = slot
        self.path = path
        self.store = store
        # The name a store publishes its file under once written, when it is not `path` itself.
        self.name = None if name == path else name
        # The published file's inode and modification time, which no later file of `name` shares.
        self.identity: tuple[int, int] | None = None
        # Whether another file held `name` first, so this store published nothing.
        self.taken = False
        self.ended = threading.Event()
        self.failure: OSError | None = None

    @property
    def kept(self) -> str | None:
        """The file a finished store left its bytes in."""
        if not self.store or self.failure is not None or self.taken:
            return None
        return self.name or self.path

    def move(self) -> None:
        """Writes the slot to its file and publishes it, or reads the file into the slot."""
        try:
            if not self.store:
                self.slot.read_from_file(self.path, 0, self.slot.nbytes)
                return
            self.slot.write_to_file(self.path)
            if self.name is not None:
                made = os.stat(self.path)
                try:
                    # The first file to take a name keeps it.
                    os.link(self.path, self.name)
                    self.identity = (made.st_ino, made.st_mtime_ns)
                except FileExistsError:
                    self.taken = True
                os.unlink(self.path)
        except OSError as error:
            self.failure = error
        except Exception as error:
            self.failure = OSError(str(error))
        finally:
            self.ended.set()

    def fail(self, reason: str) -> None:
        """Ends this part unmoved."""
        self.failure = OSError(reason)
        self.ended.set()


@final
class Landing:
    """The device-to-host copy a slot's file stores wait for: they start once it ends, or fail
    with it."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.parts: list[Part] = []
        self.failure: str | None = None

    def hold(self, part: Part) -> None:
        with self.lock:
            if self.failure is None:
                self.parts.append(part)
                return
        part.fail(self.failure)

    def take(self) -> list[Part]:
        """The held stores, now free to move."""
        with self.lock:
            parts, self.parts = self.parts, []
        return parts

    def fail(self, reason: str) -> None:
        with self.lock:
            self.failure = reason
            parts, self.parts = self.parts, []
        for part in parts:
            part.fail(reason)


@final
class Parts:
    """File copies that end together."""

    def __init__(self, parts: list[Part]) -> None:
        self.parts = parts
        # The parts before this one ended: each check resumes there.
        self.ended = 0

    def done(self, *, wait: bool = False) -> bool:
        """Whether every part ended, waiting for them with `wait`, failed or not."""
        for part in self.parts[self.ended :]:
            if wait:
                _ = part.ended.wait()
            elif not part.ended.is_set():
                return False
            self.ended += 1
        return True


@final
class Files:
    """The file threads, started as parts arrive. A dropper thread starts each stored file's
    writeback `WRITEBACK` seconds after its store and drops its cached pages `DROP` seconds after
    it, waiting for no device."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.loads: queue.SimpleQueue[Part] = queue.SimpleQueue()
        self.stores: queue.SimpleQueue[Part] = queue.SimpleQueue()
        # Each kind's threads, stores' by `True`, started as parts of that kind arrive.
        self.threads = {False: 0, True: 0}
        # Each finished store's file and when its store ended, for the dropper thread.
        self.written: queue.SimpleQueue[tuple[float, str]] = queue.SimpleQueue()

    def submit(self, parts: list[Part]) -> None:
        for part in parts:
            (self.stores if part.store else self.loads).put(part)
        with self.lock:
            for store, limit in ((False, LOAD_THREADS), (True, STORE_THREADS)):
                arrived = sum(part.store == store for part in parts)
                wanted = min(limit, self.threads[store] + arrived)
                if store and self.threads[store] == 0 < wanted:
                    threading.Thread(target=self.drop, name="kv-drop", daemon=True).start()
                while self.threads[store] < wanted:
                    work = self.store if store else self.load
                    threading.Thread(target=work, name="kv-file", daemon=True).start()
                    self.threads[store] += 1

    def store(self) -> None:
        while True:
            part = self.stores.get()
            part.move()
            if part.kept is not None:
                self.written.put((time.monotonic(), part.kept))

    def load(self) -> None:
        while True:
            self.loads.get().move()

    def drop(self) -> None:
        # Stored files whose writeback started, in store order, with when their store ended.
        started: collections.deque[tuple[float, str]] = collections.deque()
        while True:
            due = started[0][0] + DROP if started else None
            try:
                ended, path = self.written.get(
                    timeout=None if due is None else max(0.0, due - time.monotonic())
                )
            except queue.Empty:
                settle(started.popleft()[1], evict)
                continue
            # The drops due before this file's writeback starts.
            while started and started[0][0] + DROP <= ended + WRITEBACK:
                time.sleep(max(0.0, started[0][0] + DROP - time.monotonic()))
                settle(started.popleft()[1], evict)
            time.sleep(max(0.0, ended + WRITEBACK - time.monotonic()))
            settle(path, writeback)
            started.append((ended, path))


def writeback(fd: int) -> None:
    """Starts writing back the dirty pages of the file at `fd`."""
    _ = LIBC.sync_file_range(fd, ctypes.c_longlong(0), ctypes.c_longlong(0), START)


def evict(fd: int) -> None:
    """Drops the written-back pages of the file at `fd` from the page cache."""
    os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)


IN_MOVED_TO: Final = 0x80
IN_CREATE: Final = 0x100
IN_CLOEXEC: Final = 0o2000000
# The names a watch keeps, the newest last.
NAMES: Final = 1 << 18
EVENT: Final = struct.Struct("iIII")


@final
class Published:
    """The names created in `directory` since the watch began, the last `NAMES` of them. Its thread
    passes each to `notify`. Without an inotify instance (the host's per-user limit), only `seen`
    answers, from the directory itself."""

    def __init__(self, directory: Path, notify: Callable[[str], None] | None = None) -> None:
        self.directory = directory
        self.notify = notify
        self.names: OrderedDict[str, None] = OrderedDict()
        # The names since the last `fresh`, for a watch that notifies.
        self.pending: list[str] = []
        self.lock = threading.Lock()
        self.thread: threading.Thread | None = None
        libc = ctypes.CDLL(None, use_errno=True)
        self.fd: int = libc.inotify_init1(IN_CLOEXEC)
        mask = IN_CREATE | IN_MOVED_TO
        if self.fd < 0 or libc.inotify_add_watch(self.fd, os.fsencode(directory), mask) < 0:
            logger.warning(
                "no inotify watch of %s (%s): hand-offs look for their records in the directory",
                directory,
                os.strerror(ctypes.get_errno()),
            )
            if self.fd >= 0:
                os.close(self.fd)
            return
        self.woken, self.wake = os.pipe2(os.O_CLOEXEC)
        self.thread = threading.Thread(target=self.read, name="kv-published", daemon=True)
        self.thread.start()

    def read(self) -> None:
        poller = select.poll()
        poller.register(self.fd, select.POLLIN)
        poller.register(self.woken, select.POLLIN)
        while all(fd != self.woken for fd, _ in poller.poll()):
            data, at, names = os.read(self.fd, 1 << 16), 0, []
            while at < len(data):
                *_, size = EVENT.unpack_from(data, at)
                at += EVENT.size + size
                name = data[at - size : at].rstrip(b"\0").decode()
                if name and not name.endswith(".tmp"):
                    names.append(name)
            with self.lock:
                self.names.update(dict.fromkeys(names))
                self.pending += names if self.notify is not None else ()
                while len(self.names) > NAMES:
                    _ = self.names.popitem(last=False)
            if self.notify is not None:
                for name in names:
                    self.notify(name)

    def seen(self, names: Iterable[str]) -> bool:
        """Whether any of `names` was created in the directory."""
        if self.thread is None:
            return any(os.path.exists(self.directory / name) for name in names)
        with self.lock:
            return any(name in self.names for name in names)

    def fresh(self) -> list[str]:
        """The new names in the directory since the last call."""
        with self.lock:
            names, self.pending = self.pending, []
        return names

    def close(self) -> None:
        """Ends the watch and releases its inotify instance."""
        if self.thread is None:
            return
        _ = os.write(self.wake, b"\0")
        self.thread.join()
        self.thread = None
        for fd in (self.fd, self.woken, self.wake):
            os.close(fd)
