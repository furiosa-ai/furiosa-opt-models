"""vLLM's KV cache offloading to host memory on RNGD: `RNGDOffloadingConnector`, the connector the
platform makes `--kv-offloading-size` select.

- It is vLLM's offloading connector over `spec.FuriosaOffloadingSpec`, where one process drives
  every rank of a replica: the plugin's scheduler (`scheduler.Scheduler`) keys and stores less, the
  host tier (`primary.Primary`, with `eviction.LRU`) pins and evicts chunks together, and disk
  tiers (`disk.Disk`) sit under it through `tiering.Tiering`.
- Its worker side, `worker.Handler`, moves a step's stores and loads as one copy each, after the
  step's launches, over the engine cache that `register` gives it.
"""

from __future__ import annotations

from itertools import islice
from typing import TYPE_CHECKING, final

from typing_extensions import override
from vllm.distributed.kv_transfer.kv_connector.v1 import (
    KVConnectorBase_V1,
    KVConnectorRole,
)
from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorTransferResults
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.common import (
    OffloadingConnectorMetadata,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.config import (
    build_offloading_config,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.scheduler import (
    OffloadingConnectorScheduler,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.worker import (
    OffloadingConnectorWorker,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading_connector import (
    OffloadingConnector,
)
from vllm.v1.kv_offload.base import CanonicalKVCaches, GPULoadStoreSpec

import furiosa_opt_engine as engine
from furiosa_opt_vllm import spread
from furiosa_opt_vllm.additional import Section
from furiosa_opt_vllm.offload.scheduler import Reset, Scheduler, Written
from furiosa_opt_vllm.offload.spec import (
    BINDINGS,
    HOSTS,
    Binding,
    FuriosaOffloadingSpec,
    Versions,
)
from furiosa_opt_vllm.offload.worker import Handler, Spread

if TYPE_CHECKING:
    from collections.abc import Sequence

    import torch
    from vllm.config import VllmConfig
    from vllm.v1.kv_cache_interface import KVCacheConfig
    from vllm.v1.kv_offload.base import LoadStoreSpec, OffloadingSpec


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
        # Flush stores deferred from a step without a collected output, then wait for every
        # submitted store to enter the device queue before the next launch.
        assert isinstance(self.worker, Handler)
        flush = kv_connector_metadata.jobs_to_flush
        # Held transfers exist only when the previous step skipped `flush_stores()`.
        if self.worker.held[True]:
            self.worker.flush(store=True)
        if self.worker.held[False]:
            self.worker.flush(store=False)
        self.worker.stores.started()
        if flush and isinstance(kv_connector_metadata, Reset):
            for job_id in flush:
                entry = kv_connector_metadata.store_jobs.pop(job_id, None)
                if entry is None:
                    continue
                if not self._is_store_writer:
                    self._connector_worker_meta.mark_completed(job_id)
                    continue
                assert isinstance(entry.src_spec, GPULoadStoreSpec)
                self._unsubmitted_store_jobs.append((job_id, entry.src_spec, entry.dst_spec))
            for job_id, src_spec, dst_spec in self._unsubmitted_store_jobs:
                assert isinstance(src_spec, GPULoadStoreSpec)
                assert self.worker.submit_store(job_id, src_spec, dst_spec)
            self._unsubmitted_store_jobs.clear()
            self.worker.wait(flush)
            return
        if flush and (load_flush := flush & self._load_jobs.keys()):
            self.worker.wait(load_flush)
        urgent = False
        if flush:
            for job_id in flush:
                entry = kv_connector_metadata.store_jobs.pop(job_id, None)
                if entry is None:
                    continue
                if not self._is_store_writer:
                    self._connector_worker_meta.mark_completed(job_id)
                    continue
                assert isinstance(entry.src_spec, GPULoadStoreSpec)
                assert self.worker.submit_store(job_id, entry.src_spec, entry.dst_spec)
                urgent = True
        deferred: list[tuple[int, GPULoadStoreSpec, LoadStoreSpec]] = []
        for job_id, src_spec, dst_spec in self._unsubmitted_store_jobs:
            assert isinstance(src_spec, GPULoadStoreSpec)
            if flush and job_id in flush:
                assert self.worker.submit_store(job_id, src_spec, dst_spec)
                urgent = True
            else:
                deferred.append((job_id, src_spec, dst_spec))
        self._unsubmitted_store_jobs.clear()
        if urgent:
            # Runtime leases order later zeroing and launches behind fenced stores; host slots
            # stay pinned until get_finished reports completion.
            self.worker.flush(store=True)
            self.worker.stores.started()
        for job_id, src_spec, dst_spec in deferred:
            assert self.worker.submit_store(job_id, src_spec, dst_spec)

    @override
    def start_kv_transfers(self, metadata: OffloadingConnectorMetadata) -> None:
        assert isinstance(self.worker, Handler)
        if self._is_store_writer:
            for job, entry in list(metadata.store_jobs.items()):
                if isinstance(entry.src_spec, Written):
                    del metadata.store_jobs[job]
                    self._unsubmitted_store_jobs.append((job, entry.src_spec, entry.dst_spec))
        if not metadata.offloading_enabled:
            assert not metadata.store_jobs and not metadata.load_jobs
        for job_id, src_spec, dst_spec in self._unsubmitted_store_jobs:
            assert isinstance(src_spec, GPULoadStoreSpec)
            assert self.worker.submit_store(job_id, src_spec, dst_spec)
        self._unsubmitted_store_jobs.clear()
        sync_job_ids: set[int] = set()
        for job_id, entry in metadata.load_jobs.items():
            assert isinstance(entry.dst_spec, GPULoadStoreSpec)
            if entry.sync:
                sync_job_ids.add(job_id)
                self._load_jobs[job_id] = None
                assert self.worker.submit_load(job_id, entry.src_spec, entry.dst_spec)
            else:
                self._load_jobs[job_id] = entry.req_id
                assert self.worker.submit_load(job_id, entry.src_spec, entry.dst_spec)
        if sync_job_ids:
            self.worker.wait(sync_job_ids)
        # Defer both stores and loads until after the host reads the previous step's tokens,
        # so bulk H2D loads do not contend with token reads on the device lock.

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
        copies = (
            engine.decoder.Copies.EVERY
            if spread.published(vllm_config) is None
            else engine.decoder.Copies.ONE
        )
        offloading = build_offloading_config(vllm_config, kv_cache_config)
        section = Section.parse(vllm_config)
        spec = FuriosaOffloadingSpec(offloading, copies, section.trace, section.check)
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
        self,
        cache: engine.decoder.Cache,
        tables: Sequence[int | None],
        device: engine.Device,
        chips: int,
        decoder: engine.Decoder | None = None,
    ) -> None:
        """Move the blocks of `cache`, whose engine groups vLLM pages in the groups `tables` names,
        `None` for one the engine holds a sequence, and whose layers span the `chips` chips of
        `device`: vLLM registers caches as torch tensors, which the engine's cache layers are
        not. `decoder` keeps the versions of the cache's open C128 group states."""
        groups: dict[int, list[tuple[engine.HbmBuffer, int, Spread | None]] | engine.Pages] = {}
        storage = iter(cache.layers)
        spec = cache.spec
        spread = Spread(cache.blocks // chips) if spec.copies == engine.decoder.Copies.ONE else None
        if spec.pages:
            # A cache of lanes lays each table's block as its pages say.
            groups = {
                table: cache.pages(group) for group, table in enumerate(tables) if table is not None
            }
        else:
            for group, table in zip(spec.groups, tables, strict=True):
                page = spec.pools[group.pool].bytes
                layers = [(layer, page, spread) for layer in islice(storage, len(group.layers))]
                if table is not None:
                    groups.setdefault(table, []).extend(layers)
        versions = None if decoder is None else Versions(decoder, cache)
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
