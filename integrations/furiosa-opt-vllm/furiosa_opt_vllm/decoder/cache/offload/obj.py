"""vLLM object tier over registered native host tensor pages."""

from __future__ import annotations

import ctypes
import logging
import struct
import threading
import uuid
from collections.abc import Iterable, Sequence
from contextlib import ExitStack
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np
from typing_extensions import override
from vllm.distributed.nixl_utils import NixlWrapper as nixl_agent
from vllm.distributed.nixl_utils import nixl_agent_config
from vllm.v1.kv_offload.base import (
    Locality,
    Medium,
    OffloadingEvent,
    OffloadKey,
    ReqContext,
    ScheduleEndContext,
)
from vllm.v1.kv_offload.file_mapper import FileMapper
from vllm.v1.kv_offload.tiering.async_lookup import AsyncLookupManager
from vllm.v1.kv_offload.tiering.backpressure import BackpressureDetector
from vllm.v1.kv_offload.tiering.base import JobId, JobResult, SecondaryTierManager
from vllm.v1.kv_offload.tiering.obj.config import ObjStoreConfig
from vllm.v1.kv_offload.tiering.obj.manager import (
    NIXL_DEV_ID,
    ObjectStoreSecondaryTierManager,
)

from furiosa_opt_vllm.decoder.cache.offload import pool as host_pool

if TYPE_CHECKING:
    from vllm.v1.kv_offload.base import OffloadingSpec

logger = logging.getLogger(__name__)

_MANIFEST_MAGIC = b"FURKVOB1"
_MANIFEST_VERSION = 1
_MANIFEST = struct.Struct("<8sII16s")
_PROBE_ADDR = 0
_PROBE_LEN = 1
_PROBE_DEV_ID = 0
_NIXL_DONE = "DONE"
_NIXL_PROC = "PROC"
_NIXL_WRITE = "WRITE"
_NIXL_READ = "READ"

# NIXL cleanup errors are rare, but dropping registered backing memory after
# one would let NIXL retain a dangling pointer. Keep failed resources alive for
# the process lifetime; the native vLLM manager follows the same fail-safe
# lifetime by not closing its agent explicitly.
_QUARANTINE_LOCK = threading.Lock()
_QUARANTINED_NIXL_RESOURCES: list[tuple[object, ...]] = []


def _quarantine_nixl_resources(reason: str, *resources: object | None) -> None:
    retained = tuple(resource for resource in resources if resource is not None)
    with _QUARANTINE_LOCK:
        _QUARANTINED_NIXL_RESOURCES.append(retained)
    logger.error("retaining NIXL resources after cleanup failure: %s", reason)


@dataclass
class _Phase:
    stage: str
    xfer_handle: object | None
    object_desc: object | None
    object_handle: object | None
    local_handle: object


@dataclass
class _Job:
    job_id: JobId
    operation: str
    chunk_ids: list[int]
    leases: ExitStack
    manifest_keys: list[str]
    generations: list[bytes] = field(default_factory=list)
    metadata: bytearray | None = None
    metadata_registration: object | None = None
    metadata_handle: object | None = None
    phase: _Phase | None = None
    transfer_time: float = 0.0
    cleanup_failure: BaseException | None = None


class _ManifestLookup(AsyncLookupManager):
    def __init__(self, tier: FuriosaObjectStoreTierManager) -> None:
        super().__init__(tier_type=tier.tier_type)
        self._tier = tier

    def batch_lookup(self, keys: list[OffloadKey], req_context: ReqContext) -> Iterable[bool]:
        del req_context
        descriptors = [
            (_PROBE_ADDR, _PROBE_LEN, _PROBE_DEV_ID, self._tier._manifest_key(key)) for key in keys
        ]
        results = self._tier._agent.query_memory(descriptors, "OBJ", "OBJ")
        return (result is not None for result in results)


class FuriosaObjectStoreTierManager(ObjectStoreSecondaryTierManager):
    """Keep vLLM object keys and NIXL policy while storing page fragments.

    Each immutable generation is written under fragment object keys. A
    manifest becomes visible only after every fragment transfer completes.
    Readers probe the manifest, fetch it, then read the named generation.
    """

    medium: ClassVar[Medium] = Medium.STORAGE

    def __init__(
        self,
        offloading_spec: OffloadingSpec,
        primary_kv_view: memoryview,
        tier_type: str,
        store_config: dict[str, Any],
        prefix: str = "",
        io_threads: int = 4,
        enable_kv_events: bool = False,
        locality: str | None = None,
        backpressure_detector: BackpressureDetector | None = None,
    ) -> None:
        SecondaryTierManager.__init__(
            self, offloading_spec, primary_kv_view, tier_type, backpressure_detector
        )
        if type(io_threads) is not int or io_threads <= 0:
            raise ValueError("io_threads must be a positive integer")
        self.locality = Locality(locality) if locality is not None else None
        self.events: list[OffloadingEvent] | None = None
        if enable_kv_events:
            if offloading_spec.kv_events_config.enable_kv_cache_events:
                self.events = []
            else:
                logger.warning(
                    "enable_kv_events is set on secondary tier '%s' but KV "
                    "cache events are disabled globally; the tier will not "
                    "emit events.",
                    tier_type,
                )

        self._store_job_keys: dict[JobId, list[OffloadKey]] = {}
        self._load_job_keys: dict[JobId, list[OffloadKey]] = {}
        self._transfers: dict[JobId, _Job] = {}
        self._pending_results: list[JobResult] = []
        self._cleanup_errors: list[BaseException] = []
        self._next_obj_dev_id = 1
        self._blocks_per_chunk = int(offloading_spec.blocks_per_chunk)
        self._num_chunks = int(offloading_spec.num_chunks)
        self._block_size_bytes = int(primary_kv_view.strides[0])
        self._engine_id = offloading_spec.config.engine_id
        registration = host_pool.get(self._engine_id)
        self._host = registration.cache
        self._layout_fingerprint = registration.layout_fingerprint
        self._page_bytes = int(self._host.buffer_bytes)
        if self._blocks_per_chunk <= 0 or self._num_chunks <= 0:
            raise ValueError("object tier requires at least one offload chunk")
        if len(self._host) < self._blocks_per_chunk * self._num_chunks:
            raise ValueError("vLLM object chunks exceed the engine host buffer pool")
        if self._page_bytes * self._blocks_per_chunk > self._block_size_bytes:
            raise ValueError("engine host pages exceed vLLM's object chunk size")

        root_dir = f"{prefix}/" if prefix else ""
        self._file_mapper = FileMapper.from_offloading_spec(
            root_dir, offloading_spec, parallel_agnostic=True
        )
        if nixl_agent is None or nixl_agent_config is None:
            raise RuntimeError("vLLM object storage requires its optional NIXL support")
        config = ObjStoreConfig(**store_config)
        self._agent = nixl_agent("ObjAgent", nixl_agent_config(backends=[]))
        self._agent.create_backend(
            "OBJ", {**config.to_nixl_params(), "num_threads": str(io_threads)}
        )
        regions = self._host.regions()
        if len(regions) != len(self._host) or any(size != self._page_bytes for _, size in regions):
            raise ValueError("engine host buffer regions do not match the page layout")
        self._host_registration = None
        self._dram_prepped_handle = None
        try:
            self._host_registration = self._agent.register_memory(
                [(addr, size, NIXL_DEV_ID, "") for addr, size in regions], "DRAM"
            )
            if self._host_registration is None:
                raise RuntimeError("NIXL failed to register engine host pages")
            self._dram_prepped_handle = self._agent.prep_xfer_dlist(
                "NIXL_INIT_AGENT",
                [(addr, size, NIXL_DEV_ID) for addr, size in regions],
                "DRAM",
            )
            if not self._dram_prepped_handle:
                raise RuntimeError("NIXL failed to prepare engine host pages")
            self._probe_connectivity()
            self._lookup_manager = _ManifestLookup(self)
        except BaseException as setup_error:
            if self._dram_prepped_handle is not None:
                try:
                    self._agent.release_dlist_handle(self._dram_prepped_handle)
                    self._dram_prepped_handle = None
                except BaseException as error:
                    setup_error.add_note(f"initial DRAM dlist cleanup also failed: {error!r}")
                    _quarantine_nixl_resources(
                        f"initial DRAM dlist release failed: {error}",
                        self._agent,
                        self._dram_prepped_handle,
                        self._host_registration,
                        self._host,
                    )
                    self._host_registration = None
            if self._host_registration is not None:
                try:
                    self._agent.deregister_memory(self._host_registration)
                    self._host_registration = None
                except BaseException as error:
                    setup_error.add_note(
                        f"initial host registration cleanup also failed: {error!r}"
                    )
                    _quarantine_nixl_resources(
                        f"initial host registration release failed: {error}",
                        self._agent,
                        self._host_registration,
                        self._host,
                    )
                    self._host_registration = None
            raise

    def _manifest_key(self, key: OffloadKey) -> str:
        return self._manifest_key_for_base(self._file_mapper.get_file_name(key))

    def _manifest_key_for_base(self, base: str) -> str:
        return (
            f"{base}.furiosa-v1-b{self._blocks_per_chunk}-p{self._page_bytes}"
            f"-l{self._layout_fingerprint}.manifest"
        )

    def _fragment_key(self, base: str, generation: bytes, page: int) -> str:
        return self._fragment_key_for_manifest(self._manifest_key_for_base(base), generation, page)

    @staticmethod
    def _fragment_key_for_manifest(manifest: str, generation: bytes, page: int) -> str:
        return f"{manifest}.{generation.hex()}.page-{page:06d}"

    @override
    def on_schedule_end(self, context: ScheduleEndContext) -> None:
        super().on_schedule_end(context)
        # Native tiering calls this after flushing promotions and cascades. The uni executor
        # next runs device copies on this same thread: all exports must end before that DMA.
        self.drain_jobs()

    @override
    def _submit_transfer(
        self,
        job_id: JobId,
        block_ids: np.ndarray,
        obj_keys: Iterable[str],
        operation: str,
    ) -> None:
        bases = list(obj_keys)
        chunks = [int(chunk) for chunk in block_ids]
        if len(bases) != len(chunks):
            raise ValueError("vLLM object job keys and chunks differ in count")
        if any(not 0 <= chunk < self._num_chunks for chunk in chunks):
            raise ValueError("vLLM object chunk is outside the engine host pool")
        if len(set(chunks)) != len(chunks):
            raise ValueError("vLLM object job contains duplicate host chunks")
        if operation not in (_NIXL_WRITE, _NIXL_READ):
            raise ValueError(f"unsupported vLLM object operation {operation!r}")
        if not bases:
            self._pending_results.append(JobResult(job_id=job_id, success=True))
            return

        leases = ExitStack()
        job: _Job | None = None
        try:
            manifests = [self._manifest_key_for_base(base) for base in bases]
            local_indices: list[int] = []
            generations: list[bytes] = []
            objects: list[str] = []
            page_indices = [
                self._chunk_page(chunk, page)
                for chunk in chunks
                for page in range(self._blocks_per_chunk)
            ]
            for index in sorted(page_indices):
                leases.enter_context(self._host.buffer(index).access())
            if operation == _NIXL_WRITE:
                generations = [uuid.uuid4().bytes for _ in bases]
                for chunk, generation, base in zip(chunks, generations, bases, strict=True):
                    for page in range(self._blocks_per_chunk):
                        index = self._chunk_page(chunk, page)
                        local_indices.append(index)
                        objects.append(self._fragment_key(base, generation, page))
            job = _Job(job_id, operation, chunks, leases, manifests, generations=generations)
            self._transfers[job_id] = job
            if operation == _NIXL_WRITE:
                self._start_phase(
                    job,
                    objects,
                    local_indices,
                    self._page_bytes,
                    self._dram_prepped_handle,
                    stage="store_fragments",
                )
            else:
                metadata = bytearray(_MANIFEST.size * len(bases))
                self._initialize_metadata(job, metadata)
                self._start_phase(
                    job,
                    manifests,
                    list(range(len(bases))),
                    _MANIFEST.size,
                    self._meta_handle(job),
                    stage="load_manifest",
                )
        except BaseException as error:
            if job is None:
                try:
                    leases.close()
                except BaseException as cleanup_error:
                    error.add_note(f"page lease cleanup also failed: {cleanup_error!r}")
                raise
            logger.exception("object tier setup failed for job %d", job_id)
            if self._transfers.get(job_id) is job:
                if job.phase is None:
                    self._fail_phase(job, None)
                else:
                    # Starting a transfer may have succeeded before raising. Its terminal state
                    # must still be observed before its page exports can end.
                    logger.error(
                        "retaining object tier job %d after setup error: %s", job_id, error
                    )
            if not isinstance(error, Exception):
                raise

    def _chunk_page(self, chunk: int, page: int) -> int:
        return chunk * self._blocks_per_chunk + page

    def _initialize_metadata(self, job: _Job, metadata: bytearray) -> None:
        job.metadata = metadata
        job.metadata_registration = None
        job.metadata_handle = None

    def _meta_handle(self, job: _Job) -> object:
        metadata = job.metadata
        assert metadata is not None
        address = ctypes.addressof(ctypes.c_char.from_buffer(metadata))
        try:
            job.metadata_registration = self._agent.register_memory(
                [(address, len(metadata), NIXL_DEV_ID, "")], "DRAM"
            )
        except BaseException as error:
            self._quarantine_job_metadata(job, f"manifest registration raised: {error}")
            raise
        if job.metadata_registration is None:
            raise RuntimeError("NIXL failed to register object tier manifest memory")
        descriptors = [
            (address + index * _MANIFEST.size, _MANIFEST.size, NIXL_DEV_ID)
            for index in range(len(job.manifest_keys))
        ]
        try:
            job.metadata_handle = self._agent.prep_xfer_dlist(
                "NIXL_INIT_AGENT", descriptors, "DRAM"
            )
        except BaseException as error:
            self._quarantine_job_metadata(job, f"manifest dlist setup raised: {error}")
            raise
        if not job.metadata_handle:
            raise RuntimeError("NIXL failed to prepare object tier manifest memory")
        return job.metadata_handle

    def _start_phase(
        self,
        job: _Job,
        object_keys: Sequence[str],
        local_indices: Sequence[int],
        object_bytes: int,
        local_handle: object,
        *,
        stage: str,
    ) -> None:
        if not object_keys:
            self._complete(job, True)
            return
        object_descriptors = [
            (0, object_bytes, dev_id, key)
            for dev_id, key in enumerate(object_keys, self._next_obj_dev_id)
        ]
        self._next_obj_dev_id += len(object_descriptors)
        phase = _Phase(stage, None, None, None, local_handle)
        try:
            object_desc = self._agent.register_memory(object_descriptors, "OBJ")
            phase.object_desc = object_desc
            if object_desc is None:
                self._fail_phase(job, phase)
                return
            object_handle = self._agent.prep_xfer_dlist("ObjAgent", object_desc.trim())
            phase.object_handle = object_handle
            if not object_handle:
                self._fail_phase(job, phase)
                return
            xfer_handle = self._agent.make_prepped_xfer(
                job.operation,
                local_handle,
                np.asarray(local_indices, dtype=np.int32),
                object_handle,
                np.arange(len(object_keys), dtype=np.int32),
            )
            phase.xfer_handle = xfer_handle
            if not xfer_handle:
                self._fail_phase(job, phase)
                return
        except BaseException as error:
            logger.warning("object tier phase setup failed for job %d: %s", job.job_id, error)
            self._quarantine_job_metadata(
                job,
                f"phase setup raised for job {job.job_id}: {error}",
                phase,
                object_descriptors,
            )
            job.phase = None
            self._complete(job, False)
            if not isinstance(error, Exception):
                raise
            return

        # Once transfer() is entered, an exception does not prove that NIXL
        # left the pages untouched. Track the handle first and poll it before
        # releasing any host-page lease.
        job.phase = phase
        try:
            state = self._agent.transfer(xfer_handle)
        except BaseException as error:
            logger.warning("NIXL transfer start raised for job %d: %s", job.job_id, error)
            if not isinstance(error, Exception):
                raise
            return
        if state == "ERR":
            self._fail_phase(job, phase)
            return
        return

    def _release_phase(self, job: _Job, *, release_xfer: bool) -> None:
        phase = job.phase
        if phase is None:
            return
        if release_xfer:
            try:
                self._agent.release_xfer_handle(phase.xfer_handle)
            except BaseException as error:
                logger.warning("release_xfer_handle failed for job %d: %s", job.job_id, error)
                # Callers have established a terminal state, or have not started the transfer.
                # Retain handles and backing memory, but release the export and report failure.
                self._quarantine_job_metadata(
                    job,
                    f"terminal transfer cleanup failed for job {job.job_id}",
                    phase,
                    self._dram_prepped_handle,
                    self._host_registration,
                )
                job.cleanup_failure = error
                self._cleanup_errors.append(error)
                job.phase = None
                return
        cleanup_errors = False
        if phase.object_handle:
            try:
                self._agent.release_dlist_handle(phase.object_handle)
            except BaseException as error:
                logger.warning("release_dlist_handle failed for job %d: %s", job.job_id, error)
                self._cleanup_errors.append(error)
                cleanup_errors = True
        if phase.object_desc is not None:
            if not cleanup_errors:
                try:
                    self._agent.deregister_memory(phase.object_desc)
                except BaseException as error:
                    logger.warning("deregister_memory failed for job %d: %s", job.job_id, error)
                    self._cleanup_errors.append(error)
                    cleanup_errors = True
        job.phase = None
        if cleanup_errors:
            _quarantine_nixl_resources(
                f"object phase cleanup failed for job {job.job_id}",
                self._agent,
                phase,
                job.metadata,
                self._host,
            )
        return

    def _fail_phase(self, job: _Job, phase: _Phase | None) -> None:
        if phase is not None:
            job.phase = phase
            self._release_phase(job, release_xfer=phase.xfer_handle is not None)
        if job.metadata_handle is not None or job.metadata_registration is not None:
            self._release_meta(job)
        self._complete(job, False)

    def _release_meta(self, job: _Job) -> None:
        handle = job.metadata_handle
        if handle:
            try:
                self._agent.release_dlist_handle(handle)
            except BaseException as error:
                logger.warning("release manifest dlist failed for job %d: %s", job.job_id, error)
                _quarantine_nixl_resources(
                    f"manifest dlist release failed for job {job.job_id}",
                    self._agent,
                    handle,
                    job.metadata_registration,
                    job.metadata,
                    self._host,
                )
                self._cleanup_errors.append(error)
                job.metadata_handle = None
                job.metadata_registration = None
                job.metadata = None
                return
            job.metadata_handle = None
        registration = job.metadata_registration
        if registration is not None:
            try:
                self._agent.deregister_memory(registration)
            except BaseException as error:
                logger.warning(
                    "deregister manifest memory failed for job %d: %s", job.job_id, error
                )
                _quarantine_nixl_resources(
                    f"manifest memory deregistration failed for job {job.job_id}",
                    self._agent,
                    registration,
                    job.metadata,
                    self._host,
                )
                self._cleanup_errors.append(error)
            job.metadata_registration = None

    def _quarantine_job_metadata(self, job: _Job, reason: str, *resources: object) -> None:
        _quarantine_nixl_resources(
            reason,
            self._agent,
            job.metadata_handle,
            job.metadata_registration,
            job.metadata,
            self._host,
            *resources,
        )
        job.metadata_handle = None
        job.metadata_registration = None
        job.metadata = None

    def _poll_active_transfers(self) -> None:
        for job in tuple(self._transfers.values()):
            phase = job.phase
            if phase is None:
                continue
            stage = phase.stage
            try:
                state = self._agent.check_xfer_state(phase.xfer_handle)
            except Exception as error:
                logger.warning("check_xfer_state failed for job %d: %s", job.job_id, error)
                continue
            if state == _NIXL_PROC:
                continue
            success = state == _NIXL_DONE
            if success:
                try:
                    telemetry = self._agent.get_xfer_telemetry(phase.xfer_handle)
                    job.transfer_time += telemetry.xferDuration / 1e6
                except Exception:
                    pass
            self._release_phase(job, release_xfer=True)
            success = success and job.cleanup_failure is None
            if job.metadata_handle is not None or job.metadata_registration is not None:
                self._release_meta(job)
            try:
                if not success:
                    self._complete(job, False)
                elif stage == "store_fragments":
                    self._start_manifest_store(job)
                elif stage == "store_manifest":
                    self._complete(job, True)
                elif stage == "load_manifest":
                    self._start_page_load(job)
                elif stage == "load_pages":
                    self._complete(job, True)
                else:
                    raise RuntimeError(f"unknown object transfer phase {stage!r}")
            except BaseException as error:
                logger.warning("object tier next phase failed for job %d: %s", job.job_id, error)
                if self._transfers.get(job.job_id) is job and job.phase is None:
                    self._fail_phase(job, None)
                if not isinstance(error, Exception):
                    raise

    def _start_manifest_store(self, job: _Job) -> None:
        metadata = bytearray()
        for generation in job.generations:
            metadata.extend(
                _MANIFEST.pack(
                    _MANIFEST_MAGIC,
                    _MANIFEST_VERSION,
                    self._page_bytes,
                    generation,
                )
            )
        self._initialize_metadata(job, metadata)
        local_handle = self._meta_handle(job)
        self._start_phase(
            job,
            job.manifest_keys,
            list(range(len(job.manifest_keys))),
            _MANIFEST.size,
            local_handle,
            stage="store_manifest",
        )

    def _start_page_load(self, job: _Job) -> None:
        assert job.metadata is not None
        try:
            generations = []
            for index in range(len(job.manifest_keys)):
                start = index * _MANIFEST.size
                magic, version, page_bytes, generation = _MANIFEST.unpack_from(job.metadata, start)
                if (
                    magic != _MANIFEST_MAGIC
                    or version != _MANIFEST_VERSION
                    or page_bytes != self._page_bytes
                ):
                    raise ValueError("object tier manifest does not match the engine page layout")
                generations.append(generation)
        except (struct.error, ValueError) as error:
            logger.warning("invalid object tier manifest for job %d: %s", job.job_id, error)
            self._complete(job, False)
            return
        job.generations = generations
        objects: list[str] = []
        local_indices: list[int] = []
        for manifest_key, chunk, generation in zip(
            job.manifest_keys, job.chunk_ids, generations, strict=True
        ):
            for page in range(self._blocks_per_chunk):
                objects.append(self._fragment_key_for_manifest(manifest_key, generation, page))
                local_indices.append(self._chunk_page(chunk, page))
        self._start_phase(
            job,
            objects,
            local_indices,
            self._page_bytes,
            self._dram_prepped_handle,
            stage="load_pages",
        )

    def _complete(self, job: _Job, success: bool) -> None:
        if job.phase is not None:
            logger.error(
                "refusing to complete object tier job %d with an active transfer", job.job_id
            )
            return
        self._release_meta(job)
        self._transfers.pop(job.job_id, None)
        try:
            job.leases.close()
        except BaseException as error:
            self._cleanup_errors.append(error)
            success = False
        self._pending_results.append(
            JobResult(
                job_id=job.job_id,
                success=success and job.cleanup_failure is None,
                transfer_time=job.transfer_time or None,
            )
        )

    @override
    def shutdown(self) -> None:
        self.drain_jobs()
        self._lookup_manager.shutdown()
        if self._cleanup_errors:
            _quarantine_nixl_resources(
                "shared host resources retained after object tier cleanup failure",
                self._agent,
                self._dram_prepped_handle,
                self._host_registration,
                self._host,
            )
            # Failed transfer cleanup retained these shared resources too. Do not destroy
            # descriptors or registrations that an unreleased NIXL handle still references.
            self._dram_prepped_handle = None
            self._host_registration = None
            self._raise_cleanup_errors()
        if self._dram_prepped_handle is not None:
            try:
                self._agent.release_dlist_handle(self._dram_prepped_handle)
                self._dram_prepped_handle = None
            except BaseException as error:
                logger.warning("failed to release object tier host dlist: %s", error)
                _quarantine_nixl_resources(
                    "object tier host dlist release failed",
                    self._agent,
                    self._dram_prepped_handle,
                    self._host_registration,
                    self._host,
                )
                self._dram_prepped_handle = None
                self._host_registration = None
                self._cleanup_errors.append(error)
                self._raise_cleanup_errors()
                return
        if self._host_registration is not None:
            try:
                self._agent.deregister_memory(self._host_registration)
                self._host_registration = None
            except BaseException as error:
                logger.warning("failed to release object tier host registration: %s", error)
                _quarantine_nixl_resources(
                    "object tier host registration release failed",
                    self._agent,
                    self._host_registration,
                    self._host,
                )
                self._host_registration = None
                self._cleanup_errors.append(error)
        self._raise_cleanup_errors()

    def _raise_cleanup_errors(self) -> None:
        errors, self._cleanup_errors = self._cleanup_errors, []
        if errors:
            raise BaseExceptionGroup("object tier terminal cleanup failed", errors)
