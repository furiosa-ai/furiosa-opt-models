"""vLLM's KV cache offloading to host memory on RNGD: `RNGDOffloadingConnector`, the connector the
platform makes `--kv-offloading-size` select.

- It is vLLM's offloading connector: vLLM chooses the blocks to store and load and when each job
  starts and is reported. `register` gives its worker side the engine cache, in place of the torch
  tensors vLLM's own worker copies.
- `Host` keeps each layer's host rows in one host buffer, row after row; a row holds every chip's
  part of one block, chip after chip, and a host chunk is `blocks_per_chunk` rows of every layer.
  Blocks whose rows follow each other move in one copy.
- A copy returns once submitted: the device orders it after the calls and copies that wrote its
  bytes and before the ones that write or read them later. `Jobs` keeps each copy from its
  submission until the job reports it.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import islice, pairwise
from time import monotonic
from typing import TYPE_CHECKING, cast, final

from typing_extensions import override
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.worker import (
    OffloadingConnectorWorker,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading_connector import OffloadingConnector
from vllm.v1.kv_offload.base import (
    GPULoadStoreSpec,
    LoadStoreSpec,
    OffloadingWorker,
    TransferResult,
)
from vllm.v1.kv_offload.cpu.common import CPULoadStoreSpec
from vllm.v1.kv_offload.cpu.spec import CPUOffloadingSpec

import furiosa_opt_models as engine

if TYPE_CHECKING:
    from collections.abc import Iterable

    import torch
    from vllm.config import VllmConfig
    from vllm.distributed.kv_transfer.kv_connector.v1.offloading.common import (
        OffloadingConnectorMetadata,
    )
    from vllm.v1.kv_cache_interface import KVCacheConfig


@final
class _Worker(OffloadingConnectorWorker):
    """Worker side of `RNGDOffloadingConnector` passing `GPULoadStoreSpec` straight to `Host`."""

    def __init__(
        self,
        spec: CPUOffloadingSpec,
        vllm_config: VllmConfig,
        kv_cache_config: KVCacheConfig,
        host: Host,
    ) -> None:
        super().__init__(spec, vllm_config, kv_cache_config)
        self.host = host
        self.worker = cast("OffloadingWorker", cast("object", host))

    @override
    def handle_preemptions(self, kv_connector_metadata: OffloadingConnectorMetadata) -> None:
        if kv_connector_metadata.jobs_to_flush:
            for job_id in kv_connector_metadata.jobs_to_flush:
                entry = kv_connector_metadata.store_jobs.pop(job_id, None)
                if entry is not None:
                    assert isinstance(entry.src_spec, GPULoadStoreSpec)
                    self._unsubmitted_store_jobs.append((job_id, entry.src_spec, entry.dst_spec))
        for job_id, src_spec, dst_spec in self._unsubmitted_store_jobs:
            assert self.host.submit_store(job_id, src_spec, dst_spec)
        self._unsubmitted_store_jobs.clear()
        if kv_connector_metadata.jobs_to_flush:
            self.host.wait(kv_connector_metadata.jobs_to_flush)

    @override
    def start_kv_transfers(self, metadata: OffloadingConnectorMetadata) -> None:
        if not metadata.offloading_enabled:
            assert not metadata.store_jobs and not metadata.load_jobs
        for job_id, src_spec, dst_spec in self._unsubmitted_store_jobs:
            assert self.host.submit_store(job_id, src_spec, dst_spec)
        self._unsubmitted_store_jobs.clear()
        sync_job_ids: set[int] = set()
        for job_id, entry in metadata.load_jobs.items():
            assert isinstance(entry.dst_spec, GPULoadStoreSpec)
            self._load_jobs[job_id] = None if entry.sync else entry.req_id
            assert self.host.submit_load(job_id, entry.src_spec, entry.dst_spec)
            if entry.sync:
                sync_job_ids.add(job_id)
        if sync_job_ids:
            self.host.wait(sync_job_ids)


@final
class RNGDOffloadingConnector(OffloadingConnector):
    """vLLM's offloading connector over the engine cache that `register` gives its worker side."""

    @property
    @override
    def supports_transfer_polling(self) -> bool:
        return False

    def register(self, cache: engine.decoder.Cache, device: engine.Device) -> None:
        """Move the blocks of `cache`, which lies on `device`, from now on."""
        assert self.connector_worker is not None, "the runner registers on the worker side"
        spec = self.connector_worker.spec
        assert isinstance(spec, CPUOffloadingSpec), "the platform admits no other offloading spec"
        if spec.num_chunks == 0:
            raise ValueError("kv_offloading_size must hold at least one chunk of cache blocks")
        host = Host(cache, device, spec.num_chunks, spec.blocks_per_chunk)
        self.connector_worker = _Worker(
            spec, self.connector_worker.vllm_config, self.connector_worker.kv_cache_config, host
        )

    @override
    def register_kv_caches(self, kv_caches: dict[str, torch.Tensor]) -> None:
        # vLLM registers caches as torch tensors, which the engine's cache layers are not.
        assert not kv_caches, "the runner registers the engine cache"

    @classmethod
    @override
    def get_required_kvcache_layout(cls, vllm_config: VllmConfig) -> str | None:
        # The engine lays its cache out itself, so the connector asks vLLM for no layout.
        return None


@final
class Host:
    """The host tier of `cache`, which lies on `device`: `chunks` chunks of `blocks` rows of every
    layer, and the jobs that copy blocks between them."""

    def __init__(
        self, cache: engine.decoder.Cache, device: engine.Device, chunks: int, blocks: int
    ) -> None:
        self.device = device
        self.layers = cache.layers
        self.chips = len(device.placement.chips)
        self.blocks = blocks
        shape = [chunks * blocks, cache.spec.entry_bytes * self.chips]
        self.rows = [engine.Tensor.empty(shape, "uint8") for _ in self.layers]
        self.jobs = Jobs()

    def submit_store(
        self, job_id: int, src_spec: GPULoadStoreSpec, dst_spec: LoadStoreSpec
    ) -> bool:
        pieces = self.pieces(src_spec, dst_spec)
        transfers = (self.device.to_host([piece]) for piece in pieces)
        self.jobs.submit(job_id, transfers, sum(row.nbytes for _, row in pieces))
        return True

    def submit_load(self, job_id: int, src_spec: LoadStoreSpec, dst_spec: GPULoadStoreSpec) -> bool:
        pieces = self.pieces(dst_spec, src_spec)
        transfers = (self.device.to_device([(row, block)]) for block, row in pieces)
        self.jobs.submit(job_id, transfers, sum(row.nbytes for _, row in pieces))
        return True

    def get_finished(self) -> list[TransferResult]:
        return self.jobs.finished()

    def wait(self, job_ids: set[int]) -> None:
        self.jobs.wait(job_ids)

    def is_ready(self) -> bool:
        return True

    def shutdown(self) -> None:
        self.jobs.shutdown()

    def pieces(
        self, device: GPULoadStoreSpec, host: LoadStoreSpec
    ) -> list[tuple[engine.Tensor[engine.device.Dram], engine.Tensor[engine.host.Dram]]]:
        """Each layer's runs of the cache blocks that `device` names, beside the host rows `host`
        holds them in, in order: a group's first block takes its chunk's row of the block's index
        in the request."""
        assert isinstance(host, CPULoadStoreSpec)
        # The engine holds one cache, so vLLM's blocks lie in one group.
        (count,) = device.group_sizes
        (index,) = device.block_indices
        skip = index % self.blocks
        rows = list(
            islice(
                (
                    int(chunk) * self.blocks + offset
                    for chunk in host.block_ids
                    for offset in range(self.blocks)
                ),
                skip,
                skip + count,
            )
        )
        blocks = [int(block) for block in device.block_ids]
        assert len(rows) == len(blocks) == count
        moved = self.runs(blocks, rows, self.chips)
        return [
            (layer[block : block + length], held[row : row + length])
            for layer, held in zip(self.layers, self.rows, strict=True)
            for block, row, length in moved
        ]

    @staticmethod
    def runs(device: list[int], host: list[int], chips: int) -> list[tuple[int, int, int]]:
        """`device` blocks beside the `host` rows they move to or from, as `(block, row, length)`
        runs that each move in one copy: blocks and rows that both step by one. A copy moves each
        chip's part of its blocks in turn while a row holds every chip's part of one block, so on
        more than one chip a run is one block."""
        starts = [
            i
            for i in range(len(device))
            if i == 0 or chips > 1 or (device[i] - device[i - 1], host[i] - host[i - 1]) != (1, 1)
        ]
        return [
            (device[start], host[start], end - start)
            for start, end in pairwise([*starts, len(device)])
        ]


@final
class Jobs:
    """Submitted jobs, each reported once after its copies ended.

    A copy that fails raises from the call that finds it, once every copy that call waits for
    ended: it poisoned the memory it touched, and vLLM asserts that each job succeeded.
    """

    def __init__(self) -> None:
        self.running: dict[int, Job] = {}

    def submit(self, job_id: int, transfers: Iterable[engine.Submitted], size: int) -> None:
        """Run job `job_id`, whose copies move `size` bytes: `transfers` submits each copy as it
        is read, and the job keeps it at once. A copy that fails to submit raises once the copies
        submitted before it ended."""
        started = monotonic()
        submitted: list[engine.Submitted] = []
        try:
            for transfer in transfers:
                submitted.append(transfer)
        except Exception:
            _ = Job(tuple(submitted), size, started).settle()
            raise
        self.running[job_id] = Job(tuple(submitted), size, started)

    def finished(self) -> list[TransferResult]:
        """The jobs whose copies ended since the last call, without waiting."""
        ended = [(job_id, job) for job_id, job in self.running.items() if job.done()]
        for job_id, _ in ended:
            del self.running[job_id]
        return [
            TransferResult(job_id, True, job.size, monotonic() - job.started)
            for job_id, job in ended
        ]

    def wait(self, job_ids: set[int]) -> None:
        """Wait until the running jobs of `job_ids` ended; `finished` still reports them."""
        self.drain(job_ids & self.running.keys())

    def shutdown(self) -> None:
        """Wait until every running job ended, then forget them."""
        try:
            self.drain(set(self.running))
        finally:
            self.running.clear()

    def drain(self, job_ids: set[int]) -> None:
        """Wait for each copy of the jobs of `job_ids`, then raise the first failure among them."""
        failures = [self.running[job_id].settle() for job_id in sorted(job_ids)]
        failure = next((error for error in failures if error is not None), None)
        if failure is not None:
            raise failure


@dataclass(frozen=True, slots=True)
class Job:
    """A submitted store or load: its copies, their bytes and when they were submitted."""

    transfers: tuple[engine.Submitted, ...]
    size: int
    started: float

    def done(self) -> bool:
        """Whether every copy ended, without waiting; a failed copy it reaches raises."""
        return all(transfer.done() for transfer in self.transfers)

    def settle(self) -> RuntimeError | None:
        """Wait until every copy ended, then return the first failure among them."""
        failure: RuntimeError | None = None
        for transfer in self.transfers:
            try:
                transfer.wait()
            except RuntimeError as error:
                failure = failure or error
        return failure
