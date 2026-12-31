"""The consumer side of disaggregated prefill from an RNGD: a vLLM KV connector for a GPU instance
that decodes a prompt an RNGD instance prefilled.

- A request arrives with the `kv_transfer_params` its producer returned. The scheduler side
  reports the prompt's positions but the last as loadable, which vLLM computes itself, and names
  the blocks vLLM assigned them to the worker side.
- The worker side asks the producer where the prompt's keys and values lie in its engine cache,
  reads them over RDMA from device memory into a staging buffer in GPU memory, and moves them
  from the engine's row format into vLLM's blocks. It does so on a thread of its own, so a step
  never waits for a transfer: the request waits for its load while the others decode, and a
  load that failed gives its blocks back for vLLM to prefill the prompt itself.

The producer side is `furiosa_opt_vllm.kvlink.RNGDTransferConnector` with `kv_role` of
`kv_producer`. Select this side with::

    --kv-transfer-config '{"kv_connector": "RNGDConsumerConnector",
        "kv_connector_module_path": "furiosa_opt_kvlink.consumer", "kv_role": "kv_consumer"}'

`kv_connector_extra_config` optionally takes `rdma_device` (default: the first RDMA device) and
`load_seconds` (how long one read may take, default 30). With `"kv_load_failure_policy":
"recompute"` beside the connector a prompt whose load failed is prefilled here instead of failed.
"""

from __future__ import annotations

import os
import queue
import socket
import threading
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, final

import torch
from typing_extensions import override
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorBase_V1,
    KVConnectorMetadata,
    KVConnectorRole,
    KVConnectorTransferResults,
    SupportsHMA,
)
from vllm.logger import init_logger

from furiosa_opt_kvlink import codes, cuda, verbs, wire
from furiosa_opt_kvlink.layout import Geometry, layer_index, plan, routed
from furiosa_opt_kvlink.producer import Stage

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.forward_context import ForwardContext
    from vllm.v1.attention.backend import AttentionMetadata
    from vllm.v1.core.kv_cache_manager import KVCacheBlocks
    from vllm.v1.core.sched.output import SchedulerOutput
    from vllm.v1.kv_cache_interface import KVCacheConfig
    from vllm.v1.request import Request

# vLLM writes the records of its own loggers, so a load is reported through one.
logger = init_logger("vllm.furiosa_opt_kvlink.consumer")

VERSION = 3
MTU = 4096
# The ID of vLLM's null block, which stands for every block a windowed group released.
NULL = 0


@dataclass(frozen=True)
class Fetch:
    """A prompt to read: `positions` positions from `skip` on, into `blocks`."""

    request: str
    remote: str
    host: str
    port: int
    skip: int
    positions: int
    blocks: list[list[int]]
    """The request's blocks in position order, in each of vLLM's cache groups."""


@dataclass(frozen=True)
class Release:
    """A prompt this instance takes from nowhere: its producer may free it."""

    remote: str
    host: str
    port: int


@dataclass
class ConsumerMetadata(KVConnectorMetadata):
    """The prompts whose blocks vLLM assigned since the last step."""

    fetches: list[Fetch] = field(default_factory=list)
    releases: list[Release] = field(default_factory=list)
    """The prompts this instance takes from nowhere, whose producers may free them."""


@dataclass
class Source:
    """One cache group of a producer: where it lies and what its rows hold."""

    geometry: Geometry
    layers: list[int]
    starts: list[int]
    """Where each layer starts in its region."""
    regions: list[int]
    """For each layer, the producer's key of the memory region that holds it."""
    element: str
    """`bf16`, or `e4m3` for codes under each layer's `scales`."""
    scales: list[list[float]]
    """Each layer's key and value scale, for codes."""


def source(request: Request) -> tuple[str, str, int] | None:
    """The request and side channel of the producer that holds `request`'s prompt, if its
    `kv_transfer_params` name one that still holds it."""
    parameters = request.kv_transfer_params
    if not parameters or not parameters.get("do_remote_prefill"):
        return None
    match parameters:
        case {"remote_request_id": str(remote), "remote_host": str(host), "remote_port": int(port)}:
            return remote, host, port
        case _:
            return None


def window(spec: object) -> int | None:
    """The positions a row of a cache group of `spec` reads back to, if not its whole history."""
    specs = getattr(spec, "kv_cache_specs", None)
    if specs:
        spec = next(iter(specs.values()))
    reach = getattr(spec, "sliding_window", None)
    return None if reach is None else int(reach)


@final
class Session:
    """One producer: its side channel, the queue pair this side reads through and its staging."""

    def __init__(
        self, host: str, port: int, device: str, gpu: torch.device, timeout: float
    ) -> None:
        self.link = verbs.Link(device, verbs.roce_v2(device))
        self._gpu = gpu
        self._stage: Stage | None = None
        self._local: verbs.Region | None = None
        try:
            self.channel = socket.create_connection((host, port), timeout=timeout)
            wire.send(
                self.channel,
                {
                    "kind": "pull",
                    "version": VERSION,
                    "gid": self.link.address.gid,
                    "queue": self.link.address.queue,
                    "mtu": MTU,
                },
            )
            answer = wire.receive(self.channel)
            if answer.get("kind") != "hello":
                raise ConnectionRefusedError(f"the producer refused: {answer.get('reason')}")
            self.sources = [
                Source(
                    Geometry(
                        layers=len(group["layers"]),
                        layer_bytes=int(group["layer_bytes"]),
                        page=int(group["page"]),
                        block=int(group["block"]),
                    ),
                    [int(layer) for layer in group["layers"]],
                    [int(start) for start in group["starts"]],
                    [int(region) for region in group["regions"]],
                    str(group.get("element", "bf16")),
                    [[float(k), float(v)] for k, v in group.get("scales") or []],
                )
                for group in answer["groups"]  # pyright: ignore[reportGeneralTypeIssues]
            ]
            for origin in self.sources:
                if not len(origin.starts) == len(origin.regions) == origin.geometry.layers:
                    raise ValueError("the producer names no start and region for each layer")
            self.link.connect(verbs.Address(str(answer["gid"]), int(answer["queue"])), MTU)  # pyright: ignore[reportArgumentType]
        except BaseException:
            self.close()
            raise

    def stage(self, size: int) -> tuple[Stage, verbs.Region]:
        """A registered staging buffer of at least `size` bytes."""
        if self._stage is None or self._stage.size < size:
            # The buffer it outgrew goes first, registration then memory: no read is in flight
            # between two loads, and the NIC would keep the old memory as long as its region.
            if self._local is not None:
                self.link.deregister(self._local)
            self._stage = self._local = None
            stage = Stage(self._gpu, size)
            dmabuf = cuda.export(stage.device, stage.pointer, stage.size)
            try:
                self._local = self.link.register(dmabuf, stage.size)
            finally:
                os.close(dmabuf)
            self._stage = stage
        assert self._local is not None
        return self._stage, self._local

    def ask(self, message: wire.Message) -> wire.Message:
        wire.send(self.channel, message)
        return wire.receive(self.channel)

    def close(self) -> None:
        channel = getattr(self, "channel", None)
        if channel is not None:
            channel.close()
        self.link.close()


@final
class RNGDConsumerConnector(KVConnectorBase_V1, SupportsHMA):
    """Loads a prompt's keys and values from the RNGD instance that prefilled it."""

    def __init__(
        self, vllm_config: VllmConfig, role: KVConnectorRole, kv_cache_config: KVCacheConfig
    ) -> None:
        super().__init__(vllm_config, role, kv_cache_config)
        transfer = vllm_config.kv_transfer_config
        assert transfer is not None
        extra: dict[str, Any] = transfer.kv_connector_extra_config
        self._device: str | None = extra.get("rdma_device")
        self._timeout = float(extra.get("load_seconds", 30))
        # The model layers each of vLLM's cache groups holds, by index.
        self._groups = [
            [layer_index(name) for name in group.layer_names]
            for group in kv_cache_config.kv_cache_groups
        ]
        # The positions a row of each windowed group reads back to.
        self._windows = [
            reach
            for group in kv_cache_config.kv_cache_groups
            if (reach := window(group.kv_cache_spec)) is not None
        ]
        self._assigned: list[Fetch] = []
        self._declined: list[Release] = []
        # What vLLM held of a request itself when it asked what the producer holds.
        self._local: dict[str, int] = {}
        self._layers: dict[int, torch.Tensor] = {}
        self._sessions: dict[tuple[str, int], Session] = {}
        self._codes: torch.Tensor | None = None
        # The loads a worker's thread runs, and what ended since the last step.
        self._fetches: queue.SimpleQueue[Fetch | Release | None] = queue.SimpleQueue()
        self._lock = threading.Lock()
        self._ended: set[str] = set()
        self._failed: set[str] = set()
        self._thread: threading.Thread | None = None

    # The scheduler side.

    @override
    def get_num_new_matched_tokens(
        self, request: Request, num_computed_tokens: int
    ) -> tuple[int | None, bool]:
        # vLLM computes the prompt's last position itself, once the load of the others ended.
        count = request.num_prompt_tokens - 1 - num_computed_tokens
        origin = source(request)
        if origin is None:
            return 0, False
        held = (request.kv_transfer_params or {}).get("remote_held_from")
        uncovered = (
            isinstance(held, int)
            and bool(self._windows)
            and held > max(0, request.num_prompt_tokens - min(self._windows))
        )
        if count <= 0 or uncovered:
            # Nothing is loaded: vLLM holds the prompt itself, or the producer released what the
            # last position's window still reads and this instance prefills the prompt. Either
            # way the producer's blocks wait for no one.
            logger.info("request %s: nothing is loaded from its producer", request.request_id)
            self._declined.append(Release(*origin))
            assert request.kv_transfer_params is not None
            request.kv_transfer_params["do_remote_prefill"] = False
            return 0, False
        self._local[request.request_id] = num_computed_tokens
        return count, True

    @override
    def update_state_after_alloc(
        self, request: Request, blocks: KVCacheBlocks, num_external_tokens: int
    ) -> None:
        held = source(request)
        skip = self._local.pop(request.request_id, 0)
        if held is None or num_external_tokens <= 0:
            return
        remote, host, port = held
        ids = [list(group) for group in blocks.get_block_ids()]
        self._assigned.append(
            Fetch(request.request_id, remote, host, port, skip, num_external_tokens, ids)
        )
        assert request.kv_transfer_params is not None
        request.kv_transfer_params["do_remote_prefill"] = False

    @override
    def build_connector_meta(self, scheduler_output: SchedulerOutput) -> KVConnectorMetadata:
        fetches, self._assigned = self._assigned, []
        declined, self._declined = self._declined, []
        return ConsumerMetadata(fetches, declined)

    @override
    def request_finished(
        self, request: Request, block_ids: list[int]
    ) -> tuple[bool, dict[str, Any] | None]:
        return False, None

    @override
    def request_finished_all_groups(
        self, request: Request, block_ids: tuple[list[int], ...]
    ) -> tuple[bool, dict[str, Any] | None]:
        return False, None

    # The worker side.

    @override
    def register_kv_caches(self, kv_caches: dict[str, torch.Tensor]) -> None:
        self._layers = {layer_index(name): cache for name, cache in kv_caches.items()}
        for name, cache in kv_caches.items():
            if cache.dim() != 4 or cache.dtype != torch.bfloat16:
                raise NotImplementedError(
                    f"cache layer {name} is {tuple(cache.shape)} {cache.dtype}: the consumer fills "
                    "BF16 layers of [blocks, heads, positions, key and value]"
                )

    @override
    def start_load_kv(self, forward_context: ForwardContext, **kwargs: object) -> None:
        metadata = self._get_connector_metadata()
        assert isinstance(metadata, ConsumerMetadata)
        if (metadata.fetches or metadata.releases) and self._thread is None:
            self._thread = threading.Thread(target=self._run, name="kvlink-loader", daemon=True)
            self._thread.start()
        for fetch in metadata.fetches:
            self._fetches.put(fetch)
        for release in metadata.releases:
            self._fetches.put(release)

    def _run(self) -> None:
        """Run the loads in the order vLLM assigned them, until `shutdown`."""
        while (fetch := self._fetches.get()) is not None:
            key = (fetch.host, fetch.port)
            if isinstance(fetch, Release):
                # Best effort: a producer that cannot be told frees the prompt at its lease's end.
                try:
                    _ = self._session(key).ask({"kind": "release", "request": fetch.remote})
                except Exception:  # noqa: BLE001
                    logger.warning("the producer at %s:%d was not told of a release", *key)
                    self._drop(key)
                continue
            try:
                try:
                    self._pull(self._session(key), fetch)
                except ConnectionError:
                    # A producer that restarted left its session behind: one more try on a new one.
                    self._drop(key)
                    self._pull(self._session(key), fetch)
            except Exception:  # noqa: BLE001 - every failure ends the request's wait
                logger.exception("request %s was not loaded from %s:%d", fetch.request, *key)
                self._drop(key)
                with self._lock:
                    self._failed.add(fetch.request)
            else:
                with self._lock:
                    self._ended.add(fetch.request)
        for session in self._sessions.values():
            session.close()
        self._sessions.clear()

    def _session(self, key: tuple[str, int]) -> Session:
        session = self._sessions.get(key)
        if session is None:
            gpu = next(iter(self._layers.values())).device
            device = self._device or verbs.first()
            session = Session(*key, device, gpu, self._timeout)
            self._sessions[key] = session
        return session

    def _drop(self, key: tuple[str, int]) -> None:
        broken = self._sessions.pop(key, None)
        if broken is not None:
            broken.close()

    def _pull(self, session: Session, fetch: Fetch) -> None:
        """Read `fetch`'s positions from its producer into vLLM's blocks."""
        started = time.perf_counter()
        held = session.ask({"kind": "fetch", "request": fetch.remote})
        if held.get("kind") != "held":
            raise RuntimeError(f"the producer holds no prompt {fetch.remote}: {held.get('reason')}")
        end = fetch.skip + fetch.positions
        if end > int(held["positions"]):  # pyright: ignore[reportArgumentType]
            raise ValueError(f"the producer holds {held['positions']} positions, not {end}")
        parts: list[dict[str, Any]] = held["groups"]  # pyright: ignore[reportAssignmentType]
        # Where each layer's blocks of the request start: a windowed group holds none before its
        # window, on either side.
        plans: list[tuple[Source, int, list[int], int, dict[int, int]]] = []
        size = 0
        for origin, part in zip(session.sources, parts, strict=True):
            theirs, blocks = int(part["skip"]), [int(block) for block in part["blocks"]]
            firsts: dict[int, int] = {}
            for layer in origin.layers:
                cache = self._layers[layer]
                span = int(cache.shape[2])
                ids = fetch.blocks[self._owner(layer)]
                first, last = fetch.skip // span, -(-end // span)
                while first < last - 1 and ids[first] == NULL:
                    first += 1
                # Not before what vLLM holds itself: a local hit may end inside a block.
                firsts[layer] = max(first * span, fetch.skip, theirs)
            first = min(firsts.values())
            plans.append(
                (origin, first, blocks[(first - theirs) // origin.geometry.block :], size, firsts)
            )
            size += origin.geometry.layers * origin.geometry.stride(end - first)
        stage, local = session.stage(size)
        moved = 0
        for origin, first, blocks, base, _ in plans:
            copies = plan(origin.geometry, blocks, end - first, origin.starts)
            for region, part in routed(copies, origin.regions, base):
                moved += session.link.read(local, region, part, self._timeout)
        try:
            for origin, first, _, base, firsts in plans:
                count = end - first
                stride = origin.geometry.stride(count)
                for index, layer in enumerate(origin.layers):
                    cache = self._layers[layer]
                    _, heads, span, content = cache.shape
                    raw = stage._bytes[base + index * stride :][: count * origin.geometry.row]  # pyright: ignore[reportPrivateUsage]
                    rows = self._rows(raw, origin, index, (count, heads, content // 2))
                    begin = firsts[layer]
                    ids = fetch.blocks[self._owner(layer)][begin // span : -(-end // span)]
                    index = torch.tensor(ids, device=cache.device)
                    # The blocks as they are, so that only the loaded positions change: a block may
                    # hold positions of a local hit before them.
                    held = cache[index].view(len(ids), heads, span, 2, content // 2)
                    # [blocks, heads, block, key | value, head]
                    # -> [positions, key | value, heads, head]
                    pages = held.permute(0, 2, 3, 1, 4).reshape(
                        len(ids) * span, 2, heads, content // 2
                    )
                    lead = begin % span
                    pages[lead : lead + end - begin] = rows[begin - first :]
                    pages = pages.view(len(ids), span, 2, heads, content // 2).transpose(1, 3)
                    # [blocks, heads, key | value, block, head]
                    # -> [blocks, heads, block, key and value]
                    cache[index] = torch.cat((pages[:, :, 0], pages[:, :, 1]), dim=-1)
        finally:
            # The copies above are queued, not done. The next load's read overwrites the staging
            # buffer without CUDA knowing, and vLLM schedules the request once the load is
            # reported: both wait until the blocks hold the rows, and the first also when a copy
            # failed.
            torch.cuda.synchronize(stage.device)
        seconds = time.perf_counter() - started
        _ = session.ask({"kind": "release", "request": fetch.remote})
        logger.info(
            "request %s: read positions %d..%d (%.1f MB) from %s:%d in %.0f ms",
            fetch.request,
            fetch.skip,
            end,
            moved / 1e6,
            fetch.host,
            fetch.port,
            seconds * 1e3,
        )

    def _owner(self, layer: int) -> int:
        return next(index for index, held in enumerate(self._groups) if layer in held)

    def _rows(
        self, raw: torch.Tensor, origin: Source, index: int, shape: tuple[int, int, int]
    ) -> torch.Tensor:
        """`raw`, a layer's staged rows, as BF16 `[positions, key | value, heads, head]`."""
        count, heads, width = shape
        if origin.element == "bf16":
            return raw.clone().view(torch.bfloat16).view(count, 2, heads, width)
        if origin.element != "e4m3":
            raise NotImplementedError(f"the producer caches {origin.element} rows")
        if self._codes is None:
            self._codes = codes.values().to(raw.device)
        values = self._codes[raw.long()].view(count, 2, heads, width)
        scales = torch.tensor(origin.scales[index], device=raw.device).view(1, 2, 1, 1)
        return (values * scales).to(torch.bfloat16)

    @override
    def wait_for_layer_load(self, layer_name: str) -> None:
        pass

    @override
    def save_kv_layer(
        self,
        layer_name: str,
        kv_layer: torch.Tensor,
        attn_metadata: AttentionMetadata,
        **kwargs: object,
    ) -> None:
        pass

    @override
    def wait_for_save(self) -> None:
        pass

    @override
    def get_finished(self, finished_req_ids: set[str]) -> tuple[set[str] | None, set[str] | None]:
        results = self.get_transfer_results(finished_req_ids)
        return None, results.finished_recving or None

    @override
    def get_transfer_results(self, finished_req_ids: set[str]) -> KVConnectorTransferResults:
        # A failed load ends its request's wait too, by name: a model's cache groups number
        # their blocks each on their own, so lost blocks would name no request. The failure
        # policy then decides; under `recompute` vLLM prefills the prompt itself.
        with self._lock:
            ended, self._ended = self._ended, set()
            failed, self._failed = self._failed, set()
        return KVConnectorTransferResults(finished_recving=ended | failed, failed_recving=failed)

    @override
    def shutdown(self) -> None:
        if self._thread is not None:
            self._fetches.put(None)
            self._thread.join(timeout=self._timeout)
