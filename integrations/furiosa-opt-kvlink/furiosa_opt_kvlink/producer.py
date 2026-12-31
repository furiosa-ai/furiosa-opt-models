"""The producer side of disaggregated prefill for RNGD: a vLLM KV connector for a GPU instance that
prefills a prompt and writes its keys and values into an RNGD consumer's cache.

- Its scheduler side keeps the blocks of a finished prompt whose request asked for
  `do_remote_decode` and returns `kv_transfer_params` that name this instance's side channel,
  which a proxy passes to the consumer with the same prompt. Any other request frees its blocks
  as it finishes.
- Its worker side listens on the side channel. A consumer says where its cache lies and which of
  its blocks a request's positions go to; the worker gathers those positions from vLLM's cache
  into a staging buffer in the consumer's row format, and writes them from GPU memory into the
  consumer's device memory over RDMA. The request's blocks are free once its write completed, or
  once its lease ran out.

Select it with::

    --kv-transfer-config '{"kv_connector": "RNGDProducerConnector",
        "kv_connector_module_path": "furiosa_opt_kvlink.producer", "kv_role": "kv_producer",
        "kv_connector_extra_config": {"host": "<this host>"}}'

`kv_connector_extra_config` takes `host`, the address consumers reach the side channel at, and
optionally `port` (default `kv_port`), `rdma_device` (default: the first RDMA device),
`staging_tokens` (positions one transfer stages at most, default 8192) and `lease_seconds` (how
long a finished prompt's blocks wait for their consumer, default 60).
"""

from __future__ import annotations

import os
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
    SupportsHMA,
)
from vllm.logger import init_logger
from vllm.v1.request import RequestStatus

from furiosa_opt_kvlink import codes, cuda, verbs, wire
from furiosa_opt_kvlink.layout import Geometry, layer_index, plan, routed

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.forward_context import ForwardContext
    from vllm.v1.attention.backend import AttentionMetadata
    from vllm.v1.core.kv_cache_manager import KVCacheBlocks
    from vllm.v1.core.sched.output import SchedulerOutput
    from vllm.v1.kv_cache_interface import KVCacheConfig
    from vllm.v1.request import Request

# vLLM writes the records of its own loggers, so a transfer is reported through one.
logger = init_logger("vllm.furiosa_opt_kvlink.producer")

VERSION = 3
# Seconds a load waits for its prompt to reach the worker.
ARRIVAL = 5.0
# The ID of vLLM's null block, which stands for every block a windowed group released.
NULL = 0


@dataclass(frozen=True)
class Held:
    """A finished prompt whose blocks wait for a consumer."""

    request: str
    blocks: list[list[int]]
    """The prompt's blocks in position order, in each of vLLM's cache groups."""
    tokens: int


@dataclass
class ProducerMetadata(KVConnectorMetadata):
    """The prompts that finished since the last step, which the worker serves from now on."""

    held: list[Held] = field(default_factory=list)


@final
class RNGDProducerConnector(KVConnectorBase_V1, SupportsHMA):
    """Hands a finished prompt's keys and values to an RNGD consumer over RDMA."""

    def __init__(
        self, vllm_config: VllmConfig, role: KVConnectorRole, kv_cache_config: KVCacheConfig
    ) -> None:
        super().__init__(vllm_config, role, kv_cache_config)
        transfer = vllm_config.kv_transfer_config
        assert transfer is not None
        extra: dict[str, Any] = transfer.kv_connector_extra_config
        if "host" not in extra:
            raise ValueError(
                "kv_connector_extra_config needs host, the address consumers reach this instance at"
            )
        self._host = str(extra["host"])
        self._port = int(extra.get("port", transfer.kv_port))
        self._block = vllm_config.cache_config.block_size
        # The model layers each of vLLM's cache groups holds, by index.
        groups = [
            [layer_index(name) for name in group.layer_names]
            for group in kv_cache_config.kv_cache_groups
        ]
        # The positions a block of each group holds.
        self._spans = [
            int(group.kv_cache_spec.block_size) for group in kv_cache_config.kv_cache_groups
        ]
        self._finished: list[Held] = []
        self._server: Server | None = None
        if role == KVConnectorRole.WORKER:
            self._server = Server(
                self._host,
                self._port,
                device=extra.get("rdma_device"),
                staging=int(extra.get("staging_tokens", 8192)),
                lease=float(extra.get("lease_seconds", 60)),
                block=self._block,
                groups=groups,
            )

    # The scheduler side.

    @override
    def get_num_new_matched_tokens(
        self, request: Request, num_computed_tokens: int
    ) -> tuple[int | None, bool]:
        return 0, False

    @override
    def update_state_after_alloc(
        self, request: Request, blocks: KVCacheBlocks, num_external_tokens: int
    ) -> None:
        pass

    @override
    def build_connector_meta(self, scheduler_output: SchedulerOutput) -> KVConnectorMetadata:
        held, self._finished = self._finished, []
        return ProducerMetadata(held)

    @override
    def request_finished(
        self, request: Request, block_ids: list[int]
    ) -> tuple[bool, dict[str, Any] | None]:
        return self.request_finished_all_groups(request, (block_ids,))

    @override
    def request_finished_all_groups(
        self, request: Request, block_ids: tuple[list[int], ...]
    ) -> tuple[bool, dict[str, Any] | None]:
        # Only a prompt a consumer was asked to decode: any other request's blocks would wait a
        # whole lease for a consumer that never comes.
        parameters = request.kv_transfer_params
        asked = bool(parameters and parameters.get("do_remote_decode"))
        done = (RequestStatus.FINISHED_LENGTH_CAPPED, RequestStatus.FINISHED_STOPPED)
        if not asked or request.status not in done or not any(block_ids):
            return False, None
        tokens = request.num_prompt_tokens
        self._finished.append(Held(request.request_id, [list(ids) for ids in block_ids], tokens))
        # A windowed group released the blocks its next position's window left: the first
        # position this instance still holds, which a consumer checks against what it reads.
        held = 0
        for span, ids in zip(self._spans, block_ids, strict=True):
            last = -(-tokens // span)
            first = next((index for index in range(last) if ids[index] != NULL), last)
            held = max(held, first * span)
        return True, {
            "do_remote_prefill": True,
            "do_remote_decode": False,
            "remote_request_id": request.request_id,
            "remote_host": self._host,
            "remote_port": self._port,
            "remote_num_tokens": tokens,
            "remote_held_from": held,
        }

    # The worker side.

    @override
    def register_kv_caches(self, kv_caches: dict[str, torch.Tensor]) -> None:
        assert self._server is not None
        self._server.caches(kv_caches)

    @override
    def start_load_kv(self, forward_context: ForwardContext, **kwargs: object) -> None:
        metadata = self._get_connector_metadata()
        assert isinstance(metadata, ProducerMetadata) and self._server is not None
        self._server.hold(metadata.held)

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
        assert self._server is not None
        return self._server.released() or None, None

    @override
    def shutdown(self) -> None:
        if self._server is not None:
            self._server.close()


@final
class Server:
    """The side channel of a producer: it accepts consumers and writes the prompts it holds."""

    def __init__(
        self,
        host: str,
        port: int,
        *,
        device: str | None,
        staging: int,
        lease: float,
        block: int,
        groups: list[list[int]],
    ) -> None:
        self._device = device or verbs.first()
        self._staging = staging
        self._lease = lease
        self._block = block
        # The model layers each of vLLM's cache groups holds.
        self._groups = groups
        # vLLM's cache of each model layer.
        self._layers: dict[int, torch.Tensor] = {}
        self._lock = threading.Lock()
        # A consumer may ask for a prompt before the step that reports it as finished reached the
        # worker, so a load waits for its prompt to arrive.
        self._arrived = threading.Condition(self._lock)
        # request -> (its prompt, when its lease ends)
        self._held: dict[str, tuple[Held, float]] = {}
        self._released: set[str] = set()
        self._closed = False
        self._listener = socket.create_server((host, port))
        thread = threading.Thread(target=self._accept, name="kvlink-producer", daemon=True)
        thread.start()
        logger.info("kvlink producer listens on %s:%d over %s", host, port, self._device)

    def caches(self, caches: dict[str, torch.Tensor]) -> None:
        """Serve prompts from `caches`, vLLM's cache of each attention layer."""
        self._layers = {layer_index(name): cache for name, cache in caches.items()}
        logger.info(
            "kvlink producer caches %s",
            sorted({(tuple(cache.shape[1:]), str(cache.dtype)) for cache in caches.values()}),
        )
        for name, cache in caches.items():
            # A layer's blocks hold, for each head and each position of a block, the key then the
            # value on the last axis. vLLM sizes each group's blocks so that all page alike, so a
            # group of narrower rows holds more positions a block.
            if cache.dim() != 4 or cache.dtype != torch.bfloat16:
                raise NotImplementedError(
                    f"cache layer {name} is {tuple(cache.shape)} {cache.dtype}: the producer reads "
                    "BF16 layers of [blocks, heads, positions, key and value]"
                )

    def hold(self, prompts: list[Held]) -> None:
        """Keep `prompts` until a consumer took them or their lease ran out."""
        deadline = time.monotonic() + self._lease
        with self._arrived:
            for prompt in prompts:
                self._held[prompt.request] = (prompt, deadline)
            self._arrived.notify_all()

    def released(self) -> set[str]:
        """The requests whose blocks are free since the last call: written, or out of lease."""
        now = time.monotonic()
        with self._lock:
            expired = [request for request, (_, deadline) in self._held.items() if deadline < now]
            for request in expired:
                logger.warning("no consumer took the prompt of request %s", request)
                del self._held[request]
            released, self._released = self._released | set(expired), set()
        return released

    def close(self) -> None:
        self._closed = True
        self._listener.close()

    def _accept(self) -> None:
        while not self._closed:
            try:
                connection, peer = self._listener.accept()
            except OSError:
                return
            thread = threading.Thread(
                target=self._serve, args=(connection, peer), name="kvlink-consumer", daemon=True
            )
            thread.start()

    def _serve(self, connection: socket.socket, peer: object) -> None:
        link: verbs.Link | None = None
        try:
            with connection:
                hello = wire.receive(connection)
                if hello.get("kind") != "hello" or hello.get("version") != VERSION:
                    wire.send(connection, {"kind": "refused", "reason": "another protocol"})
                    return
                targets = [Target.parse(group) for group in _list(hello, "groups")]
                reason = self._mismatch(targets)
                if reason is not None:
                    wire.send(connection, {"kind": "refused", "reason": reason})
                    return
                # Each group stages after the last, a windowed one only what its window reads.
                base = 0
                for target in targets:
                    target.base = base
                    base += target.geometry.layers * target.geometry.stride(
                        target.most(self._staging)
                    )
                link = verbs.Link(self._device, verbs.roce_v2(self._device))
                stage = Stage(next(iter(self._layers.values())).device, base)
                dmabuf = cuda.export(stage.device, stage.pointer, stage.size)
                try:
                    local = link.register(dmabuf, stage.size)
                finally:
                    # The registration keeps the memory; the descriptor is no longer needed.
                    os.close(dmabuf)
                wire.send(
                    connection,
                    {"kind": "hello", "gid": link.address.gid, "queue": link.address.queue},
                )
                link.connect(
                    verbs.Address(str(hello["gid"]), _integer(hello, "queue")),
                    _integer(hello, "mtu"),
                )
                logger.info("kvlink consumer %s connected: %d cache groups", peer, len(targets))
                while True:
                    message = wire.receive(connection)
                    match message.get("kind"):
                        case "load":
                            wire.send(connection, self._load(message, targets, stage, link, local))
                        case "release":
                            # The consumer takes the prompt from nowhere: its blocks are free.
                            request = str(message.get("request"))
                            with self._arrived:
                                _ = self._arrived.wait_for(
                                    lambda request=request: request in self._held, timeout=ARRIVAL
                                )
                                if self._held.pop(request, None) is not None:
                                    self._released.add(request)
                            wire.send(connection, {"kind": "released", "request": request})
                        case kind:
                            raise ValueError(f"unexpected message {kind!r}")
        except ConnectionError:
            logger.info("kvlink consumer %s left", peer)
        except Exception:
            logger.exception("kvlink consumer %s failed", peer)
        finally:
            if link is not None:
                link.close()

    def _mismatch(self, targets: list[Target]) -> str | None:
        """Why this instance's cache cannot fill a consumer's groups `targets`, if it cannot."""
        if not self._layers:
            return "the producer has no cache yet"
        if not targets:
            return "the consumer names no cache group"
        for target in targets:
            geometry = target.geometry
            missing = [layer for layer in target.layers if layer not in self._layers]
            if missing:
                return f"the producer caches no layer {missing[0]}"
            shapes = {tuple(self._layers[layer].shape[1:]) for layer in target.layers}
            if len(shapes) != 1:
                return f"the producer caches the layers of a group in several shapes: {shapes}"
            for layer in target.layers:
                _, heads, _, content = self._layers[layer].shape
                width = 1 if target.element == "e4m3" else self._layers[layer].element_size()
                row = heads * content * width
                if geometry.row != row:
                    return (
                        f"the consumer caches a position of layer {layer} in {geometry.row} "
                        f"bytes; the producer in {row} bytes"
                    )
            # vLLM may split the layers that page alike among several groups, each with block
            # tables of its own, so every layer reads the blocks of the group that holds it.
            target.groups = []
            for layer in target.layers:
                owners = [index for index, held in enumerate(self._groups) if layer in held]
                if not owners:
                    return f"no cache group of the producer holds layer {layer}"
                target.groups.append(owners[0])
        return None

    def _load(
        self,
        message: wire.Message,
        targets: list[Target],
        stage: Stage,
        link: verbs.Link,
        local: verbs.Region,
    ) -> wire.Message:
        request = str(message["request"])
        skip, positions = _integer(message, "skip"), _integer(message, "positions")
        parts = _list(message, "groups")
        with self._arrived:
            _ = self._arrived.wait_for(lambda: request in self._held, timeout=ARRIVAL)
            entry = self._held.get(request)
        try:
            if entry is None:
                raise LookupError("the producer holds no such prompt")
            prompt = entry[0]
            end = skip + positions
            if end > prompt.tokens or positions <= 0 or skip < 0:
                raise ValueError(f"positions {skip}..{end} are not the prompt's")
            if len(parts) != len(targets):
                raise ValueError("a load names its blocks in every cache group")
            started = time.perf_counter()
            moved = 0
            for target, part in zip(targets, parts, strict=True):
                geometry = target.geometry
                first = _integer(part, "skip")
                blocks = [int(block) for block in _list(part, "blocks")]
                count = end - first
                if first % geometry.block or not skip <= first < end:
                    raise ValueError(f"a group's positions {first}..{end} are not the load's")
                if count > target.most(self._staging):
                    raise ValueError(f"{count} positions exceed what one transfer stages")
                layers = [self._layers[layer] for layer in target.layers]
                # The producer's blocks of the group hold `span` positions each.
                span = int(layers[0].shape[2])
                sources = [
                    prompt.blocks[group][first // span : -(-end // span)] for group in target.groups
                ]
                stage.fill(
                    layers, sources, (first % span, count), geometry, target.base, target.scales
                )
                copies = plan(geometry, blocks, count, target.starts)
                for region, part in routed(copies, target.regions, target.base):
                    moved += link.write(local, region, part)
            seconds = time.perf_counter() - started
        except Exception as error:  # noqa: BLE001 - every failure is the consumer's to report
            logger.warning("request %s was not transferred: %s", request, error)
            return {"kind": "failed", "request": request, "reason": str(error)}
        with self._lock:
            self._held.pop(request, None)
            self._released.add(request)
        logger.info(
            "request %s: wrote positions %d..%d (%.1f MB) in %.0f ms",
            request,
            skip,
            end,
            moved / 1e6,
            seconds * 1e3,
        )
        return {"kind": "done", "request": request, "bytes": moved, "seconds": seconds}


@dataclass
class Target:
    """One cache group of a consumer: where it lies and which model layers it caches."""

    geometry: Geometry
    layers: list[int]
    """The model layers the group caches, in the group's layer order."""
    starts: list[int]
    """Where each layer starts in its region."""
    regions: list[int]
    """For each layer, the consumer's key of the memory region that holds it."""
    window: int | None
    """Positions a row reads back to, if not its whole history."""
    element: str = "bf16"
    """What a row holds: `bf16` keys and values, or `e4m3` codes under each layer's `scales`."""
    scales: list[list[float]] = field(default_factory=list)
    """Each layer's key and value scale, for codes."""
    base: int = 0
    """Where the group stages in the staging buffer."""
    groups: list[int] = field(default_factory=list)
    """For each layer, the producer's cache group that names the layer's blocks."""

    @classmethod
    def parse(cls, message: object) -> Target:
        if not isinstance(message, dict):
            raise ValueError("a cache group is an object")
        layers = [int(layer) for layer in _list(message, "layers")]
        window = message.get("window")
        return cls(
            Geometry(
                layers=len(layers),
                layer_bytes=_integer(message, "layer_bytes"),
                page=_integer(message, "page"),
                block=_integer(message, "block"),
            ),
            layers,
            cls.places(message, "starts", len(layers)),
            cls.places(message, "regions", len(layers)),
            None if window is None else int(window),
            cls.rows(message),
            [[float(key), float(value)] for key, value in message.get("scales") or []],
        )

    @staticmethod
    def places(message: dict[str, Any], key: str, layers: int) -> list[int]:
        """A group's `key`, one non-negative integer for each of its `layers` layers."""
        values = _list(message, key)
        if len(values) != layers or not all(type(value) is int and value >= 0 for value in values):
            raise ValueError(f"a cache group names one of its {key} for each layer")
        return values

    @staticmethod
    def rows(message: dict[str, Any]) -> str:
        element = str(message.get("element", "bf16"))
        if element not in ("bf16", "e4m3"):
            raise ValueError(f"a consumer's cache of {element} rows is not one this producer fills")
        if element == "e4m3" and len(message.get("scales") or []) != len(_list(message, "layers")):
            raise ValueError("a cache of codes names every layer's scales")
        return element

    def most(self, staging: int) -> int:
        """Positions one transfer stages of the group at most."""
        if self.window is None:
            return staging
        return min(staging, self.window + 2 * self.geometry.block)


@final
class Stage:
    """GPU memory a transfer stages a prompt in, as a dma-buf exports it: whole export units."""

    def __init__(self, device: torch.device, size: int) -> None:
        self.size = -(-size // cuda.ALIGNMENT) * cuda.ALIGNMENT
        # An allocation of its own, a unit longer, holds an aligned range of `size` bytes.
        self._memory = torch.empty(self.size + cuda.ALIGNMENT, dtype=torch.uint8, device=device)
        start = -self._memory.data_ptr() % cuda.ALIGNMENT
        self._bytes = self._memory[start : start + self.size]
        self.pointer = self._bytes.data_ptr()
        self._magnitudes: torch.Tensor | None = None
        self.device = device.index or 0

    def fill(
        self,
        layers: list[torch.Tensor],
        blocks: list[list[int]],
        span: tuple[int, int],
        geometry: Geometry,
        base: int = 0,
        scales: list[list[float]] | None = None,
    ) -> None:
        """Stage `positions` positions of every one of `layers`, which `blocks` hold layer by
        layer, from the `lead`-th on, for `span = (lead, positions)`: a position's key then its
        value, each layer `geometry.stride(positions)` after the last, the first at `base`."""
        lead, positions = span
        stride = geometry.stride(positions)
        for layer, (cache, held) in enumerate(zip(layers, blocks, strict=True)):
            index = torch.tensor(held, device=self._bytes.device)
            # [blocks, heads, block, key and value] -> [positions, key | value, heads, head]
            pages = cache.index_select(0, index).transpose(1, 2)
            keys, values = pages.split(pages.shape[-1] // 2, dim=-1)
            rows = torch.stack((keys, values), dim=2).flatten(0, 1)[lead : lead + positions]
            if scales:
                # The consumer caches codes: each key over the layer's key scale, each value over
                # its value scale.
                if self._magnitudes is None:
                    self._magnitudes = codes.values()[:127].to(self._bytes.device)
                scale = torch.tensor(scales[layer], device=rows.device).view(1, 2, 1, 1)
                raw = codes.encode(rows.float() / scale, self._magnitudes).flatten()
            else:
                raw = rows.contiguous().view(torch.uint8).flatten()
            start = base + layer * stride
            self._bytes[start : start + raw.numel()] = raw
        torch.cuda.synchronize(self._bytes.device)


def _integer(message: wire.Message, key: str) -> int:
    value = message.get(key)
    if not isinstance(value, int) or isinstance(value, bool):
        raise ValueError(f"message field {key!r} is no integer")
    return value


def _list(message: wire.Message, key: str) -> list[Any]:
    value = message.get(key)
    if not isinstance(value, list):
        raise ValueError(f"message field {key!r} is no list")
    return value
