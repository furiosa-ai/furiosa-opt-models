"""The transfer connector's worker side: the engine cache as the target of a producer's writes.

- `Receiver` exports the cache's storage from the chip as a dma-buf once, and keeps one session a
  producer: its side channel and the queue pair the producer writes through.
- A load names a request's blocks to its producer and waits for the producer's answer on a thread
  of its own, so a step never waits for a transfer; `ended` hands the step the loads that ended
  since the last one.
- The engine cannot see a producer's writes. A request's blocks are its own from their assignment
  until the load ends, and vLLM schedules the request only afterwards, so no call reads them
  meanwhile.
"""

from __future__ import annotations

import queue
import socket
import threading
from dataclasses import dataclass
from typing import TYPE_CHECKING, final

from vllm.logger import init_logger

from furiosa_opt_kvlink import npu, verbs, wire
from furiosa_opt_kvlink.layout import Geometry

if TYPE_CHECKING:
    import furiosa_opt_engine as engine

# vLLM writes the records of its own loggers, so a failed load is reported through one.
logger = init_logger("vllm.furiosa_opt_vllm.transfer")

VERSION = 2
MTU = 4096


@dataclass(frozen=True)
class Load:
    """A prompt to receive: `positions` positions from `skip` on, into `blocks`."""

    request: str
    """The request as this instance names it."""
    remote: str
    """The request as its producer names it."""
    host: str
    port: int
    skip: int
    positions: int
    parts: list[Part]
    """The request's blocks in each of vLLM's cache groups."""


@dataclass(frozen=True)
class Release:
    """A prompt this instance takes from nowhere: its producer may free it."""

    remote: str
    """The request as its producer names it."""
    host: str
    port: int


@dataclass(frozen=True)
class Part:
    """A load's blocks in one of vLLM's cache groups."""

    layers: frozenset[int]
    """The model layers the group caches."""
    skip: int
    """The first position the group loads: a windowed group needs only what its window reads."""
    blocks: list[int]
    """The blocks that hold the positions from `skip` to the load's last."""


@dataclass(frozen=True)
class Group:
    """One engine cache group as producers fill it."""

    geometry: Geometry
    layers: list[int]
    """The model layers the group caches, in the order its storage holds them."""
    starts: list[int]
    """Where each layer's storage starts in the exported range."""
    exported: npu.Exported
    window: int | None


@final
class Session:
    """One producer: its side channel and the queue pair it writes through."""

    def __init__(
        self,
        host: str,
        port: int,
        device: str,
        groups: list[Group],
        element: str = "bf16",
        scales: list[list[list[float]]] | None = None,
    ) -> None:
        self.groups = groups
        self.link = verbs.Link(device, verbs.roce_v2(device))
        try:
            described = [
                {
                    "layers": group.layers,
                    "layer_bytes": group.geometry.layer_bytes,
                    "page": group.geometry.page,
                    "block": group.geometry.block,
                    "starts": group.starts,
                    "region": self.link.register(
                        group.exported.dmabuf, group.exported.length
                    ).remote,
                    "offset": group.exported.offset,
                    "window": group.window,
                    "element": element,
                    "scales": None if scales is None else scales[index],
                }
                for index, group in enumerate(groups)
            ]
            self.channel = socket.create_connection((host, port), timeout=10)
            wire.send(
                self.channel,
                {
                    "kind": "hello",
                    "version": VERSION,
                    "groups": described,
                    "gid": self.link.address.gid,
                    "queue": self.link.address.queue,
                    "mtu": MTU,
                },
            )
            answer = wire.receive(self.channel)
            match answer:
                case {"kind": "hello", "gid": str(gid), "queue": int(number)}:
                    self.link.connect(verbs.Address(gid, number), MTU)
                case {"kind": "refused", "reason": reason}:
                    raise ConnectionRefusedError(f"the producer refused the cache: {reason}")
                case _:
                    raise ConnectionError("the producer answered another protocol")
        except BaseException:
            self.close()
            raise

    def load(self, load: Load, timeout: float) -> None:
        """Have the producer write `load`; return once it did. Raises when it did not."""
        self.channel.settimeout(timeout)
        # vLLM may split an engine group's layers among groups of its own that page alike; the
        # first of them names the engine group's blocks, as the runner's block tables do.
        parts = [
            next(part for part in load.parts if part.layers <= set(group.layers))
            for group in self.groups
        ]
        wire.send(
            self.channel,
            {
                "kind": "load",
                "request": load.remote,
                "skip": load.skip,
                "positions": load.positions,
                "groups": [{"skip": part.skip, "blocks": part.blocks} for part in parts],
            },
        )
        match wire.receive(self.channel):
            case {"kind": "done", "request": load.remote}:
                return
            case {"kind": "failed", "reason": reason}:
                raise RuntimeError(f"the producer did not transfer the prompt: {reason}")
            case _:
                raise ConnectionError("the producer answered another request")

    def release(self, remote: str, timeout: float) -> None:
        """Tell the producer that nothing reads the prompt of its request `remote`."""
        self.channel.settimeout(timeout)
        wire.send(self.channel, {"kind": "release", "request": remote})
        _ = wire.receive(self.channel)

    def close(self) -> None:
        channel = getattr(self, "channel", None)
        if channel is not None:
            channel.close()
        self.link.close()


@final
class Receiver:
    """The cache `cache` on `chip`, whose blocks hold `block` positions, as producers fill it."""

    def __init__(
        self,
        cache: engine.decoder.Cache,
        chip: int,
        block: int,
        device: str | None,
        timeout: float,
    ) -> None:
        spec = cache.spec
        storage = iter(cache.layers)
        self.groups: list[Group] = []
        # The cache lists each layer's storage group by group, in the group's layer order.
        for group in spec.groups:
            layers = [next(storage) for _ in group.layers]
            page = spec.pools[group.pool].bytes
            size = len(layers[0])
            if any(len(layer) != size for layer in layers) or size != page * cache.blocks:
                raise NotImplementedError("a transfer fills cache layers of whole pages")
            start = min(layer.addr for layer in layers)
            end = max(layer.addr for layer in layers) + size
            self.groups.append(
                Group(
                    Geometry(len(layers), size, page, block),
                    list(group.layers),
                    [layer.addr - start for layer in layers],
                    npu.export(chip, start, end - start),
                    group.window,
                )
            )
        self._device = device or verbs.first()
        self.device = self._device
        self.element = "bf16"
        """What a row of the cache holds: `bf16`, or `e4m3` codes under `scales`."""
        self.scales: list[list[list[float]]] | None = None
        self._timeout = timeout
        self._sessions: dict[tuple[str, int], Session] = {}
        self._loads: queue.SimpleQueue[Load | Release | None] = queue.SimpleQueue()
        self._lock = threading.Lock()
        self._loaded: set[str] = set()
        self._failed: set[str] = set()
        self._thread = threading.Thread(target=self._run, name="kvlink-receiver", daemon=True)
        self._thread.start()

    def submit(self, load: Load) -> None:
        """Start `load`; `ended` reports it once."""
        self._loads.put(load)

    def release(self, release: Release) -> None:
        """Tell a producer, behind the loads already started, that its prompt is not read."""
        self._loads.put(release)

    def ended(self) -> tuple[set[str], set[str]]:
        """The requests whose loads ended since the last call: those written, and those that
        failed."""
        with self._lock:
            loaded, self._loaded = self._loaded, set()
            failed, self._failed = self._failed, set()
        return loaded, failed

    def shutdown(self) -> None:
        """End the loads not yet started and leave every producer."""
        self._loads.put(None)
        self._thread.join(timeout=self._timeout)

    def _run(self) -> None:
        while (load := self._loads.get()) is not None:
            key = (load.host, load.port)
            if isinstance(load, Release):
                # Best effort: a producer that cannot be told frees the prompt at its lease's end.
                try:
                    self._session(key).release(load.remote, self._timeout)
                except Exception:  # noqa: BLE001
                    logger.warning("the producer at %s:%d was not told of a release", *key)
                    self._drop(key)
                continue
            try:
                try:
                    self._session(key).load(load, self._timeout)
                except ConnectionError:
                    # A producer that restarted left its session behind: one more try on a new one.
                    self._drop(key)
                    self._session(key).load(load, self._timeout)
            except Exception:  # noqa: BLE001 - every failure ends the request's wait
                logger.exception("request %s was not loaded from %s:%d", load.request, *key)
                self._drop(key)
                with self._lock:
                    self._failed.add(load.request)
            else:
                with self._lock:
                    self._loaded.add(load.request)
        for session in self._sessions.values():
            session.close()
        self._sessions.clear()

    def _session(self, key: tuple[str, int]) -> Session:
        session = self._sessions.get(key)
        if session is None:
            session = Session(*key, self._device, self.groups, self.element, self.scales)
            self._sessions[key] = session
        return session

    def _drop(self, key: tuple[str, int]) -> None:
        broken = self._sessions.pop(key, None)
        if broken is not None:
            broken.close()
