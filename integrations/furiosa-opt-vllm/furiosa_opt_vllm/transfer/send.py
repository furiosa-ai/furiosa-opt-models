"""The transfer connector's worker side as a producer: the engine cache as the source of a
consumer's reads.

- `Sender` listens on the side channel. A consumer, a GPU instance, connects and learns where
  the cache's groups lie in device memory, which `receive.Receiver` exported, and what their rows
  hold; then it asks for a finished prompt's blocks, reads them over RDMA and releases them.
- A finished prompt's blocks stay the request's own until its consumer released them or their
  lease ran out, so the engine writes none of them while a consumer reads.
"""

from __future__ import annotations

import socket
import threading
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, final

from vllm.logger import init_logger

from furiosa_opt_kvlink import verbs, wire

if TYPE_CHECKING:
    from furiosa_opt_vllm.transfer.receive import Group, Part

logger = init_logger("vllm.furiosa_opt_vllm.transfer")

VERSION = 2
# Seconds a fetch waits for its prompt to reach the worker.
ARRIVAL = 5.0


@dataclass(frozen=True)
class Held:
    """A finished prompt whose blocks wait for a consumer."""

    request: str
    tokens: int
    parts: list[Part]
    """The prompt's blocks in each of vLLM's cache groups."""


@final
class Sender:
    """The cache groups `groups` as consumers read them; `element` and `scales` say what a row
    of each group holds: BF16 keys and values, or E4M3 codes under each layer's two scales."""

    def __init__(
        self,
        groups: list[Group],
        host: str,
        port: int,
        device: str,
        lease: float,
        element: str = "bf16",
        scales: list[list[list[float]]] | None = None,
    ) -> None:
        self._groups = groups
        self._device = device
        self._lease = lease
        self._element = element
        self._scales = scales
        self._lock = threading.Lock()
        self._arrived = threading.Condition(self._lock)
        # request -> (its prompt, when its lease ends)
        self._held: dict[str, tuple[Held, float]] = {}
        self._released: set[str] = set()
        self._closed = False
        self._listener = socket.create_server((host, port))
        threading.Thread(target=self._accept, name="kvlink-sender", daemon=True).start()
        logger.info("kvlink sender listens on %s:%d over %s", host, port, device)

    def hold(self, prompts: list[Held]) -> None:
        """Keep `prompts` until a consumer released them or their lease ran out."""
        deadline = time.monotonic() + self._lease
        with self._arrived:
            for prompt in prompts:
                self._held[prompt.request] = (prompt, deadline)
            self._arrived.notify_all()

    def released(self) -> set[str]:
        """The requests whose blocks are free since the last call: read, or out of lease."""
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
            threading.Thread(
                target=self._serve, args=(connection, peer), name="kvlink-reader", daemon=True
            ).start()

    def _serve(self, connection: socket.socket, peer: object) -> None:
        link: verbs.Link | None = None
        try:
            with connection:
                hello = wire.receive(connection)
                if hello.get("kind") != "pull" or hello.get("version") != VERSION:
                    wire.send(connection, {"kind": "refused", "reason": "another protocol"})
                    return
                link = verbs.Link(self._device, verbs.roce_v2(self._device))
                described = [
                    {
                        "layers": group.layers,
                        "layer_bytes": group.geometry.layer_bytes,
                        "page": group.geometry.page,
                        "block": group.geometry.block,
                        "starts": group.starts,
                        "region": link.register(group.exported.dmabuf, group.exported.length).remote,
                        "offset": group.exported.offset,
                        "element": self._element,
                        "scales": None if self._scales is None else self._scales[index],
                    }
                    for index, group in enumerate(self._groups)
                ]
                wire.send(
                    connection,
                    {
                        "kind": "hello",
                        "groups": described,
                        "gid": link.address.gid,
                        "queue": link.address.queue,
                    },
                )
                link.connect(
                    verbs.Address(str(hello["gid"]), int(hello["queue"])),  # pyright: ignore[reportArgumentType]
                    int(hello["mtu"]),  # pyright: ignore[reportArgumentType]
                )
                logger.info("kvlink consumer %s connected", peer)
                while True:
                    message = wire.receive(connection)
                    request = str(message.get("request"))
                    match message.get("kind"):
                        case "fetch":
                            wire.send(connection, self._fetch(request))
                        case "release":
                            # A consumer that declined may ask before the prompt reached here.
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

    def _fetch(self, request: str) -> wire.Message:
        with self._arrived:
            _ = self._arrived.wait_for(lambda: request in self._held, timeout=ARRIVAL)
            entry = self._held.get(request)
            if entry is None:
                return {"kind": "failed", "request": request, "reason": "no such prompt is held"}
            # A consumer that reads keeps the blocks for a lease of its own.
            prompt = entry[0]
            self._held[request] = (prompt, time.monotonic() + self._lease)
        # vLLM may split an engine group's layers among groups of its own that page alike; the
        # first of them names the engine group's blocks, as the runner's block tables do.
        parts = [
            next(part for part in prompt.parts if part.layers <= set(group.layers))
            for group in self._groups
        ]
        logger.info(
            "request %s: %d positions held from %s", request, prompt.tokens, [p.skip for p in parts]
        )
        return {
            "kind": "held",
            "request": request,
            "positions": prompt.tokens,
            "groups": [{"skip": part.skip, "blocks": part.blocks} for part in parts],
        }
