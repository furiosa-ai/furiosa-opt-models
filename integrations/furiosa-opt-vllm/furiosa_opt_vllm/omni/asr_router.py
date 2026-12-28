"""Async least-in-flight streaming router over multiple `vllm serve` Qwen3-ASR workers.

Usage:
    python -m furiosa_opt_vllm.omni.asr_router \\
        --host 127.0.0.1 --port 8103 \\
        --workers http://127.0.0.1:8201,http://127.0.0.1:8202
"""

from __future__ import annotations

import argparse
import asyncio
import json
import socket
from collections.abc import Awaitable, Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Final, cast, final

import aiohttp
import uvicorn

_ROUTED_PATHS: Final = frozenset({"/v1/audio/transcriptions", "/v1/audio/translations"})
_ERR_CT_HEADERS: Final[list[tuple[bytes, bytes]]] = [(b"content-type", b"application/json")]

ASGIScope = Mapping[str, object]
ASGIReceive = Callable[[], Awaitable[Mapping[str, object]]]
ASGISend = Callable[[Mapping[str, object]], Awaitable[None]]


@final
@dataclass(slots=True)
class WorkerState:
    url: str
    in_flight: int = 0
    total_routed: int = 0


@final
class AsrRouterApp:
    """Raw ASGI router with least-in-flight worker selection and SSE pass-through."""

    def __init__(self, worker_urls: Sequence[str], *, request_timeout_s: float = 300.0) -> None:
        if not worker_urls:
            raise ValueError("at least one worker URL is required")
        self._workers: list[WorkerState] = [WorkerState(u.rstrip("/")) for u in worker_urls]
        self._rr: int = 0
        self._timeout: aiohttp.ClientTimeout = aiohttp.ClientTimeout(
            total=request_timeout_s, sock_connect=30.0
        )
        self._session: aiohttp.ClientSession | None = None

    @property
    def workers(self) -> tuple[WorkerState, ...]:
        return tuple(self._workers)

    def pick_worker(self) -> WorkerState:
        """Select the least-in-flight worker (round-robin tie-break) and increment its counters."""
        best: WorkerState | None = None
        n = len(self._workers)
        start = self._rr % n
        for offset in range(n):
            worker = self._workers[(start + offset) % n]
            if best is None or worker.in_flight < best.in_flight:
                best = worker
        assert best is not None
        self._rr = (self._workers.index(best) + 1) % n
        best.in_flight += 1
        best.total_routed += 1
        return best

    async def _startup(self) -> None:
        conn = aiohttp.TCPConnector(limit=0, keepalive_timeout=60.0, force_close=False)
        self._session = aiohttp.ClientSession(connector=conn, timeout=self._timeout)

    async def _shutdown(self) -> None:
        if self._session is not None:
            await self._session.close()
            self._session = None

    async def _send_json(self, send: ASGISend, status: int, payload: object) -> None:
        body = json.dumps(payload).encode("utf-8")
        await send(
            {
                "type": "http.response.start",
                "status": status,
                "headers": [
                    (b"content-type", b"application/json"),
                    (b"content-length", str(len(body)).encode("ascii")),
                ],
            }
        )
        await send({"type": "http.response.body", "body": body, "more_body": False})

    async def _handle_health(self, send: ASGISend) -> None:
        assert self._session is not None
        results = await asyncio.gather(
            *(self._check_one(w) for w in self._workers),
            return_exceptions=True,
        )
        if all(r is True for r in results):
            await send({"type": "http.response.start", "status": 200, "headers": []})
            await send({"type": "http.response.body", "body": b"", "more_body": False})
        else:
            await self._send_json(send, 503, {"status": "unhealthy"})

    async def _check_one(self, worker: WorkerState) -> bool:
        assert self._session is not None
        async with self._session.get(
            f"{worker.url}/health",
            timeout=aiohttp.ClientTimeout(total=5.0),
        ) as resp:
            return resp.status == 200

    async def _proxy_request(
        self,
        scope: ASGIScope,
        receive: ASGIReceive,
        send: ASGISend,
        *,
        use_least_inflight: bool,
    ) -> None:
        assert self._session is not None
        method = cast(str, scope["method"])
        path = cast(str, scope["path"])
        qs = cast(bytes, scope.get("query_string", b""))
        suffix = f"{path}?{qs.decode('latin-1')}" if qs else path

        chunks: list[bytes] = []
        while True:
            msg = await receive()
            body = cast(bytes, msg.get("body", b""))
            if body:
                chunks.append(body)
            if not bool(msg.get("more_body", False)):
                break
        req_body = b"".join(chunks) if len(chunks) > 1 else (chunks[0] if chunks else b"")

        fwd_headers: dict[str, str] = {}
        raw_headers = cast(Iterable[tuple[bytes, bytes]], scope.get("headers", ()))
        for k, v in raw_headers:
            kl = k.lower()
            if kl in (b"content-type", b"accept", b"authorization"):
                fwd_headers[kl.decode("latin-1")] = v.decode("latin-1")

        worker = self.pick_worker() if use_least_inflight else self._workers[0]
        if not use_least_inflight:
            worker.in_flight += 1
        try:
            async with self._session.request(
                method,
                f"{worker.url}{suffix}",
                data=req_body if req_body else None,
                headers=fwd_headers,
            ) as resp:
                resp_headers: list[tuple[bytes, bytes]] = []
                for k, v in resp.headers.items():
                    kl = k.lower()
                    if kl in ("content-type", "cache-control", "x-accel-buffering"):
                        resp_headers.append((kl.encode("latin-1"), v.encode("latin-1")))
                await send(
                    {
                        "type": "http.response.start",
                        "status": resp.status,
                        "headers": resp_headers,
                    }
                )
                async for data in resp.content.iter_any():
                    if data:
                        await send(
                            {
                                "type": "http.response.body",
                                "body": data,
                                "more_body": True,
                            }
                        )
                await send({"type": "http.response.body", "body": b"", "more_body": False})
        except Exception as exc:
            err = json.dumps({"error": str(exc)}).encode("utf-8")
            await send(
                {
                    "type": "http.response.start",
                    "status": 502,
                    "headers": _ERR_CT_HEADERS,
                }
            )
            await send({"type": "http.response.body", "body": err, "more_body": False})
        finally:
            worker.in_flight -= 1

    async def __call__(self, scope: ASGIScope, receive: ASGIReceive, send: ASGISend) -> None:
        stype = cast(str, scope["type"])
        if stype == "lifespan":
            while True:
                msg = await receive()
                if msg["type"] == "lifespan.startup":
                    await self._startup()
                    await send({"type": "lifespan.startup.complete"})
                elif msg["type"] == "lifespan.shutdown":
                    await self._shutdown()
                    await send({"type": "lifespan.shutdown.complete"})
                    return
        if stype != "http":
            return

        path = cast(str, scope["path"])
        method = cast(str, scope["method"])
        if path == "/health" and method == "GET":
            await self._handle_health(send)
            return
        if path == "/metrics" and method == "GET":
            await self._send_json(
                send,
                200,
                {
                    "workers": [
                        {
                            "url": w.url,
                            "in_flight": w.in_flight,
                            "total_routed": w.total_routed,
                        }
                        for w in self._workers
                    ]
                },
            )
            return
        await self._proxy_request(
            scope,
            receive,
            send,
            use_least_inflight=(path in _ROUTED_PATHS and method == "POST"),
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Least-in-flight async router over vllm serve Qwen3-ASR workers."
    )
    _ = parser.add_argument("--host", default="127.0.0.1")
    _ = parser.add_argument("--port", type=int, default=8103)
    _ = parser.add_argument("--workers", required=True, help="Comma-separated worker base URLs.")
    args = parser.parse_args()
    host = cast(str, args.host)
    port = cast(int, args.port)
    workers_arg = cast(str, args.workers)

    urls = [u.strip() for u in workers_arg.split(",") if u.strip()]
    app = AsrRouterApp(urls)

    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    sock.bind((host, port))
    sock.listen(2048)

    config = uvicorn.Config(
        app,
        host=host,
        port=port,
        log_level="warning",
        access_log=False,
        backlog=2048,
    )
    uvicorn.Server(config).run(sockets=[sock])


if __name__ == "__main__":
    main()
