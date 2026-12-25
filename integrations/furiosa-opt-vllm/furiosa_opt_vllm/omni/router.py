"""Voice-affinity least-in-flight HTTP streaming router over multiple 4-PE vLLM-Omni
Qwen3-TTS worker processes (e.g. 4 workers across 2x RNGD or 2 workers on 1x RNGD).

Usage:
    python -m furiosa_opt_vllm.omni.router \\
        --host 127.0.0.1 --port 8092 \\
        --workers http://127.0.0.1:8191,http://127.0.0.1:8192,http://127.0.0.1:8193,http://127.0.0.1:8194
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import socket
from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Any

import aiohttp
import httpx
import uvicorn
from fastapi import FastAPI, Request, Response
from fastapi.responses import JSONResponse, StreamingResponse

_WS_BYTES = frozenset(b" \t\r\n")
_REF_FULL_HASH_LIMIT = 8192
_REF_SAMPLE_SLICE = 1024
_SPEECH_PATH = "/v1/audio/speech"
_DEFAULT_CT_BYTES = b"application/json"
_DEFAULT_AUDIO_CT_BYTES = b"audio/pcm"
_ERR_CT_HEADERS = [(b"content-type", b"application/json")]


def _hash_ref_bytes(data: bytes | memoryview) -> str:
    """Hash a ref_audio byte slice into a compact affinity key.

    Small values (<= 8 KiB) are hashed in full; large inline base64 clips (> 8 KiB)
    hash length plus five 1 KiB slices spread across the payload (~6 us vs ~400 us
    for full JSON parse + UTF-8 copy + full hash on a 250-400 KiB base64 WAV).
    """
    n = len(data)
    if n <= _REF_FULL_HASH_LIMIT:
        return f"ref:{hashlib.blake2b(data, digest_size=16).hexdigest()}"
    h = hashlib.blake2b(n.to_bytes(8, "little"), digest_size=16)
    s = _REF_SAMPLE_SLICE
    h.update(data[:s])
    h.update(data[n // 4 : n // 4 + s])
    h.update(data[n // 2 : n // 2 + s])
    h.update(data[(3 * n) // 4 : (3 * n) // 4 + s])
    h.update(data[n - s :])
    return f"ref:{h.hexdigest()}"


def _fast_extract_ref_slice(body: bytes) -> memoryview | None:
    """Locate an unescaped JSON string value for `ref_audio` / `reference_audio`
    directly in raw UTF-8 JSON bytes without `json.loads` copying the full payload."""
    n = len(body)
    lo = 0
    while lo < n and body[lo] in _WS_BYTES:
        lo += 1
    hi = n - 1
    while hi >= lo and body[hi] in _WS_BYTES:
        hi -= 1
    if lo >= hi or body[lo] != 123 or body[hi] != 125:  # '{' ... '}'
        return None

    for key in (b'"ref_audio"', b'"reference_audio"'):
        pos = body.find(key, lo + 1, hi)
        while pos >= 0:
            # Verify this token is a JSON object key preceded by '{' or ','.
            prev = pos - 1
            while prev >= lo and body[prev] in _WS_BYTES:
                prev -= 1
            if prev >= lo and body[prev] in (123, 44):  # '{' or ','
                cur = pos + len(key)
                while cur < hi and body[cur] in _WS_BYTES:
                    cur += 1
                if cur < hi and body[cur] == 58:  # ':'
                    cur += 1
                    while cur < hi and body[cur] in _WS_BYTES:
                        cur += 1
                    if cur < hi and body[cur] == 34:  # '"'
                        val_start = cur + 1
                        val_end = body.find(b'"', val_start, hi)
                        if val_end > val_start and body.find(b"\\", val_start, val_end) < 0:
                            return memoryview(body)[val_start:val_end]
                        return None
                    return None
            pos = body.find(key, pos + len(key), hi)
    return None


def extract_voice_key(body: bytes) -> str | None:
    """Derive a compact affinity key identifying the voice of a `/v1/audio/speech` JSON body."""
    if not body:
        return None
    ref_mv = _fast_extract_ref_slice(body)
    if ref_mv is not None:
        return _hash_ref_bytes(ref_mv)
    try:
        payload = json.loads(body)
    except (ValueError, TypeError):
        return None
    if not isinstance(payload, dict):
        return None
    ref_audio = payload.get("ref_audio") or payload.get("reference_audio")
    if isinstance(ref_audio, str) and ref_audio:
        return _hash_ref_bytes(ref_audio.encode("utf-8", "ignore"))
    voice = payload.get("voice") or payload.get("speaker")
    if isinstance(voice, str) and voice.strip():
        return f"spk:{voice.strip().lower()}"
    return None


@dataclass
class Worker:
    name: str
    url: str
    in_flight: int = 0
    name_bytes: bytes = field(init=False)
    speech_url: str = field(init=False)
    health_url: str = field(init=False)
    models_url: str = field(init=False)

    def __post_init__(self) -> None:
        self.name_bytes = self.name.encode("ascii")
        self.speech_url = f"{self.url}/v1/audio/speech"
        self.health_url = f"{self.url}/health"
        self.models_url = f"{self.url}/v1/models"


class Router:
    def __init__(
        self,
        urls: Sequence[str],
        *,
        affinity_slack: int = 1,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        if not urls:
            raise ValueError("Router requires at least one upstream worker URL")
        self.workers = [Worker(name=f"pe4-{i}", url=u.rstrip("/")) for i, u in enumerate(urls)]
        self.affinity_slack = int(affinity_slack)
        self._rr = 0
        self.affinity_hits = 0
        self.affinity_overflows = 0
        self.round_robin = 0
        # Preserve explicit httpx.AsyncClient injection for callers/tests; otherwise use a
        # lazily created aiohttp.ClientSession (C llhttp + TCP_NODELAY + keep-alive pool).
        self.client: httpx.AsyncClient | None = client
        self._session: aiohttp.ClientSession | None = None

    async def get_session(self) -> aiohttp.ClientSession:
        session = self._session
        if session is None or session.closed:
            connector = aiohttp.TCPConnector(
                limit=0,
                limit_per_host=0,
                keepalive_timeout=300.0,
                ttl_dns_cache=300,
                enable_cleanup_closed=False,
            )
            timeout = aiohttp.ClientTimeout(
                total=None, connect=10.0, sock_connect=10.0, sock_read=None
            )
            session = aiohttp.ClientSession(
                connector=connector,
                timeout=timeout,
                auto_decompress=False,
                read_bufsize=65536,
            )
            self._session = session
        return session

    def home_worker(self, voice_key: str) -> Worker:
        digest = hashlib.blake2b(voice_key.encode("utf-8"), digest_size=8).digest()
        idx = int.from_bytes(digest, "little") % len(self.workers)
        return self.workers[idx]

    def pick(self, voice_key: str | None = None) -> Worker:
        min_load = min(w.in_flight for w in self.workers)
        if voice_key is not None and self.affinity_slack >= 0:
            preferred = self.home_worker(voice_key)
            # Never let voice-affinity slack push a worker across an 8-stream NPU wave boundary
            # (e.g. 8->9 at c=32 or 16->17 at c=64) when another worker is below that boundary.
            crosses_wave = (preferred.in_flight > min_load) and (preferred.in_flight % 8 == 0)
            if not crosses_wave and preferred.in_flight <= min_load + self.affinity_slack:
                self.affinity_hits += 1
                return preferred
            self.affinity_overflows += 1
        else:
            self.round_robin += 1
        n = len(self.workers)
        for off in range(n):
            idx = (self._rr + off) % n
            if self.workers[idx].in_flight == min_load:
                self._rr = (idx + 1) % n
                return self.workers[idx]
        return self.workers[0]

    async def healthy(self) -> bool:
        if self.client is not None:
            client = self.client

            async def _check_httpx(w: Worker) -> bool:
                try:
                    r = await client.get(w.health_url, timeout=3.0)
                    return r.status_code == 200
                except httpx.HTTPError:
                    return False

            results = await asyncio.gather(*(_check_httpx(w) for w in self.workers))
            return all(results)

        session = await self.get_session()
        health_timeout = aiohttp.ClientTimeout(total=3.0)

        async def _check_aio(w: Worker) -> bool:
            try:
                async with session.get(w.health_url, timeout=health_timeout) as r:
                    await r.read()
                    return r.status == 200
            except (aiohttp.ClientError, TimeoutError, OSError):
                return False

        results = await asyncio.gather(*(_check_aio(w) for w in self.workers))
        return all(results)

    async def close(self) -> None:
        if self._session is not None and not self._session.closed:
            await self._session.close()
            self._session = None
        if self.client is not None:
            await self.client.aclose()


async def _read_asgi_body(receive: Any) -> bytes:
    msg = await receive()
    first = msg.get("body", b"")
    if not msg.get("more_body", False):
        return first
    chunks = [first] if first else []
    while True:
        msg = await receive()
        part = msg.get("body", b"")
        if part:
            chunks.append(part)
        if not msg.get("more_body", False):
            break
    if not chunks:
        return b""
    return chunks[0] if len(chunks) == 1 else b"".join(chunks)


def _extract_content_type(scope: dict[str, Any]) -> str:
    for name, value in scope.get("headers") or ():
        if name == b"content-type":
            return value.decode("latin-1")
    return "application/json"


async def _send_json_error(send: Any, status: int, message: str) -> None:
    payload = json.dumps({"error": message}).encode("utf-8")
    await send({"type": "http.response.start", "status": status, "headers": _ERR_CT_HEADERS})
    await send({"type": "http.response.body", "body": payload, "more_body": False})


class _SpeechProxyMiddleware:
    """Zero-overhead raw ASGI fast path for `POST /v1/audio/speech`.

    Bypasses FastAPI dependency resolution, Starlette Request/StreamingResponse, and
    anyio TaskGroup creation on the hot streaming path, while leaving `/health`,
    `/v1/models`, and lifespan handling on the wrapped FastAPI app.
    """

    def __init__(self, app: Any, router: Router) -> None:
        self.app = app
        self.router = router

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if (
            scope.get("type") != "http"
            or scope.get("method") != "POST"
            or scope.get("path") != _SPEECH_PATH
        ):
            await self.app(scope, receive, send)
            return

        body = await _read_asgi_body(receive)
        content_type = _extract_content_type(scope)
        voice_key = extract_voice_key(body)
        worker = self.router.pick(voice_key)
        worker.in_flight += 1

        if self.router.client is not None:
            await self._proxy_httpx(worker, body, content_type, send)
        else:
            await self._proxy_aiohttp(worker, body, content_type, send)

    async def _proxy_aiohttp(
        self,
        worker: Worker,
        body: bytes,
        content_type: str,
        send: Any,
    ) -> None:
        session = await self.router.get_session()
        resp: aiohttp.ClientResponse | None = None
        completed = False
        try:
            resp = await session.post(
                worker.speech_url,
                data=body,
                headers={"Content-Type": content_type},
            )
            if resp.status != 200:
                err = await resp.read()
                completed = True
                ct = resp.headers.get("Content-Type", "application/json").encode("latin-1")
                status = resp.status
                await send(
                    {
                        "type": "http.response.start",
                        "status": status,
                        "headers": [(b"content-type", ct)],
                    }
                )
                await send({"type": "http.response.body", "body": err, "more_body": False})
                return

            ct_raw = resp.headers.get("Content-Type")
            ct_bytes = ct_raw.encode("latin-1") if ct_raw else _DEFAULT_AUDIO_CT_BYTES
            await send(
                {
                    "type": "http.response.start",
                    "status": 200,
                    "headers": [
                        (b"content-type", ct_bytes),
                        (b"x-worker", worker.name_bytes),
                    ],
                }
            )
            async for chunk in resp.content.iter_any():
                if chunk:
                    await send({"type": "http.response.body", "body": chunk, "more_body": True})
            completed = True
            await send({"type": "http.response.body", "body": b"", "more_body": False})
        except (aiohttp.ClientError, OSError) as exc:
            if resp is None:
                await _send_json_error(send, 502, f"{worker.name}: {exc}")
            else:
                raise
        finally:
            if resp is not None:
                if completed:
                    resp.release()
                else:
                    resp.close()
            worker.in_flight -= 1

    async def _proxy_httpx(
        self,
        worker: Worker,
        body: bytes,
        content_type: str,
        send: Any,
    ) -> None:
        assert self.router.client is not None
        client = self.router.client
        req = client.build_request(
            "POST",
            worker.speech_url,
            content=body,
            headers={"content-type": content_type},
        )
        upstream: httpx.Response | None = None
        try:
            upstream = await client.send(req, stream=True)
            if upstream.status_code != 200:
                err = await upstream.aread()
                ct = upstream.headers.get("content-type", "application/json").encode("latin-1")
                await send(
                    {
                        "type": "http.response.start",
                        "status": upstream.status_code,
                        "headers": [(b"content-type", ct)],
                    }
                )
                await send({"type": "http.response.body", "body": err, "more_body": False})
                return

            ct_raw = upstream.headers.get("content-type")
            ct_bytes = ct_raw.encode("latin-1") if ct_raw else _DEFAULT_AUDIO_CT_BYTES
            await send(
                {
                    "type": "http.response.start",
                    "status": 200,
                    "headers": [
                        (b"content-type", ct_bytes),
                        (b"x-worker", worker.name_bytes),
                    ],
                }
            )
            async for chunk in upstream.aiter_raw():
                if chunk:
                    await send({"type": "http.response.body", "body": chunk, "more_body": True})
            await send({"type": "http.response.body", "body": b"", "more_body": False})
        except httpx.HTTPError as exc:
            if upstream is None:
                await _send_json_error(send, 502, f"{worker.name}: {exc}")
            else:
                raise
        finally:
            if upstream is not None:
                await upstream.aclose()
            worker.in_flight -= 1


def build_app(router: Router) -> FastAPI:
    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        try:
            if router.client is None:
                await router.get_session()
            yield
        finally:
            await router.close()

    app = FastAPI(title="Qwen3-TTS Multi-Worker Voice-Affinity Router", lifespan=lifespan)
    app.add_middleware(_SpeechProxyMiddleware, router=router)

    @app.get("/health")
    async def health() -> JSONResponse:
        if await router.healthy():
            return JSONResponse(
                {
                    "status": "ok",
                    "workers": len(router.workers),
                    "in_flight": {w.name: w.in_flight for w in router.workers},
                    "routing": {
                        "affinity_hits": router.affinity_hits,
                        "affinity_overflows": router.affinity_overflows,
                        "round_robin": router.round_robin,
                    },
                }
            )
        return JSONResponse({"status": "loading"}, status_code=503)

    @app.get("/v1/models")
    async def list_models() -> Response:
        worker = router.workers[0]
        if router.client is not None:
            try:
                upstream = await router.client.get(worker.models_url, timeout=10.0)
            except httpx.HTTPError as exc:
                return JSONResponse({"error": f"{worker.name}: {exc}"}, status_code=502)
            return Response(
                content=upstream.content,
                status_code=upstream.status_code,
                media_type=upstream.headers.get("content-type", "application/json"),
            )
        session = await router.get_session()
        try:
            async with session.get(
                worker.models_url, timeout=aiohttp.ClientTimeout(total=10.0)
            ) as r:
                content = await r.read()
                return Response(
                    content=content,
                    status_code=r.status,
                    media_type=r.headers.get("Content-Type", "application/json"),
                )
        except (aiohttp.ClientError, TimeoutError, OSError) as exc:
            return JSONResponse({"error": f"{worker.name}: {exc}"}, status_code=502)

    @app.post("/v1/audio/speech")
    async def audio_speech(request: Request) -> Response:
        # Fallback route (live requests are handled by _SpeechProxyMiddleware).
        body = await request.body()
        content_type = request.headers.get("content-type", "application/json")
        voice_key = extract_voice_key(body)
        worker = router.pick(voice_key)
        worker.in_flight += 1
        session = await router.get_session()
        try:
            upstream = await session.post(
                worker.speech_url,
                data=body,
                headers={"Content-Type": content_type},
            )
        except (aiohttp.ClientError, OSError) as exc:
            worker.in_flight -= 1
            return JSONResponse({"error": f"{worker.name}: {exc}"}, status_code=502)

        if upstream.status != 200:
            err = await upstream.read()
            upstream.release()
            worker.in_flight -= 1
            return Response(
                content=err,
                status_code=upstream.status,
                media_type=upstream.headers.get("Content-Type", "application/json"),
            )

        async def relay() -> AsyncIterator[bytes]:
            try:
                async for chunk in upstream.content.iter_any():
                    if chunk:
                        yield chunk
            finally:
                upstream.release()
                worker.in_flight -= 1

        return StreamingResponse(
            relay(),
            media_type=upstream.headers.get("Content-Type", "audio/pcm"),
            headers={"X-Worker": worker.name},
        )

    return app


def _bind_nodelay_socket(host: str, port: int, backlog: int = 2048) -> socket.socket:
    """Create a listening TCP socket with TCP_NODELAY enabled so accepted client
    connections inherit low-latency non-Nagle delivery on Linux."""
    infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM, flags=socket.AI_PASSIVE)
    family, socktype, proto, _, sockaddr = infos[0]
    sock = socket.socket(family, socktype, proto)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    sock.bind(sockaddr)
    sock.listen(backlog)
    sock.setblocking(False)
    return sock


def main() -> None:
    p = argparse.ArgumentParser(
        description="Qwen3-TTS multi-worker voice-affinity streaming router"
    )
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8092)
    p.add_argument("--workers", required=True, help="Comma-separated upstream worker base URLs")
    p.add_argument(
        "--affinity-slack",
        type=int,
        default=1,
        help=(
            "Max in-flight excess over min worker load before overflowing voice affinity "
            "(-1 disables)"
        ),
    )
    args = p.parse_args()
    urls = [u.strip() for u in args.workers.split(",") if u.strip()]
    router = Router(urls, affinity_slack=args.affinity_slack)
    sock = _bind_nodelay_socket(args.host, args.port)
    config = uvicorn.Config(
        build_app(router),
        host=args.host,
        port=args.port,
        loop="auto",
        http="auto",
        log_level="warning",
        access_log=False,
        timeout_keep_alive=300,
        backlog=2048,
        date_header=False,
        server_header=False,
    )
    server = uvicorn.Server(config)
    try:
        server.run(sockets=[sock])
    finally:
        sock.close()


if __name__ == "__main__":
    main()
