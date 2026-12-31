"""Run one loopback furiosa-opt-serve process in each generic Ray Serve replica."""

from __future__ import annotations

import argparse
import atexit
import ipaddress
import os
import signal
import subprocess
import time
import tomllib
from pathlib import Path
from urllib.error import URLError
from urllib.parse import urlsplit
from urllib.request import urlopen

_HOP_BY_HOP_HEADERS = {
    "connection",
    "content-encoding",
    "content-length",
    "host",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailer",
    "transfer-encoding",
    "upgrade",
}


def _local_base_url(config_path: Path) -> str:
    with config_path.open("rb") as config_file:
        config = tomllib.load(config_file)
    bind = config.get("bind", "127.0.0.1:8000")
    parsed = urlsplit(f"http://{bind}")
    host = parsed.hostname
    if host is None:
        raise ValueError("furiosa-opt-serve config bind must be a host and port")
    try:
        is_loopback = ipaddress.ip_address(host).is_loopback
    except ValueError:
        is_loopback = host == "localhost"
    if not is_loopback or parsed.port is None:
        raise ValueError(
            "the Ray replica example requires furiosa-opt-serve to bind a loopback address"
        )
    return f"http://{parsed.netloc}"


class OptServeReplica:
    """A Ray Serve replica that owns one local opt-serve child process."""

    def __init__(
        self,
        binary: str,
        config: str,
        startup_timeout_s: float = 300.0,
    ) -> None:
        if startup_timeout_s <= 0:
            raise ValueError("startup_timeout_s must be positive")
        self._base_url = _local_base_url(Path(config).resolve())
        self._process = subprocess.Popen(
            [binary, "--config", str(Path(config).resolve())],
            stdin=subprocess.DEVNULL,
            start_new_session=True,
        )
        atexit.register(self.shutdown)
        self._wait_until_ready(startup_timeout_s)

    def _wait_until_ready(self, timeout_s: float) -> None:
        deadline = time.monotonic() + timeout_s
        ready_url = f"{self._base_url}/ready"
        while time.monotonic() < deadline:
            if self._process.poll() is not None:
                self._raise_startup_error("furiosa-opt-serve exited before becoming ready")
            try:
                with urlopen(ready_url, timeout=0.5) as response:
                    if response.status == 200:
                        return
            except (OSError, URLError):
                time.sleep(0.1)
        self._raise_startup_error(f"furiosa-opt-serve did not become ready at {ready_url}")

    def _raise_startup_error(self, message: str) -> None:
        self.shutdown()
        raise RuntimeError(message)

    async def __call__(self, request):
        import httpx
        from starlette.background import BackgroundTask
        from starlette.responses import StreamingResponse

        path = request.url.path
        if request.url.query:
            path = f"{path}?{request.url.query}"
        headers = {
            name: value
            for name, value in request.headers.items()
            if name.lower() not in _HOP_BY_HOP_HEADERS
        }
        client = httpx.AsyncClient(timeout=None)
        try:
            upstream_request = client.build_request(
                request.method,
                f"{self._base_url}{path}",
                headers=headers,
                content=await request.body(),
            )
            upstream_response = await client.send(upstream_request, stream=True)
        except Exception:
            await client.aclose()
            raise
        response_headers = {
            name: value
            for name, value in upstream_response.headers.items()
            if name.lower() not in _HOP_BY_HOP_HEADERS
        }

        async def close_upstream() -> None:
            await upstream_response.aclose()
            await client.aclose()

        return StreamingResponse(
            upstream_response.aiter_bytes(),
            status_code=upstream_response.status_code,
            headers=response_headers,
            background=BackgroundTask(close_upstream),
        )

    def shutdown(self) -> None:
        process = getattr(self, "_process", None)
        if process is not None and process.poll() is None:
            try:
                os.killpg(process.pid, signal.SIGTERM)
                process.wait(timeout=10)
            except (ProcessLookupError, subprocess.TimeoutExpired):
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                process.wait()

    def __del__(self) -> None:
        self.shutdown()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="opt-serve TOML mounted on every Ray node")
    parser.add_argument("--binary", default="furiosa-opt-serve")
    parser.add_argument("--replicas", type=int, default=1)
    parser.add_argument(
        "--npu-resource",
        required=True,
        help="Ray custom resource required by each replica",
    )
    parser.add_argument("--startup-timeout-s", type=float, default=300.0)
    args = parser.parse_args()

    from ray import serve

    actor_options = {"resources": {args.npu_resource: 1}}
    deployment = serve.deployment(
        name="furiosa-opt-serve",
        num_replicas=args.replicas,
        max_replicas_per_node=1,
        ray_actor_options=actor_options,
    )(OptServeReplica)
    serve.run(
        deployment.bind(args.binary, args.config, args.startup_timeout_s),
        route_prefix="/",
    )


if __name__ == "__main__":
    main()
