"""Start vLLM on leased chips, in this process or as a server, and stop it with its chips free."""

from __future__ import annotations

import gc
import os
import socket
import subprocess
import time
import urllib.request
from collections.abc import Generator, Mapping, Sequence
from contextlib import contextmanager, suppress
from signal import SIGKILL, SIGTERM
from typing import TYPE_CHECKING, Any, Final, TypeVar

from pydantic import JsonValue, TypeAdapter
from tests.integrations.device import Device

if TYPE_CHECKING:
    from http.client import HTTPResponse

    from pydantic import BaseModel
    from vllm import LLM


# A flag's value, where it is JSON.
JSON: Final = TypeAdapter[JsonValue](JsonValue)
Reply = TypeVar("Reply", bound="BaseModel")


def chips_for_options(options: Mapping[str, object]) -> int:
    """Derive RNGD chip count from `LLM` options: `tp * dp` plus separate draft chips."""

    def positive_int(value: object, default: int = 1) -> int:
        if isinstance(value, bool):
            return default
        if isinstance(value, int):
            return value
        if isinstance(value, str):
            return int(value)
        return default

    tp = positive_int(options.get("tensor_parallel_size"), 1)
    dp = positive_int(options.get("data_parallel_size"), 1)
    draft = 0
    spec = options.get("speculative_config")
    if isinstance(spec, Mapping) and (spec.get("method") == "draft_model" or "model" in spec):
        draft = positive_int(spec.get("draft_tensor_parallel_size"), 1)
    return tp * dp + draft


def chips_for_flags(arguments: Sequence[str]) -> int:
    """Derive RNGD chip count from `vllm serve` CLI flags."""
    parsed: dict[str, object] = {}
    items = iter(arguments)
    for token in items:
        if token in ("-tp", "--tensor-parallel-size"):
            parsed["tensor_parallel_size"] = next(items)
        elif token.startswith("--tensor-parallel-size="):
            parsed["tensor_parallel_size"] = token.split("=", 1)[1]
        elif token in ("-dp", "--data-parallel-size"):
            parsed["data_parallel_size"] = next(items)
        elif token.startswith("--data-parallel-size="):
            parsed["data_parallel_size"] = token.split("=", 1)[1]
        elif token == "--speculative-config":
            parsed["speculative_config"] = JSON.validate_json(next(items))
        elif token.startswith("--speculative-config="):
            parsed["speculative_config"] = JSON.validate_json(token.split("=", 1)[1])
    return chips_for_options(parsed)


@contextmanager
def leased_llm(*args: Any, **kwargs: Any) -> Generator[LLM]:
    """Run `vllm.LLM` on dynamically leased RNGD chips and release them after shutdown."""
    from vllm import LLM

    with Device.open(chips_for_options(kwargs)) as device, device.bind():
        llm: LLM | None = None
        try:
            llm = LLM(*args, **kwargs)
            yield llm
        finally:
            if llm is not None:
                llm.llm_engine.engine_core.shutdown()
            _ = gc.collect()


@contextmanager
def serve(arguments: list[str]) -> Generator[str]:
    """The URL of `vllm serve` with `arguments`, on leased chips until its process tree exits."""
    with Device.open(chips_for_flags(arguments)) as device:
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            port: int = probe.getsockname()[1]
        # A group of its own reaches the engine core even when it outlives the server.
        process = subprocess.Popen(
            ["vllm", "serve", *arguments, "--port", str(port)],
            process_group=0,
            env=device.env(),
        )
        url = f"http://127.0.0.1:{port}"
        deadline = time.monotonic() + 300

        def ready() -> bool:
            try:
                response: HTTPResponse = urllib.request.urlopen(f"{url}/health", timeout=5)
            except OSError:
                return False
            with response:
                return response.status == 200

        try:
            while not ready():
                assert process.poll() is None and time.monotonic() < deadline, (
                    f"vllm serve did not start (exit={process.poll()})"
                )
                time.sleep(2)
            yield url
        finally:
            stop(process, 60)


def stop(process: subprocess.Popen[bytes], timeout: float) -> None:
    """End `process` and the processes of its group: terminate them, kill those still running
    `timeout` seconds later, and wait as long again for them."""
    import psutil

    def running() -> bool:
        for member in psutil.process_iter():
            with suppress(psutil.NoSuchProcess, ProcessLookupError):
                if (
                    os.getpgid(member.pid) == process.pid
                    and member.status() != psutil.STATUS_ZOMBIE
                ):
                    return True
        return False

    for signal in (SIGTERM, SIGKILL):
        with suppress(ProcessLookupError):
            os.killpg(process.pid, signal)
        deadline = time.monotonic() + timeout
        while process.poll() is None or running():
            if time.monotonic() > deadline:
                break
            time.sleep(0.2)
        else:
            return
    raise TimeoutError(f"processes of group {process.pid} outlived SIGKILL by {timeout} s")


def post(url: str, request: BaseModel, reply: type[Reply]) -> Reply:
    """The server's answer to `request` posted to `url`, parsed as vLLM's `reply`."""
    body = request.model_dump_json(exclude_unset=True).encode()
    response: HTTPResponse = urllib.request.urlopen(
        urllib.request.Request(url, body, {"Content-Type": "application/json"}), timeout=300
    )
    with response:
        return reply.model_validate_json(response.read())
