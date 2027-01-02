"""Serve an inventory row through SGLang on leased chips, one server at a time."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap
import time
from collections.abc import Callable, Generator, Mapping, Sequence
from contextlib import ExitStack, contextmanager
from http.client import HTTPResponse
from pathlib import Path
from typing import Any, ClassVar, NamedTuple, final
from urllib.request import Request, urlopen

import pytest
from pydantic import BaseModel, ConfigDict
from tests.integrations.device import Device
from tests.integrations.inventory import INVENTORY, Row, Session

DEFAULT = INVENTORY.row("Qwen/Qwen3-0.6B")
SERVER_START_TIMEOUT_SECONDS = 180

# Encoder-only startup also loads its media checkpoint, so allow a longer warm start.
ENCODER_START_TIMEOUT_SECONDS = 600
SERVER_LOG_TAIL_BYTES = 16 * 1024
EMBEDDING_WITNESS = INVENTORY.row("Qwen/Qwen3-Embedding-0.6B")
CACHE_DTYPE = "--kv-cache-dtype"
"""The one row flag SGLang reads as vLLM does; the others select vLLM's own loading."""
TOP = 5


def install(directory: Path, name: str) -> str:
    """The `PYTHONPATH` under which each server process loads `npu/decoder/fixtures/<name>.py` as
    an SGLang plugin, which SGLang finds by the entry point of a distribution in `directory`."""
    module = Path(__file__).parent / f"npu/decoder/fixtures/{name}.py"
    (directory / module.name).symlink_to(module)
    metadata = directory / f"{name}-0.dist-info"
    metadata.mkdir()
    _ = (metadata / "METADATA").write_text(f"Metadata-Version: 2.1\nName: {name}\nVersion: 0\n")
    _ = (metadata / "entry_points.txt").write_text(
        f"[sglang.srt.plugins]\n{name} = {name}:register\n"
    )
    return os.pathsep.join(filter(None, [str(directory), os.environ.get("PYTHONPATH")]))


def served(rows: Sequence[Mapping[str, Any]]) -> list[Any]:
    """`rows` as server parameters keyed by checkpoint ID, marking quantized rows alone."""
    return [
        pytest.param(
            row,
            marks=[pytest.mark.feature(name="Quantized checkpoints (FP8, NVFP4)")]
            if row.get("quantization")
            else [],
            id=row["id"],
        )
        for row in rows
    ]


def serve_each(metafunc: pytest.Metafunc, rows: Mapping[str, Sequence[Row]]) -> None:
    """Run the accuracy test that `rows` names on its rows: one checkpoint per signature, or every
    one under `--all-models`."""
    if (served_by := rows.get(metafunc.function.__name__)) is not None:
        selected = Session.of(metafunc.config).select(served_by)
        metafunc.parametrize("server", served(selected), indirect=True)


class Shared(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True)
    kv_cache_dtype: str | None = None
    enable_prefix_caching: bool = True

    @classmethod
    def parse(cls, flags: list[str]) -> Shared:
        values: dict[str, str | bool] = {}
        arguments = iter(flags)
        for flag in arguments:
            if not flag.startswith("--"):
                continue
            name, separator, value = flag[2:].partition("=")
            enabled = not name.startswith("no-")
            name = name.removeprefix("no-").replace("-", "_")
            if name not in cls.model_fields:
                continue
            field = cls.model_fields[name]
            values[name] = (
                enabled if field.annotation is bool else value if separator else next(arguments)
            )
        return cls.model_validate(values)

    def flags(self) -> list[str]:
        return [
            *([CACHE_DTYPE, self.kv_cache_dtype] if self.kv_cache_dtype is not None else []),
            *([] if self.enable_prefix_caching else ["--disable-radix-cache"]),
        ]


def shared(flags: list[str]) -> list[str]:
    return Shared.parse(flags).flags()


@pytest.fixture(scope="session")
def plugin(tmp_path_factory: pytest.TempPathFactory) -> None:
    """SGLang's plugin loader registers the furiosa platform, worker and hooks in a new interpreter,
    as each server process loads them; SGLang only logs a plugin or hook that fails to apply."""
    script = textwrap.dedent(
        """
        from sglang.srt.plugins import load_plugins
        from sglang.srt.plugins.hook_registry import HookRegistry
        load_plugins()
        from sglang.srt.managers import tp_worker
        from sglang.srt.platforms import current_platform
        from furiosa_opt_sglang.platform import Platform
        from furiosa_opt_sglang.worker import Worker
        assert isinstance(current_platform, Platform), current_platform
        assert tp_worker.TpModelWorker is Worker, tp_worker.TpModelWorker
        assert HookRegistry._hooks.keys() <= HookRegistry._patched, HookRegistry._patched
        """
    )
    loader = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        check=False,
        # The servers also start in an empty directory, so both import the same plugin.
        cwd=tmp_path_factory.mktemp("loader"),
    )
    assert loader.returncode == 0, loader.stderr


def chips_for_flags(flags: Sequence[str]) -> int:
    """Derive RNGD chip count from SGLang launch flags: `tp * dp`."""
    tp = dp = 1
    items = iter(flags)
    for token in items:
        if token in ("--tp-size", "--tensor-parallel-size"):
            tp = int(next(items))
        elif token.startswith(("--tp-size=", "--tensor-parallel-size=")):
            tp = int(token.split("=", 1)[1])
        elif token in ("--dp-size", "--data-parallel-size"):
            dp = int(next(items))
        elif token.startswith(("--dp-size=", "--data-parallel-size=")):
            dp = int(token.split("=", 1)[1])
    return tp * dp


class Live(NamedTuple):
    """A started server, the function that sends it requests, and its chip-lease stack."""

    process: subprocess.Popen[bytes]
    send: Callable[..., HTTPResponse]
    lease: ExitStack


@final
class Chips:
    """The chips the tests serve on, held by one server at a time: starting a server stops the one
    before it, releases its chip lease, and leases fresh chips for the new topology."""

    def __init__(self) -> None:
        self._live: Live | None = None

    @contextmanager
    def serve(
        self, tmp_path_factory: pytest.TempPathFactory, row: dict[str, Any]
    ) -> Generator[Callable[..., HTTPResponse], None, None]:
        """Serve an inventory row on dynamically leased chips for this scope."""
        cwd = tmp_path_factory.mktemp("sglang")
        log = cwd / "server.log"
        process, url, stack = self.start(row, cwd, log)

        def send(
            path: str, body: dict[str, object] | None = None, timeout: float = 60
        ) -> HTTPResponse:
            return urlopen(
                Request(
                    url + path,
                    data=json.dumps(body).encode() if body is not None else None,
                    headers={"Content-Type": "application/json"},
                ),
                timeout=timeout,
            )

        self._live = Live(process, send, stack)
        try:
            timeout = (
                ENCODER_START_TIMEOUT_SECONDS
                if row.get("task") == "encoder"
                else SERVER_START_TIMEOUT_SECONDS
            )
            deadline = time.monotonic() + timeout
            while True:
                exit_code = process.poll()
                timed_out = time.monotonic() >= deadline
                if exit_code is not None or timed_out:
                    with log.open("rb") as server_log:
                        server_log.seek(0, os.SEEK_END)
                        log_size = server_log.tell()
                        server_log.seek(max(0, log_size - SERVER_LOG_TAIL_BYTES))
                        log_tail = server_log.read().decode("utf-8", errors="replace")
                    reason = (
                        f"SGLang exited with code {exit_code}"
                        if exit_code is not None
                        else f"SGLang did not become healthy within {timeout}s"
                    )
                    omitted = (
                        "[earlier server log omitted]\n" if log_size > SERVER_LOG_TAIL_BYTES else ""
                    )
                    pytest.fail(f"{reason}; server log {log}:\n{omitted}{log_tail}")
                try:
                    with urlopen(url + "/health", timeout=1) as response:
                        if response.status == 200:
                            break
                except OSError:
                    time.sleep(0.1)
            yield send
        finally:
            if self.holds(send):
                self.stop()

    def refusal(self, tmp_path_factory: pytest.TempPathFactory, row: dict[str, Any]) -> str:
        """The log of a server for `row` that exits before it serves."""
        cwd = tmp_path_factory.mktemp("sglang")
        log = cwd / "server.log"
        process, _, stack = self.start(row, cwd, log)
        try:
            _ = process.wait(timeout=300)
        finally:
            try:
                self.end(process)
            finally:
                stack.close()
        return log.read_text()

    def holds(self, send: Callable[..., HTTPResponse]) -> bool:
        return self._live is not None and self._live.send is send

    def start(
        self, row: dict[str, Any], cwd: Path, log: Path | None = None
    ) -> tuple[subprocess.Popen[bytes], str, ExitStack]:
        """Stop any live server, lease chips for `row`, and start SGLang in `cwd`."""
        from sglang.srt.utils.network import get_free_port

        self.stop()
        flags = list(row.get("flags", []))
        stack = ExitStack()
        try:
            device = stack.enter_context(Device.open(chips_for_flags(flags)))
            embedding = row["task"] == "embedding"
            pooling = embedding or row["task"] == "classification"
            encoder = row["task"] == "encoder"
            port = get_free_port()
            with ExitStack() as io:
                output = io.enter_context(log.open("w")) if log is not None else None
                process = subprocess.Popen(
                    [
                        sys.executable,
                        "-m",
                        "sglang.launch_server",
                        "--model-path",
                        row["id"],
                        *(["--revision", row["revision"]] if "revision" in row else []),
                        *(["--is-embedding"] if pooling else []),
                        # SGLang serves `dimensions` only for Matryoshka embeddings, and its
                        # `--language-model-only` refuses most multimodal architectures, so a
                        # checkpoint serves its text model through the config.
                        "--json-model-override-args",
                        json.dumps(
                            {}
                            if encoder
                            else {"is_matryoshka": True}
                            if embedding
                            else {"language_model_only": True}
                        ),
                        *shared(row.get("serve", [])),
                        *(["--disable-radix-cache"] if row.get("disable_radix_cache") else []),
                        # Small budgets prefill prompts in chunks and batch two requests.
                        "--context-length",
                        "128",
                        "--chunked-prefill-size",
                        "32",
                        "--max-running-requests",
                        "2",
                        "--host",
                        "127.0.0.1",
                        "--port",
                        str(port),
                        *flags,
                    ],
                    stdout=output,
                    stderr=subprocess.STDOUT if output is not None else None,
                    cwd=cwd,
                    env=device.env(os.environ | row.get("env", {})),
                )
        except BaseException:
            stack.close()
            raise
        return process, f"http://127.0.0.1:{port}", stack

    def stop(self) -> None:
        if self._live is not None:
            live = self._live
            self._live = None
            try:
                self.end(live.process)
            finally:
                live.lease.close()

    @staticmethod
    def end(process: subprocess.Popen[bytes]) -> None:
        """Stop `process` and the scheduler processes that hold its chips."""
        import psutil
        from sglang.srt.utils import kill_process_tree

        if process.poll() is None:
            children = psutil.Process(process.pid).children(recursive=True)
            kill_process_tree(process.pid)
            _ = psutil.wait_procs(children, timeout=30)
        _ = process.wait(timeout=10)


@pytest.fixture(scope="session")
def chips(plugin: None) -> Generator[Chips, None, None]:
    del plugin
    held = Chips()
    yield held
    held.stop()


@final
class Server:
    """A served inventory row and the callable that sends it JSON requests."""

    def __init__(
        self,
        row: Mapping[str, object],
        send: Callable[[str, dict[str, object] | None], HTTPResponse],
    ) -> None:
        self.row: Mapping[str, object] = row
        self._send = send

    def __call__(self, path: str, body: Mapping[str, object] | None = None) -> HTTPResponse:
        return self._send(path, dict(body) if body is not None else None)


@pytest.fixture(scope="module")
def server(
    tmp_path_factory: pytest.TempPathFactory, chips: Chips, request: pytest.FixtureRequest
) -> Generator[Server, None, None]:
    """Serve one inventory row and yield a handle exposing its row and JSON request callable.

    `request.param` is the row, optionally with `disable_radix_cache` and SGLang `flags` that
    override the defaults; tests that pass none share a Qwen3-0.6B server. The row's flags that
    mean the same in SGLang are passed on; the task flags are vLLM's. A test that starts its own
    server stops this one, which starts again for the next request.
    """
    row = getattr(request, "param", DEFAULT)
    with ExitStack() as stack:
        live = stack.enter_context(chips.serve(tmp_path_factory, row))

        def send(path: str, body: dict[str, object] | None = None) -> HTTPResponse:
            nonlocal live
            if not chips.holds(live):
                live = stack.enter_context(chips.serve(tmp_path_factory, row))
            return live(path, body)

        yield Server(row, send)
