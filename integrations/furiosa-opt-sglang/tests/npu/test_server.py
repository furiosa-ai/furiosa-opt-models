"""SGLang's HTTP server returns the checkpoint's answer with its scheduling and caching intact.

Tests run on the checkpoints in the inventory, so a new row is tested without editing
a test.
"""

import json
import os
import subprocess
import sys
import textwrap
import time
import uuid
from collections.abc import Callable, Generator, Mapping, Sequence
from contextlib import ExitStack, contextmanager
from http.client import HTTPResponse
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar, Final, NamedTuple, NotRequired, final
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest
from integrations.conftest import INVENTORY, Device, Session
from pydantic import BaseModel, ConfigDict, TypeAdapter, with_config

# Pydantic parses only this module's TypedDict before Python 3.12.
from typing_extensions import TypedDict

if TYPE_CHECKING:
    import torch


DEFAULT = INVENTORY.row("Qwen/Qwen3-0.6B")
SERVER_START_TIMEOUT_SECONDS = 180
# Encoder-only startup also loads its media checkpoint, so allow a longer warm start.
ENCODER_START_TIMEOUT_SECONDS = 600
SERVER_LOG_TAIL_BYTES = 16 * 1024
ENCODERS = [
    pytest.param(
        {
            "id": "unsloth/gemma-4-12b-it-NVFP4",
            "revision": INVENTORY.revisions["unsloth/gemma-4-12b-it-NVFP4"],
            "task": "encoder",
            "flags": ["--encoder-only"],
        },
        id="gemma4",
    )
]
TEXT_ALL = INVENTORY.task("text")
EMBEDDING_ALL = INVENTORY.task("embedding")
EMBEDDING_WITNESS = INVENTORY.row("Qwen/Qwen3-Embedding-0.6B")
RERANKING = INVENTORY.task("reranking")
CLASSIFICATION = INVENTORY.task("classification")
GEMMA4_MEDIA = {
    "id": "unsloth/gemma-4-12b-it-NVFP4",
    "revision": "b1f649734b34aa5575b03d186abd1b9be3d0d5c4",
    "task": "multimodal",
    "multimodal": True,
    "context_length": 4096,
    "chunked_prefill_size": 512,
}
MEDIA_REQUESTS = [
    pytest.param(
        "image_data",
        "https://vllm-public-assets.s3.us-west-2.amazonaws.com/vision_model_images/stop_sign.jpg",
        "What is shown in this image? Answer briefly.",
        id="image",
    ),
    pytest.param(
        "video_data",
        "https://huggingface.co/datasets/raushan-testing-hf/videos-test/resolve/main/sample_demo_1.mp4",
        "What happens in this video? Answer briefly.",
        id="video",
    ),
    pytest.param(
        "audio_data",
        "https://vllm-public-assets.s3.us-west-2.amazonaws.com/multimodal_asset/mary_had_lamb.ogg",
        "Transcribe this audio.",
        id="audio",
    ),
]
WATERMARK_KEY = "0x5eed"
WATERMARKED = DEFAULT | {
    "flags": [
        "--enable-watermark",
        "--watermark-config",
        json.dumps({"key": WATERMARK_KEY}),
        "--context-length",
        "1024",
    ]
}
PROCESSING = DEFAULT | {"flags": ["--enable-custom-logit-processor"]}
# Parsers split a chat answer into tool calls and reasoning; a chat with tools exceeds 128 tokens.
PARSING = INVENTORY.row("Qwen/Qwen3-1.7B") | {
    "flags": [
        "--tool-call-parser",
        "qwen25",
        "--reasoning-parser",
        "qwen3",
        "--context-length",
        "1024",
    ]
}
PROMPTS = ["The capital of France is Paris. " * 5, "What is a compiler?"]
CACHE_DTYPE = "--kv-cache-dtype"
"""The one row flag SGLang reads as vLLM does; the others select vLLM's own loading."""
TOP = 5


def pytest_generate_tests(metafunc: pytest.Metafunc) -> None:
    """Accuracy tests serve one checkpoint per signature, or every one under `--all-models`."""
    rows = {
        "test_greedy_matches": TEXT_ALL,
        "test_embeddings_match_transformers": EMBEDDING_ALL,
    }.get(metafunc.function.__name__)
    if rows is not None:
        selected = Session.of(metafunc.config).select(rows)
        metafunc.parametrize("server", served(selected), indirect=True)


def served(rows: Sequence[Mapping[str, Any]]) -> list[Any]:
    """`rows` as server parameters keyed by checkpoint ID, marking quantized rows alone."""
    return [
        pytest.param(
            row,
            marks=[pytest.mark.feature("Quantized checkpoints (FP8, NVFP4)")]
            if row.get("quantization")
            else [],
            id=row["id"],
        )
        for row in rows
    ]


class Shared(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True)
    kv_cache_dtype: str | None = None
    enable_prefix_caching: bool = True

    @classmethod
    def parse(cls, flags: list[str]) -> "Shared":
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


@pytest.fixture(scope="session", autouse=True)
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
                if row.get("task") in {"encoder", "multimodal"}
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
        self, row: dict[str, Any], cwd: Path, log: Path, device: Device | None = None
    ) -> tuple[subprocess.Popen[bytes], str, ExitStack]:
        """Stop any live server, then start SGLang from `cwd` with output logged to `log`."""
        from sglang.srt.utils.network import get_free_port

        self.stop()
        flags = list(row.get("flags", []))
        stack = ExitStack()
        try:
            device = device or stack.enter_context(Device.open(chips_for_flags(flags)))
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
                        *(["--revision", row["revision"]] if row.get("revision") else []),
                        *(["--is-embedding"] if pooling else []),
                        # SGLang serves `dimensions` only for Matryoshka embeddings, and its
                        # `--language-model-only` refuses most multimodal architectures, so a
                        # checkpoint serves its text model through the config.
                        "--json-model-override-args",
                        json.dumps(
                            {}
                            if encoder or row.get("multimodal")
                            else {"is_matryoshka": True}
                            if embedding
                            else {"language_model_only": True}
                        ),
                        *shared(row.get("serve", [])),
                        *(["--disable-radix-cache"] if row.get("disable_radix_cache") else []),
                        # Small budgets prefill prompts in chunks and batch two requests.
                        "--context-length",
                        str(row.get("context_length", 128)),
                        "--chunked-prefill-size",
                        str(row.get("chunked_prefill_size", 32)),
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
def chips() -> Generator[Chips, None, None]:
    held = Chips()
    yield held
    held.stop()


@pytest.mark.feature("Disaggregated encoder and encoder caches")
@pytest.mark.parametrize("row", ENCODERS)
def test_encoder_only_server_passes_media_health_check(
    tmp_path_factory: pytest.TempPathFactory, chips: Chips, row: dict[str, object]
) -> None:
    """SGLang loads each registered engine media producer through its encoder-only service."""
    with chips.serve(tmp_path_factory, row):
        pass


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


@pytest.mark.parametrize(("field", "media", "text"), MEDIA_REQUESTS)
@pytest.mark.feature("Multimodal inputs (images, video, audio)")
def test_gemma4_consumes_media_and_generates_text(
    tmp_path_factory: pytest.TempPathFactory,
    chips: Chips,
    field: str,
    media: str,
    text: str,
) -> None:
    """A real Gemma 4 decoder step consumes each media input and returns a token."""
    with chips.serve(tmp_path_factory, GEMMA4_MEDIA) as send:
        with send(
            "/generate",
            {
                "text": text,
                field: media,
                "sampling_params": {"temperature": 0, "max_new_tokens": 1, "ignore_eos": True},
            },
            timeout=600,
        ) as response:
            result = json.load(response)

    assert len(result["output_ids"]) == 1


@pytest.mark.feature("Disaggregated encoder and encoder caches")
@pytest.mark.feature("Multimodal inputs (images, video, audio)")
def test_gemma4_epd_producer_rows_reach_language_only_consumer(
    tmp_path_factory: pytest.TempPathFactory, chips: Chips
) -> None:
    """EPD transfers each Gemma media modality to the engine-backed language-only decoder."""
    encoder_log = tmp_path_factory.mktemp("sglang-epd-encoder") / "server.log"
    consumer_log = tmp_path_factory.mktemp("sglang-epd-consumer") / "server.log"
    encoder = GEMMA4_MEDIA | {
        "task": "encoder",
        "flags": ["--encoder-only", "--encoder-transfer-backend", "zmq_to_scheduler"],
    }
    consumer_flags = ["--language-only", "--encoder-transfer-backend", "zmq_to_scheduler"]
    consumer = GEMMA4_MEDIA | {"flags": consumer_flags}

    def log_tail(path: Path) -> str:
        with path.open("rb") as stream:
            stream.seek(0, os.SEEK_END)
            stream.seek(max(0, stream.tell() - SERVER_LOG_TAIL_BYTES))
            return stream.read().decode("utf-8", errors="replace")

    def wait_ready(process: subprocess.Popen[bytes], url: str, log: Path) -> None:
        deadline = time.monotonic() + ENCODER_START_TIMEOUT_SECONDS
        while True:
            if process.poll() is not None or time.monotonic() >= deadline:
                pytest.fail(f"SGLang EPD server did not start; see {log}")
            try:
                with urlopen(url + "/health", timeout=1) as response:
                    if response.status == 200:
                        return
            except OSError:
                time.sleep(0.1)

    # Release any retained single-chip server before requesting the paired lease.
    chips.stop()
    with Device.open(2) as lease:
        encoder_device = Device((lease.chips[0],))
        consumer_device = Device((lease.chips[1],))
        encoder_process: subprocess.Popen[bytes] | None = None
        consumer_process: subprocess.Popen[bytes] | None = None
        encoder_stack = ExitStack()
        consumer_stack = ExitStack()
        try:
            encoder_process, encoder_url, encoder_stack = chips.start(
                encoder, encoder_log.parent, encoder_log, encoder_device
            )
            consumer_flags.extend(["--encoder-urls", encoder_url])
            consumer_process, consumer_url, consumer_stack = chips.start(
                consumer, consumer_log.parent, consumer_log, consumer_device
            )
            wait_ready(encoder_process, encoder_url, encoder_log)
            wait_ready(consumer_process, consumer_url, consumer_log)
            for request in MEDIA_REQUESTS:
                field, media, text = request.values
                try:
                    with urlopen(
                        Request(
                            consumer_url + "/generate",
                            data=json.dumps(
                                {
                                    "text": text,
                                    field: media,
                                    "sampling_params": {
                                        "temperature": 0,
                                        "max_new_tokens": 1,
                                        "ignore_eos": True,
                                    },
                                }
                            ).encode(),
                            headers={"Content-Type": "application/json"},
                        ),
                        timeout=600,
                    ) as response:
                        result = json.load(response)
                except HTTPError as error:
                    body = error.read(SERVER_LOG_TAIL_BYTES).decode("utf-8", errors="replace")
                    pytest.fail(
                        f"Gemma 4 EPD {field} returned HTTP {error.code}: {body}\n"
                        f"encoder log {encoder_log}:\n{log_tail(encoder_log)}\n"
                        f"consumer log {consumer_log}:\n{log_tail(consumer_log)}",
                        pytrace=False,
                    )
                assert len(result["output_ids"]) == 1
        finally:
            if consumer_process is not None:
                chips.end(consumer_process)
            if encoder_process is not None:
                chips.end(encoder_process)
            consumer_stack.close()
            encoder_stack.close()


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


@pytest.mark.parametrize(
    ("flags", "kept"),
    [
        (
            ["--kv-cache-dtype", "fp8_e4m3", "--tokenizer-mode", "mistral"],
            ["--kv-cache-dtype", "fp8_e4m3"],
        ),
        (["--config-format", "hf", "--kv-cache-dtype=fp8_e4m3"], ["--kv-cache-dtype", "fp8_e4m3"]),
        (["--language-model-only", "--config-format", "hf"], []),
        (["--no-enable-prefix-caching"], ["--disable-radix-cache"]),
        (["--no-enable-prefix-caching", "--enable-prefix-caching"], []),
    ],
    ids=["split", "joined", "absent", "disabled", "last-choice"],
)
def test_translates_shared_options(flags: list[str], kept: list[str]) -> None:
    assert shared(flags) == kept


@pytest.mark.parametrize(
    "server",
    [DEFAULT | {"flags": ["--dp-size", "2", "--load-balance-method", "round_robin"]}],
    indirect=True,
    ids=["dp2"],
)
@pytest.mark.feature("Data parallelism")
def test_replicas_answer_alike(server: Callable[..., HTTPResponse]) -> None:
    """Two data-parallel replicas, each on its own chip and taking requests in turn, answer one
    prompt with the same greedy tokens."""
    params = {"temperature": 0, "max_new_tokens": 8, "ignore_eos": True}
    answers = []
    for _ in range(2):
        body = {"text": "The capital of France is", "sampling_params": params}
        with server("/generate", body) as response:
            answers.append(json.load(response)["output_ids"])
    assert answers[0] == answers[1]


NGRAM = ("--speculative-algorithm", "NGRAM", "--speculative-ngram-max-bfs-breadth", "1")
STANDALONE = ("--speculative-algorithm", "STANDALONE", "--speculative-draft-model-path")


SPEC_REPEATED: Final = "Repeat: red blue red blue red blue"
SPEC_LONG: Final = "Explain briefly. " * 24 + "The capital of France is"


@pytest.fixture(scope="module")
def speculative_baseline(
    tmp_path_factory: pytest.TempPathFactory, chips: Chips
) -> tuple[list[tuple[list[str], int]], list[list[list[int]]]]:
    """Ordinary greedy answers for the speculative parity requests, computed once per module."""
    with chips.serve(tmp_path_factory, DEFAULT) as send:
        with send("/v1/tokenize", {"prompt": SPEC_LONG}) as response:
            length = len(json.load(response)["tokens"])
        # The context holds 128 tokens; the last request's final chains run out of room.
        requests = [
            ([SPEC_REPEATED, "The capital of France is"], 16),
            ([SPEC_LONG], 128 - length),
        ]
        expected: list[list[list[int]]] = []
        for texts, tokens in requests:
            body = {"text": texts, "sampling_params": {"temperature": 0, "max_new_tokens": tokens}}
            with send("/generate", body) as response:
                expected.append([item["output_ids"] for item in json.load(response)])
    return requests, expected


@pytest.mark.parametrize("algorithm", ["ngram", "standalone"])
@pytest.mark.feature("Speculative decoding (ngram, suffix, draft model)")
def test_speculative_parity(
    tmp_path_factory: pytest.TempPathFactory,
    chips: Chips,
    speculative_baseline: tuple[list[tuple[list[str], int]], list[list[list[int]]]],
    algorithm: str,
) -> None:
    """Speculation accepts drafts and returns the greedy tokens of ordinary generation, for a batch
    of requests of different lengths and up to the context's last token."""
    requests, expected = speculative_baseline
    # TODO(upstream): SGLang's speculative_hook reads draft config without revision; pass snapshot.
    flags = (
        [*NGRAM, "--speculative-num-draft-tokens", "4"]
        if algorithm == "ngram"
        else [*STANDALONE, INVENTORY.snapshot("Qwen/Qwen3-0.6B")]
    )
    with chips.serve(tmp_path_factory, DEFAULT | {"flags": flags}) as send:
        answers = []
        for texts, tokens in requests:
            body = {"text": texts, "sampling_params": {"temperature": 0, "max_new_tokens": tokens}}
            with send("/generate", body) as response:
                answers.append(json.load(response))
    assert [[item["output_ids"] for item in answer] for answer in answers] == expected
    assert max(item["meta_info"]["spec_accept_length"] for answer in answers for item in answer) > 1


@pytest.mark.parametrize(
    ("row", "draft", "requirement"),
    [
        pytest.param(
            DEFAULT,
            "mistralai/Mistral-7B-v0.1",
            "speculative_draft_model_path requires the target's token-to-id mapping",
            id="draft-tokenizer",
        ),
        pytest.param(
            EMBEDDING_WITNESS | {"flags": list(NGRAM)},
            None,
            "speculative_algorithm requires a causal attention language model",
            id="embedding-target",
        ),
    ],
)
@pytest.mark.feature("Speculative decoding (ngram, suffix, draft model)")
def test_refuses_checkpoints(
    tmp_path_factory: pytest.TempPathFactory,
    chips: Chips,
    row: dict[str, Any],
    draft: str | None,
    requirement: str,
) -> None:
    """A draft or target checkpoint speculation cannot serve stops the server with the reason."""
    if draft is not None:
        row = row | {"flags": [*STANDALONE, INVENTORY.snapshot(draft)]}
    assert f"furiosa-opt-sglang {requirement}" in chips.refusal(tmp_path_factory, row)


GREEDY = "serves only greedy decoding, without logprobs or logit changes"


@pytest.mark.parametrize(
    ("body", "requirement"),
    [
        pytest.param(
            {"sampling_params": {"temperature": 0.8}},
            f"requires temperature 0 or top_k 1: {GREEDY}",
            marks=pytest.mark.feature("Sampling, logprobs and logit controls", when="unsupported"),
            id="sampling",
        ),
        pytest.param(
            {"sampling_params": {"temperature": 0, "frequency_penalty": 0.2}},
            GREEDY,
            marks=pytest.mark.feature("Sampling, logprobs and logit controls", when="unsupported"),
            id="penalty",
        ),
        # SGLang biases the scores of a request given any logit bias, even an empty one.
        pytest.param(
            {"sampling_params": {"temperature": 0, "logit_bias": {}}},
            GREEDY,
            marks=pytest.mark.feature("Sampling, logprobs and logit controls", when="unsupported"),
            id="empty-bias",
        ),
        pytest.param(
            {"sampling_params": {"temperature": 0, "regex": " (Paris|Rome)"}},
            GREEDY,
            marks=pytest.mark.feature("Structured outputs", when="unsupported"),
            id="grammar",
        ),
        pytest.param(
            {"sampling_params": {"temperature": 0}, "return_logprob": True},
            GREEDY,
            marks=pytest.mark.feature("Sampling, logprobs and logit controls", when="unsupported"),
            id="logprobs",
        ),
    ],
)
@pytest.mark.feature("Text generation")
def test_refuses_scored_requests(
    server: Callable[..., HTTPResponse], body: dict[str, object], requirement: str
) -> None:
    """A request that reads scores, which the engine's calls do not return, fails alone with the
    reason, and the server goes on answering greedy requests."""
    prompt = {"text": "The capital of France is"}
    with pytest.raises(HTTPError) as error:
        server("/generate", prompt | body)
    assert error.value.code == 400
    assert json.load(error.value)["error"]["message"] == f"furiosa-opt-sglang {requirement}"
    greedy = {"sampling_params": {"temperature": 0, "max_new_tokens": 1}}
    with server("/generate", prompt | greedy) as response:
        assert "Paris" in json.load(response)["text"]


@pytest.mark.parametrize(
    ("row", "requirement"),
    [
        pytest.param(
            DEFAULT | {"flags": ["--enable-watermark"]},
            "serves no watermarking, which samples from scores the engine does not return",
            marks=pytest.mark.feature("Watermarking", when="unsupported"),
            id="watermark",
        ),
        pytest.param(
            DEFAULT | {"serve": [CACHE_DTYPE, "fp8_e4m3"]},
            "kv_cache: unsupported, every implementation caches keys and values in BF16",
            marks=pytest.mark.feature("FP8 KV cache", when="unsupported"),
            id="fp8-cache",
        ),
        *(
            pytest.param(
                row,
                "ForSequenceClassification is no served decoder",
                marks=pytest.mark.feature(
                    "Classification and rewards from a score head", when="unsupported"
                ),
                id="score-head",
            )
            for row in CLASSIFICATION
        ),
        pytest.param(
            DEFAULT | {"flags": ["--tp-size", "2"]},
            "chips: unsupported, every implementation runs on one chip",
            marks=pytest.mark.feature(
                "Tensor parallelism over a compiled chip count", when="unsupported"
            ),
            id="tensor-parallel",
        ),
        # A checkpoint of a family the engine lists no model of, refused with the engine's reason.
        pytest.param(
            {
                "id": "hf-internal-testing/tiny-random-MambaForCausalLM",
                "revision": INVENTORY.revisions["hf-internal-testing/tiny-random-MambaForCausalLM"],
                "task": "text",
            },
            "MambaForCausalLM: unsupported, no model type is implemented",
            id="recurrent",
        ),
    ],
)
def test_refuses_at_startup(
    tmp_path_factory: pytest.TempPathFactory,
    chips: Chips,
    row: dict[str, object],
    requirement: str,
) -> None:
    """An option or checkpoint the plugin cannot serve yet stops the server with the reason."""
    assert f"furiosa-opt-sglang {requirement}" in chips.refusal(tmp_path_factory, row)


@pytest.mark.feature("Long contexts, up to the compiled window")
def test_bounds_context_by_the_window(
    tmp_path_factory: pytest.TempPathFactory, chips: Chips, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A context one position past the decoder's window stops the server, naming the window, even
    where SGLang allows a context past the checkpoint's own; the window itself serves."""
    monkeypatch.setenv("SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN", "1")
    # Qwen3-0.6B's decoder is compiled for 131072 positions.
    past = DEFAULT | {"flags": ["--context-length", "131073"]}
    log = chips.refusal(tmp_path_factory, past)
    assert "furiosa-opt-sglang requires context_length at most 131072" in log
    body = {
        "text": "The capital of France is",
        "sampling_params": {"temperature": 0, "max_new_tokens": 1},
    }
    whole = DEFAULT | {"flags": ["--context-length", "131072"]}
    with chips.serve(tmp_path_factory, whole) as send, send("/generate", body) as response:
        assert "Paris" in json.load(response)["text"]


@pytest.mark.parametrize(
    "server",
    [
        pytest.param(DEFAULT, id=DEFAULT["id"]),
        # Deterministic inference keeps the radix cache, whose prefixes a batch-invariant load reads
        # as it wrote them.
        pytest.param(
            DEFAULT | {"flags": ["--enable-deterministic-inference"]},
            id="deterministic",
            marks=pytest.mark.feature("Batch invariance"),
        ),
    ],
    indirect=True,
)
@pytest.mark.feature("Automatic prefix caching")
def test_prefix_cache(server: Callable[..., HTTPResponse]) -> None:
    prompt = "Explain briefly. " * 20 + "The capital of France is"
    body = {"text": prompt, "sampling_params": {"temperature": 0, "max_new_tokens": 4}}
    with server("/generate", body) as response:
        first = json.load(response)
    with server("/generate", body) as response:
        second = json.load(response)
    assert second["output_ids"] == first["output_ids"]
    assert second["meta_info"]["cached_tokens"] > 0


@pytest.mark.feature("Text generation")
def test_greedy_matches(server: Server, pytestconfig: pytest.Config) -> None:
    """Greedy token output agrees with the reference within BF16 top-score rounding."""
    from integrations.reference import GreedyCache, Reference
    from transformers import AutoConfig, AutoTokenizer

    checkpoint = server.row["id"]
    revision = server.row.get("revision")
    assert isinstance(checkpoint, str)
    assert revision is None or isinstance(revision, str)
    config = AutoConfig.from_pretrained(checkpoint, revision=revision)
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, revision=revision)
    prompt_ids: list[int] = tokenizer(Reference.render(tokenizer, Reference.QUESTION)).input_ids
    body = {
        "input_ids": prompt_ids,
        "sampling_params": {"temperature": 0, "max_new_tokens": 4, "ignore_eos": True},
    }
    with server("/generate", body) as response:
        generated: list[int] = json.load(response)["output_ids"]
    assert len(generated) == 4
    GreedyCache.of(Session.of(pytestconfig)).verify(
        checkpoint,
        prompt_ids,
        generated,
        revision=revision,
        load_reference=lambda: Reference.load(checkpoint, config, revision=revision),
    )


# A device pool that one request and its answer mostly fill.
SMALL: Final = ("--max-total-tokens", "128")
# A host tier twice the device pool, by SGLang's own hierarchical cache options.
HIERARCHICAL: Final = ("--enable-hierarchical-cache", "--hicache-ratio", "2")
PAGE: Final = 16
# Whose home and hobby each prompt asks about; the first prompt ends inside a page, so a hit on
# either tier leaves the same tokens to compute.
NOTES: Final = (
    (("Dmitri", "Kyiv", "painting"), ("Esra", "Izmir", "cycling"), ("Femi", "Lagos", "drumming")),
    (("Alice", "Paris", "the violin"), ("Bruno", "Lima", "chess"), ("Chen", "Oslo", "rowing")),
    (("Gita", "Pune", "hiking"), ("Hugo", "Lyon", "baking"), ("Ines", "Porto", "surfing")),
)


@with_config(ConfigDict(extra="forbid"))
class Tiers(TypedDict):
    """The cached prompt tokens SGLang found on each tier of its hierarchical cache."""

    device: int
    host: int


class Meta(TypedDict):
    cached_tokens: int
    # None for a prompt none of whose tokens SGLang found cached.
    cached_tokens_details: NotRequired[Tiers | None]


class Generated(TypedDict):
    output_ids: list[int]
    meta_info: Meta


@with_config(ConfigDict(extra="forbid"))
class Allocation(TypedDict):
    """A host-pool allocation, as the watcher logs it: its pages that held a copy, and those whose
    copy still ran."""

    reused: int
    running: int


GENERATED: Final = TypeAdapter(Generated)
ALLOCATION: Final = TypeAdapter(Allocation)


def ask(checkpoint: str, people: tuple[tuple[str, str, str], ...]) -> list[int]:
    """A chat question whose answer only the notes at its start hold."""
    from transformers import AutoTokenizer, PreTrainedTokenizerBase

    tokenizer = AutoTokenizer.from_pretrained(
        checkpoint, revision=INVENTORY.revisions.get(checkpoint)
    )
    assert isinstance(tokenizer, PreTrainedTokenizerBase)
    facts = " ".join(
        f"{name} lives in {city} and spends every weekend on {hobby}."
        for name, city, hobby in people
    )
    question = (
        f"Read these notes. {facts} "
        f"Where does {people[1][0]} live, and what does {people[2][0]} do on weekends?"
    )
    text = tokenizer.apply_chat_template(
        [{"role": "user", "content": question}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    assert isinstance(text, str)
    return tokenizer.encode(text, add_special_tokens=False)


def generate(
    send: Callable[[str, dict[str, object]], HTTPResponse], prompt: list[int], tokens: int = 32
) -> Generated:
    """The server's greedy answer to `prompt`, `tokens` long."""
    params = {"temperature": 0, "max_new_tokens": tokens, "ignore_eos": True}
    with send("/generate", {"input_ids": prompt, "sampling_params": params}) as response:
        return GENERATED.validate_json(response.read())


@pytest.mark.feature("KV cache offloading")
def test_reloads_evicted_prefix(
    chips: Chips,
    tmp_path_factory: pytest.TempPathFactory,
) -> None:
    """A prompt whose pages other prompts evicted from the device reloads them from host memory:
    the hierarchical cache answers it as a server without one answers from its device cache."""
    first, *others = (ask(DEFAULT["id"], people) for people in NOTES)
    cached = len(first) // PAGE * PAGE
    flags = list(SMALL)
    with chips.serve(tmp_path_factory, DEFAULT | {"flags": flags}) as server:
        _ = generate(server, first)
        resident = generate(server, first)
    assert resident["meta_info"]["cached_tokens"] == cached
    with chips.serve(tmp_path_factory, DEFAULT | {"flags": [*flags, *HIERARCHICAL]}) as server:
        _ = generate(server, first)
        for prompt in others:
            _ = generate(server, prompt)
        reloaded = generate(server, first)
    assert reloaded["meta_info"].get("cached_tokens_details") == {"device": 0, "host": cached}
    assert reloaded["output_ids"] == resident["output_ids"]


# A host tier smaller than the device pool, which SGLang fills only with the prompts it evicts.
WRITE_BACK: Final = (
    "--enable-hierarchical-cache",
    "--hicache-ratio",
    "0.5",
    "--hicache-write-policy",
    "write_back",
)


@pytest.mark.feature("KV cache offloading")
def test_reloads_reallocated_host_pages(
    chips: Chips, tmp_path_factory: pytest.TempPathFactory
) -> None:
    """Reallocated host pages reload the new prompt, whether prior copies finished or not."""
    model: str = DEFAULT["id"]
    reloaded_prompt = ask(model, NOTES[0])
    assert 4 * PAGE < len(reloaded_prompt) < 5 * PAGE
    prefix = reloaded_prompt[: 4 * PAGE]
    # Each prompt prefills in one call, and an answer of one token leaves only the prompt's pages.
    flags = [*SMALL, "--chunked-prefill-size", str(8 * PAGE)]
    with chips.serve(tmp_path_factory, DEFAULT | {"flags": flags}) as server:
        _ = generate(server, prefix, tokens=1)
        resident = generate(server, reloaded_prompt)
    assert resident["meta_info"]["cached_tokens"] == 4 * PAGE
    # SGLang loads the watcher in each server process as the plugin of a distribution here.
    plugin = tmp_path_factory.mktemp("watcher")
    (plugin / "watcher.py").symlink_to(Path(__file__).with_name("watcher.py"))
    (plugin / "watcher-0.dist-info").mkdir()
    _ = (plugin / "watcher-0.dist-info/METADATA").write_text(
        "Metadata-Version: 2.1\nName: watcher\nVersion: 0\n"
    )
    _ = (plugin / "watcher-0.dist-info/entry_points.txt").write_text(
        "[sglang.srt.plugins]\nwatcher = watcher:register\n"
    )
    path = os.pathsep.join(filter(None, [str(plugin), os.environ.get("PYTHONPATH")]))
    hierarchical = DEFAULT | {"flags": [*flags, *WRITE_BACK], "env": {"PYTHONPATH": path}}
    with chips.serve(tmp_path_factory, hierarchical) as server:
        # The last prompt evicts both others: SGLang frees a page beyond a prefill's own pages.
        for prompt in (ask(model, NOTES[1])[: 2 * PAGE], prefix, ask(model, NOTES[2])[: 4 * PAGE]):
            _ = generate(server, prompt, tokens=1)
        reloaded = generate(server, reloaded_prompt)
    log = (plugin / "allocations.jsonl").read_text().splitlines()
    allocations = [ALLOCATION.validate_json(line) for line in log]
    assert any(allocation["reused"] for allocation in allocations), allocations
    assert reloaded["meta_info"].get("cached_tokens_details") == {"device": 0, "host": 4 * PAGE}
    assert reloaded["output_ids"] == resident["output_ids"]


# SGLang accepts input embeddings only with the radix cache off.
@pytest.mark.parametrize(
    "server",
    [DEFAULT | {"disable_radix_cache": True}],
    indirect=True,
    ids=lambda row: row["id"],
)
@pytest.mark.feature("Prompt embeddings")
def test_embedding_inputs(server: Callable[..., HTTPResponse]) -> None:
    from huggingface_hub import snapshot_download
    from safetensors import safe_open

    params = {"temperature": 0, "max_new_tokens": 16}
    with server("/model_info") as response:
        checkpoint = json.load(response)["model_path"]
    directory = (
        Path(checkpoint)
        if Path(checkpoint).is_dir()
        else Path(snapshot_download(checkpoint, revision=INVENTORY.revisions.get(checkpoint)))
    )
    index = directory / "model.safetensors.index.json"
    shard = (
        json.loads(index.read_text())["weight_map"]["model.embed_tokens.weight"]
        if index.exists()
        else "model.safetensors"
    )
    tokens = [642, 643, 644] * 12
    with safe_open(directory / shard, framework="pt") as tensors:
        weight = tensors.get_slice("model.embed_tokens.weight")
        embeddings = [weight[token].float().tolist() for token in tokens]
    with server("/generate", {"input_ids": tokens, "sampling_params": params}) as response:
        expected = json.load(response)["output_ids"]
    with server("/generate", {"input_embeds": embeddings, "sampling_params": params}) as response:
        assert json.load(response)["output_ids"] == expected


def test_chat_completion(server: Callable[..., HTTPResponse]) -> None:
    with server(
        "/v1/chat/completions",
        {
            "model": DEFAULT["id"],
            "messages": [{"role": "user", "content": "What is 2+2?"}],
            "temperature": 0,
            "max_tokens": 16,
            "chat_template_kwargs": {"enable_thinking": False},
        },
    ) as response:
        result = json.load(response)
    assert "4" in result["choices"][0]["message"]["content"]
    assert result["choices"][0]["finish_reason"] == "stop"


@pytest.mark.parametrize(
    "server",
    [DEFAULT, DEFAULT | {"flags": ["--disable-overlap-schedule"]}],
    indirect=True,
    ids=["overlap", "serial"],
)
@pytest.mark.feature("Structured outputs")
@pytest.mark.feature("Sampling, logprobs and logit controls")
def test_follows_grammar(server: Callable[..., HTTPResponse]) -> None:
    """Constrained decoding keeps the answer inside a regex and a JSON schema."""
    params = {"temperature": 0, "max_new_tokens": 16}
    body = {
        "text": "The capital of France is",
        "sampling_params": params | {"regex": " (Paris|Rome)"},
    }
    with server("/generate", body) as response:
        assert json.load(response)["text"] in {" Paris", " Rome"}
    schema = {
        "type": "object",
        "properties": {"city": {"type": "string", "maxLength": 12}},
        "required": ["city"],
        "additionalProperties": False,
    }
    constrained = params | {"max_new_tokens": 32, "json_schema": json.dumps(schema)}
    body = {"text": "The capital of France, in JSON:", "sampling_params": constrained}
    with server("/generate", body) as response:
        assert set(json.loads(json.load(response)["text"])) == {"city"}


@pytest.mark.feature("Per-request metrics")
def test_reports_latency(server: Callable[..., HTTPResponse]) -> None:
    """Each finished request reports its own end-to-end latency and token count."""
    params = {"temperature": 0, "max_new_tokens": 4, "ignore_eos": True}
    with server(
        "/generate", {"text": "The capital of France is", "sampling_params": params}
    ) as response:
        meta = json.load(response)["meta_info"]
    assert meta["e2e_latency"] > 0
    assert meta["completion_tokens"] == 4


@pytest.mark.parametrize("server", [PARSING], indirect=True, ids=lambda row: row["id"])
@pytest.mark.feature("Tool calling and reasoning outputs")
def test_calls_tools(server: Callable[..., HTTPResponse]) -> None:
    """A request offering a tool returns the call the model writes, parsed into the tool's name and
    the arguments its schema requires."""
    tool = {
        "type": "function",
        "function": {
            "name": "weather",
            "description": "The current weather of a city",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            },
        },
    }
    body = {
        "model": PARSING["id"],
        "messages": [{"role": "user", "content": "What is the weather in Paris?"}],
        "tools": [tool],
        "tool_choice": "auto",
        "temperature": 0,
        "max_tokens": 64,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    with server("/v1/chat/completions", body) as response:
        (call,) = json.load(response)["choices"][0]["message"]["tool_calls"]
    assert call["function"]["name"] == "weather"
    assert "city" in json.loads(call["function"]["arguments"])


@pytest.mark.parametrize("server", [PARSING], indirect=True, ids=lambda row: row["id"])
@pytest.mark.feature("Tool calling and reasoning outputs")
def test_separates_reasoning(server: Callable[..., HTTPResponse]) -> None:
    """The reasoning parser returns the thinking apart from the answer."""
    body = {
        "model": PARSING["id"],
        "messages": [{"role": "user", "content": "What is 2+2? Answer with the number."}],
        "temperature": 0,
        "max_tokens": 768,
        "separate_reasoning": True,
    }
    with server("/v1/chat/completions", body) as response:
        message = json.load(response)["choices"][0]["message"]
    assert message["reasoning_content"]
    assert "<think>" not in (message["content"] or "")


@pytest.mark.parametrize("server", [WATERMARKED], indirect=True, ids=lambda row: row["id"])
@pytest.mark.feature("Watermarking")
@pytest.mark.feature("Sampling, logprobs and logit controls")
def test_detects_watermark(server: Callable[..., HTTPResponse]) -> None:
    """SGLang's detector finds the server key in a watermarked answer and not in a plain one."""
    from sglang.srt.sampling.watermarking.detector import WatermarkDetector

    with server("/v1/tokenize", {"prompt": "Write a story about a lighthouse keeper."}) as response:
        prompt: list[int] = json.load(response)["tokens"]
    detector = WatermarkDetector(WATERMARK_KEY)
    params = {"temperature": 1.0, "max_new_tokens": 200, "ignore_eos": True, "sampling_seed": 7}
    p_values = {}
    for enabled in (True, False):
        body = {
            "input_ids": prompt,
            "sampling_params": params | {"watermark": {"enabled": enabled}},
        }
        with server("/generate", body) as response:
            answer = json.load(response)["output_ids"]
        detection = detector.detect_tokens(answer, prompt_token_ids=prompt)
        p_values[enabled] = detection.combined.p_value
    # One decision threshold: a plain answer falls below it with probability 1e-3.
    assert p_values[True] < 1e-3 <= p_values[False]


@pytest.mark.parametrize("server", CLASSIFICATION, indirect=True, ids=lambda row: row["id"])
@pytest.mark.feature("Classification and rewards from a score head")
def test_classifies(server: Callable[..., HTTPResponse]) -> None:
    """Each prompt's label scores equal the checkpoint's score head on its last hidden row, up to
    each BF16 hidden value's weighted relative precision."""
    import torch
    from transformers import AutoModelForSequenceClassification

    with server("/model_info") as response:
        checkpoint = json.load(response)["model_path"]
    with server("/v1/tokenize", {"prompt": PROMPTS}) as response:
        prompts: list[list[int]] = json.load(response)["tokens"]
    with server("/encode", {"input_ids": prompts}) as response:
        actual = torch.tensor([item["embedding"] for item in json.load(response)])
    model = (
        AutoModelForSequenceClassification.from_pretrained(
            checkpoint, revision=INVENTORY.revisions.get(checkpoint)
        )
        .float()
        .eval()
    )
    weight = model.score.weight
    with torch.inference_mode():
        rows = torch.stack(
            [
                model.base_model(input_ids=torch.tensor([prompt])).last_hidden_state[0, -1]
                for prompt in prompts
            ]
        )
        expected = rows @ weight.T
        bound = rows.abs() @ weight.abs().T * 2**-8
    assert actual.shape == expected.shape
    assert ((actual - expected).abs() <= bound).all(), (actual, expected, bound)


@pytest.mark.parametrize("server", [PROCESSING], indirect=True, ids=lambda row: row["id"])
@pytest.mark.feature("Custom logits processors")
@pytest.mark.feature("Sampling, logprobs and logit controls")
def test_applies_logit_processor(server: Callable[..., HTTPResponse]) -> None:
    """A request's custom logit processor reaches the step's scores: a disallowed greedy token is
    never chosen, and a request without the processor keeps it."""
    from sglang.srt.sampling.custom_logit_processor import DisallowedTokensLogitsProcessor

    params = {"temperature": 0, "max_new_tokens": 1}
    body = {"text": "The capital of France is", "sampling_params": params}
    with server("/generate", body) as response:
        (greedy,) = json.load(response)["output_ids"]
    processed = body | {
        "sampling_params": params | {"custom_params": {"token_ids": [greedy]}},
        "custom_logit_processor": DisallowedTokensLogitsProcessor.to_str(),
    }
    with server("/generate", processed) as response:
        assert json.load(response)["output_ids"] != [greedy]
    with server("/generate", body) as response:
        assert json.load(response)["output_ids"] == [greedy]


def test_abort_releases(server: Callable[..., HTTPResponse]) -> None:
    rid = uuid.uuid4().hex
    with server(
        "/generate",
        {
            "rid": rid,
            "text": "Count upwards: 1, 2, 3,",
            "stream": True,
            # Stays below the 128-token context, so only the abort ends it.
            "sampling_params": {"temperature": 0, "max_new_tokens": 110, "ignore_eos": True},
        },
    ) as response:
        assert response.readline().startswith(b"data: ")
        with server("/abort_request", {"rid": rid}) as aborted:
            assert aborted.status == 200
        events = [json.loads(line[6:]) for line in response if line.startswith(b"data: {")]
    assert events[-1]["meta_info"]["finish_reason"]["type"] == "abort"
    # SGLang flushes its cache only once no request holds the scheduler.
    with server("/flush_cache?timeout=10") as response:
        assert response.status == 200
    with server(
        "/generate",
        {
            "text": "The capital of France is",
            "sampling_params": {"temperature": 0, "max_new_tokens": 1},
        },
    ) as response:
        assert "Paris" in json.load(response)["text"]


@pytest.mark.feature("Sampling, logprobs and logit controls")
def test_sampling_and_logprobs(server: Callable[..., HTTPResponse]) -> None:
    with server(
        "/generate",
        {
            "text": "The capital of France is",
            "return_logprob": True,
            "logprob_start_len": 0,
            "sampling_params": {"temperature": 0.8, "max_new_tokens": 4, "frequency_penalty": 0.2},
        },
    ) as response:
        result = json.load(response)
    meta = result["meta_info"]
    # Each output token carries its logprob, and each prompt token from `logprob_start_len`.
    assert [token for _, token, _ in meta["output_token_logprobs"]] == result["output_ids"]
    assert len(meta["input_token_logprobs"]) == meta["prompt_tokens"]


@pytest.fixture(scope="module")
def reference(server: Callable[..., HTTPResponse]) -> "torch.Tensor":
    """Transformers' last-token hidden state per prompt for the served checkpoint."""
    import torch
    from transformers import AutoModel, AutoTokenizer

    with server("/model_info") as response:
        checkpoint = json.load(response)["model_path"]
    revision = INVENTORY.revisions.get(checkpoint)
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, revision=revision, padding_side="left")
    inputs = tokenizer(PROMPTS, padding=True, return_tensors="pt")
    model = AutoModel.from_pretrained(checkpoint, revision=revision, dtype=torch.bfloat16).eval()
    with torch.inference_mode():
        return model(**inputs).last_hidden_state[:, -1].float()


def embed(server: Callable[..., HTTPResponse], **options: object) -> "torch.Tensor":
    """`/v1/embeddings` for `PROMPTS`, one row per prompt."""
    import torch

    with server("/model_info") as response:
        checkpoint = json.load(response)["model_path"]
    body = {"model": checkpoint, "input": PROMPTS} | options
    with server("/v1/embeddings", body) as response:
        return torch.tensor([item["embedding"] for item in json.load(response)["data"]])


@pytest.mark.feature("Embeddings")
def test_embeddings_match_transformers(
    server: Callable[..., HTTPResponse], reference: "torch.Tensor"
) -> None:
    import torch

    actual = embed(server)
    torch.testing.assert_close(actual.norm(dim=-1), torch.ones(len(PROMPTS)))
    similarity = torch.nn.functional.cosine_similarity(actual, reference)
    assert torch.all(similarity > 0.999), similarity


@pytest.mark.parametrize("server", [EMBEDDING_WITNESS], indirect=True, ids=lambda row: row["id"])
def test_embeddings_repeat_exactly(server: Callable[..., HTTPResponse]) -> None:
    import torch

    torch.testing.assert_close(embed(server), embed(server), atol=0, rtol=0)


@pytest.mark.parametrize("server", [EMBEDDING_WITNESS], indirect=True, ids=lambda row: row["id"])
def test_pooled_hidden_states_normalize_to_embeddings(server: Callable[..., HTTPResponse]) -> None:
    import torch

    with server("/encode", {"text": PROMPTS, "return_pooled_hidden_states": True}) as response:
        outputs = json.load(response)
    raw = torch.tensor([item["pooled_hidden_state"] for item in outputs])
    embeddings = torch.tensor([item["embedding"] for item in outputs])
    torch.testing.assert_close(
        torch.nn.functional.normalize(raw, dim=-1), embeddings, atol=0, rtol=0
    )


@pytest.mark.parametrize("server", [EMBEDDING_WITNESS], indirect=True, ids=lambda row: row["id"])
def test_dimensions_truncate_and_normalize(
    server: Callable[..., HTTPResponse], reference: "torch.Tensor"
) -> None:
    import torch

    reduced = embed(server, dimensions=128)
    assert reduced.shape == (len(PROMPTS), 128)
    torch.testing.assert_close(reduced.norm(dim=-1), torch.ones(len(PROMPTS)))
    similarity = torch.nn.functional.cosine_similarity(reduced, reference[:, :128])
    assert torch.all(similarity > 0.999), similarity


@pytest.mark.parametrize("server", RERANKING, indirect=True, ids=lambda row: row["id"])
@pytest.mark.feature("Reranking")
@pytest.mark.feature("Sampling, logprobs and logit controls")
def test_reranking_ranks_relevant_document_first(server: Callable[..., HTTPResponse]) -> None:
    """The relevant document ranks first, and a repeated request, whose prompts the cache holds,
    ranks and scores the documents as the first does, up to rounding."""
    import torch

    request = {
        "query": "What is the capital of France?",
        "documents": ["Tokyo is the capital of Japan.", "Paris is the capital of France."],
    }
    with server("/v1/rerank", request) as response:
        first = json.load(response)
    with server("/v1/rerank", request) as response:
        repeated = json.load(response)
    assert [item["index"] for item in first] == [1, 0], first
    assert [item["index"] for item in repeated] == [1, 0], repeated
    # A cached prompt runs in other calls than the first, whose attention rounds differently; the
    # vLLM suite holds a reranking score to this tolerance against transformers.
    torch.testing.assert_close(
        torch.tensor([item["score"] for item in repeated]),
        torch.tensor([item["score"] for item in first]),
        atol=0.01,
        rtol=0.02,
    )
    assert 0 <= first[1]["score"] < first[0]["score"] <= 1
