"""Tests run on the inventory's checkpoints, served with the flags their model pages document.

A test that takes `row` runs once per `.github/benchmarks.json` row whose task is its module's
`TASK`, so a new row is tested without editing a test. The chips a module's in-process models hold
are free before the next module's tests start.
"""

from __future__ import annotations

import gc
import os
import re
import socket
import subprocess
import time
import urllib.request
from contextlib import contextmanager, suppress
from pathlib import Path
from signal import SIGKILL, SIGTERM
from typing import TYPE_CHECKING, Final, Literal, NamedTuple, NotRequired, Required, TypeVar
from urllib.error import HTTPError

import pytest
from pydantic import ConfigDict, JsonValue, TypeAdapter, ValidationError, with_config
from transformers import AutoTokenizer, PreTrainedTokenizerBase

# Pydantic parses only this module's TypedDict before Python 3.12.
from typing_extensions import TypedDict
from vllm.config.cache import CacheDType
from vllm.config.model import ConvertOption, ModelDType, RunnerOption

if TYPE_CHECKING:
    from collections.abc import Generator
    from http.client import HTTPResponse

    import torch
    from pydantic import BaseModel
    from transformers import PreTrainedModel


class Reference(NamedTuple):
    model: PreTrainedModel
    weight: torch.Tensor
    bias: torch.Tensor | None = None

    def rows(
        self, sequences: list[list[int]], side: Literal["right", "left"] = "right"
    ) -> list[torch.Tensor]:
        import torch

        width = max(map(len, sequences))
        ids = torch.full((len(sequences), width), self.model.config.pad_token_id)
        mask = torch.zeros_like(ids)
        spans = [
            slice(0, len(tokens)) if side == "right" else slice(width - len(tokens), width)
            for tokens in sequences
        ]
        for row, (tokens, span) in enumerate(zip(sequences, spans, strict=True)):
            ids[row, span] = torch.tensor(tokens)
            mask[row, span] = 1
        with torch.inference_mode():
            hidden = self.model.base_model(input_ids=ids, attention_mask=mask).last_hidden_state
        return [hidden[row, span] for row, span in enumerate(spans)]

    def check(self, actual: torch.Tensor, rows: torch.Tensor) -> None:
        # Each BF16 hidden value can move a score by its weighted relative precision.
        import torch

        expected = torch.nn.functional.linear(rows, self.weight, self.bias)
        bound = torch.nn.functional.linear(rows.abs(), self.weight.abs()) * 2**-8
        assert actual.shape == expected.shape
        assert ((actual - expected).abs() <= bound).all(), (actual, expected, bound)


class Task(TypedDict, total=False):
    """The flags every row of a task documents."""

    serve: list[str]


class Row(TypedDict):
    """A checkpoint of the inventory and the task its tests serve."""

    id: str
    task: str
    serve: NotRequired[list[str]]
    revision: NotRequired[str]
    download: NotRequired[list[str]]
    reference: NotRequired[str]


class Inventory(TypedDict):
    tasks: dict[str, Task]
    models: list[Row]


# Unknown flags fail the row's tests rather than reach `LLM` unchecked.
@with_config(ConfigDict(extra="forbid"))
class Options(TypedDict, total=False):
    """`LLM` keyword arguments of the flags the inventory documents."""

    model: Required[str]
    runner: RunnerOption
    convert: ConvertOption
    dtype: ModelDType
    enable_prefix_caching: bool
    generation_config: str
    hf_overrides: dict[str, JsonValue]
    chat_template: str
    kv_cache_dtype: CacheDType
    language_model_only: bool
    max_model_len: int
    tensor_parallel_size: int


INVENTORY: Final = TypeAdapter(Inventory).validate_json(
    (Path(__file__).resolve().parents[3] / ".github/benchmarks.json").read_bytes()
)
# A flag's value, where it is JSON.
JSON: Final = TypeAdapter[JsonValue](JsonValue)


def pytest_generate_tests(metafunc: pytest.Metafunc) -> None:
    if "row" in metafunc.fixturenames:
        rows = [row for row in INVENTORY["models"] if row["task"] == metafunc.module.TASK]
        if (
            metafunc.module.__name__ == "test_speculative"
            and metafunc.function.__name__ == "test_keeps_greedy"
        ):
            cases = [
                pytest.param(
                    row,
                    id=row["id"],
                    marks=pytest.mark.xfail(
                        reason="Qwen3-4B-Thinking speculative decoding diverges from greedy",
                        raises=AssertionError,
                        strict=True,
                    ),
                )
                if row["id"] == "Qwen/Qwen3-4B-Thinking-2507"
                else pytest.param(row, id=row["id"])
                for row in rows
            ]
            metafunc.parametrize("row", cases, scope="module")
        else:
            metafunc.parametrize("row", rows, ids=[row["id"] for row in rows], scope="module")


# Contracts for requests that currently require vocabulary scores. Keep these running so that
# support landing is reported as XPASS, while setup errors and other refusals still fail.
SCORE_CONTRACTS: Final = {
    "test_generation.py": {
        "test_bad_words_never_appear",
        "test_logit_bias_and_allowed_tokens_bound_the_choice",
        "test_logprob_token_ids_match_the_full_distribution",
        "test_logprobs_keep_greedy_tokens",
        "test_min_p_of_one_samples_the_greedy_tokens",
        "test_min_tokens_hold_back_the_stop",
        "test_next_token_matches_transformers",
        "test_one_kept_token_samples_the_greedy_tokens",
        "test_parallel_samples_are_seeded_children",
        "test_presence_and_frequency_penalties_lower_repeated_tokens",
        "test_repetition_penalty_applies_to_its_request_alone",
        "test_sampling_and_logprobs",
        "test_structured_choice",
        "test_structured_json_and_regex",
    },
    "test_logits_processors.py": {"test_generates_target", "test_keeps_plain"},
    "test_logprobs_mode.py": {"test_reports_logits"},
    "test_seed.py": {"test_distinguishes_seed", "test_repeats_seed"},
    "test_preemption.py": {"test_keeps_reset"},
    "test_prompt_logprobs.py": {"test_scores_prompt"},
    "test_reasoning.py": {"test_thinking_ends_within_the_budget"},
    "test_replay.py": {"test_reports_support", "test_scores_trace"},
    "test_speculative.py": {"test_sampling_finishes"},
    "test_watermark_detection.py": {
        "test_detects_watermark",
        "test_honors_optout",
        "test_repeats_seeded",
    },
}


# These rows fail before their behavioral tests start. Match the specific VllmConfig error.
NEMO: Final = "RedHatAI/Mistral-Nemo-Instruct-2407-FP8"
CHECKPOINT_REFUSALS: Final = {
    NEMO: "config.json: hidden_size: 5120, the size Mistral-7B holds 4096",
    "mistralai/Mistral-7B-v0.1": (
        "config.json: unsupported, sliding_window: the size attends the whole history"
    ),
    "unsloth/gemma-4-12b-it-NVFP4": (
        "encoder: unsupported, a media encoder loads alone, so choose the encoder"
    ),
}

# Run only these fixtures' synchronous engines inline so worker errors reach pytest unchanged.
INLINE_STARTUP: Final = {
    ("test_classification", "llm"),
    ("test_reranking", "llm"),
    ("test_score_heads", "served"),
    ("test_draft_model", "llm"),
}


@pytest.hookimpl(wrapper=True)
def pytest_fixture_setup(
    fixturedef: pytest.FixtureDef[object], request: pytest.FixtureRequest
) -> Generator[None, object, object]:
    if (
        os.environ.get("FURIOSA_NIGHTLY_CONTRACTS") == "1"
        and (
            fixturedef.func.__module__,
            fixturedef.argname,
        )
        in INLINE_STARTUP
    ):
        from vllm import envs

        with pytest.MonkeyPatch.context() as patch:
            # Override the module attribute so even a cached environment lookup sees the value.
            patch.setitem(vars(envs), "VLLM_ENABLE_V1_MULTIPROCESSING", False)
            return (yield)
    return (yield)


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    if os.environ.get("FURIOSA_NIGHTLY_CONTRACTS") != "1":
        return

    from furiosa_opt_vllm.admission import Refused

    greedy_only = "furiosa-opt-vllm serves only greedy decoding, without logprobs or logit changes"
    scores = pytest.RaisesExc(
        Refused,
        match=f"^{re.escape(greedy_only)}$",
        check=lambda error: error.option == "sampling_params",
    )
    embeds = pytest.RaisesExc(
        Refused,
        match=r"^furiosa-opt-vllm takes token IDs, not prompt embeddings$",
        check=lambda error: error.option == "prompt_embeds",
    )
    removed_model = pytest.RaisesExc(
        AttributeError, match=r"^module 'furiosa_opt_engine' has no attribute 'Model'$"
    )
    missing_head = pytest.RaisesExc(
        ValueError,
        match=r"^\['Qwen3ForSequenceClassification'\] has no score head to classify with$",
    )
    vocabulary_scores = pytest.RaisesExc(
        NotImplementedError,
        match=r"^classifier_from_token reads vocabulary scores, which the engine does not return$",
    )
    draft_cache = pytest.RaisesExc(
        AttributeError, match=r"^'engine\.decoder\.CacheSpec' object has no attribute 'vocabulary'$"
    )
    tool_choice = pytest.RaisesExc(HTTPError, match=re.escape(greedy_only))
    for item in items:
        if not isinstance(item, pytest.Function):
            continue
        file, test = item.path.name, item.originalname
        params = getattr(item, "callspec", None)
        row = params.params.get("row") if params is not None else None
        checkpoint = row["id"] if row is not None else None
        if (file, test) == ("test_vllm_platform.py", "test_keeps_quantization"):
            checkpoint = NEMO
        if checkpoint is not None and checkpoint in CHECKPOINT_REFUSALS:
            reason = CHECKPOINT_REFUSALS[checkpoint]
            raises = pytest.RaisesExc(
                ValidationError, match=re.escape(f"Value error, furiosa-opt-vllm {reason}")
            )
        elif (file, test) == ("test_generation.py", "test_prompt_embeds_match_token_ids"):
            reason, raises = "the adapter accepts token IDs only", embeds
        elif (
            file == "test_classification.py"
            and checkpoint == "tomaarsen/Qwen3-Reranker-0.6B-seq-cls"
        ) or (
            file == "test_score_heads.py"
            and test in {"test_scores_last", "test_activates", "test_scores_tokens"}
        ):
            reason, raises = "the adapter does not serve this classification head", missing_head
        elif file == "test_reranking.py" and checkpoint in {
            "Qwen/Qwen3-Reranker-0.6B",
            "Qwen/Qwen3-Reranker-4B",
            "Qwen/Qwen3-Reranker-8B",
        }:
            reason, raises = "reranking requires vocabulary scores", vocabulary_scores
        elif file == "test_draft_model.py" and test in {
            "test_keeps_greedy",
            "test_sampling_finishes",
        }:
            reason, raises = (
                "the standalone drafter still reads the removed cache vocabulary",
                draft_cache,
            )
        elif (file, test) == ("test_serving.py", "test_calls_tool"):
            reason, raises = "required tool choices need constrained decoding", tool_choice
        elif file == "test_draft_model.py" and test in {
            "test_loads_its_cache_dtype",
            "test_matches_standalone",
            "test_refuses_another_vocabulary",
            "test_refuses_shorter_window",
        }:
            reason, raises = (
                "draft-model tests still use the removed engine.Model API",
                removed_model,
            )
        elif test in SCORE_CONTRACTS.get(file, ()):
            reason, raises = (
                "the current decoder returns greedy tokens without vocabulary scores",
                scores,
            )
        else:
            continue
        item.add_marker(pytest.mark.xfail(reason=reason, raises=raises, strict=True), append=False)


@pytest.hookimpl(wrapper=True)
def pytest_runtest_protocol(
    item: pytest.Item, nextitem: pytest.Item | None
) -> Generator[None, object, object]:
    finished = yield
    module = item.getparent(pytest.Module)
    # vLLM-Omni's VAEs and PyTorch's parametrized modules form reference cycles, which keep a model
    # they reach, and its chips, until a full collection: in a long session, minutes later.
    if nextitem is not None and nextitem.getparent(pytest.Module) is not module:
        _ = gc.collect()
    return finished


@pytest.fixture(scope="module")
def flags(row: Row) -> list[str]:
    """The row's documented `vllm serve` flags: its task's, then its own."""
    return [*INVENTORY["tasks"][row["task"]].get("serve", []), *row.get("serve", [])]


@pytest.fixture(scope="module")
def options(row: Row, flags: list[str]) -> Options:
    """`LLM` keyword arguments equal to the row's documented `vllm serve` command.

    Values parse as JSON where they are JSON, as vLLM parses numbers and `--hf-overrides`; a flag
    without a value is `True`, except the flag disabling prefix caching; `{checkpoint}/<file>` is
    that file of the downloaded checkpoint.
    """
    from huggingface_hub import hf_hub_download

    arguments: dict[str, JsonValue] = {"model": row["id"]}
    name = ""
    for flag in flags:
        if flag.startswith("--"):
            name = flag.removeprefix("--").replace("-", "_")
            if name == "no_enable_prefix_caching":
                name = "enable_prefix_caching"
                arguments[name] = False
            else:
                arguments[name] = True
            continue
        if flag.startswith("{checkpoint}/"):
            flag = hf_hub_download(row["id"], flag.removeprefix("{checkpoint}/"))
        try:
            arguments[name] = JSON.validate_json(flag)
        except ValidationError:
            arguments[name] = flag
    return TypeAdapter(Options).validate_python(arguments)


Reply = TypeVar("Reply", bound="BaseModel")


@pytest.fixture(scope="module")
def serving() -> list[str]:
    """The `vllm serve` flags a module adds to its rows' documented ones."""
    return []


@pytest.fixture(scope="module")
def server(
    row: Row, flags: list[str], serving: list[str], tmp_path_factory: pytest.TempPathFactory
) -> Generator[str]:
    """`vllm serve` with the row's documented flags and the module's `serving` ones, on a chip of
    its own."""
    with serve([row["id"], *flags, *serving], tmp_path_factory) as url:
        yield url


@contextmanager
def serve(arguments: list[str], tmp_path_factory: pytest.TempPathFactory) -> Generator[str]:
    """The URL of `vllm serve` with `arguments`, until it and every process it started exited, so
    that a server started next finds the chips free."""
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port: int = probe.getsockname()[1]
    log = tmp_path_factory.mktemp("serve") / "serve.log"
    with log.open("wb") as output:
        # A group of its own reaches the engine core even when it outlives the server.
        process = subprocess.Popen(
            ["vllm", "serve", *arguments, "--port", str(port)],
            stdout=output,
            stderr=subprocess.STDOUT,
            process_group=0,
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
            assert process.poll() is None and time.monotonic() < deadline, log.read_text()[-4000:]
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


@pytest.fixture(scope="module")
def reference(row: Row) -> Path:
    """The row's reference outputs, where the checkpoints action downloads them."""
    if "reference" not in row:
        raise LookupError(f"{row['id']} documents no reference outputs")
    return Path(os.environ["FURIOSA_OPT_REFERENCES"], row["reference"])


@pytest.fixture
def served(tmp_path: Path) -> Path:
    """The configuration of a checkpoint the engine serves, without its weights, in `tmp_path`."""
    from transformers import AutoConfig

    AutoConfig.from_pretrained("Qwen/Qwen3-0.6B").save_pretrained(tmp_path)
    return tmp_path


@pytest.fixture(scope="module")
def tokenizer() -> PreTrainedTokenizerBase:
    tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")
    assert isinstance(tokenizer, PreTrainedTokenizerBase)
    return tokenizer


@pytest.fixture
def platform_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """The process environment restored after the test, since the platform's configuration check
    sets the worker start method and numba's thread count for the whole process."""
    monkeypatch.setenv("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    # Registering the thread count restores its value or its absence.
    current = os.environ.get("NUMBA_NUM_THREADS")
    monkeypatch.setenv("NUMBA_NUM_THREADS", current or "1")
    if current is None:
        monkeypatch.delenv("NUMBA_NUM_THREADS")
