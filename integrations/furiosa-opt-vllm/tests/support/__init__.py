"""Tests run on the inventory's checkpoints, served with the flags their model pages document.

A test that takes `row` runs once per inventory row whose task is its module's
`TASK`, so a new row is tested without editing a test. The chips a module's in-process models hold
are free before the next module's tests start.
"""

from __future__ import annotations

import gc
import os
from collections.abc import Generator
from importlib import import_module
from pathlib import Path
from typing import TYPE_CHECKING, Required

import pytest
from pydantic import ConfigDict, JsonValue, TypeAdapter, ValidationError, with_config
from tests.integrations.features import FeatureTable
from tests.integrations.inventory import INVENTORY, Row, Session
from transformers import AutoTokenizer, PreTrainedTokenizerBase

# Pydantic parses only this module's TypedDict before Python 3.12.
from typing_extensions import TypedDict
from vllm.config.cache import CacheDType
from vllm.config.model import ConvertOption, ModelDType, RunnerOption

from support.launch import JSON, serve

if TYPE_CHECKING:
    from _pytest.mark.structures import ParameterSet
    from vllm.engine.arg_utils import EngineArgs

    from furiosa_opt_vllm import Refused


# Unknown flags fail the row's tests rather than reach `LLM` unchecked.
@with_config(ConfigDict(extra="forbid"))
class Options(TypedDict, total=False):
    """`LLM` keyword arguments of the flags the inventory documents."""

    model: Required[str]
    revision: str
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


def pytest_sessionstart() -> None:
    # A broken OpenCV import can leave its directory shadowing Python's typing module.
    import_module("cv2")


def row_flags(row: Row) -> list[str]:
    """The row's documented `vllm serve` flags: its task's, then its own."""
    return [*INVENTORY.tasks[row["task"]].get("serve", []), *row.get("serve", [])]


def parse_flags(flags: list[str]) -> dict[str, JsonValue]:
    """Parse CLI flags into option values, preserving `--no-X` polarity and last-flag precedence."""
    arguments: dict[str, JsonValue] = {}
    name = ""
    for flag in flags:
        if flag.startswith("--"):
            positive = not flag.startswith("--no-")
            name = flag.removeprefix("--").removeprefix("no-").replace("-", "_")
            arguments[name] = positive
            continue
        try:
            arguments[name] = JSON.validate_json(flag)
        except ValidationError:
            arguments[name] = flag
    return arguments


def prefix_caching_enabled(row: Row) -> bool:
    """Whether `row`'s effective serve flags leave prefix caching enabled."""
    return bool(parse_flags(row_flags(row)).get("enable_prefix_caching", True))


def row_param(row: Row) -> ParameterSet:
    """Inventory `row` as a pytest parameter, marking quantized checkpoints on that row alone."""
    return pytest.param(
        row,
        marks=[pytest.mark.feature(name="Quantized checkpoints (FP8, NVFP4)")]
        if row.get("quantization")
        else [],
        id=row["id"],
    )


def pytest_generate_tests(metafunc: pytest.Metafunc) -> None:
    def explicitly_parametrized(name: str) -> bool:
        for mark in metafunc.definition.iter_markers("parametrize"):
            argnames = mark.args[0]
            names = (
                [part.strip() for part in argnames.split(",")]
                if isinstance(argnames, str)
                else list(argnames)
            )
            if name in names:
                return True
        return False

    if "row" not in metafunc.fixturenames or explicitly_parametrized("row"):
        return
    rows = INVENTORY.task(metafunc.module.TASK)
    if (select := getattr(metafunc.module, "rows_for", None)) is not None:
        rows = select(metafunc.function.__name__, rows, Session.of(metafunc.config))
    metafunc.parametrize("row", [row_param(row) for row in rows], scope="module")


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    FeatureTable.load("vLLM").mark(items)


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
    return row_flags(row)


@pytest.fixture(scope="module")
def options(row: Row, flags: list[str]) -> Options:
    return parse_options(row, flags)


def parse_options(row: Row, flags: list[str]) -> Options:
    """`LLM` keyword arguments equal to the row's documented `vllm serve` command.

    Values parse as JSON where they are JSON, as vLLM parses numbers and `--hf-overrides`; a flag
    without a value is `True`, or `False` for `--no-X`.
    `{checkpoint}/<file>` resolves a checkpoint file.
    """
    from huggingface_hub import hf_hub_download

    revision = row["revision"]
    resolved = [
        hf_hub_download(row["id"], flag.removeprefix("{checkpoint}/"), revision=revision)
        if flag.startswith("{checkpoint}/")
        else flag
        for flag in flags
    ]
    arguments: dict[str, JsonValue] = {
        "model": row["id"],
        "revision": revision,
        **parse_flags(resolved),
    }
    return TypeAdapter(Options).validate_python(arguments)


@pytest.fixture(scope="module")
def serving() -> list[str]:
    """The `vllm serve` flags a module adds to its rows' documented ones."""
    return []


@pytest.fixture(scope="module")
def server(row: Row, flags: list[str], serving: list[str]) -> Generator[str]:
    """`vllm serve` with the row's documented flags and the module's `serving` ones, on a chip of
    its own."""
    with serve([row["id"], "--revision", row["revision"], *flags, *serving]) as url:
        yield url


@pytest.fixture(scope="module")
def reference_tag(row: Row) -> str:
    """The reference release named by the inventory row."""
    if "reference" not in row:
        raise LookupError(f"{row['id']} documents no reference outputs")
    return row["reference"]


@pytest.fixture(scope="module")
def reference(request: pytest.FixtureRequest, reference_tag: str) -> Path:
    """Locate reference outputs by tag under `--references` or the XDG cache default."""
    path = Session.of(request.config).references / reference_tag
    if not path.is_dir():
        pytest.fail(
            f"Reference outputs not found at {path}; download them or pass --references <dir>",
            pytrace=False,
        )
    return path


@pytest.fixture
def served(tmp_path: Path) -> Path:
    """The configuration of a checkpoint the engine serves, without its weights, in `tmp_path`."""
    from transformers import AutoConfig

    AutoConfig.from_pretrained(
        "Qwen/Qwen3-0.6B", revision=INVENTORY.revisions["Qwen/Qwen3-0.6B"]
    ).save_pretrained(tmp_path)
    return tmp_path


@pytest.fixture(scope="module")
def tokenizer() -> PreTrainedTokenizerBase:
    tokenizer = AutoTokenizer.from_pretrained(
        "Qwen/Qwen3-0.6B", revision=INVENTORY.revisions["Qwen/Qwen3-0.6B"]
    )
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


def refused(arguments: EngineArgs) -> Refused:
    """The platform's refusal while vLLM configures `arguments`."""
    from furiosa_opt_vllm import Refused as PluginRefused

    with pytest.raises(ValidationError) as error:
        _ = arguments.create_engine_config()
    refusal = error.value.errors()[0].get("ctx", {}).get("error")
    assert isinstance(refusal, PluginRefused)
    return refusal


def refusal(arguments: EngineArgs) -> str:
    """The option the platform refuses while vLLM configures `arguments`."""
    return refused(arguments).option
