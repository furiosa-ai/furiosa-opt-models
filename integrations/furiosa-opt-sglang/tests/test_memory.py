"""Weight controls keep SGLang's protocol and operate on the served checkpoint."""

import subprocess
import sys
import textwrap
from collections.abc import Callable, Generator
from http.client import HTTPResponse
from typing import ClassVar
from urllib.error import HTTPError

import pytest
from pydantic import BaseModel, ConfigDict
from test_server import Chips
from test_server import chips as chips
from test_server import plugin as plugin


def test_enables_engine_memory_saving() -> None:
    """The framework factory enables memory saving without replacing scheduler handlers."""
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            textwrap.dedent("""
            from sglang.srt.plugins import load_plugins
            from sglang.srt.plugins.hook_registry import HookRegistry
            from sglang.srt.utils.torch_memory_saver_adapter import TorchMemorySaverAdapter
            load_plugins()
            assert HookRegistry._hooks.keys() <= HookRegistry._patched
            adapter = TorchMemorySaverAdapter.create(True)
            assert adapter.enabled
            assert not TorchMemorySaverAdapter.create(False).enabled
            manager = (
                "sglang.srt.managers.scheduler_components.weight_updater."
                "SchedulerWeightUpdaterManager"
            )
            assert f"{manager}.release_memory_occupation" not in HookRegistry._hooks
            assert f"{manager}.resume_memory_occupation" not in HookRegistry._hooks
            with adapter.configure_subprocess(), adapter.region("weights", True), adapter.disable():
                pass
        """),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr


CHECKPOINT = "Qwen/Qwen3-0.6B"


class Result(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True)
    success: bool
    message: str


class Generation(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True)
    output_ids: list[int]


@pytest.fixture(scope="module", params=[False, True], ids=["files", "host-copy"])
def server(
    request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory
) -> Generator[Callable[..., HTTPResponse], None, None]:
    device = request.getfixturevalue("chips")
    assert isinstance(device, Chips)
    flags = ["--enable-memory-saver"]
    if request.param:
        flags.append("--enable-weights-cpu-backup")
    with device.serve(tmp_path_factory, {"id": CHECKPOINT, "task": "text", "flags": flags}) as send:
        yield send


def tokens(server: Callable[..., HTTPResponse]) -> list[int]:
    with server(
        "/generate",
        {
            "text": "The capital of France is",
            "sampling_params": {"temperature": 0, "max_new_tokens": 8},
        },
    ) as response:
        return Generation.model_validate_json(response.read()).output_ids


@pytest.mark.feature("Reload weights")
def test_reloads_served_checkpoint(server: Callable[..., HTTPResponse]) -> None:
    """Reloading the same checkpoint preserves greedy token IDs."""
    before = tokens(server)
    with server("/update_weights_from_disk", {"model_path": CHECKPOINT}) as response:
        assert Result.model_validate_json(response.read()).success
    assert tokens(server) == before


@pytest.mark.parametrize(
    ("body", "reason"),
    [
        ({"model_path": "another/checkpoint"}, "served checkpoint"),
        ({"model_path": CHECKPOINT, "load_format": "dummy"}, "auto"),
    ],
)
def test_refuses_reload_from_other_source(
    server: Callable[..., HTTPResponse], body: dict[str, str], reason: str
) -> None:
    """A refused source does not replace the weights or interrupt generation."""
    before = tokens(server)
    with pytest.raises(HTTPError) as error:
        _ = server("/update_weights_from_disk", body)
    with error.value as response:
        result = Result.model_validate_json(response.read())
    assert not result.success
    assert reason in result.message
    assert tokens(server) == before


def test_refuses_reload_while_released(server: Callable[..., HTTPResponse]) -> None:
    """Resume the released weights before asking SGLang to reload them."""
    with server("/release_memory_occupation", {"tags": ["weights"]}):
        pass
    try:
        with pytest.raises(HTTPError) as error:
            _ = server("/update_weights_from_disk", {"model_path": CHECKPOINT})
        with error.value as response:
            result = Result.model_validate_json(response.read())
        assert not result.success
        assert "resume the weights first" in result.message
    finally:
        with server("/resume_memory_occupation", {"tags": ["weights"]}):
            pass


@pytest.mark.parametrize(
    ("path", "body"),
    [
        ("/begin_weight_update", {}),
        ("/end_weight_update", {}),
        ("/update_weights_from_distributed", {"names": [], "dtypes": [], "shapes": []}),
        ("/update_weights_from_tensor", {"serialized_named_tensors": []}),
    ],
)
def test_refuses_tensor_updates(
    server: Callable[..., HTTPResponse], path: str, body: dict[str, list[str]]
) -> None:
    """Tensor controls report the missing engine load capability."""
    with pytest.raises(HTTPError) as error:
        _ = server(path, body)
    with error.value as response:
        result = Result.model_validate_json(response.read())
    assert not result.success
    assert "host tensors" in result.message
