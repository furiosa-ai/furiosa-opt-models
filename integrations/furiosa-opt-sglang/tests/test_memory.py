"""The memory plugin preserves SGLang's handlers and refuses engine weight control requests."""

import json
import subprocess
import sys
import textwrap
from collections.abc import Callable
from http.client import HTTPResponse
from urllib.error import HTTPError

import pytest
from test_server import chips as chips
from test_server import plugin as plugin
from test_server import server as server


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
            from sglang.srt.entrypoints.engine import Engine
            from furiosa_opt_sglang.platform import Refused
            engine = Engine.__new__(Engine)
            for method in ("save_remote_model", "save_sharded_model"):
                try:
                    engine.collective_rpc(method)
                except Refused:
                    pass
                else:
                    raise AssertionError(method)
        """),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize(
    ("path", "body"),
    [
        ("/update_weights_from_disk", {"model_path": "Qwen/Qwen3-1.7B"}),
        ("/update_weights_from_tensor", {"serialized_named_tensors": []}),
        ("/update_weights_from_distributed", {"names": [], "dtypes": [], "shapes": []}),
        ("/update_weights_from_ipc", {"zmq_handles": {}}),
        ("/get_weights_by_name", {"name": "model.embed_tokens.weight"}),
        ("/weights_checker", {"action": "checksum"}),
        ("/begin_weight_update", {}),
        ("/end_weight_update", {}),
    ],
)
def test_refuses_engine_weight_controls(
    server: Callable[..., HTTPResponse],
    path: str,
    body: dict[str, str | list[str] | dict[str, str]],
) -> None:
    """Unsupported controls fail before reaching the scheduler, which keeps serving."""
    with pytest.raises(HTTPError) as error:
        server(path, body)
    assert error.value.code == 400
    assert "engine" in str(json.load(error.value))
    with server(
        "/generate",
        {
            "text": "The capital of France is",
            "sampling_params": {"temperature": 0, "max_new_tokens": 1},
        },
    ) as response:
        assert "Paris" in json.load(response)["text"]
