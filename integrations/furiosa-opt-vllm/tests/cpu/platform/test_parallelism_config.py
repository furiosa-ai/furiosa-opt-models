"""Startup refuses unsupported parallelism and runs one process per data-parallel replica."""

from typing import Any

import pytest
from tests.integrations.inventory import INVENTORY


@pytest.mark.usefixtures("platform_env")
@pytest.mark.feature(name="Pipeline, expert and context parallelism", when="unsupported")
@pytest.mark.parametrize(
    ("options", "refused"),
    [
        ({"pipeline_parallel_size": 2}, "pipeline_parallel_size"),
        ({"prefill_context_parallel_size": 2}, "prefill_context_parallel_size"),
        # vLLM itself requires several ranks per node.
        ({"tensor_parallel_size": 2, "nnodes": 2}, "nnodes"),
    ],
    ids=["pipeline", "prefill-context", "nodes"],
)
def test_refuses_parallelism_at_startup(options: dict[str, Any], refused: str) -> None:
    """Startup refuses unsupported parallel options by name before opening devices."""
    from vllm.engine.arg_utils import EngineArgs

    arguments = EngineArgs(
        model="Qwen/Qwen3-0.6B",
        revision=INVENTORY.revisions["Qwen/Qwen3-0.6B"],
        dtype="bfloat16",
        **options,
    )
    with pytest.raises(ValueError, match=refused):
        arguments.create_engine_config()


@pytest.mark.usefixtures("platform_env")
@pytest.mark.feature(name="Data parallelism")
def test_runs_each_data_parallel_replica_in_one_process() -> None:
    """A dense model's data-parallel replicas each run one engine process over its own chips."""
    from vllm.engine.arg_utils import EngineArgs

    arguments = EngineArgs(
        model="Qwen/Qwen3-0.6B",
        revision=INVENTORY.revisions["Qwen/Qwen3-0.6B"],
        dtype="bfloat16",
        data_parallel_size=2,
    )
    config = arguments.create_engine_config()
    assert config.parallel_config.distributed_executor_backend == "uni"
