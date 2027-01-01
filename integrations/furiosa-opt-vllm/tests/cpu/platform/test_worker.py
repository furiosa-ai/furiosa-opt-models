import gc
from collections.abc import Generator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import pytest
from vllm.engine.arg_utils import EngineArgs
from vllm.v1.core.sched.output import SchedulerOutput

import furiosa_opt_models as engine
from furiosa_opt_vllm.decoder.causal import Causal
from furiosa_opt_vllm.worker import Worker


@pytest.fixture(autouse=True)
def collector() -> Generator[None]:
    """The process's garbage collector, which a worker tunes for its own process, restored."""
    thresholds = gc.get_threshold()
    yield
    gc.unfreeze()
    gc.set_threshold(*thresholds)
    gc.enable()


@pytest.mark.usefixtures("platform_env")
def test_propagates_failure(served: Path) -> None:
    """A step that vLLM issues before it collects a failed sample raises with that failure."""
    config = EngineArgs(
        model=str(served), dtype="bfloat16", skip_tokenizer_init=True
    ).create_engine_config()
    worker = Worker(config, local_rank=0, rank=0, distributed_init_method="")
    worker.init_device()
    # Sampling before any execution fails, as a sampler error does.
    with pytest.raises(RuntimeError) as failed:
        _ = worker.sample_tokens(None)

    with pytest.raises(RuntimeError) as stopped:
        _ = worker.execute_model(SchedulerOutput.make_empty())

    assert stopped.value.__cause__ is failed.value


def test_object_serves_and_drops_on_another_thread() -> None:
    """Engine objects serve any thread, since a framework loads its model on one thread and runs
    its requests on another."""
    created = [engine.Tensor([1, 2, 3])]

    def use() -> object:
        # The only reference leaves the list here, so the object also drops on this thread.
        return created.pop().numpy().tolist()

    with ThreadPoolExecutor(max_workers=1) as thread:
        assert thread.submit(use).result() == [1, 2, 3]


@pytest.mark.usefixtures("platform_env")
def test_keeps_loaded_weights_out_of_collections(served: Path) -> None:
    """A worker collects its oldest generations rarely, and never scans what loading made."""
    config = EngineArgs(
        model=str(served), dtype="bfloat16", skip_tokenizer_init=True
    ).create_engine_config()
    worker = Worker(config, local_rank=0, rank=0, distributed_init_method="")
    worker.init_device()
    assert gc.get_threshold() == (50_000, 50, 50)
    loaded: list[object] = []

    def load_model(*, load_dummy_weights: bool = False) -> None:
        _ = load_dummy_weights
        loaded.append([loaded])

    worker.runner = cast("Causal", cast("object", SimpleNamespace(load_model=load_model)))

    worker.load_model()

    assert loaded and gc.get_freeze_count() > 0
    assert not any(held is loaded for held in gc.get_objects())
