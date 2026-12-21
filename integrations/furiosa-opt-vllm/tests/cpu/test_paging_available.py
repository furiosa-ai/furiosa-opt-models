from types import SimpleNamespace

from pytest import MonkeyPatch

from furiosa_opt_vllm import paging
from furiosa_opt_vllm.decoder import Decoder
from furiosa_opt_vllm.runner import Runner


def test_available_memory_reads_runner_workspace(monkeypatch: MonkeyPatch) -> None:
    """Cache budgeting subtracts the runner's workspace before sizing pages."""
    cache = SimpleNamespace(max_blocks_for_budget=lambda memory, others: memory // 64)
    runner = object.__new__(Runner)
    runner.model = Decoder(
        SimpleNamespace(cache=cache),
        None,
        None,
        None,
        SimpleNamespace(available=1024, capacity=1024),
        32,
    )
    runner.vllm_config = SimpleNamespace(
        cache_config=SimpleNamespace(kv_cache_memory_bytes=None, gpu_memory_utilization=1),
    )
    monkeypatch.setattr(Decoder, "workspace", 32)
    runner.selection = SimpleNamespace(capacity=lambda blocks: blocks)
    monkeypatch.setattr(
        paging, "describe", lambda _: {"layer": SimpleNamespace(page_size_bytes=64)}
    )
    assert paging.available(runner) == 960
