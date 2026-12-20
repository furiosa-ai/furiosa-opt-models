"""Documented vLLM serve flags, chip topology sizing, and nightly collection contracts."""

import subprocess
import sys
from contextlib import suppress
from pathlib import Path

import pytest
from integrations.conftest import INVENTORY, Row
from integrations.features import Collector
from integrations.vllm_test_support import (
    chips_for_flags,
    chips_for_options,
    parse_flags,
    parse_options,
    prefix_caching_enabled,
    stop,
)
from pydantic import ValidationError


@pytest.mark.parametrize(
    ("flags", "expected"),
    [
        (["--language-model-only"], {"language_model_only": True}),
        (["--no-language-model-only"], {"language_model_only": False}),
        (["--no-enable-prefix-caching"], {"enable_prefix_caching": False}),
        (
            ["--no-enable-prefix-caching", "--enable-prefix-caching"],
            {"enable_prefix_caching": True},
        ),
    ],
)
def test_parses_booleans(flags: list[str], expected: dict[str, bool]) -> None:
    """Documented boolean flags preserve their polarity and last occurrence."""
    assert parse_flags(flags) == expected
    parsed = parse_options({"id": "checkpoint", "task": "text", "revision": "a" * 40}, flags)
    assert parsed == {"model": "checkpoint", "revision": "a" * 40, **expected}


def test_prefix_caching_follows_flag_parser() -> None:
    """Row prefix-cache filtering delegates to the shared flag parser."""
    base: Row = {"id": "checkpoint", "task": "text", "revision": "a" * 40}
    assert prefix_caching_enabled(base) is True
    assert (
        prefix_caching_enabled(
            {
                "id": "checkpoint",
                "task": "text",
                "revision": "a" * 40,
                "serve": ["--no-enable-prefix-caching"],
            }
        )
        is False
    )


def test_preserves_pinned_revision() -> None:
    """Pinned inventory rows forward their revision into `LLM` options."""
    parsed = parse_options({"id": "checkpoint", "task": "text", "revision": "a" * 40}, [])
    assert parsed == {"model": "checkpoint", "revision": "a" * 40}


def test_refuses_unknown() -> None:
    """Unknown documented flags fail at the options boundary."""
    with pytest.raises(ValidationError):
        _ = parse_options(
            {"id": "checkpoint", "task": "text", "revision": "a" * 40},
            ["--no-unknown"],
        )


def test_nightly_collects_quantized_witnesses(tmp_path: Path) -> None:
    """Nightly collection runs every text checkpoint and marks only FP8/NVFP4 ones quantized."""
    items = Collector.collect(
        [Path(__file__).resolve().parents[1] / "npu/test_generation.py"],
        tmp_path / "collected.json",
    )
    Collector.assert_quantized(items, "test_greedy_matches")
    greedy = {item.row_id for item in items if item.name == "test_greedy_matches"}
    assert greedy == {row["id"] for row in INVENTORY.task("text")}, greedy
    assert any(
        item.name == "test_prefix_cache"
        and not item.skipped
        and "Automatic prefix caching" in item.features
        for item in items
    ), "Expected at least one unskipped nightly item for test_prefix_cache"


def test_derives_chip_count_from_topology_and_draft_config() -> None:
    """Chip leasing derives count from tp * dp plus separate draft chips."""
    assert chips_for_options({}) == 1
    assert chips_for_options({"tensor_parallel_size": 2, "data_parallel_size": 3}) == 6
    assert chips_for_options({"speculative_config": {"method": "ngram"}}) == 1
    assert chips_for_options({"speculative_config": {"method": "draft_model", "model": "m"}}) == 2
    assert chips_for_flags(["Qwen/Qwen3-0.6B", "-tp", "2", "--data-parallel-size=2"]) == 4
    assert chips_for_flags(["m", "--speculative-config", '{"method":"draft_model"}']) == 2


def test_stops_every_process_a_server_started() -> None:
    """Stopping a server ends its process group, including children that ignore SIGTERM."""
    import psutil

    child = (
        "import os, signal, time\n"
        "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
        "print(os.getpid(), flush=True)\n"
        "time.sleep(600)\n"
    )
    starts = f"import subprocess, sys, time\nsubprocess.Popen([sys.executable, '-c', {child!r}])\n"
    command = [sys.executable, "-c", starts + "time.sleep(600)\n"]
    with subprocess.Popen(command, stdout=subprocess.PIPE, process_group=0) as server:
        assert server.stdout is not None
        survivor = psutil.Process(int(server.stdout.readline()))
        stop(server, 1)
    with suppress(psutil.NoSuchProcess):
        assert survivor.status() == psutil.STATUS_ZOMBIE
