"""The evaluation tools' arithmetic and formats, on hand-computed inputs."""

from __future__ import annotations

import io
import json
import random
import sys
import time
from pathlib import Path
from typing import Any

import pytest
from integrations.evaluation import accuracy, changepoint, images, power, serving
from integrations.evaluation.fidelity import beyond
from integrations.evaluation.records import Record, percentile, read, record, tag, write

pytestmark = pytest.mark.cpu

TAGS = {"framework": "vllm", "model": "org/M-1", "scenario": "8-3", "batch": 2}


def row(**changes: Any) -> dict[str, Any]:
    """A run of two requests: 100 and 300 ms to the first token, then 3 tokens."""
    return {
        "max_concurrency": 2,
        "num_prompts": 2,
        "completed": 2,
        "failed": 0,
        "duration": 2.0,
        "request_throughput": 1.0,
        "output_throughput": 3.0,
        "total_output_tokens": 6,
        "median_ttft_ms": 200.0,
        "p99_ttft_ms": 298.0,
        "ttfts": [0.1, 0.3],
        "latencies": [0.5, 2.0],
        "output_lens": [3, 3],
        "start_times": [100.0, 100.0],
        **changes,
    }


def values(records: list[Record]) -> dict[str, float]:
    return {r["metric"].removeprefix("furiosa_opt."): r["value"] for r in records}


def constant(watts: float, start: float, end: float, chip: int = 0) -> list[power.Sample]:
    ticks = round((end - start) / 0.1) + 1
    return [power.Sample(t=start + i / 10, chip=chip, watts=watts) for i in range(ticks)]


def test_record_is_tagged_as_datadog_stores_it(tmp_path: Path) -> None:
    assert tag("model", "Qwen/Qwen3-0.6B@x y") == "model:qwen/qwen3-0.6b_x_y"
    item = record("serving", "ttft_ms", 1, {"model": "M", "batch": 2})
    assert item == {
        "metric": "furiosa_opt.serving.ttft_ms",
        "tags": ["batch:2", "model:m"],
        "value": 1.0,
    }
    assert write([item, item], tmp_path / "new" / "r.jsonl") == 2
    assert list(read(tmp_path / "new" / "r.jsonl")) == [item, item]
    with pytest.raises(ValueError, match="not finite"):
        _ = record("serving", "ttft_ms", float("nan"), {})
    with pytest.raises(ValueError, match="empty tag"):
        _ = record("serving", "ttft_ms", 1, {"model": ""})


def test_percentile_interpolates() -> None:
    assert percentile([4, 1, 2, 3], 0.5) == 2.5
    assert percentile([1], 0.99) == 1


def test_energy_integrates_each_chip_over_the_window() -> None:
    samples = constant(50, 0, 10) + constant(30, 0, 10, chip=1)
    window = power.energy(samples, 2.05, 4.05)
    assert window is not None
    assert window.joules == pytest.approx(160)
    assert window.watts == pytest.approx(80)
    assert window.watts_p95 == pytest.approx(80)
    # A ramp from 0 to 100 W over 10 s holds 500 J.
    ramp = [power.Sample(t=i / 10, chip=0, watts=i) for i in range(101)]
    total = power.energy(ramp, 0, 10)
    assert total is not None and total.joules == pytest.approx(500)
    assert power.energy(samples, 2, 2.5) is None, "too few ticks to integrate"


def test_sampler_reads_the_visible_board(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for index, chip in enumerate((3, 1)):
        board = tmp_path / f"hwmon{index}"
        board.mkdir()
        _ = (board / "name").write_text(f"rngd{chip}\n")
        _ = (board / "power1_average").write_text(f"{chip}5000000\n")
        _ = (tmp_path / f"npu{chip}mgmt").touch()
    monkeypatch.delenv("FURIOSA_VISIBLE_CHIPS", raising=False)
    assert power.visible(tmp_path) == [1, 3]
    monkeypatch.setenv("FURIOSA_VISIBLE_CHIPS", "3,1")
    assert power.visible(tmp_path) == [3, 1]
    with pytest.raises(FileNotFoundError):
        _ = power.boards([2], tmp_path)
    output = io.StringIO()
    before = time.perf_counter()
    with power.Sampler(power.boards([3], tmp_path), output, 0.01):
        time.sleep(0.05)
    samples = [json.loads(line) for line in output.getvalue().splitlines()]
    assert len(samples) >= 2
    assert all(s["chip"] == 3 and s["watts"] == 35 for s in samples)
    assert before <= samples[0]["t"] <= time.perf_counter()


def test_power_runs_the_command_without_a_sensor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def missing(_: object) -> None:
        raise FileNotFoundError("no sensor")

    monkeypatch.setattr(power, "boards", missing)
    command = [sys.executable, "-c", "raise SystemExit(7)"]
    assert power.run(command, [0], tmp_path / "power.jsonl", 0.1) == 7


def test_serving_records_latency_goodput_and_energy() -> None:
    slo = {"ttft": 200, "tpot": 250}
    got = values(list(serving.measure(row(), TAGS, slo, constant(60, 99, 103))))
    assert got == pytest.approx(
        {
            "serving.ttft_ms": 200,
            "serving.ttft_p99_ms": 298,
            "serving.requests_per_s": 1,
            "serving.tokens_per_s": 3,
            # The first request takes 200 ms a token; the second misses both objectives.
            "serving.goodput": 0.5,
            "efficiency.watts": 60,
            "efficiency.watts_p95": 60,
            "efficiency.joules_per_request": 60,
            "efficiency.joules_per_token": 20,
        }
    )


def test_serving_refuses_a_partial_run() -> None:
    with pytest.raises(ValueError, match="1 of 2 completed"):
        _ = list(serving.measure(row(completed=1), TAGS))


def test_images_leave_the_rows_serving_reads() -> None:
    seen: list[int] = []

    def request(index: int) -> None:
        seen.append(index)
        time.sleep(0.02)

    got = images.drive(request, 2, 4)
    assert sorted(seen) == [0, 1, 2, 3]
    assert 0.04 <= got["duration"] < 0.08
    measured = values(list(serving.measure(got, TAGS, {"request": 10_000})))
    assert measured["serving.request_ms"] >= 20
    assert measured["serving.goodput"] == measured["serving.requests_per_s"]
    assert "serving.tokens_per_s" not in measured


def test_accuracy_keeps_each_score_with_its_error() -> None:
    results = {
        "config": {"limit": None},
        "results": {
            "gsm8k": {
                "alias": "gsm8k",
                "exact_match,strict-match": 0.4,
                "exact_match_stderr,strict-match": 0.01,
                "acc,none": 0.5,
                "acc_stderr,none": "N/A",
            }
        },
    }
    got = {
        (r["metric"], r["tags"][1]): r["value"]
        for r in accuracy.measure(results, {"framework": "vllm", "model": "m"})
    }
    assert got == {
        ("furiosa_opt.accuracy.score", "metric:exact_match-strict-match"): 0.4,
        ("furiosa_opt.accuracy.stderr", "metric:exact_match-strict-match"): 0.01,
        ("furiosa_opt.accuracy.score", "metric:acc"): 0.5,
    }
    with pytest.raises(ValueError, match="limited"):
        _ = list(accuracy.measure({**results, "config": {"limit": 10}}, {}))


def noise(center: float, count: int, generator: random.Random) -> list[float]:
    return [generator.gauss(center, center * 0.01) for _ in range(count)]


def test_changepoint_finds_steps_and_no_noise() -> None:
    generator = random.Random(1)
    steps = noise(100, 20, generator) + noise(110, 15, generator) + noise(95, 20, generator)
    found = changepoint.shifts(steps)
    assert [s.index for s in found] == [20, 35]
    assert found[0].change == pytest.approx(0.10, abs=0.02)
    # At alpha 0.01 without a least shift, steady series stay quiet but for chance.
    flagged = sum(
        bool(changepoint.shifts(noise(100, 30, generator), least=0, permutations=199))
        for _ in range(40)
    )
    assert flagged <= 3
    assert changepoint.shifts([5.0] * 30) == []
    # One outlier night is not a shift.
    assert changepoint.shifts([*noise(100, 15, generator), 150, *noise(100, 15, generator)]) == []


def test_changepoint_reads_a_series_in_time_order() -> None:
    def series(commit: str, at: int, value: float) -> dict[str, Any]:
        return {"scope": f"commit:{commit},model:m", "pointlist": [[at, None], [at + 1, value]]}

    answer = {"series": [series("b", 20, 2), series("a", 10, 1)]}
    assert changepoint.ordered(answer, ["model"]) == {"m": [("a", 1), ("b", 2)]}
    with pytest.raises(RuntimeError, match="denied"):
        _ = changepoint.ordered({"errors": ["denied"]}, ["model"])


def test_every_recorded_metric_is_a_listed_series() -> None:
    """The publish step waits for exactly the tags `series.json` lists."""
    listed = json.loads(changepoint.SERIES.read_text())
    recorded = [
        *serving.measure(row(), TAGS, {"ttft": 1}, constant(1, 99, 103)),
        *accuracy.measure(
            {"results": {"t": {"m,f": 1, "m_stderr,f": 1}}}, {"framework": "f", "model": "m"}
        ),
    ]
    for item in recorded:
        name = item["metric"].removeprefix("furiosa_opt.")
        assert sorted(t.partition(":")[0] for t in item["tags"]) == sorted(listed[name]), name


def test_fidelity_limits_have_a_side() -> None:
    limits = {"top1": 0.97, "kl": 0.01}
    assert beyond({"top1": 0.98, "kl": 0.005}, limits) == []
    assert len(beyond({"top1": 0.96, "kl": 0.02}, limits)) == 2
    assert beyond({"top1": 0.98}, limits) == []
