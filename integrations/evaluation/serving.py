"""Records of a serving sweep: latency, throughput, goodput and energy at each concurrency.

`vllm bench serve --save-detailed` drives vLLM and SGLang servers alike and `images` drives the
image endpoint; each leaves a `summary.json` of one row per run under
`<sweep>/<checkpoint>/<scenario>/<width>/`. This module turns the rows into records:

    python -m integrations.evaluation.serving --sweep sweep --framework vllm \\
        --model Qwen/Qwen3-0.6B --power power.jsonl --output records.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any, Final

from integrations.evaluation import power
from integrations.evaluation.records import Record, percentile, record, write

INVENTORY: Final = Path(__file__).resolve().parents[2] / "docs/models/inventory.json"

#: Each latency's name in the records and in a sweep's rows.
LATENCIES: Final = {"ttft": "ttft", "tpot": "tpot", "request": "e2el"}


def latencies(row: Mapping[str, Any]) -> dict[str, list[float]]:
    """Each request's latencies in milliseconds, from a row's per-request lists."""
    requests = {"request": [1000 * s for s in row["latencies"]]}
    if row.get("ttfts"):
        requests["ttft"] = [1000 * s for s in row["ttfts"]]
        # As vLLM defines it: the time after the first token over the tokens after it.
        requests["tpot"] = [
            1000 * (latency - ttft) / (tokens - 1) if tokens > 1 else 0.0
            for latency, ttft, tokens in zip(
                row["latencies"], row["ttfts"], row["output_lens"], strict=True
            )
        ]
    return requests


def goodput(row: Mapping[str, Any], slo: Mapping[str, float]) -> float:
    """Requests per second that met every objective of `slo`, in milliseconds."""
    requests = latencies(row)
    met = zip(*([value <= slo[name] for value in requests[name]] for name in slo), strict=True)
    return sum(all(request) for request in met) / row["duration"]


def measure(
    row: Mapping[str, Any],
    tags: Mapping[str, object],
    slo: Mapping[str, float] | None = None,
    samples: Sequence[power.Sample] = (),
) -> Iterator[Record]:
    """The records of one run.

    Raises:
        ValueError: A request failed, so the run measured another workload.
    """
    if row["completed"] != row["num_prompts"] or row.get("failed"):
        raise ValueError(f"{dict(tags)}: {row['completed']} of {row['num_prompts']} completed")
    for name, key in LATENCIES.items():
        if (value := row.get(f"median_{key}_ms")) is not None:
            yield record("serving", f"{name}_ms", value, tags)
        if (value := row.get(f"p99_{key}_ms")) is not None:
            yield record("serving", f"{name}_p99_ms", value, tags)
    yield record("serving", "requests_per_s", row["request_throughput"], tags)
    tokens = row.get("total_output_tokens")
    if tokens:
        yield record("serving", "tokens_per_s", row["output_throughput"], tags)
    if slo:
        yield record("serving", "goodput", goodput(row, slo), tags)

    if not row.get("start_times"):
        return
    start = min(row["start_times"])
    window = power.energy(samples, start, start + row["duration"])
    if window is None:
        return
    yield record("efficiency", "watts", window.watts, tags)
    yield record("efficiency", "watts_p95", window.watts_p95, tags)
    yield record("efficiency", "joules_per_request", window.joules / row["completed"], tags)
    if tokens:
        yield record("efficiency", "joules_per_token", window.joules / tokens, tags)


def summarize(latency: Sequence[float]) -> dict[str, float]:
    """The median and 99th percentile of request latencies in seconds, as a sweep's row names
    them."""
    return {
        "median_e2el_ms": 1000 * percentile(latency, 0.5),
        "p99_e2el_ms": 1000 * percentile(latency, 0.99),
    }


def objectives(inventory: Mapping[str, Any], model: str) -> Mapping[str, float] | None:
    """The latency objectives of the task `model` serves, or `None` for one the inventory does not
    list, such as a checkpoint measured by hand."""
    task = next((row["task"] for row in inventory["models"] if row["id"] == model), None)
    return inventory["tasks"][task].get("slo") if task else None


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m integrations.evaluation.serving")
    _ = parser.add_argument("--sweep", type=Path, required=True)
    _ = parser.add_argument("--framework", choices=("vllm", "sglang"), required=True)
    _ = parser.add_argument("--model", required=True)
    _ = parser.add_argument("--power", type=Path, help="samples of evaluation.power")
    _ = parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    slo = objectives(json.loads(INVENTORY.read_text()), args.model)
    samples = power.load(args.power) if args.power and args.power.exists() else []
    summaries = sorted(args.sweep.glob("*/*/*/summary.json"))
    if not summaries:
        parser.error(f"no */*/*/summary.json under {args.sweep}")
    for summary in summaries:
        for row in json.loads(summary.read_text()):
            tags = {
                "framework": args.framework,
                "model": args.model,
                "scenario": summary.parents[1].name,
                "batch": row["max_concurrency"],
            }
            _ = write(measure(row, tags, slo, samples), args.output)
    return 0


if __name__ == "__main__":
    sys.exit(main())
