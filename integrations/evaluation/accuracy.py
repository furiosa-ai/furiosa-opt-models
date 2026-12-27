"""Records of lm-evaluation-harness results.

`lm-eval run --output_path <directory>` writes `results_*.json`; each task's metrics become a
score and its standard error:

    python -m integrations.evaluation.accuracy --results results --framework vllm \\
        --model Qwen/Qwen3-0.6B --output records.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

from integrations.evaluation.records import Record, record, write


def measure(results: Mapping[str, Any], tags: Mapping[str, object]) -> Iterator[Record]:
    """The records of one harness run.

    The harness names a metric `<metric>,<filter>` and its error `<metric>_stderr,<filter>`.

    Raises:
        ValueError: The run holds no score, or covers part of a task.
    """
    if results.get("config", {}).get("limit") is not None:
        raise ValueError("the run was limited to part of each task")
    count = 0
    for task, metrics in results["results"].items():
        for key, value in metrics.items():
            name, comma, kind = key.partition(",")
            if not comma or name.endswith("_stderr") or not isinstance(value, int | float):
                continue
            metric = name if kind == "none" else f"{name}-{kind}"
            labels = {**tags, "task": task, "metric": metric}
            yield record("accuracy", "score", value, labels)
            count += 1
            error = metrics.get(f"{name}_stderr,{kind}")
            if isinstance(error, int | float):
                yield record("accuracy", "stderr", error, labels)
    if not count:
        raise ValueError("the run holds no score")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m integrations.evaluation.accuracy")
    _ = parser.add_argument("--results", type=Path, required=True)
    _ = parser.add_argument("--framework", choices=("vllm", "sglang"), required=True)
    _ = parser.add_argument("--model", required=True)
    _ = parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    files = sorted(args.results.rglob("results_*.json"))
    if len(files) != 1:
        parser.error(f"expected one results_*.json under {args.results}, found {len(files)}")
    tags = {"framework": args.framework, "model": args.model}
    _ = write(measure(json.loads(files[0].read_text()), tags), args.output)
    return 0


if __name__ == "__main__":
    sys.exit(main())
