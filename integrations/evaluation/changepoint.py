"""Find the nights on which a measurement shifted.

A fixed threshold flags noise and misses drift, so each nightly series is split where its
distribution changes: E-divisive means (Matteson & James 2014), as MongoDB (Daly et al., ICPE 2020)
and DataStax Hunter scan theirs. The scan reads the history from Datadog and prints Markdown:

    python -m integrations.evaluation.changepoint --days 60
"""

from __future__ import annotations

import argparse
import json
import os
import random
import statistics
import sys
import time
import urllib.parse
import urllib.request
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

SERIES: Final = Path(__file__).resolve().parents[2] / ".github/actions/metrics/series.json"
API: Final = "https://api.us3.datadoghq.com/api/v1/query"

#: Chance of reporting a shift in a series that has none.
ALPHA: Final = 0.01
#: Nights a distribution needs on either side of a shift.
SEGMENT: Final = 5
#: Least relative shift of the median worth a report: the budget of a forward measurement.
SHIFT: Final = 0.03
PERMUTATIONS: Final = 499
#: Kernel cycles barely vary, so their budget against the base commit already finds each step.
SKIPPED: Final = frozenset({"kernel.cycles", "accuracy.stderr"})


@dataclass(frozen=True)
class Shift:
    """A change of distribution between nights `index - 1` and `index`."""

    index: int
    before: float
    after: float
    p: float

    @property
    def change(self) -> float:
        """The relative change of the median; infinite from zero."""
        if self.before == 0:
            return float("inf") if self.after else 0.0
        return (self.after - self.before) / abs(self.before)


def split(values: Sequence[float], segment: int = SEGMENT) -> tuple[int, float]:
    """The split of `values` with the largest energy distance between its sides, and that
    statistic; each side keeps at least `segment` values."""
    n = len(values)
    left = right = cross = 0.0
    right = sum(abs(a - b) for i, a in enumerate(values) for b in values[i + 1 :])
    best = (0, float("-inf"))
    for at in range(1, n):
        # Move one value from the right side to the left.
        moved = values[at - 1]
        to_left = sum(abs(moved - v) for v in values[: at - 1])
        to_right = sum(abs(moved - v) for v in values[at:])
        left += to_left
        right -= to_right
        cross += to_right - to_left
        if at < segment or n - at < segment:
            continue
        m, k = at, n - at
        distance = 2 * cross / (m * k)
        distance -= 2 * left / (m * (m - 1)) + 2 * right / (k * (k - 1))
        if (statistic := m * k / n * distance) > best[1]:
            best = (at, statistic)
    return best


def shifts(
    values: Sequence[float],
    *,
    alpha: float = ALPHA,
    segment: int = SEGMENT,
    least: float = SHIFT,
    permutations: int = PERMUTATIONS,
) -> list[Shift]:
    """The significant shifts of `values`, in order, of at least `least` of the median.

    A split is significant when at most `alpha` of random orders of the same values split as
    well; each side is then searched on its own.
    """
    if segment < 2:
        raise ValueError("a segment needs two values to have a spread")
    generator = random.Random(0)

    def search(start: int, end: int) -> list[Shift]:
        part = list(values[start:end])
        if len(part) < 2 * segment:
            return []
        at, statistic = split(part, segment)
        exceeded, shuffled = 0, part[:]
        for _ in range(permutations):
            generator.shuffle(shuffled)
            exceeded += split(shuffled, segment)[1] >= statistic
            if (exceeded + 1) / (permutations + 1) > alpha:
                return []
        found = Shift(
            start + at,
            statistics.median(part[:at]),
            statistics.median(part[at:]),
            (exceeded + 1) / (permutations + 1),
        )
        return [*search(start, start + at), found, *search(start + at, end)]

    return [shift for shift in search(0, len(values)) if abs(shift.change) >= least]


def history(metric: str, tags: Sequence[str], days: int) -> dict[str, list[tuple[str, float]]]:
    """Each nightly series of `metric`: its `(commit, value)` points in time order, by tags."""
    now = int(time.time())
    group = ",".join([*tags, "commit"])
    query = f"avg:furiosa_opt.{metric}{{event:schedule,!fork:true,!stage:sample}} by {{{group}}}"
    parameters = urllib.parse.urlencode({"from": now - days * 86400, "to": now, "query": query})
    request = urllib.request.Request(
        f"{API}?{parameters}",
        headers={
            "DD-API-KEY": os.environ["DATADOG_API_KEY"],
            "DD-APPLICATION-KEY": os.environ["DATADOG_APP_KEY"],
        },
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        return ordered(json.load(response), tags)


def ordered(answer: Mapping[str, Any], tags: Sequence[str]) -> dict[str, list[tuple[str, float]]]:
    """A Datadog answer's series, one point a commit: its last.

    Raises:
        RuntimeError: Datadog reports an error.
    """
    if answer.get("errors") or answer.get("error"):
        raise RuntimeError(f"Datadog: {answer.get('errors') or answer['error']}")
    points: dict[str, list[tuple[float, str, float]]] = defaultdict(list)
    for series in answer.get("series", []):
        scope = dict(part.partition(":")[::2] for part in series["scope"].split(","))
        values = [(t, v) for t, v in series["pointlist"] if v is not None]
        if values and "commit" in scope:
            at, value = values[-1]
            points[", ".join(scope.get(t, "") for t in tags)].append((at, scope["commit"], value))
    return {key: [(c, v) for _, c, v in sorted(rows)] for key, rows in points.items()}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m integrations.evaluation.changepoint")
    _ = parser.add_argument("--days", type=int, default=60)
    args = parser.parse_args(argv)
    rows: list[str] = []
    for metric, tags in json.loads(SERIES.read_text()).items():
        if metric in SKIPPED:
            continue
        for key, points in sorted(history(metric, tags, args.days).items()):
            for shift in shifts([value for _, value in points]):
                commits = f"{points[shift.index - 1][0]}..{points[shift.index][0]}"
                rows.append(
                    f"| {metric} | {key} | `{commits}` | {shift.before:.4g} | {shift.after:.4g}"
                    f" | {shift.change:+.1%} | {shift.p:.3f} |"
                )
    print(f"### Shifts in the last {args.days} days\n")
    if rows:
        print("| Measurement | Series | Commits | Before | After | Change | p |")
        print("| --- | --- | --- | --- | --- | --- | --- |")
    print("\n".join(rows) or "None.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
