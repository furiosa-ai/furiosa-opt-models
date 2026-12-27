"""The measurement record every evaluation tool writes and the publish step reads."""

from __future__ import annotations

import json
import math
import re
from collections.abc import Iterable, Iterator, Mapping
from pathlib import Path
from typing import Final, TypedDict

#: The namespace of every published metric.
PREFIX: Final = "furiosa_opt"

_UNSUPPORTED: Final = re.compile(r"[^a-z0-9_./-]")


class Record(TypedDict):
    """One measurement: `furiosa_opt.<axis>.<name>`, its `key:value` tags, and a finite value."""

    metric: str
    tags: list[str]
    value: float


def tag(key: str, value: object) -> str:
    """`key:value` as Datadog stores it: lowercased, unsupported characters as `_`.

    The collect step's `jq` applies the same rule to trace tags, so a series keeps one name
    whichever tool wrote it.
    """
    return f"{key}:{_UNSUPPORTED.sub('_', str(value).lower())}"


def record(axis: str, name: str, value: float, tags: Mapping[str, object]) -> Record:
    """A record of `value` for `furiosa_opt.<axis>.<name>`, tagged in key order.

    Raises:
        ValueError: `value` is not finite, or a tag value is empty.
    """
    if not math.isfinite(value):
        raise ValueError(f"{axis}.{name} {dict(tags)}: {value} is not finite")
    if any(str(v) == "" for v in tags.values()):
        raise ValueError(f"{axis}.{name}: empty tag in {dict(tags)}")
    return Record(
        metric=f"{PREFIX}.{axis}.{name}",
        tags=[tag(k, tags[k]) for k in sorted(tags)],
        value=float(value),
    )


def write(records: Iterable[Record], path: Path) -> int:
    """Append `records` to the JSON-lines file at `path`; return how many were written."""
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("a") as file:
        for item in records:
            _ = file.write(json.dumps(item, separators=(",", ":")) + "\n")
            count += 1
    return count


def read(path: Path) -> Iterator[Record]:
    """The records of the JSON-lines file at `path`."""
    with path.open() as file:
        for line in file:
            if line.strip():
                yield json.loads(line)


def median(values: Iterable[float]) -> float:
    """The lower median, as the collect step's `jq` takes it, so both agree on even counts."""
    ordered = sorted(values)
    if not ordered:
        raise ValueError("median of no values")
    return ordered[(len(ordered) - 1) // 2]


def percentile(values: Iterable[float], fraction: float) -> float:
    """The `fraction` quantile by linear interpolation between the closest ranks."""
    ordered = sorted(values)
    if not ordered:
        raise ValueError("percentile of no values")
    position = fraction * (len(ordered) - 1)
    low = math.floor(position)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)
