"""Sample RNGD board power while a command runs, and integrate it over measured windows.

Each RNGD board reports its total power, `RMS_TOTAL`, in microwatts through hwmon as
`power1_average`. The sampler reads the boards of the chips a workload holds every interval and
appends one JSON line per board and tick, `{"t": <seconds>, "chip": <index>, "watts": ..}`, so the
sampler and the tool that later reads its windows need not share a process. `t` is
`time.perf_counter()`, the host-wide monotonic clock that `vllm bench serve` stamps requests with:

    python -m integrations.evaluation.power run --output power.jsonl -- <command>

This is accelerator board power, not wall power: the host, fans and power supply lie outside it.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import threading
import time
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final, TextIO, TypedDict, final

from integrations.evaluation.records import percentile

#: Where the kernel lists hwmon devices.
HWMON: Final = Path("/sys/class/hwmon")
#: Where the driver lists installed chips.
DEVICES: Final = Path("/dev/rngd")
#: Ticks a window needs before its energy is recorded, as MLPerf Power requires a minimum run.
MINIMUM_SAMPLES: Final = 10


class Sample(TypedDict):
    t: float
    chip: int
    watts: float


@dataclass(frozen=True)
class Energy:
    """What the boards drew in one window: average and 95th-percentile watts, and joules."""

    seconds: float
    watts: float
    watts_p95: float
    joules: float
    samples: int


def boards(chips: Iterable[int], root: Path = HWMON) -> dict[int, Path]:
    """The `power1_average` file of each chip's board, found by its hwmon name `rngd<chip>`.

    Raises:
        FileNotFoundError: A chip has no RNGD hwmon device.
    """
    names = {
        (entry / "name").read_text().strip(): entry
        for entry in sorted(root.iterdir())
        if (entry / "name").is_file()
    }
    found: dict[int, Path] = {}
    for chip in chips:
        entry = names.get(f"rngd{chip}")
        if entry is None or not (entry / "power1_average").is_file():
            raise FileNotFoundError(f"no RNGD power sensor for chip {chip} under {root}")
        found[chip] = entry / "power1_average"
    return found


def visible(devices: Path = DEVICES) -> list[int]:
    """The chips a workload may open, in the order the engine's `Placement.visible` takes them:
    those `FURIOSA_VISIBLE_CHIPS` lists, else every installed chip in index order."""
    listed = [c.strip() for c in os.environ.get("FURIOSA_VISIBLE_CHIPS", "").split(",")]
    if any(listed):
        return [int(c) for c in listed if c]
    nodes = (re.fullmatch(r"npu(\d+)mgmt", node.name) for node in devices.glob("npu*mgmt"))
    return sorted(int(node[1]) for node in nodes if node)


@final
class Sampler:
    """A thread that appends a sample of each board every `interval` seconds until stopped."""

    def __init__(self, sensors: Mapping[int, Path], output: TextIO, interval: float) -> None:
        if interval <= 0:
            raise ValueError(f"interval {interval} s is not positive")
        self._sensors = dict(sensors)
        self._output = output
        self._interval = interval
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="power-sampler", daemon=True)

    def __enter__(self) -> Sampler:
        self._thread.start()
        return self

    def __exit__(self, *_: object) -> None:
        self._stop.set()
        self._thread.join()
        self._output.flush()

    def _run(self) -> None:
        deadline = time.monotonic()
        while True:
            now = time.perf_counter()
            for chip, sensor in self._sensors.items():
                watts = int(sensor.read_text()) / 1e6
                line = Sample(t=now, chip=chip, watts=watts)
                _ = self._output.write(json.dumps(line) + "\n")
            deadline += self._interval
            if self._stop.wait(max(0.0, deadline - time.monotonic())):
                return


def load(path: Path) -> list[Sample]:
    """The samples of the JSON-lines file at `path`, in time order."""
    with path.open() as file:
        samples: list[Sample] = [json.loads(line) for line in file if line.strip()]
    return sorted(samples, key=lambda s: (s["t"], s["chip"]))


def energy(
    samples: Sequence[Sample], start: float, end: float, minimum: int = MINIMUM_SAMPLES
) -> Energy | None:
    """The boards' energy between clock readings `start` and `end`, or `None` for a window with
    fewer than `minimum` ticks of every chip.

    Each chip's power is integrated by the trapezoid rule over its own ticks inside the window,
    held flat from the window's edges to its first and last tick, and the chips are summed.
    """
    if end <= start:
        raise ValueError(f"window [{start}, {end}] is empty")
    by_chip: dict[int, list[tuple[float, float]]] = defaultdict(list)
    for sample in samples:
        if start <= sample["t"] <= end:
            by_chip[sample["chip"]].append((sample["t"], sample["watts"]))
    if not by_chip or any(len(points) < minimum for points in by_chip.values()):
        return None
    joules = 0.0
    for points in by_chip.values():
        joules += points[0][1] * (points[0][0] - start) + points[-1][1] * (end - points[-1][0])
        for (t0, w0), (t1, w1) in zip(points, points[1:], strict=False):
            joules += (w0 + w1) / 2 * (t1 - t0)
    # The boards' summed power at each tick, read where every chip sampled together.
    ticks: dict[float, float] = defaultdict(float)
    for points in by_chip.values():
        for t, watts in points:
            ticks[round(t, 3)] += watts
    seconds = end - start
    return Energy(
        seconds=seconds,
        watts=joules / seconds,
        watts_p95=percentile(ticks.values(), 0.95),
        joules=joules,
        samples=min(len(points) for points in by_chip.values()),
    )


def run(command: Sequence[str], chips: Sequence[int], output: Path, interval: float) -> int:
    """Run `command` while sampling the boards of `chips` into `output`; return its exit code.

    A host without the sensors still runs the command, so a missing one costs only the energy.
    """
    try:
        sensors = boards(chips)
    except FileNotFoundError as error:
        print(f"::warning::Energy is not measured: {error}", file=sys.stderr)
        return subprocess.run(command, check=False).returncode
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("a") as file, Sampler(sensors, file, interval):
        return subprocess.run(command, check=False).returncode


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m integrations.evaluation.power")
    commands = parser.add_subparsers(dest="action", required=True)
    sample = commands.add_parser("run", help="run a command while sampling board power")
    _ = sample.add_argument("--count", type=int, default=1, help="chips the command opens")
    _ = sample.add_argument("--interval-ms", type=float, default=100.0)
    _ = sample.add_argument("--output", type=Path, required=True)
    _ = sample.add_argument("command", nargs="+", help="the command, after --")
    args = parser.parse_args(argv)
    chips = visible()[: args.count]
    if len(chips) < args.count:
        parser.error(f"{args.count} chips requested, {len(chips)} visible")
    return run(args.command, chips, args.output, args.interval_ms / 1000)


if __name__ == "__main__":
    sys.exit(main())
