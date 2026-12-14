"""The phases of each request's load from the tiers, one line an event, in `handoff.log` of the
directory `furiosa.trace` names: `<event> <microseconds of time.monotonic_ns> <fields>`, the
clock of the serving timing hooks.

- `lookup <request> <tokens | retry>`: a step's prefix lookup of a waiting request.
- `resume <request> <end> <boundary> <held>`: on a prefill server, a lookup whose prefix ends at
  `end` before the prompt's last aligned block, the deepest boundary within that block of a partial
  record the server stored for the prompt (0 for none), and whether the host tier holds the record.
- `promote <request> <chunks>`, `promoted <request> <ok>`: a disk tier's copy of the chunks to the
  host tier, submitted and ended.
- `issue <request> <job>...`: the step that allocated the request's blocks issues its load.
- `commit <request> <version> <blocks>`: the load declares its open C128 states committed in
  `version`.
- `copy <job> <store>`, `copied <job>`: the worker starts the job's copy and finds it ended.
- `recved <request>`: the scheduler learns that the request's load ended.
- `first <request>`: the request's first scheduled rows.
- `refused <request> <chip>`: a step's refusal of a placed waiting prompt whose chip lacks its
  blocks, before its lookup.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import final


@final
class Trace:
    """Appends the events of the hand-off trace."""

    def __init__(self, path: Path) -> None:
        self.file = path.open("a", buffering=1)

    @classmethod
    def open(cls, directory: Path | None) -> Trace | None:
        """The trace in `directory`, `None` without one."""
        return None if directory is None else cls(directory / "handoff.log")

    def __call__(self, event: str, *fields: object) -> None:
        _ = self.file.write(
            " ".join((event, str(time.monotonic_ns() // 1000), *map(str, fields))) + "\n"
        )

    def close(self) -> None:
        self.file.close()
