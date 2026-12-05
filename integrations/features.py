"""Read plugin support from the serving feature table."""

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Final, Literal, NamedTuple
from xml.etree import ElementTree

import pytest

When = Literal["supported", "unsupported", "always"]
WHEN: Final[frozenset[When]] = frozenset({"supported", "unsupported", "always"})


class Support(NamedTuple):
    supported: bool
    reason: str


def parse_when(value: object) -> When:
    """Parse a feature mark's `when` mode."""
    match value:
        case "supported":
            return "supported"
        case "unsupported":
            return "unsupported"
        case "always":
            return "always"
        case _:
            raise ValueError(f"feature mark `when` must be one of {sorted(WHEN)}, got {value!r}")


def features(framework: str) -> dict[str, Support]:
    section = (
        (Path(__file__).resolve().parents[1] / "docs/serving/index.md")
        .read_text()
        .split("## Feature support\n", 1)[1]
        .split("\n## ", 1)[0]
    )
    table = [line.split("|")[1:-1] for line in section.splitlines() if line.startswith("|")]
    column = [cell.strip() for cell in table[0]].index(framework)
    cells = {
        row[0].strip(): ElementTree.fromstring(
            row[column].strip().split("</span>", 1)[0] + "</span>"
        )
        for row in table[2:]
    }
    return {
        name: Support("support-yes" in cell.attrib["class"].split(), "".join(cell.itertext()))
        for name, cell in cells.items()
    }


def mark_unsupported(framework: str, items: list[pytest.Item]) -> None:
    cells = features(framework)
    for item in items:
        for mark in item.iter_markers("feature"):
            args: Sequence[object] = mark.args
            kwargs: Mapping[str, object] = mark.kwargs
            if len(args) != 1 or not isinstance(args[0], str):
                raise ValueError(f"feature mark expects one feature name, got {args!r}")
            unknown = set(kwargs) - {"when"}
            if unknown:
                raise ValueError(f"feature mark accepts only `when`, got {sorted(unknown)!r}")
            name = args[0]
            when = parse_when(kwargs.get("when", "supported"))
            support = cells[name]
            if when == "supported" and not support.supported:
                item.add_marker(pytest.mark.skip(reason=support.reason))
            elif when == "unsupported" and support.supported:
                item.add_marker(pytest.mark.skip(reason=f"{name}: {support.reason}"))
