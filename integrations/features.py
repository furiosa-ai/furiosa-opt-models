"""Read plugin support from the serving feature table."""

from pathlib import Path
from typing import NamedTuple
from xml.etree import ElementTree

import pytest


class Support(NamedTuple):
    supported: bool
    reason: str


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
            support = cells[mark.args[0]]
            if not support.supported:
                item.add_marker(pytest.mark.skip(reason=support.reason))
