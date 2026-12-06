"""Read plugin support from the serving feature table."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar, Final, Literal, NamedTuple, cast, final, get_args
from xml.etree import ElementTree

import pytest
from integrations.conftest import REPO_ROOT, Inventory
from typing_extensions import override

QUANTIZED_FEATURE: Final = "Quantized checkpoints (FP8, NVFP4)"

When = Literal["supported", "unsupported", "always"]
WHEN: Final[frozenset[When]] = frozenset(get_args(When))


class Support(NamedTuple):
    supported: bool
    reason: str


class CollectedItem(NamedTuple):
    """Pytest `--collect-only` item metadata; does not represent device execution.

    `skipped` is conservatively True for `skip`, `skipif`, or `xfail(run=False)` marks.
    """

    name: str
    nodeid: str
    row_id: str | None
    quantized: bool
    features: tuple[str, ...]
    skipped: bool


@dataclass(frozen=True)
class FeatureTable(Mapping[str, Support]):
    """One framework column parsed from the serving feature support table."""

    DOC: ClassVar[Path] = REPO_ROOT / "docs/serving/index.md"

    cells: Mapping[str, Support]

    @staticmethod
    def parse_when(value: object) -> When:
        """Parse a feature mark's `when` mode."""
        if isinstance(value, str) and value in WHEN:
            return value
        raise ValueError(f"feature mark `when` must be one of {sorted(WHEN)}, got {value!r}")

    @classmethod
    def parse(cls, markdown: str, framework: str) -> FeatureTable:
        """Parse one framework column from the serving feature table, failing on bad rows."""
        if "## Feature support\n" not in markdown:
            raise ValueError("missing '## Feature support' section")
        section = markdown.split("## Feature support\n", 1)[1].split("\n## ", 1)[0]
        table = [line.split("|")[1:-1] for line in section.splitlines() if line.startswith("|")]
        if len(table) < 3:
            raise ValueError("feature support table has no rows")
        headers = [cell.strip() for cell in table[0]]
        if framework not in headers:
            raise ValueError(f"framework column {framework!r} not found in {headers!r}")
        column = headers.index(framework)
        parsed: dict[str, Support] = {}
        for row in table[2:]:
            if len(row) <= column:
                raise ValueError(f"malformed feature support row: {row!r}")
            name = row[0].strip()
            if not name:
                raise ValueError("feature support table contains an empty feature name")
            if name in parsed:
                raise ValueError(f"duplicate feature name in feature support table: {name!r}")
            raw_cell = row[column].strip()
            if "</span>" not in raw_cell:
                raise ValueError(
                    f"feature {name!r} ({framework}) missing </span> tag: {raw_cell!r}"
                )
            span = ElementTree.fromstring(raw_cell.split("</span>", 1)[0] + "</span>")
            classes = set(span.attrib.get("class", "").split())
            matched = classes & {"support-yes", "support-no"}
            if len(matched) != 1:
                raise ValueError(
                    f"feature {name!r} ({framework}) must carry exactly one of "
                    + f"support-yes or support-no, got {sorted(classes)!r}"
                )
            parsed[name] = Support("support-yes" in matched, "".join(span.itertext()))
        return cls(parsed)

    @classmethod
    def load(cls, framework: str) -> FeatureTable:
        """Load `framework`'s column from `docs/serving/index.md`."""
        return cls.parse(cls.DOC.read_text(), framework)

    def mark(self, items: list[pytest.Item]) -> None:
        """Attach skip marks to `items` whose feature declarations do not match this table."""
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
                when = self.parse_when(kwargs.get("when", "supported"))
                support = self[name]
                if when == "supported" and not support.supported:
                    item.add_marker(pytest.mark.skip(reason=support.reason))
                elif when == "unsupported" and support.supported:
                    item.add_marker(pytest.mark.skip(reason=f"{name}: {support.reason}"))

    @override
    def __getitem__(self, key: str) -> Support:
        return self.cells[key]

    @override
    def __iter__(self) -> Iterator[str]:
        return iter(self.cells)

    @override
    def __len__(self) -> int:
        return len(self.cells)


@final
class Collector:
    """Pytest `--collect-only` witness collector for nightly `--all-models` coverage checks."""

    def __init__(self) -> None:
        self.records: list[dict[str, object]] = []

    @pytest.hookimpl(trylast=True)
    def pytest_collection_finish(self, session: pytest.Session) -> None:
        for item in session.items:
            params: Mapping[str, object] = (
                item.callspec.params
                if isinstance(item, pytest.Function) and hasattr(item, "callspec")
                else {}
            )
            row = params.get("row")
            if not isinstance(row, Mapping):
                row = params.get("server")
            row_map = cast("Mapping[str, object]", row) if isinstance(row, Mapping) else None
            row_id = row_map.get("id") if row_map is not None else None
            quantized = bool(row_map.get("quantization")) if row_map is not None else False
            marks = [
                mark.args[0]
                for mark in item.iter_markers("feature")
                if mark.args and isinstance(mark.args[0], str)
            ]
            skipped = (
                item.get_closest_marker("skip") is not None
                or item.get_closest_marker("skipif") is not None
                or any(mark.kwargs.get("run") is False for mark in item.iter_markers("xfail"))
            )
            self.records.append(
                {
                    "name": item.originalname if isinstance(item, pytest.Function) else item.name,
                    "nodeid": item.nodeid,
                    "row_id": row_id if isinstance(row_id, str) else None,
                    "quantized": quantized,
                    "features": marks,
                    "skipped": skipped,
                }
            )

    @classmethod
    def collect(
        cls,
        targets: Sequence[Path],
        output: Path,
        *,
        cwd: Path = REPO_ROOT,
    ) -> list[CollectedItem]:
        """Collect `targets` under `--all-models` via `--collect-only`; does not execute tests."""
        env = {
            key: value
            for key, value in os.environ.items()
            if key not in {"PYTEST_XDIST_WORKER", "PYTEST_CURRENT_TEST", "PYTEST_ADDOPTS"}
        }
        repo = str(REPO_ROOT)
        existing = env.get("PYTHONPATH", "")
        entries = existing.split(os.pathsep) if existing else []
        if repo not in entries:
            env["PYTHONPATH"] = os.pathsep.join((*entries, repo))
        integrations_root = (REPO_ROOT / "integrations").resolve()
        under_integrations = bool(targets) and all(
            (cwd / target).resolve().is_relative_to(integrations_root) for target in targets
        )
        extra_args = ["--all-models"]
        if not under_integrations:
            extra_args = ["-p", "integrations.conftest", *extra_args]
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "integrations.features",
                str(output),
                *extra_args,
                *(str(t) for t in targets),
            ],
            cwd=cwd,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert result.returncode == 0, (
            f"pytest --collect-only failed:\n{result.stdout}\n{result.stderr}"
        )
        raw = cast("list[dict[str, object]]", json.loads(output.read_text()))
        items: list[CollectedItem] = []
        for entry in raw:
            row_id = entry["row_id"]
            raw_features = cast("list[object]", entry["features"])
            items.append(
                CollectedItem(
                    name=cast("str", entry["name"]),
                    nodeid=cast("str", entry["nodeid"]),
                    row_id=row_id if isinstance(row_id, str) else None,
                    quantized=bool(entry["quantized"]),
                    features=tuple(name for name in raw_features if isinstance(name, str)),
                    skipped=bool(entry["skipped"]),
                )
            )
        return items

    @classmethod
    def main(cls, argv: Sequence[str]) -> int:
        if not argv:
            raise SystemExit(
                "usage: python -m integrations.features <output.json> [pytest args...]"
            )
        output = Path(argv[0])
        collector = cls()
        code = int(pytest.main(["--collect-only", "-q", *argv[1:]], plugins=[collector]))
        if code != 0:
            return code
        _ = output.write_text(json.dumps(collector.records))
        return 0

    @staticmethod
    def assert_quantized(
        items: Sequence[CollectedItem],
        test_name: str,
        *,
        inventory: Inventory | Path = Inventory.PATH,
    ) -> None:
        """Assert `test_name` collects eligible quantized rows and a BF16 inventory control.

        Verifies pytest collection and mark wiring only, not device execution.
        """
        matched = [item for item in items if item.name == test_name]
        assert matched, f"No collected items for {test_name}"
        missing_mark = [
            item.nodeid
            for item in matched
            if item.quantized and (item.skipped or QUANTIZED_FEATURE not in item.features)
        ]
        assert not missing_mark, (
            f"{test_name}: quantized items skipped or missing {QUANTIZED_FEATURE}: {missing_mark}"
        )
        quantized_ids = {
            item.row_id
            for item in matched
            if item.quantized
            and not item.skipped
            and QUANTIZED_FEATURE in item.features
            and item.row_id is not None
        }
        loaded = Inventory.load(inventory) if isinstance(inventory, Path) else inventory
        required = loaded.quantized()
        assert required, f"No quantized models defined in {inventory}"
        assert required <= quantized_ids, (
            f"{test_name}: missing quantized witnesses "
            f"{sorted(required - quantized_ids)} (got {sorted(quantized_ids)})"
        )
        nonquantized = loaded.nonquantized()
        bf16_items = [item for item in matched if item.row_id in nonquantized]
        assert any(not item.skipped and not item.quantized for item in bf16_items), (
            f"{test_name}: expected at least one unskipped non-quantized inventory item"
        )
        wrongly_marked = [
            item.nodeid
            for item in matched
            if (item.row_id in nonquantized or not item.quantized)
            and QUANTIZED_FEATURE in item.features
        ]
        assert not wrongly_marked, (
            f"{test_name}: BF16 items unexpectedly carry {QUANTIZED_FEATURE}: {wrongly_marked}"
        )


if __name__ == "__main__":
    raise SystemExit(Collector.main(sys.argv[1:]))
