"""Select inventory models and test filters from scope and changed files."""

from __future__ import annotations

import argparse
import json
import subprocess
from collections.abc import Mapping, Sequence
from collections.abc import Set as AbstractSet
from pathlib import Path
from typing import Final, Literal, NamedTuple, TypeVar, cast

REPO_ROOT: Final = Path(__file__).resolve().parents[1]
INVENTORY_PATH: Final = REPO_ROOT / "docs/models/inventory.json"

Scope = Literal["pr", "nightly"]
SCOPES: Final[frozenset[Scope]] = frozenset(("pr", "nightly"))

RowT = TypeVar("RowT", bound=Mapping[str, object])


class ModelEntry(NamedTuple):
    id: str
    scope: Scope
    task: str
    measured_as: str | None
    forward: str | None
    paths: tuple[str, ...]
    rust_tests: tuple[str, ...]


class InventoryData(NamedTuple):
    serving_scopes: dict[str, frozenset[str]]
    models: tuple[ModelEntry, ...]


class Selection(NamedTuple):
    models: tuple[str, ...]
    models_csv: str
    served: tuple[str, ...]
    forward_models: tuple[str, ...]
    forward_models_csv: str
    forward_filter: str
    rust_exclude: str

    def as_json(self) -> dict[str, object]:
        return {
            "models": list(self.models),
            "models_csv": self.models_csv,
            "served": list(self.served),
            "forward_models": list(self.forward_models),
            "forward_models_csv": self.forward_models_csv,
            "forward_filter": self.forward_filter,
            "rust_exclude": self.rust_exclude,
        }


class Active(NamedTuple):
    scope: Scope
    models: frozenset[str] | None


# Shared across conftest and test modules imported under `integrations.selection`.
_active: Active = Active("nightly", None)


def parse_scope(value: str) -> Scope:
    if value == "pr":
        return "pr"
    if value == "nightly":
        return "nightly"
    raise ValueError(f"scope must be 'pr' or 'nightly', got {value!r}")


def parse_models(raw: str, known: AbstractSet[str] | None = None) -> tuple[str, ...] | None:
    stripped = raw.strip()
    if not stripped:
        return None
    parts = tuple(part.strip() for part in stripped.split(","))
    if any(not part for part in parts):
        raise ValueError(f"models list contains an empty entry: {raw!r}")
    if known is not None:
        unknown = [part for part in parts if part not in known]
        if unknown:
            raise ValueError(f"unknown inventory models: {', '.join(unknown)}")
    return tuple(dict.fromkeys(parts))


def configure(scope: Scope, models: Sequence[str] | None = None) -> Active:
    global _active
    parsed = parse_scope(scope)
    _active = Active(parsed, frozenset(models) if models is not None else None)
    return _active


def active() -> Active:
    return _active


def filter_rows(rows: Sequence[RowT]) -> list[RowT]:
    if _active.models is not None:
        return [row for row in rows if row.get("id") in _active.models]
    if _active.scope == "pr":
        return [row for row in rows if row.get("scope") == "pr"]
    return list(rows)


def is_doc_path(path: str) -> bool:
    normalized = path.lstrip("./")
    if normalized == "README.md" or normalized.endswith("/README.md"):
        return True
    return (
        normalized.startswith("docs/")
        and normalized.endswith(".md")
        and normalized != "docs/serving/index.md"
    )


def matches_path(changed: str, prefix: str) -> bool:
    target = changed.lstrip("./")
    pattern = prefix.lstrip("./")
    if pattern.endswith("/"):
        return target.startswith(pattern)
    return target == pattern or target.startswith(f"{pattern}/")


def _as_str_tuple(raw: object, field: str) -> tuple[str, ...]:
    if raw is None:
        return ()
    if not isinstance(raw, list):
        raise ValueError(f"expected list for {field}, got {type(raw).__name__}")
    items: list[str] = []
    for entry in cast("list[object]", raw):
        if not isinstance(entry, str) or not entry:
            raise ValueError(f"expected nonempty string in {field}, got {entry!r}")
        items.append(entry)
    return tuple(items)


def load_inventory(path: Path = INVENTORY_PATH) -> InventoryData:
    raw = cast("dict[str, object]", json.loads(path.read_text()))
    raw_tasks = cast("dict[str, dict[str, object]]", raw["tasks"])
    serving_scopes: dict[str, frozenset[str]] = {}
    for task_name, task_data in raw_tasks.items():
        serving = task_data.get("serving")
        if isinstance(serving, dict):
            scopes: frozenset[str] = frozenset(
                name
                for name, workloads in cast("dict[str, object]", serving).items()
                if isinstance(workloads, list) and len(cast("list[object]", workloads)) > 0
            )
        else:
            scopes = frozenset()
        serving_scopes[task_name] = scopes

    entries: list[ModelEntry] = []
    for row in cast("list[dict[str, object]]", raw["models"]):
        model_id = row["id"]
        task = row["task"]
        scope = row["scope"]
        if not isinstance(model_id, str) or not isinstance(task, str) or not isinstance(scope, str):
            raise ValueError(f"invalid inventory row: {row!r}")
        measured_as = row.get("measured_as")
        if measured_as is not None and not isinstance(measured_as, str):
            raise ValueError(f"invalid measured_as for {model_id}: {measured_as!r}")
        forward = row.get("forward")
        if forward is not None and not isinstance(forward, str):
            raise ValueError(f"invalid forward for {model_id}: {forward!r}")
        entries.append(
            ModelEntry(
                id=model_id,
                scope=parse_scope(scope),
                task=task,
                measured_as=measured_as,
                forward=forward,
                paths=_as_str_tuple(row.get("paths"), f"{model_id}.paths"),
                rust_tests=_as_str_tuple(row.get("rust_tests"), f"{model_id}.rust_tests"),
            )
        )
    return InventoryData(serving_scopes=serving_scopes, models=tuple(entries))


def changed_files(base: str, head: str = "HEAD", repo: Path = REPO_ROOT) -> list[str]:
    diff = subprocess.run(
        ["git", "diff", "--name-only", f"{base}...{head}"],
        cwd=repo,
        capture_output=True,
        text=True,
        check=False,
    )
    if diff.returncode != 0:
        diff = subprocess.run(
            ["git", "diff", "--name-only", f"{base}..{head}"],
            cwd=repo,
            capture_output=True,
            text=True,
            check=False,
        )
    if diff.returncode != 0:
        raise RuntimeError(f"git diff failed for {base}..{head}: {diff.stderr.strip()}")
    return [line.strip() for line in diff.stdout.splitlines() if line.strip()]


def select(
    scope: Scope,
    changed: Sequence[str] | None = None,
    inventory: InventoryData | None = None,
) -> Selection:
    parsed_scope = parse_scope(scope)
    data = load_inventory() if inventory is None else inventory
    pr_ids = frozenset(entry.id for entry in data.models if entry.scope == "pr")

    if parsed_scope == "nightly":
        selected_ids = tuple(entry.id for entry in data.models)
        bench_ids = selected_ids
    elif changed is None:
        selected_ids = tuple(entry.id for entry in data.models if entry.id in pr_ids)
        bench_ids = selected_ids
    else:
        normalized = [path.strip() for path in changed if path.strip()]
        if not normalized:
            selected_ids = tuple(entry.id for entry in data.models if entry.id in pr_ids)
            bench_ids = selected_ids
        else:
            non_doc = [path for path in normalized if not is_doc_path(path)]
            if not non_doc:
                selected_ids = tuple(entry.id for entry in data.models if entry.id in pr_ids)
                bench_ids = ()
            else:
                touched: set[str] = set()
                has_shared = False
                for path in non_doc:
                    matched = [
                        entry.id
                        for entry in data.models
                        if any(matches_path(path, prefix) for prefix in entry.paths)
                    ]
                    if matched:
                        touched.update(matched)
                    else:
                        has_shared = True
                chosen = (pr_ids | touched) if has_shared else touched
                selected_ids = tuple(entry.id for entry in data.models if entry.id in chosen)
                bench_ids = selected_ids

    by_id = {entry.id: entry for entry in data.models}
    bench_set = frozenset(bench_ids)
    served = tuple(
        entry.id
        for entry in data.models
        if entry.id in bench_set
        and parsed_scope in data.serving_scopes.get(entry.task, frozenset())
        and (entry.measured_as is None or by_id[entry.measured_as].task != entry.task)
    )
    forward_entries = tuple(
        entry for entry in data.models if entry.id in bench_set and entry.forward is not None
    )
    forward_models = tuple(entry.id for entry in forward_entries)
    if forward_entries:
        cases = " | ".join(f"test(={entry.forward})" for entry in forward_entries)
        forward_filter = f"test(/_forward$/) & ({cases})"
    else:
        forward_filter = ""

    if parsed_scope == "nightly":
        rust_exclude = ""
    else:
        selected_set = frozenset(selected_ids)
        kept_tests = {
            expr for entry in data.models if entry.id in selected_set for expr in entry.rust_tests
        }
        excluded: list[str] = []
        seen: set[str] = set()
        for entry in data.models:
            if entry.id in selected_set:
                continue
            for expr in entry.rust_tests:
                if expr not in kept_tests and expr not in seen:
                    seen.add(expr)
                    excluded.append(expr)
        if excluded:
            terms = [f"({expr})" if " " in expr else expr for expr in excluded]
            rust_exclude = f"not ({' | '.join(terms)})"
        else:
            rust_exclude = ""

    return Selection(
        models=selected_ids,
        models_csv=",".join(selected_ids),
        served=served,
        forward_models=forward_models,
        forward_models_csv=",".join(forward_models),
        forward_filter=forward_filter,
        rust_exclude=rust_exclude,
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    _ = parser.add_argument("--scope", choices=("pr", "nightly"), required=True)
    _ = parser.add_argument("--base", default="")
    _ = parser.add_argument("--head", default="HEAD")
    _ = parser.add_argument("--changed-file", action="append", dest="changed_files", default=None)
    _ = parser.add_argument("--inventory", type=Path, default=INVENTORY_PATH)
    args = parser.parse_args(argv)

    scope = parse_scope(cast("str", args.scope))
    inventory = load_inventory(cast("Path", args.inventory))
    raw_changed = cast("list[str] | None", args.changed_files)
    base = cast("str", args.base)
    head = cast("str", args.head)
    if raw_changed is not None:
        changed: Sequence[str] | None = raw_changed
    elif base:
        changed = changed_files(base, head)
    else:
        changed = None

    print(json.dumps(select(scope, changed, inventory).as_json()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
