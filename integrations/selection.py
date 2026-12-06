"""Select CI surfaces, inventory models, and benchmark filters from scope and changed paths."""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from collections.abc import Mapping, Sequence
from collections.abc import Set as AbstractSet
from pathlib import Path
from typing import Final, Literal, NamedTuple, TypeVar, cast

REPO_ROOT: Final = Path(__file__).resolve().parents[1]
INVENTORY_PATH: Final = REPO_ROOT / "docs/models/inventory.json"

Scope = Literal["pr", "nightly"]
SCOPES: Final[frozenset[Scope]] = frozenset(("pr", "nightly"))
RowT = TypeVar("RowT", bound=Mapping[str, object])

_DOC_FILES: Final = frozenset(("README.md", "mkdocs.yml", "lychee.toml", "LICENSE", "NOTICE"))
_DOC_PREFIXES: Final = ("docs/assets/", "docs/theme/")
_VLLM_PREFIX: Final = "integrations/furiosa-opt-vllm/"
_SGLANG_PREFIX: Final = "integrations/furiosa-opt-sglang/"
_FORWARD_IDENT_RE: Final = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_PAIR_STATUS_RE: Final = re.compile(r"^[RC][0-9]*$")
_SINGLE_STATUSES: Final = frozenset(("A", "M", "D", "T"))


class ModelEntry(NamedTuple):
    id: str
    architecture: str
    task: str
    measured_as: str | None
    forward: str | None


class InventoryData(NamedTuple):
    serving_scopes: dict[str, frozenset[str]]
    models: tuple[ModelEntry, ...]


class Selection(NamedTuple):
    clippy: bool
    build_rust: bool
    build_python: bool
    run_rust: bool
    run_vllm: bool
    run_sglang: bool
    models: tuple[str, ...]
    models_csv: str
    served: tuple[str, ...]
    forward_models: tuple[str, ...]
    forward_models_csv: str
    forward_filter: str

    def as_json(self) -> dict[str, object]:
        return {
            "clippy": self.clippy,
            "build_rust": self.build_rust,
            "build_python": self.build_python,
            "run_rust": self.run_rust,
            "run_vllm": self.run_vllm,
            "run_sglang": self.run_sglang,
            "models": list(self.models),
            "models_csv": self.models_csv,
            "served": list(self.served),
            "forward_models": list(self.forward_models),
            "forward_models_csv": self.forward_models_csv,
            "forward_filter": self.forward_filter,
        }


class Active(NamedTuple):
    scope: Scope
    models: frozenset[str] | None


# Shared across conftest and test modules imported under `integrations.selection`.
_active: Active = Active("nightly", None)


def parse_scope(value: str) -> Scope:
    if value in ("pr", "nightly"):
        return value
    raise ValueError(f"scope must be 'pr' or 'nightly', got {value!r}")


def parse_models(raw: str, known: AbstractSet[str] | None = None) -> tuple[str, ...] | None:
    stripped = raw.strip()
    if not stripped:
        return None
    parts = tuple(part.strip() for part in stripped.split(","))
    if any(not part for part in parts):
        raise ValueError(f"models list contains an empty entry: {raw!r}")
    if known is not None and (unknown := [part for part in parts if part not in known]):
        raise ValueError(f"unknown inventory models: {', '.join(unknown)}")
    return tuple(dict.fromkeys(parts))


def configure(scope: Scope, models: Sequence[str] | None = None) -> Active:
    global _active
    _active = Active(parse_scope(scope), frozenset(models) if models is not None else None)
    return _active


def active() -> Active:
    return _active


def filter_rows(rows: Sequence[RowT]) -> list[RowT]:
    if _active.models is not None:
        return [row for row in rows if row.get("id") in _active.models]
    return list(rows)


def _normalize(path: str) -> str | None:
    if not path or "\\" in path:
        return None
    while path.startswith("./"):
        path = path[2:]
    if not path or path.startswith("/") or any(p in ("", ".", "..") for p in path.split("/")):
        return None
    return path


def is_doc_path(path: str) -> bool:
    norm = _normalize(path)
    if norm is None:
        return False
    if norm in _DOC_FILES or any(norm.startswith(prefix) for prefix in _DOC_PREFIXES):
        return True
    return norm.startswith("docs/") and norm.endswith(".md") and norm != "docs/serving/index.md"


def load_inventory(path: Path = INVENTORY_PATH) -> InventoryData:
    raw = cast("dict[str, object]", json.loads(path.read_text()))
    serving_scopes: dict[str, frozenset[str]] = {}
    for task_name, task_data in cast("dict[str, dict[str, object]]", raw["tasks"]).items():
        serving = task_data.get("serving")
        scopes = (
            frozenset(
                name
                for name, workloads in cast("dict[str, object]", serving).items()
                if isinstance(workloads, list) and len(cast("list[object]", workloads)) > 0
            )
            if isinstance(serving, dict)
            else frozenset[str]()
        )
        serving_scopes[task_name] = scopes

    entries: list[ModelEntry] = []
    seen: set[str] = set()
    for row in cast("list[dict[str, object]]", raw["models"]):
        model_id, task = cast("str", row["id"]), cast("str", row["task"])
        if not model_id or model_id in seen:
            raise ValueError(f"invalid or duplicate inventory model id: {model_id!r}")
        if task not in serving_scopes:
            raise ValueError(f"model {model_id!r} references unknown task {task!r}")
        measured_as, forward = row.get("measured_as"), row.get("forward")
        if measured_as is not None and not isinstance(measured_as, str):
            raise ValueError(f"invalid measured_as for {model_id!r}: {measured_as!r}")
        if forward is not None and (
            not isinstance(forward, str) or not _FORWARD_IDENT_RE.match(forward)
        ):
            raise ValueError(f"invalid forward test name for {model_id!r}: {forward!r}")
        seen.add(model_id)
        entries.append(
            ModelEntry(model_id, cast("str", row["architecture"]), task, measured_as, forward)
        )
    for entry in entries:
        if entry.measured_as is not None and entry.measured_as not in seen:
            raise ValueError(
                f"model {entry.id!r} references unknown measured_as {entry.measured_as!r}"
            )
    return InventoryData(serving_scopes=serving_scopes, models=tuple(entries))


def parse_name_status_z(raw: bytes) -> tuple[str, ...]:
    """Extract every touched path from `git diff --name-status -z`, including rename/copy pairs."""
    if not raw:
        return ()
    if not raw.endswith(b"\0"):
        raise ValueError("git diff -z output must terminate with NUL")
    tokens = [part.decode("utf-8") for part in raw[:-1].split(b"\0")]
    paths: list[str] = []
    i = 0
    while i < len(tokens):
        status = tokens[i]
        i += 1
        if _PAIR_STATUS_RE.match(status):
            if i + 1 >= len(tokens):
                raise ValueError(f"truncated rename/copy record for status {status!r}")
            paths.extend((tokens[i], tokens[i + 1]))
            i += 2
        elif status in _SINGLE_STATUSES:
            if i >= len(tokens):
                raise ValueError(f"truncated diff record for status {status!r}")
            paths.append(tokens[i])
            i += 1
        else:
            raise ValueError(f"unsupported git diff status {status!r}")
    return tuple(paths)


def parse_status_entry(entry: str) -> tuple[str, ...]:
    """Parse one tab-separated `--changed-status` record into touched path(s)."""
    fields = entry.split("\t")
    status = fields[0]
    if _PAIR_STATUS_RE.match(status):
        if len(fields) != 3:
            raise ValueError(f"rename/copy status requires old and new paths: {entry!r}")
        return (fields[1], fields[2])
    if status in _SINGLE_STATUSES:
        if len(fields) != 2:
            raise ValueError(f"status {status!r} requires one path: {entry!r}")
        return (fields[1],)
    raise ValueError(f"unsupported diff status {status!r} in {entry!r}")


def changed_paths(base: str, head: str = "HEAD", repo: Path = REPO_ROOT) -> tuple[str, ...] | None:
    """Return touched paths for `base...head`, or `None` on any git/parse error (fail closed)."""
    try:
        res = subprocess.run(
            ["git", "diff", "--name-status", "-z", f"{base}...{head}"],
            cwd=repo,
            capture_output=True,
            check=False,
        )
    except OSError as error:
        print(f"selection: git diff failed ({error}); falling back to full plan", file=sys.stderr)
        return None
    if res.returncode != 0:
        detail = res.stderr.decode("utf-8", errors="replace").strip()
        print(f"selection: git diff exited {res.returncode} ({detail}); full plan", file=sys.stderr)
        return None
    try:
        return parse_name_status_z(res.stdout)
    except (UnicodeDecodeError, ValueError) as error:
        print(f"selection: diff parse failed ({error}); falling back to full plan", file=sys.stderr)
        return None


def _plan(scope: Scope, data: InventoryData, *, rust: bool, vllm: bool, sglang: bool) -> Selection:
    any_suite = rust or vllm or sglang
    models = tuple(entry.id for entry in data.models) if any_suite else ()
    by_id = {entry.id: entry for entry in data.models}
    served = (
        tuple(
            entry.id
            for entry in data.models
            if scope in data.serving_scopes.get(entry.task, frozenset())
            and (entry.measured_as is None or by_id[entry.measured_as].task != entry.task)
        )
        if (rust or vllm)
        else ()
    )
    fwd = tuple(entry for entry in data.models if entry.forward is not None) if rust else ()
    fwd_models = tuple(entry.id for entry in fwd)
    cases = " | ".join(f"test(={entry.forward})" for entry in fwd)
    return Selection(
        clippy=rust,
        build_rust=rust,
        build_python=any_suite,
        run_rust=rust,
        run_vllm=vllm,
        run_sglang=sglang,
        models=models,
        models_csv=",".join(models),
        served=served,
        forward_models=fwd_models,
        forward_models_csv=",".join(fwd_models),
        forward_filter=f"binary(=forward) & ({cases})" if fwd else "",
    )


def select(
    scope: Scope,
    changed: Sequence[str] | None = None,
    inventory: InventoryData | None = None,
    *,
    event: str = "pull_request",
) -> Selection:
    """Plan CI surfaces and models using a strict fail-closed allowlist."""
    parsed = parse_scope(scope)
    data = load_inventory() if inventory is None else inventory
    if parsed == "nightly" or event != "pull_request" or not changed:
        return _plan(parsed, data, rust=True, vllm=True, sglang=True)

    vllm = False
    sglang = False
    for raw_path in changed:
        path = _normalize(raw_path)
        if path is None:
            return _plan(parsed, data, rust=True, vllm=True, sglang=True)
        if is_doc_path(path):
            continue
        if path.startswith(_VLLM_PREFIX):
            vllm = True
            continue
        if path.startswith(_SGLANG_PREFIX):
            sglang = True
            continue
        return _plan(parsed, data, rust=True, vllm=True, sglang=True)
    return _plan(parsed, data, rust=False, vllm=vllm, sglang=sglang)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    _ = parser.add_argument("--scope", choices=("pr", "nightly"), required=True)
    _ = parser.add_argument("--event", default="pull_request")
    _ = parser.add_argument("--base", default="")
    _ = parser.add_argument("--head", default="HEAD")
    _ = parser.add_argument("--changed-status", action="append", default=None)
    _ = parser.add_argument("--inventory", type=Path, default=INVENTORY_PATH)
    args = parser.parse_args(argv)

    raw_status = cast("list[str] | None", args.changed_status)
    base, head = cast("str", args.base), cast("str", args.head)
    if raw_status is not None and base:
        parser.error("--base and --changed-status are mutually exclusive")

    changed: Sequence[str] | None = None
    if raw_status is not None:
        try:
            changed = [p for entry in raw_status for p in parse_status_entry(entry)]
        except ValueError as error:
            print(f"selection: invalid --changed-status ({error}); full plan", file=sys.stderr)
    elif base:
        changed = changed_paths(base, head)

    plan = select(
        parse_scope(cast("str", args.scope)),
        changed,
        load_inventory(cast("Path", args.inventory)),
        event=cast("str", args.event),
    )
    print(json.dumps(plan.as_json()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
