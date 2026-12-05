"""Select CI surfaces, inventory models, and test filters from scope and changed files."""

from __future__ import annotations

import argparse
import json
import re
import subprocess
from collections import defaultdict, deque
from collections.abc import Mapping, Sequence
from collections.abc import Set as AbstractSet
from pathlib import Path
from typing import Final, Literal, NamedTuple, TypeVar, cast, final

REPO_ROOT: Final = Path(__file__).resolve().parents[1]
INVENTORY_PATH: Final = REPO_ROOT / "docs/models/inventory.json"
MODELS_SRC_PREFIX: Final = "crates/furiosa-opt-models/src/"

Scope = Literal["pr", "nightly"]
SCOPES: Final[frozenset[Scope]] = frozenset(("pr", "nightly"))

RowT = TypeVar("RowT", bound=Mapping[str, object])

_VLLM_ALL_TESTS: Final = "integrations/furiosa-opt-vllm/tests"
_VLLM_H3_TESTS: Final = (
    "integrations/furiosa-opt-vllm/tests/test_minimax_h3.py",
    "integrations/furiosa-opt-vllm/tests/test_omni.py",
    "integrations/furiosa-opt-vllm/tests/test_teacache.py",
)
_VLLM_GEMMA4_TESTS: Final = ("integrations/furiosa-opt-vllm/tests/test_multimodal.py",)

_DOC_FILES: Final = frozenset(("README.md", "mkdocs.yml", "lychee.toml", "LICENSE", "NOTICE"))
_DOC_PREFIXES: Final = ("docs/assets/", "docs/theme/")

_NON_SERVED_ENGINE_TESTS: Final = frozenset(
    (
        "autoencoder",
        "bamba",
        "deepseek_v2",
        "dit",
        "flux",
        "llava",
        "mamba",
        "mamba2",
        "minimax_h3",
        "mixtral",
        "mllama",
        "olmoe",
        "qwen3_moe",
        "t5",
        "whisper",
    )
)
_NON_SERVED_MODEL_PREFIXES: Final = (
    "models::diffusion",
    "models::vision_language",
    "models::encoder",
    "models::encoder_decoder",
    "models::decoder::hybrid",
    "models::decoder::recurrent",
)

_CFG_TEST_RE: Final = re.compile(r"#\s*\[\s*cfg\s*\(\s*test\s*\)\s*\]")
_INLINE_MOD_RE: Final = re.compile(
    r"\b(?:pub(?:\s*\([^)]*\))?\s+)?mod\s+([A-Za-z_][A-Za-z0-9_]*)\s*\{"
)
_USE_RE: Final = re.compile(r"\b(?:pub(?:\s*\([^)]*\))?\s+)?use\s+([^;]+);", re.S)
_PUB_USE_RE: Final = re.compile(r"\bpub(?:\s*\([^)]*\))?\s+use\s+([^;]+);", re.S)
_MOD_DECL_RE: Final = re.compile(r"\b(pub(?:\s*\([^)]*\))?\s+)?mod\s+([A-Za-z_][A-Za-z0-9_]*)\s*;")
_PATH_RE: Final = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*(?:::[A-Za-z_][A-Za-z0-9_]*)+)")
_USE_ALIAS_RE: Final = re.compile(r"^(.*?)\s+as\s+([A-Za-z_][A-Za-z0-9_]*)$")


class ModelEntry(NamedTuple):
    id: str
    task: str
    measured_as: str | None
    forward: str | None
    rust_module: str
    paths: tuple[str, ...]
    rust_tests: tuple[str, ...]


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
    rust_exclude: str
    vllm_targets: tuple[str, ...]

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
            "rust_exclude": self.rust_exclude,
            "vllm_targets": list(self.vllm_targets),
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
    return list(rows)


def is_doc_path(path: str) -> bool:
    normalized = path.lstrip("./")
    if normalized in _DOC_FILES or normalized.endswith("/README.md"):
        return True
    if any(normalized.startswith(prefix) for prefix in _DOC_PREFIXES):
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
        rust_module = row.get("rust_module")
        if (
            not isinstance(model_id, str)
            or not isinstance(task, str)
            or not isinstance(rust_module, str)
            or not rust_module
        ):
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
                task=task,
                measured_as=measured_as,
                forward=forward,
                rust_module=rust_module,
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


def _strip_source(src: str) -> str:
    """Strip comments and string/char literals so later regexes see only Rust tokens."""
    out: list[str] = []
    i, n = 0, len(src)
    while i < n:
        ch = src[i]
        if ch == "/" and i + 1 < n and src[i + 1] == "/":
            end = src.find("\n", i)
            if end == -1:
                break
            out.append("\n")
            i = end + 1
        elif ch == "/" and i + 1 < n and src[i + 1] == "*":
            depth = 1
            i += 2
            while i < n and depth > 0:
                if src[i] == "/" and i + 1 < n and src[i + 1] == "*":
                    depth += 1
                    i += 2
                elif src[i] == "*" and i + 1 < n and src[i + 1] == "/":
                    depth -= 1
                    i += 2
                else:
                    if src[i] == "\n":
                        out.append("\n")
                    i += 1
        elif ch == "r" and i + 1 < n and src[i + 1] in '#"':
            j = i + 1
            while j < n and src[j] == "#":
                j += 1
            if j < n and src[j] == '"':
                closing = '"' + "#" * (j - i - 1)
                end = src.find(closing, j + 1)
                if end != -1:
                    out.append('""')
                    i = end + len(closing)
                    continue
            out.append(ch)
            i += 1
        elif ch == '"':
            out.append('""')
            i += 1
            while i < n:
                if src[i] == "\\":
                    i += 2
                elif src[i] == '"':
                    i += 1
                    break
                else:
                    i += 1
        elif ch == "'":
            if i + 2 < n and src[i + 1] == "\\":
                end = src.find("'", i + 3)
                if end != -1 and end - i <= 10:
                    out.append("''")
                    i = end + 1
                    continue
            elif i + 2 < n and src[i + 2] == "'":
                out.append("''")
                i += 3
                continue
            out.append(ch)
            i += 1
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def _strip_tests(src: str) -> str:
    """Remove `#[cfg(test)]` items so test-only imports never create production edges."""
    out: list[str] = []
    i, n = 0, len(src)
    while i < n:
        match = _CFG_TEST_RE.search(src, i)
        if match is None:
            out.append(src[i:])
            break
        out.append(src[i : match.start()])
        j = match.end()
        while j < n:
            while j < n and src[j].isspace():
                j += 1
            if j < n and src[j] == "#":
                bracket = src.find("[", j)
                if bracket == -1:
                    break
                depth = 1
                j = bracket + 1
                while j < n and depth > 0:
                    if src[j] == "[":
                        depth += 1
                    elif src[j] == "]":
                        depth -= 1
                    j += 1
            else:
                break
        while j < n and src[j] not in ";{":
            j += 1
        if j < n and src[j] == ";":
            j += 1
        elif j < n and src[j] == "{":
            depth = 1
            j += 1
            while j < n and depth > 0:
                if src[j] == "{":
                    depth += 1
                elif src[j] == "}":
                    depth -= 1
                j += 1
        i = j
    return "".join(out)


def _expand_use(prefix: str, body: str) -> list[tuple[str, str | None]]:
    text = body.strip()
    if not text:
        return []
    parts: list[str] = []
    depth = 0
    current: list[str] = []
    for ch in text:
        if ch == "{":
            depth += 1
            current.append(ch)
        elif ch == "}":
            depth -= 1
            current.append(ch)
        elif ch == "," and depth == 0:
            parts.append("".join(current).strip())
            current = []
        else:
            current.append(ch)
    if current:
        parts.append("".join(current).strip())

    expanded: list[tuple[str, str | None]] = []
    for part in parts:
        if not part:
            continue
        if "{" in part and "}" in part:
            open_idx = part.index("{")
            close_idx = part.rindex("}")
            head = part[:open_idx].strip().rstrip(":")
            inner = part[open_idx + 1 : close_idx]
            nested = f"{prefix}::{head}" if (prefix and head) else (head or prefix)
            expanded.extend(_expand_use(nested, inner))
        else:
            alias_match = _USE_ALIAS_RE.match(part)
            if alias_match is not None:
                item = alias_match.group(1).strip().rstrip(":")
                alias: str | None = alias_match.group(2)
            else:
                item = part.strip().rstrip(":")
                alias = None
            if item == "self":
                if prefix:
                    expanded.append((prefix, alias or prefix.rsplit("::", 1)[-1]))
            elif item == "*":
                if prefix:
                    expanded.append((prefix, "*"))
            else:
                full = f"{prefix}::{item}" if prefix else item
                expanded.append((full, alias or full.rsplit("::", 1)[-1]))
    return expanded


def _parse_scopes(module: str, text: str) -> list[tuple[str, str]]:
    """Split inline `mod name { ... }` blocks while tracking their full module paths."""
    scopes: list[tuple[str, str]] = []
    own: list[str] = []
    i, n = 0, len(text)
    while i < n:
        match = _INLINE_MOD_RE.search(text, i)
        if match is None:
            own.append(text[i:])
            break
        own.append(text[i : match.start()])
        child = match.group(1)
        child_mod = child if module == "crate" else f"{module}::{child}"
        j = match.end()
        depth = 1
        while j < n and depth > 0:
            if text[j] == "{":
                depth += 1
            elif text[j] == "}":
                depth -= 1
            j += 1
        body = text[match.end() : j - 1]
        own.append(f" mod {child}; ")
        scopes.extend(_parse_scopes(child_mod, body))
        i = j
    scopes.insert(0, (module, "".join(own)))
    return scopes


@final
class RustGraph:
    """Static production module dependency graph for `crates/furiosa-opt-models/src`."""

    def __init__(self, modules: AbstractSet[str], reverse: Mapping[str, frozenset[str]]) -> None:
        self._modules: frozenset[str] = frozenset(modules)
        self._reverse: dict[str, frozenset[str]] = dict(reverse)

    @classmethod
    def from_root(cls, src_root: Path) -> RustGraph:
        files: dict[str, Path] = {}
        for path in sorted(src_root.rglob("*.rs")):
            files[cls.module_from_rel(path.relative_to(src_root))] = path
        all_mods = frozenset(files)
        cleaned = {
            mod: _strip_tests(_strip_source(path.read_text())) for mod, path in files.items()
        }

        children_by_mod: dict[str, set[str]] = {}
        reexports: dict[tuple[str, str], str] = {}
        for mod, text in cleaned.items():
            children = {match.group(2) for match in _MOD_DECL_RE.finditer(text)}
            children_by_mod[mod] = children
            for hit in _PUB_USE_RE.finditer(text):
                for raw_path, alias in _expand_use("", hit.group(1)):
                    if alias is None or alias == "*":
                        continue
                    target = _resolve_target(mod, raw_path, children, {}, {}, all_mods)
                    if target is not None and target != mod:
                        reexports[(mod, alias)] = target

        deps: dict[str, set[str]] = defaultdict(set)
        for file_mod, text in cleaned.items():
            for scope_mod, body in _parse_scopes(file_mod, text):
                decls = [(m.group(1) or "", m.group(2)) for m in _MOD_DECL_RE.finditer(body)]
                child_names = {name for _, name in decls}
                private_children = {name for vis, name in decls if not vis}
                local_aliases: dict[str, str] = {}
                for hit in _USE_RE.finditer(body):
                    for raw_path, alias in _expand_use("", hit.group(1)):
                        target = _resolve_target(
                            scope_mod, raw_path, child_names, local_aliases, reexports, all_mods
                        )
                        if target is None:
                            continue
                        if target != file_mod:
                            deps[file_mod].add(target)
                        if alias == "*":
                            for sub in children_by_mod.get(target, ()):
                                sub_mod = sub if target == "crate" else f"{target}::{sub}"
                                if sub_mod in all_mods:
                                    local_aliases[sub] = sub_mod
                        elif alias is not None:
                            local_aliases[alias] = target
                body_no_use = _USE_RE.sub("", body)
                for hit in _PATH_RE.finditer(body_no_use):
                    target = _resolve_target(
                        scope_mod, hit.group(1), child_names, local_aliases, reexports, all_mods
                    )
                    if target is not None and target != file_mod:
                        deps[file_mod].add(target)
                for child in child_names:
                    # Private `mod child;` holds impl blocks for parent types; public submodules
                    # only create an edge when locally referenced or declared in an inline scope.
                    referenced = (
                        child in private_children
                        or scope_mod != file_mod
                        or re.search(rf"(?<![:\w]){re.escape(child)}::", body_no_use) is not None
                    )
                    if referenced:
                        target = _resolve_target(
                            scope_mod, child, child_names, {}, reexports, all_mods
                        )
                        if target is not None and target != file_mod:
                            deps[file_mod].add(target)

        reverse_sets: dict[str, set[str]] = defaultdict(set)
        for source, targets in deps.items():
            for target in targets:
                reverse_sets[target].add(source)
        return cls(all_mods, {mod: frozenset(srcs) for mod, srcs in reverse_sets.items()})

    @staticmethod
    def module_from_rel(rel: Path) -> str:
        parts = list(rel.parts)
        if parts[-1] == "lib.rs":
            return "crate"
        if parts[-1] == "mod.rs":
            return "::".join(parts[:-1])
        parts[-1] = parts[-1].removesuffix(".rs")
        return "::".join(parts)

    @staticmethod
    def module_of(path: str) -> str | None:
        normalized = path.lstrip("./")
        if not normalized.startswith(MODELS_SRC_PREFIX) or not normalized.endswith(".rs"):
            return None
        return RustGraph.module_from_rel(Path(normalized.removeprefix(MODELS_SRC_PREFIX)))

    def has_module(self, module: str) -> bool:
        return module in self._modules

    def closure(self, start: str) -> frozenset[str]:
        seen = {start}
        queue = deque([start])
        while queue:
            current = queue.popleft()
            for dependent in self._reverse.get(current, ()):
                if dependent not in seen:
                    seen.add(dependent)
                    queue.append(dependent)
        return frozenset(seen)


def _resolve_target(
    scope_mod: str,
    raw_path: str,
    child_names: AbstractSet[str],
    local_aliases: Mapping[str, str],
    reexports: Mapping[tuple[str, str], str],
    all_mods: AbstractSet[str],
) -> str | None:
    parts = [part for part in raw_path.split("::") if part]
    if not parts:
        return None
    head = parts[0]
    if head == "crate":
        base: list[str] = []
        rest = parts[1:]
    elif head == "self":
        base = [] if scope_mod == "crate" else scope_mod.split("::")
        rest = parts[1:]
    elif head == "super":
        base = [] if scope_mod == "crate" else scope_mod.split("::")
        rest = parts
        while rest and rest[0] == "super":
            if base:
                _ = base.pop()
            rest = rest[1:]
    elif head in local_aliases:
        alias_target = local_aliases[head]
        base = [] if alias_target == "crate" else alias_target.split("::")
        rest = parts[1:]
    elif head in child_names:
        base = [] if scope_mod == "crate" else scope_mod.split("::")
        rest = parts
    else:
        return None

    current = list(base)
    resolved: list[str] = []
    if current:
        initial = "::".join(current)
        if initial in all_mods:
            resolved.append(initial)
    for segment in rest:
        cur_name = "::".join(current) if current else "crate"
        if (cur_name, segment) in reexports:
            mapped = reexports[(cur_name, segment)]
            current = [] if mapped == "crate" else mapped.split("::")
        else:
            current.append(segment)
        candidate = "::".join(current)
        if candidate in all_mods:
            resolved.append(candidate)
    return resolved[-1] if resolved else None


def _is_h3_module(module: str) -> bool:
    return module == "models::diffusion::minimax_h3" or module.startswith(
        "models::diffusion::minimax_h3::"
    )


def _is_gemma4_module(module: str) -> bool:
    return (
        module == "models::decoder::attention::gemma4"
        or module.startswith("models::decoder::attention::gemma4::")
        or module == "models::vision_language::gemma4_unified"
        or module.startswith("models::vision_language::gemma4_unified::")
    )


def _non_served_deleted(module: str) -> bool:
    return any(
        module == prefix or module.startswith(f"{prefix}::")
        for prefix in _NON_SERVED_MODEL_PREFIXES
    )


def _build_exclude(data: InventoryData, selected_ids: AbstractSet[str]) -> str:
    kept_tests = {
        expr for entry in data.models if entry.id in selected_ids for expr in entry.rust_tests
    }
    excluded: list[str] = []
    seen: set[str] = set()
    for entry in data.models:
        if entry.id in selected_ids:
            continue
        for expr in entry.rust_tests:
            if expr not in kept_tests and expr not in seen:
                seen.add(expr)
                excluded.append(expr)
    if not excluded:
        return ""
    terms = [f"({expr})" if " " in expr else expr for expr in excluded]
    return f"not ({' | '.join(terms)})"


def _build_selection(
    scope: Scope,
    data: InventoryData,
    *,
    clippy: bool,
    build_rust: bool,
    build_python: bool,
    run_rust: bool,
    run_vllm: bool,
    run_sglang: bool,
    selected_ids: AbstractSet[str],
    served_ids: AbstractSet[str],
    forward_ids: AbstractSet[str],
    vllm_targets: tuple[str, ...],
) -> Selection:
    models = tuple(entry.id for entry in data.models if entry.id in selected_ids)
    by_id = {entry.id: entry for entry in data.models}
    served = tuple(
        entry.id
        for entry in data.models
        if entry.id in served_ids
        and scope in data.serving_scopes.get(entry.task, frozenset())
        and (entry.measured_as is None or by_id[entry.measured_as].task != entry.task)
    )
    forward_entries = tuple(
        entry for entry in data.models if entry.id in forward_ids and entry.forward is not None
    )
    forward_models = tuple(entry.id for entry in forward_entries)
    if forward_entries:
        cases = " | ".join(f"test(={entry.forward})" for entry in forward_entries)
        forward_filter = f"test(/_forward$/) & ({cases})"
    else:
        forward_filter = ""

    rust_exclude = ""
    if run_rust and scope != "nightly" and len(models) < len(data.models):
        rust_exclude = _build_exclude(data, frozenset(models))

    return Selection(
        clippy=clippy,
        build_rust=build_rust,
        build_python=build_python,
        run_rust=run_rust,
        run_vllm=run_vllm,
        run_sglang=run_sglang,
        models=models,
        models_csv=",".join(models),
        served=served,
        forward_models=forward_models,
        forward_models_csv=",".join(forward_models),
        forward_filter=forward_filter,
        rust_exclude=rust_exclude,
        vllm_targets=vllm_targets,
    )


def select(
    scope: Scope,
    changed: Sequence[str] | None = None,
    inventory: InventoryData | None = None,
    graph: RustGraph | None = None,
) -> Selection:
    parsed_scope = parse_scope(scope)
    data = load_inventory() if inventory is None else inventory
    all_ids = frozenset(entry.id for entry in data.models)

    normalized = [path.strip().lstrip("./") for path in changed if path.strip()] if changed else []
    if parsed_scope == "nightly" or changed is None or not normalized:
        return _build_selection(
            parsed_scope,
            data,
            clippy=True,
            build_rust=True,
            build_python=True,
            run_rust=True,
            run_vllm=True,
            run_sglang=True,
            selected_ids=all_ids,
            served_ids=all_ids,
            forward_ids=all_ids,
            vllm_targets=(_VLLM_ALL_TESTS,),
        )

    clippy = False
    build_rust = False
    build_python = False
    run_rust = False
    run_vllm = False
    run_sglang = False
    vllm_full = False
    vllm_targeted: list[str] = []
    selected_ids: set[str] = set()
    served_ids: set[str] = set()
    forward_ids: set[str] = set()
    loaded_graph = graph

    def enable_all() -> None:
        nonlocal clippy, build_rust, build_python, run_rust, run_vllm, run_sglang, vllm_full
        clippy = build_rust = build_python = run_rust = run_vllm = run_sglang = True
        vllm_full = True
        selected_ids.update(all_ids)
        served_ids.update(all_ids)
        forward_ids.update(all_ids)

    def add_vllm_targets(targets: tuple[str, ...]) -> None:
        nonlocal build_python, run_vllm
        build_python = True
        run_vllm = True
        for target in targets:
            if target not in vllm_targeted:
                vllm_targeted.append(target)

    for path in normalized:
        if is_doc_path(path):
            continue

        if path.startswith("integrations/furiosa-opt-vllm/"):
            build_python = True
            run_vllm = True
            vllm_full = True
            selected_ids.update(all_ids)
            served_ids.update(all_ids)
            continue

        if path.startswith("integrations/furiosa-opt-sglang/"):
            build_python = True
            run_sglang = True
            selected_ids.update(all_ids)
            continue

        if path.startswith("crates/furiosa-opt-engine/src/diffusion/"):
            clippy = build_rust = run_rust = True
            add_vllm_targets(_VLLM_H3_TESTS)
            continue

        if path.startswith("crates/furiosa-opt-engine/src/vision_language/"):
            clippy = build_rust = run_rust = True
            add_vllm_targets(_VLLM_GEMMA4_TESTS)
            continue

        if path.startswith("crates/furiosa-opt-python/src/model/minimax_h3/"):
            clippy = build_rust = run_rust = True
            add_vllm_targets(_VLLM_H3_TESTS)
            continue

        if path == "crates/furiosa-opt-python/src/vision_language.rs":
            clippy = build_rust = run_rust = True
            add_vllm_targets(_VLLM_GEMMA4_TESTS)
            continue

        if path.startswith("crates/furiosa-opt-engine/tests/") and path.endswith(".rs"):
            stem = Path(path).stem
            if stem in _NON_SERVED_ENGINE_TESTS:
                clippy = build_rust = run_rust = True
                if stem == "minimax_h3":
                    add_vllm_targets(_VLLM_H3_TESTS)
                continue

        path_models = {
            entry.id
            for entry in data.models
            if any(matches_path(path, prefix) for prefix in entry.paths)
        }

        rust_mod = RustGraph.module_of(path)
        if rust_mod is not None:
            if loaded_graph is None:
                loaded_graph = RustGraph.from_root(REPO_ROOT / MODELS_SRC_PREFIX)
            if loaded_graph.has_module(rust_mod):
                closure = loaded_graph.closure(rust_mod)
                graph_models = {entry.id for entry in data.models if entry.rust_module in closure}
                reached = path_models | graph_models
                if len(reached) == len(all_ids):
                    enable_all()
                elif reached:
                    clippy = build_rust = build_python = run_rust = run_vllm = run_sglang = True
                    vllm_full = True
                    selected_ids.update(reached)
                    served_ids.update(reached)
                    forward_ids.update(reached)
                elif any(mod.startswith("models::") for mod in closure):
                    clippy = build_rust = run_rust = True
                    if any(_is_h3_module(mod) for mod in closure):
                        add_vllm_targets(_VLLM_H3_TESTS)
                    if any(_is_gemma4_module(mod) for mod in closure):
                        add_vllm_targets(_VLLM_GEMMA4_TESTS)
                else:
                    # Modules reaching no model root (shared schedules or engine ops) fail closed.
                    enable_all()
            elif path_models:
                clippy = build_rust = build_python = run_rust = run_vllm = run_sglang = True
                vllm_full = True
                selected_ids.update(path_models)
                served_ids.update(path_models)
                forward_ids.update(path_models)
            elif _non_served_deleted(rust_mod):
                clippy = build_rust = run_rust = True
                if _is_h3_module(rust_mod):
                    add_vllm_targets(_VLLM_H3_TESTS)
                if _is_gemma4_module(rust_mod):
                    add_vllm_targets(_VLLM_GEMMA4_TESTS)
            else:
                enable_all()
            continue

        if path_models:
            clippy = build_rust = build_python = run_rust = run_vllm = run_sglang = True
            vllm_full = True
            selected_ids.update(path_models)
            served_ids.update(path_models)
            forward_ids.update(path_models)
            continue

        enable_all()

    vllm_targets = (_VLLM_ALL_TESTS,) if vllm_full else tuple(vllm_targeted)
    return _build_selection(
        parsed_scope,
        data,
        clippy=clippy,
        build_rust=build_rust,
        build_python=build_python,
        run_rust=run_rust,
        run_vllm=run_vllm,
        run_sglang=run_sglang,
        selected_ids=selected_ids,
        served_ids=served_ids,
        forward_ids=forward_ids,
        vllm_targets=vllm_targets,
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
