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
REGISTRY_REL: Final = "crates/furiosa-opt-engine/src/registry.rs"
MODELS_SRC_PREFIX: Final = "crates/furiosa-opt-models/src/"
ENGINE_SRC_PREFIX: Final = "crates/furiosa-opt-engine/src/"
ENGINE_TESTS_PREFIX: Final = "crates/furiosa-opt-engine/tests/"
PYTHON_MODEL_PREFIX: Final = "crates/furiosa-opt-python/src/model/"
PYTHON_VISION_PATH: Final = "crates/furiosa-opt-python/src/vision_language.rs"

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

_NON_SERVED_MODEL_PREFIXES: Final = (
    "models::diffusion",
    "models::vision_language",
    "models::encoder",
    "models::encoder_decoder",
    "models::decoder::hybrid",
    "models::decoder::recurrent",
)

_FORM_PRECISION: Final[dict[str, str | None]] = {
    "Affine": None,
    "ShardedAffine": None,
    "ChannelScaled": "FP8_AT_LOAD",
    "TokenScaled": "FP8",
    "BlockScaled": "FP8",
    "TensorScaled": "FP8",
    "Nvfp4": "NVFP4",
    "Nvfp4Summed": "NVFP4",
    "Nvfp4BlockScaled": "NVFP4",
}
_LEAF_PRECISION: Final[dict[str, str]] = {"nvfp4": "NVFP4", "fp8": "FP8"}

_CFG_TEST_RE: Final = re.compile(r"#\s*\[\s*cfg\s*\(\s*test\s*\)\s*\]")
_INLINE_MOD_RE: Final = re.compile(
    r"\b(?:pub(?:\s*\([^)]*\))?\s+)?mod\s+([A-Za-z_][A-Za-z0-9_]*)\s*\{"
)
_USE_RE: Final = re.compile(r"\b(?:pub(?:\s*\([^)]*\))?\s+)?use\s+([^;]+);", re.S)
_PUB_USE_RE: Final = re.compile(r"\bpub(?:\s*\([^)]*\))?\s+use\s+([^;]+);", re.S)
_MOD_DECL_RE: Final = re.compile(r"\b(pub(?:\s*\([^)]*\))?\s+)?mod\s+([A-Za-z_][A-Za-z0-9_]*)\s*;")
_PUB_TYPE_RE: Final = re.compile(
    r"\bpub(?:\s*\([^)]*\))?\s+(?:struct|enum|type|trait)\s+([A-Za-z_][A-Za-z0-9_]*)\b"
)
_ITEM_IMPL_RE: Final = re.compile(r"(?:^|[};\]\n])\s*(?:unsafe\s+)?impl\b")
_PATH_RE: Final = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*(?:::[A-Za-z_][A-Za-z0-9_]*)+)")
_USE_ALIAS_RE: Final = re.compile(r"^(.*?)\s+as\s+([A-Za-z_][A-Za-z0-9_]*)$")
_ARCH_CONST_RE: Final = re.compile(r"\bpub\s+const\s+ARCHITECTURES\b[^=]*=\s*&\[")
_ARCH_ENTRY_RE: Final = re.compile(r'\(\s*"([^"]+)"\s*,\s*&\[')
_IMPL_OF_RE: Final = re.compile(r"\bImplementation::(?:of|pipeline)::<")
_SIZE_ARG_RE: Final = re.compile(r'<\s*"([^"]+)"\s*>')
_FAMILY_CONST_RE: Final = re.compile(r'\bconst\s+FAMILY\s*:\s*&\'static\s+str\s*=\s*"([^"]+)"')
_CLASS_FAMILY_RE: Final = re.compile(r'\bClass\s*\{\s*family\s*:\s*"([^"]+)"')
_PY_FAMILIES_RE: Final = re.compile(r"\bconst\s+FAMILIES\b[^=]*=\s*\[")
_PY_FAMILY_ENTRY_RE: Final = re.compile(
    r'\(\s*"([^"]+)"\s*,\s*([a-z_][a-z0-9_]*)::register\s*,\s*[a-z_][a-z0-9_]*::CLASSES\s*\)'
)
_CONST_BIND_RE: Final = re.compile(r"\bconst\s+([A-Z][A-Z0-9_]*)\b[^=;]*=\s*([^;]+);", re.S)
_MACRO_DEF_RE: Final = re.compile(r"\bmacro_rules!\s+([a-z_][a-z0-9_]*)\s*\{")
_TEST_FN_RE: Final = re.compile(
    r"#\[(?:tokio::)?test[^\]]*\]\s*(?:#\[[^\]]*\]\s*)*(?:async\s+)?fn\s+"
    + r"([a-z_][a-z0-9_]*)\s*\([^)]*\)[^{]*\{"
)


class ModelEntry(NamedTuple):
    id: str
    architecture: str
    task: str
    measured_as: str | None
    forward: str | None
    weight_precision: str | None


class InventoryData(NamedTuple):
    serving_scopes: dict[str, frozenset[str]]
    models: tuple[ModelEntry, ...]


class RegisteredImpl(NamedTuple):
    architecture: str
    precision: str | None
    models_module: str
    engine_module: str | None
    size: str | None
    family: str | None


class TestImpact(NamedTuple):
    models: frozenset[str]
    non_served: frozenset[str]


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


def _parse_weight_precision(raw: object, model_id: str) -> str | None:
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise ValueError(f"invalid quantization for {model_id}: {raw!r}")
    weights = cast("dict[str, object]", raw).get("weights")
    if weights is None:
        return None
    if not isinstance(weights, list):
        raise ValueError(f"invalid quantization.weights for {model_id}: {weights!r}")
    entries = cast("list[object]", weights)
    if not entries:
        return None
    first = entries[0]
    if not isinstance(first, str) or not first.strip():
        raise ValueError(f"invalid quantization.weights entry for {model_id}: {first!r}")
    return first.strip().split()[0]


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
        model_id = row.get("id")
        architecture = row.get("architecture")
        task = row.get("task")
        if (
            not isinstance(model_id, str)
            or not model_id
            or not isinstance(architecture, str)
            or not architecture
            or not isinstance(task, str)
            or not task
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
                architecture=architecture,
                task=task,
                measured_as=measured_as,
                forward=forward,
                weight_precision=_parse_weight_precision(row.get("quantization"), model_id),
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


def _skip_literal(src: str, pos: int) -> int | None:
    """Return index past a Rust string or char literal at `pos`, or `None` if not a literal."""
    n = len(src)
    ch = src[pos]
    if ch == "r" and pos + 1 < n and src[pos + 1] in '#"':
        j = pos + 1
        while j < n and src[j] == "#":
            j += 1
        if j < n and src[j] == '"':
            closing = '"' + "#" * (j - pos - 1)
            end = src.find(closing, j + 1)
            if end != -1:
                return end + len(closing)
        return None
    if ch == '"':
        j = pos + 1
        while j < n:
            if src[j] == "\\":
                j += 2
            elif src[j] == '"':
                return j + 1
            else:
                j += 1
        return n
    if ch == "'":
        if pos + 2 < n and src[pos + 1] == "\\":
            end = src.find("'", pos + 3)
            if end != -1 and end - pos <= 10:
                return end + 1
        elif pos + 2 < n and src[pos + 2] == "'":
            return pos + 3
    return None


def _strip_comments(src: str, *, blank_strings: bool = False) -> str:
    """Strip Rust comments; optionally replace string/char literals with empty tokens."""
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
        else:
            lit_end = _skip_literal(src, i)
            if lit_end is not None:
                if blank_strings:
                    out.append("''" if ch == "'" else '""')
                else:
                    out.append(src[i:lit_end])
                i = lit_end
            else:
                out.append(ch)
                i += 1
    return "".join(out)


def _find_delimited(text: str, open_idx: int, open_ch: str, close_ch: str) -> int:
    """Return index immediately past the matching `close_ch`, skipping string/char literals."""
    depth = 1
    j = open_idx + 1
    n = len(text)
    while j < n and depth > 0:
        lit_end = _skip_literal(text, j)
        if lit_end is not None:
            j = lit_end
            continue
        if text[j] == open_ch:
            depth += 1
        elif text[j] == close_ch:
            depth -= 1
        j += 1
    return j


def _strip_tests(src: str) -> str:
    """Remove `#[cfg(test)]` items so test-only entries never create production edges."""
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
                j = _find_delimited(src, bracket, "[", "]")
            else:
                break
        while j < n and src[j] not in ";{":
            lit_end = _skip_literal(src, j)
            j = lit_end if lit_end is not None else j + 1
        if j < n and src[j] == ";":
            j += 1
        elif j < n and src[j] == "{":
            j = _find_delimited(src, j, "{", "}")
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
        end = _find_delimited(text, match.end() - 1, "{", "}")
        body = text[match.end() : end - 1]
        own.append(f" mod {child}; ")
        scopes.extend(_parse_scopes(child_mod, body))
        i = end
    scopes.insert(0, (module, "".join(own)))
    return scopes


def _impl_targets(text: str) -> list[str]:
    """Return leading self-type paths of item-level `impl` blocks."""
    targets: list[str] = []
    n = len(text)
    for match in _ITEM_IMPL_RE.finditer(text):
        j = match.end()
        while j < n and text[j].isspace():
            j += 1
        if j < n and text[j] == "<":
            j = _find_delimited(text, j, "<", ">")
        start = j
        d_ang = d_par = d_brk = 0
        for_idx: int | None = None
        where_idx: int | None = None
        while j < n:
            ch = text[j]
            if ch == "<":
                d_ang += 1
            elif ch == ">":
                d_ang = max(0, d_ang - 1)
            elif ch == "(":
                d_par += 1
            elif ch == ")":
                d_par = max(0, d_par - 1)
            elif ch == "[":
                d_brk += 1
            elif ch == "]":
                d_brk = max(0, d_brk - 1)
            elif d_ang == 0 and d_par == 0 and d_brk == 0:
                if ch == "{":
                    break
                if ch == ";":
                    start = -1
                    break
                if (
                    text[j : j + 3] == "for"
                    and (j == 0 or not (text[j - 1].isalnum() or text[j - 1] == "_"))
                    and (j + 3 == n or not (text[j + 3].isalnum() or text[j + 3] == "_"))
                ):
                    k = j + 3
                    while k < n and text[k].isspace():
                        k += 1
                    if k < n and text[k] != "<":
                        for_idx = k
                if (
                    text[j : j + 5] == "where"
                    and (j == 0 or not (text[j - 1].isalnum() or text[j - 1] == "_"))
                    and (j + 5 == n or not (text[j + 5].isalnum() or text[j + 5] == "_"))
                ):
                    where_idx = j
                    break
            j += 1
        if start == -1 or j >= n:
            continue
        end = where_idx if where_idx is not None else j
        segment = (text[for_idx:end] if for_idx is not None else text[start:end]).strip()
        segment = re.sub(r"^(?:&\s*(?:'[A-Za-z_][A-Za-z0-9_]*\s*)?(?:mut\s+)?)+", "", segment)
        path_match = re.match(r"([A-Za-z_][A-Za-z0-9_]*(?:::[A-Za-z_][A-Za-z0-9_]*)*)", segment)
        if path_match is not None:
            targets.append(path_match.group(1))
    return targets


def _split_type(expr: str) -> tuple[str, tuple[str, ...]]:
    """Split `Outer<Arg0, Arg1>` into `(outer, (arg0, arg1))` respecting nested delimiters."""
    cleaned = expr.strip()
    angle = cleaned.find("<")
    if angle == -1:
        return cleaned, ()
    outer = cleaned[:angle].strip()
    close = _find_delimited(cleaned, angle, "<", ">")
    inner = cleaned[angle + 1 : close - 1]
    args: list[str] = []
    cur: list[str] = []
    d_ang = d_par = d_brk = 0
    i, n = 0, len(inner)
    while i < n:
        lit_end = _skip_literal(inner, i)
        if lit_end is not None:
            cur.append(inner[i:lit_end])
            i = lit_end
            continue
        ch = inner[i]
        if ch == "<":
            d_ang += 1
        elif ch == ">":
            d_ang = max(0, d_ang - 1)
        elif ch == "(":
            d_par += 1
        elif ch == ")":
            d_par = max(0, d_par - 1)
        elif ch == "[":
            d_brk += 1
        elif ch == "]":
            d_brk = max(0, d_brk - 1)
        elif ch == "," and d_ang == 0 and d_par == 0 and d_brk == 0:
            part = "".join(cur).strip()
            if part:
                args.append(part)
            cur = []
            i += 1
            continue
        cur.append(ch)
        i += 1
    tail = "".join(cur).strip()
    if tail:
        args.append(tail)
    return outer, tuple(args)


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
            mod: _strip_tests(_strip_comments(path.read_text(), blank_strings=True))
            for mod, path in files.items()
        }

        children_by_mod: dict[str, set[str]] = {}
        types_by_mod: dict[str, set[str]] = {}
        reexports: dict[tuple[str, str], str] = {}
        for mod, text in cleaned.items():
            children = {match.group(2) for match in _MOD_DECL_RE.finditer(text)}
            children_by_mod[mod] = children
            types_by_mod[mod] = {match.group(1) for match in _PUB_TYPE_RE.finditer(text)}
            for hit in _PUB_USE_RE.finditer(text):
                for raw_path, alias in _expand_use("", hit.group(1)):
                    if alias is None or alias == "*":
                        continue
                    target = _resolve_target(mod, raw_path, children, {}, {}, all_mods)
                    if target is not None and target != mod:
                        reexports[(mod, alias)] = target

        deps: dict[str, set[str]] = defaultdict(set)
        model_impl_targets: dict[str, set[str]] = defaultdict(set)
        parent_impl_children: set[str] = set()
        private_edges: list[tuple[str, str]] = []

        for file_mod, text in cleaned.items():
            for scope_mod, body in _parse_scopes(file_mod, text):
                decls = [(m.group(1) or "", m.group(2)) for m in _MOD_DECL_RE.finditer(body)]
                child_names = {name for _, name in decls}
                private_children = {name for vis, name in decls if not vis}
                local_aliases: dict[str, str] = {}
                glob_targets: list[str] = []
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
                            glob_targets.append(target)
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
                for type_path in _impl_targets(body_no_use):
                    target = _resolve_target(
                        scope_mod, type_path, child_names, local_aliases, reexports, all_mods
                    )
                    if target is None and "::" not in type_path:
                        for glob_mod in glob_targets:
                            if type_path in types_by_mod.get(glob_mod, ()):
                                target = glob_mod
                                break
                    if target is not None and target != file_mod:
                        if target.startswith("models::"):
                            model_impl_targets[file_mod].add(target)
                        parent_mod = file_mod.rsplit("::", 1)[0] if "::" in file_mod else "crate"
                        if target == parent_mod:
                            parent_impl_children.add(file_mod)
                for child in child_names:
                    target = _resolve_target(scope_mod, child, child_names, {}, reexports, all_mods)
                    if target is None or target == file_mod or target in deps[file_mod]:
                        continue
                    explicit = (
                        scope_mod != file_mod
                        or re.search(rf"(?<![:\w]){re.escape(child)}::", body_no_use) is not None
                    )
                    if explicit:
                        deps[file_mod].add(target)
                    elif child in private_children:
                        private_edges.append((file_mod, target))

        # A module implementing traits for a model type belongs to that model's dependency closure.
        for impl_mod, targets in model_impl_targets.items():
            for target in targets:
                deps[target].add(impl_mod)

        reverse_so_far: dict[str, set[str]] = defaultdict(set)
        for source, targets in deps.items():
            for target in targets:
                reverse_so_far[target].add(source)

        for parent_mod, child_mod in private_edges:
            if child_mod in model_impl_targets:
                continue
            external = [
                dep
                for dep in reverse_so_far.get(child_mod, ())
                if dep != parent_mod and not dep.startswith(f"{child_mod}::")
            ]
            if external and child_mod not in parent_impl_children:
                continue
            deps[parent_mod].add(child_mod)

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

    def longest_module(self, full_path: str) -> str | None:
        parts = [part for part in full_path.split("::") if part]
        for length in range(len(parts), 0, -1):
            candidate = "::".join(parts[:length])
            if candidate in self._modules:
                return candidate
        return None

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


def _module_source(src_root: Path, module: str) -> Path | None:
    parts = module.split("::")
    direct = src_root.joinpath(*parts[:-1], f"{parts[-1]}.rs")
    if direct.is_file():
        return direct
    nested = src_root.joinpath(*parts, "mod.rs")
    if nested.is_file():
        return nested
    return None


def _model_uses(text: str, graph: RustGraph) -> frozenset[str]:
    mods: set[str] = set()
    for hit in _USE_RE.finditer(text):
        for raw_path, _ in _expand_use("", hit.group(1)):
            if not raw_path.startswith("furiosa_opt_models::"):
                continue
            resolved = graph.longest_module(raw_path.removeprefix("furiosa_opt_models::"))
            if resolved is not None:
                mods.add(resolved)
    return frozenset(mods)


def _engine_uses(text: str) -> frozenset[str]:
    mods: set[str] = set()
    for hit in _USE_RE.finditer(text):
        for raw_path, _ in _expand_use("", hit.group(1)):
            if raw_path.startswith("furiosa_opt_engine::"):
                mods.add(raw_path.removeprefix("furiosa_opt_engine::"))
    return frozenset(mods)


def _family_in_module(src_root: Path, module: str, size: str | None) -> str | None:
    source = _module_source(src_root, module)
    if source is None:
        return None
    text = _strip_tests(_strip_comments(source.read_text()))
    if size is not None:
        size_re = re.compile(rf'\bimpl\s+Geometry\s+for\s+Size<\s*"{re.escape(size)}"\s*>\s*\{{')
        size_match = size_re.search(text)
        if size_match is not None:
            end = _find_delimited(text, size_match.end() - 1, "{", "}")
            fam = _FAMILY_CONST_RE.search(text[size_match.end() : end - 1])
            if fam is not None:
                return fam.group(1)
    fam = _FAMILY_CONST_RE.search(text)
    if fam is not None:
        return fam.group(1)
    cls_fam = _CLASS_FAMILY_RE.search(text)
    if cls_fam is not None:
        return cls_fam.group(1)
    return None


def _resolve_family(
    repo: Path,
    models_module: str,
    engine_module: str | None,
    size: str | None,
) -> str | None:
    models_root = repo / MODELS_SRC_PREFIX
    found = _family_in_module(models_root, models_module, size)
    if found is not None:
        return found
    if "::" in models_module:
        parent = models_module.rsplit("::", 1)[0]
        if parent.startswith("models::"):
            found = _family_in_module(models_root, parent, size)
            if found is not None:
                return found
    if engine_module is not None:
        engine_dir = (repo / ENGINE_SRC_PREFIX).joinpath(*engine_module.split("::"))
        candidates = (
            sorted(engine_dir.glob("*.rs"))
            if engine_dir.is_dir()
            else [engine_dir.with_suffix(".rs")]
        )
        for candidate in candidates:
            if not candidate.is_file():
                continue
            text = _strip_tests(_strip_comments(candidate.read_text()))
            cls_fam = _CLASS_FAMILY_RE.search(text)
            if cls_fam is not None:
                return cls_fam.group(1)
    return None


def _engine_adapters(repo: Path, graph: RustGraph) -> dict[str, str]:
    """Map `models::*` modules to engine adapters under `diffusion/` and `vision_language/`."""
    engine_root = repo / ENGINE_SRC_PREFIX
    adapters: dict[str, str] = {}
    for top in ("diffusion", "vision_language"):
        top_dir = engine_root / top
        if not top_dir.is_dir():
            continue
        for entry in sorted(top_dir.iterdir()):
            if entry.name == "mod.rs":
                continue
            if entry.is_file() and entry.suffix == ".rs":
                eng_mod = f"{top}::{entry.stem}"
                source = entry
            elif entry.is_dir() and (entry / "mod.rs").is_file():
                eng_mod = f"{top}::{entry.name}"
                source = entry / "mod.rs"
            else:
                continue
            text = _strip_tests(_strip_comments(source.read_text()))
            for mod in sorted(_model_uses(text, graph)):
                if mod.startswith("models::"):
                    adapters[mod] = eng_mod
                    break
    return adapters


@final
class Registry:
    """Production `ARCHITECTURES` table parsed from `crates/furiosa-opt-engine/src/registry.rs`."""

    def __init__(self, entries: Sequence[RegisteredImpl]) -> None:
        self._entries: tuple[RegisteredImpl, ...] = tuple(entries)

    @property
    def entries(self) -> tuple[RegisteredImpl, ...]:
        return self._entries

    @classmethod
    def from_repo(cls, repo: Path = REPO_ROOT, graph: RustGraph | None = None) -> Registry:
        loaded_graph = RustGraph.from_root(repo / MODELS_SRC_PREFIX) if graph is None else graph
        registry_file = repo / REGISTRY_REL
        text = _strip_tests(_strip_comments(registry_file.read_text()))

        model_aliases: dict[str, str] = {}
        engine_aliases: dict[str, str] = {}
        for hit in _USE_RE.finditer(text):
            for raw_path, alias in _expand_use("", hit.group(1)):
                if alias is None or alias == "*":
                    continue
                if raw_path.startswith("furiosa_opt_models::"):
                    model_aliases[alias] = raw_path.removeprefix("furiosa_opt_models::")
                elif raw_path.startswith("crate::"):
                    engine_aliases[alias] = raw_path.removeprefix("crate::")

        arch_match = _ARCH_CONST_RE.search(text)
        if arch_match is None:
            raise ValueError(f"ARCHITECTURES table not found in {registry_file}")
        table_end = _find_delimited(text, arch_match.end() - 1, "[", "]")
        table_body = text[arch_match.end() : table_end - 1]
        adapters = _engine_adapters(repo, loaded_graph)

        def expand_model(path: str) -> str | None:
            parts = path.split("::")
            head = parts[0]
            if head == "furiosa_opt_models":
                return "::".join(parts[1:])
            if head in model_aliases:
                return "::".join([model_aliases[head], *parts[1:]])
            return None

        def expand_engine(path: str) -> str | None:
            parts = path.split("::")
            head = parts[0]
            if head == "crate":
                return "::".join(parts[1:])
            if head in engine_aliases:
                return "::".join([engine_aliases[head], *parts[1:]])
            return None

        entries: list[RegisteredImpl] = []
        pos = 0
        while pos < len(table_body):
            entry_match = _ARCH_ENTRY_RE.search(table_body, pos)
            if entry_match is None:
                break
            arch = entry_match.group(1)
            list_end = _find_delimited(table_body, entry_match.end() - 1, "[", "]")
            impls_body = table_body[entry_match.end() : list_end - 1]
            pos = list_end
            if not impls_body.strip():
                continue
            for impl_match in _IMPL_OF_RE.finditer(impls_body):
                end = _find_delimited(impls_body, impl_match.end() - 1, "<", ">")
                type_expr = impls_body[impl_match.end() : end - 1].strip()
                outer, args = _split_type(type_expr)
                expanded_model = expand_model(outer)
                if expanded_model is not None and expanded_model.startswith(
                    "models::decoder::launch::"
                ):
                    if len(args) < 2:
                        raise ValueError(f"launch entry missing size/form args: {type_expr!r}")
                    size_outer, _ = _split_type(args[0])
                    size_expanded = expand_model(size_outer)
                    if size_expanded is None:
                        raise ValueError(f"cannot resolve size type {args[0]!r} in {type_expr!r}")
                    models_mod = loaded_graph.longest_module(size_expanded)
                    if models_mod is None:
                        raise ValueError(f"missing Rust module for {size_expanded!r}")
                    size_match = _SIZE_ARG_RE.search(args[0])
                    size_val = size_match.group(1) if size_match is not None else None
                    form_outer, _ = _split_type(args[1])
                    form_name = form_outer.rsplit("::", 1)[-1]
                    if form_name not in _FORM_PRECISION:
                        raise ValueError(f"unknown decoder form {form_outer!r} in {type_expr!r}")
                    precision = _FORM_PRECISION[form_name]
                    family = _resolve_family(repo, models_mod, None, size_val)
                    entries.append(
                        RegisteredImpl(arch, precision, models_mod, None, size_val, family)
                    )
                elif expanded_model is not None:
                    models_mod = loaded_graph.longest_module(expanded_model)
                    if models_mod is None:
                        raise ValueError(f"missing Rust module for {expanded_model!r}")
                    leaf = models_mod.rsplit("::", 1)[-1]
                    precision = _LEAF_PRECISION.get(leaf)
                    eng_mod = adapters.get(models_mod)
                    family = _resolve_family(repo, models_mod, eng_mod, None)
                    entries.append(
                        RegisteredImpl(arch, precision, models_mod, eng_mod, None, family)
                    )
                else:
                    expanded_eng = expand_engine(outer)
                    if expanded_eng is None:
                        raise ValueError(f"cannot resolve registry type {type_expr!r} for {arch!r}")
                    eng_parts = expanded_eng.split("::")
                    eng_mod: str | None = None
                    eng_file: Path | None = None
                    for length in range(len(eng_parts), 0, -1):
                        cand = "::".join(eng_parts[:length])
                        found = _module_source(repo / ENGINE_SRC_PREFIX, cand)
                        if found is not None:
                            eng_mod = cand
                            eng_file = found
                            break
                    if eng_mod is None or eng_file is None:
                        raise ValueError(f"missing engine module for {expanded_eng!r}")
                    eng_text = _strip_tests(_strip_comments(eng_file.read_text()))
                    imported = sorted(
                        m for m in _model_uses(eng_text, loaded_graph) if m.startswith("models::")
                    )
                    if not imported:
                        raise ValueError(f"engine module {eng_mod!r} imports no model module")
                    models_mod = imported[0]
                    family = _resolve_family(repo, models_mod, eng_mod, None)
                    entries.append(RegisteredImpl(arch, None, models_mod, eng_mod, None, family))
        return cls(entries)

    def match(self, architecture: str, precision: str | None) -> tuple[RegisteredImpl, ...]:
        return tuple(
            item
            for item in self._entries
            if item.architecture == architecture and item.precision == precision
        )

    def by_architecture(self, architecture: str) -> tuple[RegisteredImpl, ...]:
        return tuple(item for item in self._entries if item.architecture == architecture)

    def resolve_inventory(
        self, inventory: InventoryData, graph: RustGraph
    ) -> dict[str, tuple[RegisteredImpl, ...]]:
        resolved: dict[str, tuple[RegisteredImpl, ...]] = {}
        for entry in inventory.models:
            hits = self.match(entry.architecture, entry.weight_precision)
            if not hits:
                raise ValueError(
                    f"inventory model {entry.id!r} ({entry.architecture}, "
                    + f"{entry.weight_precision}) is not registered in {REGISTRY_REL}"
                )
            for item in hits:
                if not graph.has_module(item.models_module):
                    raise ValueError(
                        f"inventory model {entry.id!r} resolved to missing module "
                        + f"{item.models_module!r}"
                    )
            resolved[entry.id] = hits
        return resolved


def _test_precision(text: str) -> str | None:
    if '"NVFP4"' in text:
        return "NVFP4"
    if "Dtype::F8_E4M3" in text or ('"compressed-tensors"' in text and '"num_bits": 8' in text):
        return "FP8"
    return None


def _test_filters(stem: str, text: str, inv_hits: AbstractSet[str]) -> dict[str, list[str]]:
    """Map individual test functions inside a multi-model engine test file to inventory models."""
    const_to_id: dict[str, str] = {}
    for match in _CONST_BIND_RE.finditer(text):
        cname, rhs = match.group(1), match.group(2)
        found = [mid for mid in inv_hits if f'"{mid}"' in rhs]
        if len(found) == 1:
            const_to_id[cname] = found[0]

    test_macros: set[str] = set()
    macro_spans: list[tuple[int, int]] = []
    for match in _MACRO_DEF_RE.finditer(text):
        end = _find_delimited(text, match.end() - 1, "{", "}")
        body = text[match.end() : end - 1]
        macro_spans.append((match.start(), end))
        if "#[test]" in body or "#[tokio::test" in body:
            test_macros.add(match.group(1))

    per_model: dict[str, list[str]] = defaultdict(list)

    def match_single(snippet: str) -> str | None:
        hits = {mid for mid in inv_hits if f'"{mid}"' in snippet}
        for cname, mid in const_to_id.items():
            if re.search(rf"\b{re.escape(cname)}\b", snippet) is not None:
                hits.add(mid)
        return next(iter(hits)) if len(hits) == 1 else None

    for mname in sorted(test_macros):
        for match in re.finditer(rf"\b{re.escape(mname)}!\s*\{{", text):
            end = _find_delimited(text, match.end() - 1, "{", "}")
            body = text[match.end() : end - 1]
            for stmt in body.split(";"):
                stripped = stmt.strip()
                if not stripped or ":" not in stripped:
                    continue
                tname, rhs = stripped.split(":", 1)
                tname = tname.strip()
                if not re.fullmatch(r"[a-z_][a-z0-9_]*", tname):
                    continue
                owner = match_single(rhs)
                if owner is not None:
                    per_model[owner].append(f"binary(={stem}) & test(={tname})")

    for match in _TEST_FN_RE.finditer(text):
        if any(start <= match.start() < end for start, end in macro_spans):
            continue
        tname = match.group(1)
        end = _find_delimited(text, match.end() - 1, "{", "}")
        owner = match_single(text[match.end() : end - 1])
        if owner is not None:
            per_model[owner].append(f"binary(={stem}) & test(={tname})")
    return per_model


def _engine_tests(
    repo: Path,
    inventory: InventoryData,
    registry: Registry,
    graph: RustGraph,
    model_modules: Mapping[str, frozenset[str]],
) -> tuple[dict[str, TestImpact], dict[str, tuple[str, ...]]]:
    tests_dir = repo / ENGINE_TESTS_PREFIX
    inv_ids = frozenset(entry.id for entry in inventory.models)
    inv_by_arch_prec: dict[tuple[str, str | None], list[str]] = defaultdict(list)
    for entry in inventory.models:
        inv_by_arch_prec[(entry.architecture, entry.weight_precision)].append(entry.id)

    all_archs = sorted({item.architecture for item in registry.entries})
    file_impacts: dict[str, TestImpact] = {}
    tests_by_model: dict[str, list[str]] = {entry.id: [] for entry in inventory.models}

    if not tests_dir.is_dir():
        return file_impacts, {mid: () for mid in tests_by_model}

    for path in sorted(tests_dir.glob("*.rs")):
        if path.name == "forward.rs":
            continue
        stem = path.stem
        rel = f"{ENGINE_TESTS_PREFIX}{path.name}"
        text = _strip_tests(_strip_comments(path.read_text()))

        inv_hits: set[str] = {mid for mid in inv_ids if f'"{mid}"' in text}
        non_served_mods: set[str] = set()

        if not inv_hits:
            for mod in _model_uses(text, graph):
                if not mod.startswith("models::") or mod.startswith("models::config"):
                    continue
                direct = {mid for mid, mods in model_modules.items() if mod in mods}
                if direct:
                    inv_hits.update(direct)
                else:
                    non_served_mods.add(mod)

        if not inv_hits and not non_served_mods:
            precision = _test_precision(text)
            for arch in all_archs:
                if f'"{arch}"' not in text:
                    continue
                matched = registry.match(arch, precision) or registry.by_architecture(arch)
                for item in matched:
                    inv_for_item = inv_by_arch_prec.get((item.architecture, item.precision), ())
                    if inv_for_item:
                        inv_hits.update(inv_for_item)
                    else:
                        non_served_mods.add(item.models_module)

        if inv_hits:
            file_impacts[rel] = TestImpact(models=frozenset(inv_hits), non_served=frozenset())
            if len(inv_hits) == 1:
                tests_by_model[next(iter(inv_hits))].append(f"binary(={stem})")
            else:
                for mid, exprs in _test_filters(stem, text, inv_hits).items():
                    tests_by_model[mid].extend(exprs)
        elif non_served_mods:
            file_impacts[rel] = TestImpact(
                models=frozenset(), non_served=frozenset(non_served_mods)
            )

    deduped = {mid: tuple(dict.fromkeys(exprs)) for mid, exprs in tests_by_model.items()}
    return file_impacts, deduped


def _python_models(
    repo: Path,
    graph: RustGraph,
    model_modules: Mapping[str, frozenset[str]],
    model_families: Mapping[str, frozenset[str]],
    engine_modules: Mapping[str, str],
) -> dict[str, TestImpact]:
    py_dir = repo / PYTHON_MODEL_PREFIX
    impacts: dict[str, TestImpact] = {}
    mod_rs = py_dir / "mod.rs"
    if not mod_rs.is_file():
        return impacts

    mod_text = _strip_tests(_strip_comments(mod_rs.read_text()))
    fam_match = _PY_FAMILIES_RE.search(mod_text)
    family_submods: dict[str, str] = {}
    if fam_match is not None:
        end = _find_delimited(mod_text, fam_match.end() - 1, "[", "]")
        for hit in _PY_FAMILY_ENTRY_RE.finditer(mod_text[fam_match.end() : end - 1]):
            family_submods[hit.group(2)] = hit.group(1)

    for submod, family in family_submods.items():
        matched_ids = frozenset(mid for mid, fams in model_families.items() if family in fams)
        if not matched_ids:
            continue
        if (py_dir / f"{submod}.rs").is_file():
            prefix = f"{PYTHON_MODEL_PREFIX}{submod}.rs"
        elif (py_dir / submod).is_dir():
            prefix = f"{PYTHON_MODEL_PREFIX}{submod}/"
        else:
            continue
        impacts[prefix] = TestImpact(models=matched_ids, non_served=frozenset())

    for entry in sorted(py_dir.iterdir()):
        if entry.name == "mod.rs":
            continue
        if entry.is_file() and entry.suffix == ".rs":
            prefix = f"{PYTHON_MODEL_PREFIX}{entry.name}"
            files = [entry]
        elif entry.is_dir():
            prefix = f"{PYTHON_MODEL_PREFIX}{entry.name}/"
            files = sorted(entry.rglob("*.rs"))
        else:
            continue
        if prefix in impacts:
            continue
        inv_hits: set[str] = set()
        non_served_mods: set[str] = set()
        for src_file in files:
            text = _strip_tests(_strip_comments(src_file.read_text()))
            for eng_use in _engine_uses(text):
                for eng_mod, model_mod in engine_modules.items():
                    if eng_use == eng_mod or eng_use.startswith(f"{eng_mod}::"):
                        direct = {mid for mid, mods in model_modules.items() if model_mod in mods}
                        if direct:
                            inv_hits.update(direct)
                        else:
                            non_served_mods.add(model_mod)
            for mod in _model_uses(text, graph):
                if not mod.startswith("models::") or mod.startswith("models::config"):
                    continue
                direct = {mid for mid, mods in model_modules.items() if mod in mods}
                if direct:
                    inv_hits.update(direct)
                else:
                    non_served_mods.add(mod)
        if inv_hits:
            impacts[prefix] = TestImpact(models=frozenset(inv_hits), non_served=frozenset())
        elif non_served_mods:
            impacts[prefix] = TestImpact(models=frozenset(), non_served=frozenset(non_served_mods))
    return impacts


@final
class ImpactIndex:
    """Repository-derived `registry -> model -> ops/tests/bindings` impact tables."""

    def __init__(
        self,
        *,
        registry: Registry,
        graph: RustGraph,
        model_modules: Mapping[str, frozenset[str]],
        model_families: Mapping[str, frozenset[str]],
        rust_tests: Mapping[str, tuple[str, ...]],
        engine_tests: Mapping[str, TestImpact],
        python_models: Mapping[str, TestImpact],
        engine_modules: Mapping[str, str],
        vision_modules: frozenset[str],
    ) -> None:
        self.registry: Final[Registry] = registry
        self.graph: Final[RustGraph] = graph
        self.model_modules: Final[dict[str, frozenset[str]]] = dict(model_modules)
        self.model_families: Final[dict[str, frozenset[str]]] = dict(model_families)
        self.rust_tests: Final[dict[str, tuple[str, ...]]] = dict(rust_tests)
        self.engine_tests: Final[dict[str, TestImpact]] = dict(engine_tests)
        self.python_models: Final[dict[str, TestImpact]] = dict(python_models)
        self.engine_modules: Final[dict[str, str]] = dict(engine_modules)
        self.vision_modules: Final[frozenset[str]] = vision_modules

    @classmethod
    def from_repo(
        cls,
        repo: Path = REPO_ROOT,
        inventory: InventoryData | None = None,
        graph: RustGraph | None = None,
    ) -> ImpactIndex:
        data = (
            load_inventory(repo / "docs/models/inventory.json") if inventory is None else inventory
        )
        loaded_graph = RustGraph.from_root(repo / MODELS_SRC_PREFIX) if graph is None else graph
        registry = Registry.from_repo(repo, loaded_graph)
        resolved = registry.resolve_inventory(data, loaded_graph)

        model_modules = {
            mid: frozenset(item.models_module for item in items) for mid, items in resolved.items()
        }
        model_families = {
            mid: frozenset(item.family for item in items if item.family is not None)
            for mid, items in resolved.items()
        }
        engine_modules = {
            item.engine_module: item.models_module
            for item in registry.entries
            if item.engine_module is not None
        }
        vision_modules = frozenset(
            models_mod
            for eng_mod, models_mod in engine_modules.items()
            if eng_mod.startswith("vision_language::")
        )
        engine_tests, rust_tests = _engine_tests(repo, data, registry, loaded_graph, model_modules)
        python_models = _python_models(
            repo, loaded_graph, model_modules, model_families, engine_modules
        )
        return cls(
            registry=registry,
            graph=loaded_graph,
            model_modules=model_modules,
            model_families=model_families,
            rust_tests=rust_tests,
            engine_tests=engine_tests,
            python_models=python_models,
            engine_modules=engine_modules,
            vision_modules=vision_modules,
        )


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


def _build_exclude(
    data: InventoryData,
    rust_tests: Mapping[str, tuple[str, ...]],
    selected_ids: AbstractSet[str],
) -> str:
    kept_tests = {
        expr
        for entry in data.models
        if entry.id in selected_ids
        for expr in rust_tests.get(entry.id, ())
    }
    excluded: list[str] = []
    seen: set[str] = set()
    for entry in data.models:
        if entry.id in selected_ids:
            continue
        for expr in rust_tests.get(entry.id, ()):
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
    rust_tests: Mapping[str, tuple[str, ...]],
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
        rust_exclude = _build_exclude(data, rust_tests, frozenset(models))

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
    index: ImpactIndex | None = None,
    repo: Path = REPO_ROOT,
) -> Selection:
    parsed_scope = parse_scope(scope)
    data = load_inventory() if inventory is None else inventory
    all_ids = frozenset(entry.id for entry in data.models)

    normalized = [path.strip().lstrip("./") for path in changed if path.strip()] if changed else []
    if parsed_scope == "nightly" or changed is None or not normalized:
        return _build_selection(
            parsed_scope,
            data,
            {},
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
    loaded_index = index

    def ensure_index() -> ImpactIndex:
        nonlocal loaded_index
        if loaded_index is None:
            loaded_index = ImpactIndex.from_repo(repo, data, graph)
        return loaded_index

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

    def apply_served(reached: AbstractSet[str]) -> None:
        nonlocal clippy, build_rust, build_python, run_rust, run_vllm, run_sglang, vllm_full
        if len(reached) == len(all_ids):
            enable_all()
            return
        clippy = build_rust = build_python = run_rust = run_vllm = run_sglang = True
        vllm_full = True
        selected_ids.update(reached)
        served_ids.update(reached)
        forward_ids.update(reached)

    def apply_non_served(mods: AbstractSet[str]) -> None:
        nonlocal clippy, build_rust, run_rust
        clippy = build_rust = run_rust = True
        if any(_is_h3_module(mod) for mod in mods):
            add_vllm_targets(_VLLM_H3_TESTS)
        if any(_is_gemma4_module(mod) for mod in mods):
            add_vllm_targets(_VLLM_GEMMA4_TESTS)

    def apply_closure(idx: ImpactIndex, closure: AbstractSet[str]) -> None:
        reached = {mid for mid, mods in idx.model_modules.items() if mods & closure}
        if reached:
            apply_served(reached)
        elif any(mod.startswith("models::") for mod in closure):
            apply_non_served(closure)
        else:
            # Modules reaching no model root (shared schedules or engine ops) fail closed.
            enable_all()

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

        rust_mod = RustGraph.module_of(path)
        if rust_mod is not None:
            idx = ensure_index()
            if idx.graph.has_module(rust_mod):
                apply_closure(idx, idx.graph.closure(rust_mod))
            elif _non_served_deleted(rust_mod):
                apply_non_served({rust_mod})
            else:
                enable_all()
            continue

        if path.startswith(ENGINE_SRC_PREFIX) and path.endswith(".rs"):
            idx = ensure_index()
            eng_mod = RustGraph.module_from_rel(Path(path.removeprefix(ENGINE_SRC_PREFIX)))
            matched_models = [
                model_mod
                for reg_eng, model_mod in idx.engine_modules.items()
                if eng_mod == reg_eng
                or eng_mod.startswith(f"{reg_eng}::")
                or reg_eng.startswith(f"{eng_mod}::")
            ]
            if matched_models:
                closure: set[str] = set()
                for model_mod in matched_models:
                    closure.update(idx.graph.closure(model_mod))
                apply_closure(idx, closure)
            else:
                enable_all()
            continue

        if path.startswith(ENGINE_TESTS_PREFIX) and path.endswith(".rs"):
            idx = ensure_index()
            impact = idx.engine_tests.get(path)
            if impact is None:
                enable_all()
            elif impact.models:
                apply_served(impact.models)
            else:
                apply_non_served(impact.non_served)
            continue

        if path == PYTHON_VISION_PATH:
            idx = ensure_index()
            if idx.vision_modules:
                apply_non_served(idx.vision_modules)
            else:
                enable_all()
            continue

        if path.startswith(PYTHON_MODEL_PREFIX):
            idx = ensure_index()
            matched_impacts = [
                impact for prefix, impact in idx.python_models.items() if matches_path(path, prefix)
            ]
            if not matched_impacts:
                enable_all()
            else:
                inv_hits = {mid for item in matched_impacts for mid in item.models}
                non_served = {mod for item in matched_impacts for mod in item.non_served}
                if inv_hits:
                    apply_served(inv_hits)
                if non_served:
                    apply_non_served(non_served)
            continue

        enable_all()

    vllm_targets = (_VLLM_ALL_TESTS,) if vllm_full else tuple(vllm_targeted)
    rust_tests = (
        ensure_index().rust_tests if run_rust and len(selected_ids) < len(data.models) else {}
    )
    return _build_selection(
        parsed_scope,
        data,
        rust_tests,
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
