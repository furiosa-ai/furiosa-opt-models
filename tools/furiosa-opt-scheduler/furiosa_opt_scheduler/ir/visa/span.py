"""Source-span parsing and origin-map resolution for compiler metadata."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from ..schema import InputModel

__all__ = [
    "CallerSpan", "Callsite", "OriginKey", "RawOperatorMeta", "RawSpan", "RawStatementMeta",
    "SpanPos", "extract_origin", "lookup_origin", "match_run_origins", "pick_callsite",
]  # fmt: skip

OriginKey = tuple[str, int] | str
STAGE_RANK: dict[str, int] = {"": 0, "next": 1, "a": 2, "b": 3, "init": 4, "last": 5}


@dataclass(frozen=True, slots=True)
class CallerSpan:
    """One source call-site record (`file`, 1-based `line`, UTF-16 `character`)."""

    file: str
    line: int
    character: int = 0

    def matches(self, file: str, line: int) -> bool:
        """Matches `(file, line)` accepting exact paths or suffix paths."""
        if self.line != line:
            return False
        return (
            self.file == file
            or self.file.endswith(f"/{file}")
            or file.endswith(f"/{self.file}")
            or Path(self.file).name == file
        )

    @classmethod
    def parse(cls, raw: str | RawSpan | None) -> CallerSpan | None:
        """Parses a `RawSpan` object or `"file:line[:col]"` string into `CallerSpan`."""
        if raw is None:
            return None
        if isinstance(raw, str):
            text = raw.strip()
            if not text:
                return None
            parts = text.rsplit(":", 2)
            if len(parts) == 3 and parts[1].isdigit() and parts[2].isdigit():
                return cls(parts[0], int(parts[1]), int(parts[2]))
            if len(parts) >= 2 and parts[-1].isdigit():
                return cls(":".join(parts[:-1]), int(parts[-1]), 0)
            return cls(text, 0, 0)
        if not raw.file:
            return None
        line = raw.start.line if raw.start is not None else 0
        char = raw.start.character if raw.start is not None else 0
        return cls(raw.file, line, char)


@dataclass(frozen=True, slots=True)
class Callsite:
    """Resolved schedule call site, optional call chain, and sequencer-entry flag."""

    span: CallerSpan
    via_sequencer: bool
    chain: tuple[CallerSpan, ...] = ()

    @property
    def label(self) -> str:
        """Canonical label preserving intermediate helper frames when present."""
        frames = self.chain if len(self.chain) > 1 else (self.span,)
        return ">".join(f"{sp.file}:{sp.line}" if sp.line > 0 else sp.file for sp in frames)


class SpanPos(InputModel):
    line: int = 0
    character: int = 0


class RawSpan(InputModel):
    file: str = ""
    start: SpanPos | None = None


class RawOperatorMeta(InputModel):
    source: str | RawSpan | None = None
    caller_spans: tuple[str | RawSpan, ...] = ()
    scopes: tuple[str, ...] = ()


class RawStatementMeta(InputModel):
    origin: str | None = None
    operator: RawOperatorMeta | None = None

    def spans(self) -> tuple[CallerSpan, ...]:
        """Extracts ordered outermost-to-innermost `caller_spans` from statement metadata."""
        if self.operator is None:
            return ()
        return tuple(sp for e in self.operator.caller_spans if (sp := CallerSpan.parse(e)))

    def scope_origin(self) -> str | None:
        scopes = self.operator.scopes if self.operator is not None else ()
        return next((s for s in reversed(scopes) if s.startswith("op:") and s[3:].isdigit()), None)


def extract_origin(
    meta: RawStatementMeta | None,
    fallback: str,
    origin_map: Mapping[OriginKey, str] | None = None,
) -> tuple[str, tuple[CallerSpan, ...]]:
    """Extracts `(origin, caller_spans)` from statement metadata, joining `origin_map` if set."""
    if meta is None:
        return (fallback, ())
    spans = meta.spans()
    if (scoped := meta.scope_origin()) is not None:
        return (origin_map.get(scoped, scoped) if origin_map else scoped, spans)
    if meta.origin:
        mapped = lookup_origin(meta.origin, spans, origin_map) if origin_map else None
        return (mapped or meta.origin, spans)
    if origin_map and spans and (mapped := lookup_origin("", spans, origin_map)) is not None:
        return (mapped, spans)
    if (picked := pick_callsite(spans)) is not None:
        return (picked.label, spans)
    src = meta.operator.source if meta.operator is not None else None
    if (src_sp := CallerSpan.parse(src)) is not None:
        label = f"{src_sp.file}:{src_sp.line}" if src_sp.line > 0 else src_sp.file
        mapped = lookup_origin(label, (src_sp,), origin_map) if origin_map else None
        return (mapped or label, spans)
    return (fallback, spans)


def lookup_origin(
    origin: str,
    spans: tuple[CallerSpan, ...],
    origin_map: Mapping[OriginKey, str],
) -> str | None:
    """Resolves a canonical `Run.named` origin via explicit key or `(file, line)` span."""
    if origin in origin_map:
        return origin_map[origin]
    picked = pick_callsite(spans)
    head = (picked.span,) if picked is not None else ()
    ordered = head + tuple(sp for sp in reversed(spans) if sp not in head)
    for sp in ordered:
        keys: tuple[OriginKey, ...] = (
            (sp.file, sp.line),
            (Path(sp.file).name, sp.line),
            f"{sp.file}:{sp.line}",
            f"{Path(sp.file).name}:{sp.line}",
        )
        for key in keys:
            if key in origin_map:
                return origin_map[key]
        for key, target in origin_map.items():
            if isinstance(key, tuple) and sp.matches(key[0], key[1]):
                return target
    if (orig_sp := CallerSpan.parse(origin)) is not None and orig_sp.line > 0:
        for key, target in origin_map.items():
            if isinstance(key, tuple) and orig_sp.matches(key[0], key[1]):
                return target
    return None


def pick_callsite(spans: tuple[CallerSpan, ...]) -> Callsite | None:
    """Returns the deepest call site in the schedule file and sequencer-entry flag."""
    if not spans:
        return None
    seq_indices = tuple(i for i, sp in enumerate(spans) if Path(sp.file).name == "sequencer.rs")
    if seq_indices and seq_indices[-1] > 0:
        end = seq_indices[-1]
        if len({spans[i].line for i in seq_indices}) > 1:
            seen_lines: set[int] = set()
            for i in seq_indices:
                if spans[i].line not in seen_lines:
                    seen_lines.add(spans[i].line)
                    end = i
        if end > 0:
            start = seq_indices[0] + 1 if seq_indices[0] < end else 0
            chain = tuple(sp for sp in spans[start:end] if Path(sp.file).name != "sequencer.rs")
            if not chain:
                chain = (spans[end - 1],)
            return Callsite(chain[-1], True, chain)
    outer_file = spans[0].file
    same_file = tuple(sp for sp in spans if sp.file == outer_file)
    return Callsite(same_file[-1], False)


def match_run_origins(
    origins: Sequence[tuple[str, tuple[CallerSpan, ...]]],
    runs: Sequence[tuple[str, str]],
) -> tuple[dict[OriginKey, str], frozenset[str]]:
    """Matches raw VISA origins onto `(named, bind)` runs by stripped name or source binding."""
    by_name, by_bind = dict[str, str](), dict[str, str]()
    for nm, bd in runs:
        by_name.setdefault(nm, nm)
        by_bind.setdefault(bd, nm)
    files: dict[Path, tuple[str, ...]] = {}

    def strip_stage(name: str) -> tuple[str, int]:
        parts, tag = name.split("_"), ""
        while len(parts) > 1 and parts[-1] in STAGE_RANK and parts[-1]:
            tag = parts.pop()
        return "_".join(parts), STAGE_RANK.get(tag, 6)

    def resolve_name(raw: str) -> tuple[str, int] | None:
        if raw in by_name or raw in by_bind:
            return (by_name.get(raw) or by_bind[raw], 0)
        base, rank = strip_stage(raw)
        if base in by_name or base in by_bind:
            return (by_name.get(base) or by_bind[base], rank)
        return None

    def source_bind(spans: tuple[CallerSpan, ...]) -> str | None:
        picked = pick_callsite(spans)
        if picked is None or picked.span.line <= 0:
            return None
        path = Path(picked.span.file)
        if path not in files:
            try:
                files[path] = tuple(path.read_text(encoding="utf-8", errors="ignore").splitlines())
            except OSError:
                files[path] = ()
        lines = files[path]
        if picked.span.line > len(lines):
            return None
        txt = lines[picked.span.line - 1].strip()
        if not (txt.startswith("let ") and "=" in txt):
            return None
        lhs = txt[4 : txt.index("=")].strip().removeprefix("mut ").strip().strip("()")
        return next((tok for tok in lhs.replace(",", " ").split() if tok and tok != "_"), None)

    groups: dict[str, list[tuple[int, int, str]]] = {}
    for idx, (orig, spans) in enumerate(origins):
        hit = resolve_name(orig)
        if hit is None and (bound := source_bind(spans)) is not None:
            hit = resolve_name(bound)
        if hit is not None:
            groups.setdefault(hit[0], []).append((hit[1], idx, orig))
    if not groups:
        return {}, frozenset()
    origin_map: dict[OriginKey, str] = {}
    dropped: set[str] = set()
    for target, entries in groups.items():
        winner = min(entries, key=lambda e: (e[0], e[1]))[2]
        for _, _, orig in entries:
            origin_map[orig] = target
            if orig != winner:
                dropped.add(orig)
    return origin_map, frozenset(dropped)
