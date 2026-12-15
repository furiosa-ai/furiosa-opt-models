"""Source-span parsing and origin-map resolution for compiler metadata."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from ..schema import InputModel

if TYPE_CHECKING:
    from ..schedule.tree import Run

__all__ = [
    "CallerSpan", "Callsite", "OriginKey", "RawOperatorMeta", "RawSpan", "RawStatementMeta",
    "SpanPos", "extract_origin", "lookup_origin", "pick_callsite", "resolve_source_origins",
]  # fmt: skip

OriginKey = tuple[str, int] | str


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


class RawStatementMeta(InputModel):
    origin: str | None = None
    operator: RawOperatorMeta | None = None

    def spans(self) -> tuple[CallerSpan, ...]:
        """Extracts ordered outermost-to-innermost `caller_spans` from statement metadata."""
        if self.operator is None:
            return ()
        return tuple(
            sp
            for entry in self.operator.caller_spans
            if (sp := CallerSpan.parse(entry)) is not None
        )


def extract_origin(
    meta: RawStatementMeta | None,
    fallback: str,
    origin_map: Mapping[OriginKey, str] | None = None,
) -> tuple[str, tuple[CallerSpan, ...]]:
    """Extracts `(origin, caller_spans)` from statement metadata, joining `origin_map` if set."""
    if meta is None:
        return (fallback, ())
    spans = meta.spans()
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


def resolve_source_origins(origins: Sequence[str], runs: Sequence[Run]) -> dict[str, str]:
    """Resolves readable `file:line` origins onto logical `Run.named` via source bindings."""
    by_name = {k: r.named for r in runs for k in (r.named, r.bind, *r.all_outputs())}
    leaf_n: dict[str, int] = {}
    write_n: dict[tuple[str, str], int] = {}
    for r in runs:
        if r.leaf:
            leaf_n[r.leaf] = leaf_n.get(r.leaf, 0) + 1
        if r.call in ("write_at", "write2_at"):
            wk = (r.call, r.op.split("<", 1)[0])
            write_n[wk] = write_n.get(wk, 0) + 1
    by_leaf = {r.leaf: r.named for r in runs if r.leaf and leaf_n[r.leaf] == 1}
    by_write = {
        (r.call, r.op.split("<", 1)[0]): r.named
        for r in runs
        if r.call in ("write_at", "write2_at") and write_n[(r.call, r.op.split("<", 1)[0])] == 1
    }

    def match_tok(tok: str) -> str | None:
        if tok in by_name:
            return by_name[tok]
        for suf in ("_next", "_init", "_last"):
            if tok.endswith(suf) and (b := tok.removesuffix(suf)) in by_name:
                return by_name[b]
        return None

    cache: dict[str, tuple[str, ...] | None] = {}
    resolved: dict[str, str] = {}
    for orig in origins:
        sp = CallerSpan.parse(orig.rsplit(">", 1)[-1])
        if sp is None or sp.line <= 0:
            continue
        if sp.file not in cache:
            p = Path(sp.file)
            cache[sp.file] = (
                tuple(p.read_text(encoding="utf-8").splitlines()) if p.is_file() else None
            )
        if (lines := cache[sp.file]) is None or sp.line > len(lines):
            continue
        stmt, hit = lines[sp.line - 1].strip(), None
        if stmt.startswith("let ") and "=" in stmt:
            lhs = stmt[4:].split("=", 1)[0].split(":", 1)[0]
            toks = lhs.translate(str.maketrans("(),", "   ")).split()
            hit = next((m for t in toks if t != "mut" and (m := match_tok(t)) is not None), None)
        if hit is None:
            for mk in ('::load::<"', '::apply::<"'):
                if mk in stmt and (hit := by_leaf.get(stmt.split(mk, 1)[1].split('"', 1)[0])):
                    break
        if hit is None:
            hit = next(
                (t for (c, ct), t in by_write.items() if f".{c}(" in stmt and ct in stmt), None
            )
        if hit is not None:
            resolved[orig] = hit
    return resolved
