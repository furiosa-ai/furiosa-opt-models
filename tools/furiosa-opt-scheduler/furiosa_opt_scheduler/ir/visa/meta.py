"""Pure wire metadata models and explicit origin resolution for `--dump-visa` JSON."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from ..schema import InputModel

__all__ = [
    "CallerSpan", "OriginKey", "RawOperatorMeta", "RawSpan", "RawStatementMeta", "SpanPos",
    "extract_origin", "lookup_axis_size", "lookup_origin",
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
        return self.line == line and (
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
        """Returns innermost `"op:{id}"` scope tag from `Device::scope` metadata, if any."""
        scopes = self.operator.scopes if self.operator is not None else ()
        return next((s for s in reversed(scopes) if s.startswith("op:") and s[3:].isdigit()), None)


def extract_origin(
    meta: RawStatementMeta | None,
    fallback: str,
    origin_map: Mapping[OriginKey, str] | None = None,
) -> tuple[str, tuple[CallerSpan, ...]]:
    """Extracts `(origin, caller_spans)` prioritizing `scopes` `"op:{id}"` then `meta.origin`."""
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
    src = meta.operator.source if meta.operator is not None else None
    if (src_sp := CallerSpan.parse(src)) is not None:
        label = f"{src_sp.file}:{src_sp.line}" if src_sp.line > 0 else src_sp.file
        mapped = lookup_origin(label, (src_sp,), origin_map) if origin_map else None
        return (mapped or label, spans)
    return (fallback, spans)


def lookup_axis_size(ax_map: Mapping[str, int] | None, tile_axis: str | None) -> int | None:
    """Resolves dumped extent of `tile_axis` (exact, case-insensitive, or numeric-suffix stem)."""
    if not tile_axis or not ax_map:
        return None
    if (exact := ax_map.get(tile_axis)) is not None and exact > 0:
        return exact
    low = tile_axis.lower()
    if (
        ci := next((sz for k, sz in ax_map.items() if k.lower() == low and sz > 0), None)
    ) is not None:
        return ci
    stem = low.rstrip("0123456789")
    if stem and stem != low:
        return next(
            (
                sz
                for k, sz in ax_map.items()
                if sz > 0 and k.lower().startswith(stem) and k[len(stem) :].isdigit()
            ),
            None,
        )
    return None


def lookup_origin(
    origin: str,
    spans: tuple[CallerSpan, ...],
    origin_map: Mapping[OriginKey, str],
) -> str | None:
    """Resolves a canonical origin via explicit string key or `(file, line)` span."""
    if origin in origin_map:
        return origin_map[origin]
    for sp in reversed(spans):
        for key in (
            (sp.file, sp.line),
            (Path(sp.file).name, sp.line),
            f"{sp.file}:{sp.line}",
            f"{Path(sp.file).name}:{sp.line}",
        ):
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
