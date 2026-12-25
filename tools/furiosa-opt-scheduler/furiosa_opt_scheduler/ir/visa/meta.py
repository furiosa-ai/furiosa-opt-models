"""Pure wire metadata models and explicit origin resolution for `--dump-visa` JSON."""

from __future__ import annotations

from dataclasses import dataclass

from .. import extract_op_tag
from ..schema import InputModel

__all__ = [
    "CallerSpan",  "RawOperatorMeta", "RawSpan", "RawStatementMeta", "SpanPos",
    "extract_origin",
]  # fmt: skip


@dataclass(frozen=True, slots=True)
class CallerSpan:
    """One source call-site record (`file`, 1-based `line`, UTF-16 `character`)."""

    file: str
    line: int
    character: int = 0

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
        return extract_op_tag(reversed(scopes))


def extract_origin(
    meta: RawStatementMeta | None,
    fallback: str,
) -> tuple[str, tuple[CallerSpan, ...]]:
    """Extracts `(origin, caller_spans)` prioritizing `scopes` `"op:{id}"` then `meta.origin`."""
    if meta is None:
        return (fallback, ())
    spans = meta.spans()
    if (scoped := meta.scope_origin()) is not None:
        return (scoped, spans)
    if meta.origin:
        return (meta.origin, spans)
    src = meta.operator.source if meta.operator is not None else None
    if (sp := CallerSpan.parse(src)) is not None:
        return (f"{sp.file}:{sp.line}" if sp.line > 0 else sp.file, spans)
    return (fallback, spans)
