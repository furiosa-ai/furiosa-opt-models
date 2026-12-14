"""Mapping algebra and scalar element types mirroring device tensor layouts."""

from __future__ import annotations

from collections.abc import Iterable
from collections.abc import Mapping as PyMapping
from enum import StrEnum
from typing import Annotated, Literal, Protocol, runtime_checkable

from lark import Lark, LarkError, Token, Tree
from pydantic import BeforeValidator, Field, RootModel

from .scalar import DpePrecision, Scalar
from .schema import STRICT as STRICT
from .schema import StrictModel

__all__ = [
    "STRICT",
    "Broadcast",
    "DpePrecision",
    "Mapping",
    "MappingDoc",
    "Modulo",
    "Padding",
    "PaddingKind",
    "Pair",
    "Resize",
    "Scalar",
    "Stride",
    "Symbol",
    "parse",
    "render",
    "size",
]


class PaddingKind(StrEnum):
    BOTTOM, ZERO, TOP = "Bottom", "Zero", "Top"


@runtime_checkable
class RawDict(Protocol):
    def __len__(self) -> int: ...
    def __contains__(self, key: object) -> bool: ...
    def items(self) -> Iterable[tuple[object, object]]: ...


class MappingNode(StrictModel):
    """Shared base providing active slice extent, referenced axes, and tag normalization."""

    def active_size(self) -> int:
        return max(size(self), 1) if isinstance(self, MappingLeaf) else 1

    def axes(self) -> frozenset[str]:
        return frozenset()

    @staticmethod
    def unwrap(value: object) -> object:
        """Normalizes externally-tagged `{Tag: body}` mappings into `{kind: Tag, **body}`."""
        if not isinstance(value, RawDict) or "kind" in value or len(value) != 1:
            return value
        tag, body = next(iter(value.items()))
        if not isinstance(tag, str) or not isinstance(body, RawDict):
            return value
        entries = tuple((str(k), v) for k, v in body.items())
        if tag != "Padding":
            return {"kind": tag, **dict(entries)}
        body_map = dict(entries)
        pad_kind = body_map.get("padding_kind") or body_map.get("kind") or PaddingKind.TOP
        return {
            "kind": "Padding",
            **{k: v for k, v in entries if k not in ("kind", "padding_kind")},
            "padding_kind": PaddingKind(pad_kind) if isinstance(pad_kind, str) else pad_kind,
        }


class Symbol(MappingNode):
    kind: Literal["Symbol"] = "Symbol"
    symbol: str
    size: int = 0

    def axes(self) -> frozenset[str]:
        return frozenset({self.symbol})


class UnaryMapping(MappingNode):
    inner: Mapping

    def axes(self) -> frozenset[str]:
        return self.inner.axes()


class Stride(UnaryMapping):
    kind: Literal["Stride"] = "Stride"
    stride: int


class Modulo(UnaryMapping):
    kind: Literal["Modulo"] = "Modulo"
    modulo: int


class Resize(UnaryMapping):
    kind: Literal["Resize"] = "Resize"
    resize: int


class Padding(UnaryMapping):
    kind: Literal["Padding"] = "Padding"
    padding: int
    padding_kind: PaddingKind = PaddingKind.TOP

    def active_size(self) -> int:
        return self.inner.active_size()


class Pair(MappingNode):
    kind: Literal["Pair"] = "Pair"
    left: Mapping
    right: Mapping

    def active_size(self) -> int:
        return self.left.active_size() * self.right.active_size()

    def axes(self) -> frozenset[str]:
        return self.left.axes() | self.right.axes()


class Broadcast(MappingNode):
    kind: Literal["Broadcast"] = "Broadcast"
    size: int


MappingLeaf = Symbol | Stride | Modulo | Resize | Padding | Pair | Broadcast
Mapping = Annotated[MappingLeaf, Field(discriminator="kind"), BeforeValidator(MappingNode.unwrap)]


class MappingDoc(RootModel[Mapping]):
    """Pydantic boundary decoding internally- or externally-tagged `Mapping` payloads."""


def parse(text: str, sizes: PyMapping[str, int] | None = None) -> Mapping:
    """Parses `m![...]` surface syntax into the `Mapping` AST."""
    try:
        tree = MAPPING_PARSER.parse(text)
    except LarkError as exc:
        raise ValueError(f"invalid mapping expression: {text!r}") from exc
    size_map = sizes or {}

    def walk(node: Tree[Token] | Token) -> Mapping:
        if isinstance(node, Token):
            raise ValueError("expected mapping expression")
        ch = node.children
        match node.data:
            case "unwrap":
                return walk(ch[1])
            case "pair":
                return Pair(left=walk(ch[0]), right=walk(ch[1]))
            case "stride":
                return Stride(inner=walk(ch[0]), stride=int(str(ch[1])))
            case "modulo":
                return Modulo(inner=walk(ch[0]), modulo=int(str(ch[1])))
            case "resize":
                return Resize(inner=walk(ch[0]), resize=int(str(ch[1])))
            case "pad_bottom" | "pad_zero" | "pad_top":
                kind = PaddingKind(node.data.removeprefix("pad_").capitalize())
                return Padding(inner=walk(ch[0]), padding=int(str(ch[1])), padding_kind=kind)
            case "broadcast":
                return Broadcast(size=int(str(ch[0])))
            case "symbol":
                sym = str(ch[0])
                return Symbol(symbol=sym, size=size_map.get(sym, 0))
            case _:
                raise ValueError(f"unexpected mapping rule: {node.data!r}")

    return walk(tree)


def render(mapping: Mapping) -> str:
    """Formats a `Mapping` AST back into canonical `m![...]` Rust syntax."""

    def fmt(node: Mapping, parens: bool = False) -> str:
        match node:
            case Symbol(symbol=sym):
                return sym
            case Broadcast(size=sz):
                return str(sz)
            case Pair(left=left, right=right):
                out = f"{fmt(left)}, {fmt(right, True)}"
                return f"({out})" if parens else out
            case Stride(inner=inner, stride=n):
                op = "/"
            case Modulo(inner=inner, modulo=n):
                op = "%"
            case Resize(inner=inner, resize=n):
                op = "="
            case Padding(inner=inner, padding=n, padding_kind=pk):
                op = PAD_SYMBOLS[pk]
        return f"{fmt(inner, True)} {op} {n}"

    return f"m![{fmt(mapping)}]"


def size(mapping: Mapping, sizes: PyMapping[str, int] | None = None) -> int:
    """Evaluates total mapped element extent."""
    match mapping:
        case Symbol(symbol=sym, size=sz):
            return sizes.get(sym, sz) if sizes else sz
        case Stride(inner=inner, stride=n):
            return size(inner, sizes) // n
        case Pair(left=left, right=right):
            return size(left, sizes) * size(right, sizes)
        case Modulo(modulo=n) | Resize(resize=n) | Padding(padding=n) | Broadcast(size=n):
            return n


class MappingParser(Protocol):
    def parse(self, text: str) -> Tree[Token]: ...


PAD_SYMBOLS = {PaddingKind.TOP: "#", PaddingKind.BOTTOM: "#{!}", PaddingKind.ZERO: "#{0}"}
MAPPING_GRAMMAR = r"""
?start: MACRO_OPEN pair "]" -> unwrap | pair
?pair: pair "," term -> pair | term
?term: term "/" POS_INT -> stride | term "%" POS_INT -> modulo | term "=" POS_INT -> resize
     | term "#{!}" POS_INT -> pad_bottom | term "#{0}" POS_INT -> pad_zero
     | term "#{*}" POS_INT -> pad_top | term "#" POS_INT -> pad_top | atom
?atom: "(" pair ")" | POS_INT -> broadcast | IDENT -> symbol
MACRO_OPEN.2: "m!["
POS_INT: /[1-9][0-9]*/
IDENT: /[A-Za-z_][A-Za-z0-9_]*/
%import common.WS
%ignore WS
"""
MAPPING_PARSER: MappingParser = Lark(MAPPING_GRAMMAR, parser="lalr")

for model in (UnaryMapping, Stride, Modulo, Resize, Padding, Pair, MappingDoc):
    model.model_rebuild()
