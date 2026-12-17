"""Surface parser and canonical renderer for `m![...]` mapping syntax."""

from __future__ import annotations

from collections.abc import Mapping as PyMapping
from typing import Protocol

from lark import Lark, LarkError, Token, Tree

from ...result import Err, Ok, Result
from .nodes import (
    At,
    Broadcast,
    Mapping,
    Modulo,
    Padding,
    PaddingKind,
    Pair,
    Resize,
    Shift,
    Stride,
    Symbol,
)

__all__ = ["parse", "render"]


class MappingParser(Protocol):
    def parse(self, text: str) -> Tree[Token]: ...


PAD_SYMBOLS = {PaddingKind.TOP: "#", PaddingKind.BOTTOM: "#{!}", PaddingKind.ZERO: "#{0}"}
MAPPING_GRAMMAR = r"""
?start: MACRO_OPEN pair "]" -> unwrap | pair
?pair: term "," pair -> pair | term
?term: term "/" POS_INT -> stride | term "%" POS_INT -> modulo | term "=" POS_INT -> resize
     | term "#{!}" POS_INT -> pad_bottom | term "#{0}" POS_INT -> pad_zero
     | term "#{*}" POS_INT -> pad_top | term "#" POS_INT -> pad_top
     | term "+" "Shift" "(" signed_int ")" -> shift_pos
     | term "-" "Shift" "(" signed_int ")" -> shift_neg | atom
?atom: "(" pair ")" | "At" "(" signed_int ")" -> at | POS_INT -> broadcast | IDENT -> symbol
?signed_int: POS_INT | NONPOS_INT
MACRO_OPEN.2: "m!["
POS_INT: /[1-9][0-9]*/
NONPOS_INT: /0|-[1-9][0-9]*/
IDENT: /[A-Za-z_][A-Za-z0-9_]*/
%import common.WS
%ignore WS
"""
MAPPING_PARSER: MappingParser = Lark(MAPPING_GRAMMAR, parser="lalr")


def parse(text: str, sizes: PyMapping[str, int] | None = None) -> Result[Mapping, str]:
    """Parses `m![...]` surface syntax into the `Mapping` AST."""
    try:
        tree = MAPPING_PARSER.parse(text)
    except LarkError as exc:
        return Err(f"invalid mapping expression: {text!r}: {exc}")
    size_map = sizes or {}

    def walk(node: Tree[Token] | Token) -> Result[Mapping, str]:
        if isinstance(node, Token):
            return Err("expected mapping expression")
        ch = node.children
        match node.data:
            case "unwrap":
                return walk(ch[1])
            case "pair":
                if isinstance(lr := walk(ch[0]), Err):
                    return lr
                if isinstance(rr := walk(ch[1]), Err):
                    return rr
                return Ok(Pair(left=lr.value, right=rr.value))
            case "stride":
                return walk(ch[0]).map(lambda inner: Stride(inner=inner, stride=int(str(ch[1]))))
            case "modulo":
                return walk(ch[0]).map(lambda inner: Modulo(inner=inner, modulo=int(str(ch[1]))))
            case "resize":
                return walk(ch[0]).map(lambda inner: Resize(inner=inner, resize=int(str(ch[1]))))
            case "pad_bottom" | "pad_zero" | "pad_top":
                pk = PaddingKind(node.data[4:].capitalize())
                return walk(ch[0]).map(
                    lambda inner: Padding(inner=inner, padding=int(str(ch[1])), padding_kind=pk)
                )
            case "shift_pos" | "shift_neg":
                off = int(str(ch[1]))
                adj = -off if node.data == "shift_neg" else off
                return walk(ch[0]).map(lambda axis: Shift(axis=axis, offset=adj))
            case "at":
                return Ok(At(index=int(str(ch[0]))))
            case "broadcast":
                return Ok(Broadcast(size=int(str(ch[0]))))
            case "symbol":
                sym = str(ch[0])
                return Ok(Symbol(symbol=sym, size=size_map.get(sym, 0)))
            case _:
                return Err(f"unexpected mapping rule: {node.data!r}")

    return walk(tree)


def render(mapping: Mapping) -> str:
    """Formats a `Mapping` AST back into canonical `m![...]` Rust syntax."""

    def fmt(node: Mapping, parens: bool = False) -> str:
        match node:
            case Symbol(symbol=sym):
                return sym
            case Broadcast(size=sz):
                return str(sz)
            case At(index=idx):
                return f"At({idx})"
            case Shift(axis=ax, offset=off):
                return f"{fmt(ax, True)} {'-' if off < 0 else '+'} Shift({abs(off)})"
            case Pair(left=left, right=right):
                out = f"{fmt(left, isinstance(left, Pair))}, {fmt(right)}"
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
