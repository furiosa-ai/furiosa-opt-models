"""Strict parsers and frozen ADTs for editable @generated Rust schedule configs."""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from ...ir.program import FrozenMapping, SsaError
from .contraction import parse_contraction_generated_rs as parse_contraction_generated_rs

CMT_RE, QUOTED_RE = re.compile(r"//[^\n]*"), re.compile(r'"([^"]+)"')
MOD_RE = re.compile(r"pub\s+mod\s+([A-Za-z_][A-Za-z0-9_]*)\s*\{([^}]*)\}", re.DOTALL)
CONST_RE = re.compile(r"pub\s+const\s+([A-Z0-9_]+)\s*:\s*[^=]+=\s*([^;]+);")
REQ_KEYS = ("OP", "CANDIDATE", "TILE_ROWS", "BUFFERING", "SRAM_PAGES", "TRF_KIB", "VRF_KIB")


@dataclass(frozen=True, slots=True)
class ParsedEdit:
    op_name: str
    candidate: str
    tile_rows: int
    buffering: int
    sram_pages: int
    trf_kib: float
    vrf_kib: float


@dataclass(frozen=True, slots=True)
class ContractionSpec:
    op: str
    pm: int
    pk: int
    pn: int
    slice_order: str
    tr: int
    k_tile: int
    n_tile: int
    buf: int
    stat: str
    loop_mode: str


@dataclass(frozen=True, slots=True)
class ChainSchedule:
    mode: str
    buf: int
    ops: Sequence[str]


@dataclass(frozen=True, slots=True)
class ParsedSchedule:
    edits: Sequence[ParsedEdit]
    contractions: Sequence[ContractionSpec]
    chains: Sequence[ChainSchedule]
    op_order: Sequence[str] | None
    edge_bridges: FrozenMapping[str, str]


def extract_delimited(text: str, start: int, op: str, cl: str) -> int:
    depth, in_str = 0, False
    for i in range(start, len(text)):
        ch = text[i]
        if ch == '"' and (i == 0 or text[i - 1] != "\\"):
            in_str = not in_str
        elif not in_str and ch in (op, cl):
            depth += 1 if ch == op else -1
            if depth == 0:
                return i
    raise SsaError(f"unbalanced {op}{cl} in generated Rust")


def extract_const_slice(text: str, name: str) -> str | None:
    m = re.search(rf"pub(?:\([^)]*\))?\s+const\s+{name}\s*:[^=]+=\s*&\[", text, re.DOTALL)
    return None if m is None else text[m.end() : extract_delimited(text, m.end() - 1, "[", "]")]


def extract_structs(body: str, name: str) -> list[str]:
    pat, pos, out = re.compile(rf"\b{name}\s*\{{"), 0, []
    while (m := pat.search(body, pos)) is not None:
        pos = extract_delimited(body, m.end() - 1, "{", "}") + 1
        out.append(body[m.end() : pos - 1])
    return out


def parse_struct_fields(body: str) -> dict[str, str]:
    out, depth, in_str, start = {}, 0, False, 0
    for i, ch in enumerate(body + ","):
        if ch == '"' and (i == 0 or body[i - 1] != "\\"):
            in_str = not in_str
        elif not in_str and ch in "{[(}])":
            depth += 1 if ch in "{[(" else -1
        elif not in_str and ch == "," and depth == 0:
            if chunk := body[start:i].strip():
                k, sep, v = chunk.partition(":")
                if not sep:
                    raise SsaError(f"malformed struct field: {chunk!r}")
                out[k.strip()] = v.strip()
            start = i + 1
    return out


def slice_fields(text: str, const_name: str, struct_name: str) -> list[dict[str, str]]:
    blk = extract_const_slice(text, const_name) or ""
    return [parse_struct_fields(b) for b in extract_structs(blk, struct_name)]


def p_str(f: Mapping[str, str], k: str) -> str:
    if len(s := f.get(k, "").strip()) >= 2 and s[0] == '"' == s[-1] and s[1:-1]:
        return s[1:-1]
    raise SsaError(f"expected non-empty string literal for {k}, got {f.get(k)!r}")


def p_int(f: Mapping[str, str], k: str) -> int:
    s = f.get(k, "").strip()
    if re.fullmatch(r"-?\d+", c := s.replace("_", "")):
        return int(c)
    raise SsaError(f"expected integer literal for {k}, got {f.get(k)!r}")


def parse_rust_config(text: str) -> Sequence[ParsedEdit]:
    if not (blocks := list(MOD_RE.finditer(text))):
        raise SsaError("empty mapping config" if not text.strip() else "no `pub mod` entries")
    edits: list[ParsedEdit] = []
    for blk in blocks:
        mod_nm, ms = blk.group(1), list(CONST_RE.finditer(blk.group(2)))
        if len(kv := {m.group(1): m.group(2).strip() for m in ms}) != len(ms):
            raise SsaError(f"duplicate or conflicting constant in mod {mod_nm}")
        if miss := [k for k in REQ_KEYS if k not in kv]:
            raise SsaError(f"mod {mod_nm} missing required constants: {', '.join(miss)}")
        try:
            trf = float(kv["TRF_KIB"].replace("_", ""))
            vrf = float(kv["VRF_KIB"].replace("_", ""))
        except ValueError as exc:
            raise SsaError(f"expected float literal in mod {mod_nm}") from exc
        if not math.isfinite(trf + vrf):
            raise SsaError(f"non-finite float literal in mod {mod_nm}")
        i3 = (p_int(kv, "TILE_ROWS"), p_int(kv, "BUFFERING"), p_int(kv, "SRAM_PAGES"))
        edits.append(ParsedEdit(p_str(kv, "OP"), p_str(kv, "CANDIDATE"), *i3, trf, vrf))
    if len({e.op_name for e in edits}) != len(edits):
        raise SsaError("duplicate OP entry in mapping config")
    return tuple(edits)


def parse_generated_rust(text: str) -> ParsedSchedule:
    edits, clean = parse_rust_config(text), CMT_RE.sub("", text)
    ob = extract_const_slice(clean, "OP_ORDER")
    op_order: Sequence[str] | None = tuple(QUOTED_RE.findall(ob)) if ob is not None else None
    if op_order is not None and len(op_order) != len(set(op_order)):
        raise SsaError("duplicate op entry in OP_ORDER")
    eb = extract_const_slice(clean, "EDGE_TRANSLAYOUTS") or ""
    pairs = re.findall(r'\(\s*"([^"]+)"\s*,\s*"([^"]+)"\s*\)', eb)
    if len(edges := dict(pairs)) != len(pairs):
        raise SsaError("duplicate edge key in EDGE_TRANSLAYOUTS")
    chains: list[ChainSchedule] = []
    for f in slice_fields(clean, "CHAIN_SCHEDULES", "ChainSchedule"):
        if len(ops := tuple(QUOTED_RE.findall(f.get("ops", "")))) < 2:
            raise SsaError(f"ChainSchedule {f.get('mode')!r} requires at least 2 ops")
        chains.append(ChainSchedule(p_str(f, "mode"), p_int(f, "buf"), ops))
    specs: list[ContractionSpec] = []
    for f in slice_fields(clean, "CONTRACTION_SPECS", "ContractionSpec"):
        v = [p_int(f, k) for k in ("pm", "pk", "pn", "tr", "k_tile", "n_tile", "buf")]
        t = (v[3], v[4], v[5], v[6], p_str(f, "stat"), p_str(f, "loop_mode"))
        specs.append(ContractionSpec(p_str(f, "op"), v[0], v[1], v[2], p_str(f, "slice_order"), *t))
    return ParsedSchedule(edits, tuple(specs), tuple(chains), op_order, FrozenMapping(edges))
