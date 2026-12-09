"""Strict parsers and frozen ADTs for editable @generated Rust schedule configs."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

from ...ir.program import FrozenMapping, SsaError

MOD_RE = re.compile(r"pub\s+mod\s+([A-Za-z_][A-Za-z0-9_]*)\s*\{([^}]*)\}", re.DOTALL)
CONST_RE = re.compile(r"pub\s+const\s+([A-Z0-9_]+)\s*:\s*[^=]+=\s*([^;]+);")
REQ_KEYS = ("OP", "CANDIDATE", "TILE_ROWS", "BUFFERING", "SRAM_PAGES", "TRF_KIB", "VRF_KIB")
OP_ORDER_RE = re.compile(r"pub\s+const\s+OP_ORDER\s*:\s*&\[&str\]\s*=\s*&\[(.*?)\];", re.DOTALL)
EDGE_RE = re.compile(
    r"pub\s+const\s+EDGE_TRANSLAYOUTS\s*:\s*&\[\(&str,\s*&str\)\]\s*=\s*&\[(.*?)\];", re.DOTALL
)
CHAIN_BLK_RE = re.compile(
    r"pub\s+const\s+CHAIN_SCHEDULES\s*:\s*&\[ChainSchedule\]\s*=\s*&\[(.*?)\];", re.DOTALL
)
SPEC_BLK_RE = re.compile(
    r"pub\s+const\s+CONTRACTION_SPECS\s*:\s*&\[ContractionSpec\]\s*=\s*&\[(.*?)\];", re.DOTALL
)
QUOTED_RE = re.compile(r'"([^"]+)"')
PAIR_RE = re.compile(r'\(\s*"([^"]+)"\s*,\s*"([^"]+)"\s*\)')
CHAIN_ITEM_RE = re.compile(
    r'ChainSchedule\s*\{\s*mode:\s*"([^"]+)"\s*,\s*buf:\s*(\d+)\s*,\s*ops:\s*&\[([^\]]*)\]\s*\}',
    re.DOTALL,
)
SPEC_ITEM_RE = re.compile(
    r'ContractionSpec\s*\{\s*op:\s*"([^"]+)"\s*,\s*pm:\s*(\d+)\s*,\s*pk:\s*(\d+)\s*,'
    r'\s*pn:\s*(\d+)\s*,\s*slice_order:\s*"([^"]+)"\s*,\s*tr:\s*(\d+)\s*,'
    r"\s*k_tile:\s*(\d+)\s*,\s*n_tile:\s*(\d+)\s*,\s*buf:\s*(\d+)\s*,"
    r'\s*stat:\s*"([^"]+)"\s*,\s*loop_mode:\s*"([^"]+)"\s*,?\s*\}',
    re.DOTALL,
)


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


def parse_rust_config(text: str) -> Sequence[ParsedEdit]:
    if not text or not text.strip():
        raise SsaError("empty mapping config")
    blocks = list(MOD_RE.finditer(text))
    if not blocks:
        raise SsaError("mapping config contains no `pub mod` entries")

    def p_str(raw: str, k: str) -> str:
        s = raw.strip()
        if len(s) < 2 or not (s.startswith('"') and s.endswith('"')) or not s[1:-1]:
            raise SsaError(f"expected non-empty quoted string literal for {k}, got {raw!r}")
        return s[1:-1]

    def p_int(raw: str, k: str) -> int:
        s = raw.strip().replace("_", "")
        if not re.fullmatch(r"-?\d+", s):
            raise SsaError(f"expected integer literal for {k}, got {raw!r}")
        return int(s)

    def p_flt(raw: str, k: str) -> float:
        try:
            v = float(raw.strip().replace("_", ""))
        except ValueError as exc:
            raise SsaError(f"expected float literal for {k}, got {raw!r}") from exc
        if not (-1e300 < v < 1e300):
            raise SsaError(f"non-finite float literal for {k}")
        return v

    edits, seen = [], set()
    for blk in blocks:
        mod_nm, kv = blk.group(1), {}
        for m in CONST_RE.finditer(blk.group(2)):
            if m.group(1) in kv:
                raise SsaError(f"duplicate or conflicting constant {m.group(1)} in mod {mod_nm}")
            kv[m.group(1)] = m.group(2).strip()
        if miss := [k for k in REQ_KEYS if k not in kv]:
            raise SsaError(f"mod {mod_nm} missing required constants: {', '.join(miss)}")
        op_nm = p_str(kv["OP"], "OP")
        if op_nm in seen:
            raise SsaError(f"duplicate OP entry {op_nm!r} in mapping config")
        seen.add(op_nm)
        args = (op_nm, p_str(kv["CANDIDATE"], "CANDIDATE"), p_int(kv["TILE_ROWS"], "TILE_ROWS"))
        nums = (p_int(kv["BUFFERING"], "BUFFERING"), p_int(kv["SRAM_PAGES"], "SRAM_PAGES"))
        edits.append(
            ParsedEdit(
                *args, *nums, p_flt(kv["TRF_KIB"], "TRF_KIB"), p_flt(kv["VRF_KIB"], "VRF_KIB")
            )
        )
    return tuple(edits)


def parse_generated_rust(text: str) -> ParsedSchedule:
    edits = parse_rust_config(text)
    op_order: Sequence[str] | None = None
    if m_ord := OP_ORDER_RE.search(text):
        names = tuple(QUOTED_RE.findall(m_ord.group(1)))
        if len(names) != len(set(names)):
            raise SsaError("duplicate op entry in OP_ORDER")
        op_order = names

    edges: dict[str, str] = {}
    if m_edg := EDGE_RE.search(text):
        for ek, md in PAIR_RE.findall(m_edg.group(1)):
            if ek in edges:
                raise SsaError(f"duplicate edge key {ek!r} in EDGE_TRANSLAYOUTS")
            edges[ek] = md

    chains: list[ChainSchedule] = []
    if m_ch := CHAIN_BLK_RE.search(text):
        for mode, buf_s, ops_raw in CHAIN_ITEM_RE.findall(m_ch.group(1)):
            ops = tuple(QUOTED_RE.findall(ops_raw))
            if len(ops) < 2:
                raise SsaError(f"ChainSchedule {mode!r} requires at least 2 ops")
            chains.append(ChainSchedule(mode=mode, buf=int(buf_s), ops=ops))

    specs: list[ContractionSpec] = []
    if m_sp := SPEC_BLK_RE.search(text):
        for g in SPEC_ITEM_RE.findall(m_sp.group(1)):
            specs.append(
                ContractionSpec(
                    op=g[0],
                    pm=int(g[1]),
                    pk=int(g[2]),
                    pn=int(g[3]),
                    slice_order=g[4],
                    tr=int(g[5]),
                    k_tile=int(g[6]),
                    n_tile=int(g[7]),
                    buf=int(g[8]),
                    stat=g[9],
                    loop_mode=g[10],
                )
            )

    return ParsedSchedule(
        edits=edits,
        contractions=tuple(specs),
        chains=tuple(chains),
        op_order=op_order,
        edge_bridges=FrozenMapping(edges),
    )
