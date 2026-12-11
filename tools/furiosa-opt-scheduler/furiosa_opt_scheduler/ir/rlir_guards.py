"""Complementary sibling if-only guard and runtime-prefix detectors for RLIR commands."""

from __future__ import annotations

import math
import re
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, NamedTuple

from .program import Engine, OpRole
from .schemas import is_runtime_loop_guard

if TYPE_CHECKING:
    from .rlir import RlirCommand

ANONYM_BCAST_RE = re.compile(r"anonymbroadcast(?:\(\d+\))?[_=:]?(\d+)(?:=(\d+))?")
GUARD_TID_RE = re.compile(r"guard\s*=\s*T(\d+)")
OUTPUTS_RE = re.compile(r"outputs:\s*\[([^\]]+)\]")
INPUTS_RE = re.compile(r"inputs:\s*\[([^\]]*)\]")
TID_RE = re.compile(r"T(\d+)")
TERM_IF_RE = re.compile(
    r"(?:Declare\s*\{\s*ty:\s*Scalar\([^)]+\),\s*name:\s*\"(__scalar_tmp\d+)\",\s*init:\s*None\s*\},\s*)?"
    r"If\s*\{\s*cond:\s*Unary\s*\{\s*op:\s*Copy,\s*operand:\s*Var\(\"(__scalar_tmp\d+)\"\)\s*\},"
    r"\s*then_body:\s*\[Assign\s*\{\s*target:\s*Var\(\"(__scalar_tmp\d+)\"\),\s*value:\s*Unary\s*\{\s*op:\s*Copy,\s*operand:\s*Const\((?:Int|UInt)\(B\d+,\s*([01])\)\)\s*\}\s*\}\],"
    r"\s*else_body:\s*\[Assign\s*\{\s*target:\s*Var\(\"\3\"\),\s*value:\s*Unary\s*\{\s*op:\s*Copy,\s*operand:\s*Const\((?:Int|UInt)\(B\d+,\s*([01])\)\)\s*\}\s*\}\]\s*\}"
)
BIN_OP_RE = re.compile(
    r"Binary\s*\{\s*op:\s*(\w+),\s*lhs:\s*([^,}]+(?:\([^)]*\))?),\s*rhs:\s*([^}]+)\}"
)
DIRECT_CMP_RE = re.compile(r"^\s*([A-Za-z0-9_.]+)\s*(==|!=|<=|>=|<|>)\s*([A-Za-z0-9_.]+)\s*$")
CONST_INT_RE = re.compile(r"Const\((?:Int|UInt)\(B\d+,\s*(\d+)\)\)")
PREFIX_TOKS = (
    "commit_prefix",
    "to_trf_prefix",
    "to_dm_prefix",
    "to_hbm_prefix",
    "contract_time_prefix",
    "prefix_spm",
    " below t",
    "validlen: some",
)
OPPOSITE_CMP = frozenset(
    p
    for a, b in (("Eq", "Ne"), ("Lt", "Ge"), ("Le", "Gt"), ("==", "!="), ("<", ">="), ("<=", ">"))
    for p in ((a, b), (b, a))
)


class ComparisonExpr(NamedTuple):
    op: str
    lhs: str
    rhs: str


@dataclass(frozen=True, slots=True)
class GuardSignature:
    branch_path: str
    in_ids: tuple[str, ...] = ()
    prefix: str = ""
    cond_var: str = ""
    polarity: int = 0
    body: str = ""
    cmp_op: ComparisonExpr | None = None
    direct_expr: str = ""


def bcast_factor(kind: str, detail: str) -> int:
    low = detail.lower()
    if "dma" not in kind.lower() or ("dram -> sram" not in low and "dram_to_sram" not in low):
        return 0
    m = ANONYM_BCAST_RE.search(detail)
    return int(m.group(2) or m.group(1)) if m else 0


def is_prefix_command(kind: str, name: str, detail: str) -> bool:
    hay = f"{kind} {name} {detail}".lower()
    return any(tok in hay for tok in PREFIX_TOKS)


def wall_category(eng: Engine, detail: str, us: float) -> str:
    if eng == Engine.SYNC and us > 0.0:
        return "core_sync_barriers"
    if eng == Engine.SUB and "tuexec" in detail.lower():
        return "sub_tuexec_cmds"
    return "pcie_dma_transfers" if eng == Engine.COLLECTIVE and us > 0.0 else ""


def command_role(kind: str, name: str, detail: str) -> OpRole:
    kl = kind.lower()
    if "PcieDma" in detail or "pcie" in kl:
        return OpRole.PCIE
    if "operation_unit: Some" in detail or "MatMul" in detail or "Contraction" in detail:
        return OpRole.PROJ
    if "pass_op: Some" in detail:
        return OpRole.VE
    if "multicast" in name.lower() or "multicast" in detail.lower():
        return OpRole.MULTICAST
    return OpRole.GATHER if "dma" in kl else (OpRole.SYNC if "sync" in kl else OpRole.OTHER)


def comparisons_complementary(a: ComparisonExpr, b: ComparisonExpr) -> bool:
    if (a.op, b.op) in OPPOSITE_CMP and (
        (a.lhs, a.rhs) == (b.lhs, b.rhs)
        or (a.op in ("Eq", "Ne", "==", "!=") and (a.lhs, a.rhs) == (b.rhs, b.lhs))
    ):
        return True
    for x, y in ((a, b), (b, a)):
        lt0 = x.op in ("Lt", "<") and x.lhs == "0"
        pos = lt0 or (x.op in ("Gt", ">", "Ne", "!=") and x.rhs == "0")
        var = x.rhs if lt0 else x.lhs
        if pos and (
            (y.op in ("Eq", "==", "Le", "<=") and y.rhs == "0" and y.lhs == var)
            or (y.op in ("Eq", "==") and y.lhs == "0" and y.rhs == var)
        ):
            return True
    return False


def guards_complementary(a: GuardSignature, b: GuardSignature) -> bool:
    if a.in_ids and a.in_ids == b.in_ids:
        if (
            a.polarity
            and a.polarity == -b.polarity
            and a.prefix == b.prefix
            and a.cond_var == b.cond_var
        ):
            return True
        for x, y in ((a, b), (b, a)):
            if x.polarity == 1 and x.prefix and y.body.startswith(x.prefix):
                rest = y.body[len(x.prefix) : len(x.prefix) + 320]
                if f'operand: Var("{x.cond_var}")' in rest and "Const(Bool(false))" in rest:
                    return True
        if (
            a.polarity == 1
            and b.polarity == 1
            and a.cmp_op
            and b.cmp_op
            and comparisons_complementary(a.cmp_op, b.cmp_op)
        ):
            return True
    if a.direct_expr and b.direct_expr:
        ea, eb = a.direct_expr.strip(), b.direct_expr.strip()
        if ea == f"!{eb}" or eb == f"!{ea}":
            return True
        ma, mb = DIRECT_CMP_RE.match(ea), DIRECT_CMP_RE.match(eb)
        if ma and mb:
            return comparisons_complementary(
                ComparisonExpr(ma.group(2), ma.group(1), ma.group(3)),
                ComparisonExpr(mb.group(2), mb.group(1), mb.group(3)),
            )
    return False


def extract_imp_sig(br_path: str, cmd: RlirCommand) -> GuardSignature:
    det = cmd.detail
    stmt = det[:end] if (end := det.find(", metadata:")) != -1 else det
    in_m = INPUTS_RE.search(stmt)
    in_ids = tuple(TID_RE.findall(in_m.group(1))) if in_m else ()
    body = stmt[bi:] if (bi := stmt.find("body:")) != -1 else ""
    if not (matches := list(TERM_IF_RE.finditer(body))):
        return GuardSignature(br_path, in_ids=in_ids, body=body)
    m = matches[-1]
    pair = (m.group(4), m.group(5))
    pol = 1 if pair == ("1", "0") else (-1 if pair == ("0", "1") else 0)
    prefix = body[: m.start()]
    bops = list(BIN_OP_RE.finditer(prefix))

    def norm(s: str) -> str:
        return mm.group(1) if (mm := CONST_INT_RE.search(s)) else s.strip()

    cmp_op = (
        ComparisonExpr(bops[0].group(1), norm(bops[0].group(2)), norm(bops[0].group(3)))
        if len(bops) == 1
        else None
    )
    return GuardSignature(br_path, in_ids, prefix, m.group(2), pol, body, cmp_op)


def detect_exclusive_groups(commands: Sequence[RlirCommand]) -> tuple[tuple[str, ...], ...]:
    by_out: dict[int, RlirCommand] = {}
    loop_one, timed_else = set(), set()
    for c in commands:
        for o in c.outputs:
            by_out[o] = c
        if om := OUTPUTS_RE.search(c.detail):
            for tid in TID_RE.findall(om.group(1)):
                by_out[int(tid)] = c
        if c.kind.lower() == "loop" and ("limit: 1," in c.detail or "limit: 1 }" in c.detail):
            loop_one.add(c.path)
        if c.end > c.begin and "/else/" in c.path:
            ps = c.path.split("/")
            timed_else.update("/".join(ps[:i]) for i, t in enumerate(ps) if t == "else")
    by_scope: dict[str, list[GuardSignature]] = defaultdict(list)
    for c in commands:
        if c.kind.lower() != "branch" or c.path in timed_else:
            continue
        is_l1 = c.path.endswith("/2") and c.path[:-2] in loop_one
        src = c.path[:-2] if is_l1 else c.path
        scope = src.rsplit("/", 1)[0] if "/" in src else ""
        if gm := GUARD_TID_RE.search(c.detail):
            if (prod := by_out.get(int(gm.group(1)))) is None:
                continue
            in_m = INPUTS_RE.search(prod.detail)
            ins = [int(x) for x in TID_RE.findall(in_m.group(1))] if in_m else []
            rhs = by_out.get(ins[1]) if (is_l1 and len(ins) >= 2) else prod
            if rhs is not None and rhs.kind.lower() == "coreimpcmd":
                by_scope[scope].append(extract_imp_sig(c.path, rhs))
        else:
            txt = c.detail.strip()
            for pfx in ("guard=", "cond=", "cond:"):
                if txt.lower().startswith(pfx):
                    txt = txt[len(pfx) :].strip()
                    break
            if txt and not re.fullmatch(r"T\d+", txt):
                by_scope[scope].append(GuardSignature(c.path, direct_expr=txt))
    groups: list[tuple[str, ...]] = []
    for sigs in by_scope.values():
        used: set[int] = set()
        for i, sa in enumerate(sigs):
            if i not in used:
                for j in range(i + 1, len(sigs)):
                    if j not in used and guards_complementary(sa, sigs[j]):
                        used.update((i, j))
                        groups.append((sa.branch_path, sigs[j].branch_path))
                        break
    return tuple(groups)


VISA_SRC_RE = re.compile(r"-->\s+([^\s\"'\\]+\.rs(?::\d+(?::\d+)?)?)")
LOOP_TRIP_RE = re.compile(r"(?:trips?|bound|limit|count)[=:\s]+(\d+)", re.IGNORECASE)


def extract_sources(detail: str) -> tuple[str, ...]:
    return tuple(dict.fromkeys(VISA_SRC_RE.findall(detail))) if detail else ()


def static_trip(detail: str) -> float:
    m = LOOP_TRIP_RE.search(detail)
    return float(int(m.group(1))) if m and int(m.group(1)) > 0 else 1.0


def loop_trip_map(
    commands: Sequence[RlirCommand],
    *,
    has_overrides: bool,
    overrides: Mapping[str, float] | None = None,
) -> dict[str, float]:
    ov, by_path, loops = overrides or {}, {c.path: c for c in commands}, {}
    for c in commands:
        if c.kind.lower() != "loop":
            continue
        if c.path in ov:
            tr = ov[c.path]
        elif is_runtime_loop_guard(by_path, c.path, c.detail) or "dynamic_limit: Some" in c.detail:
            tr = 1.0
        elif c.static_trips is not None:
            tr = c.static_trips
        elif "dynamic_limit: None" in c.detail or not has_overrides:
            tr = static_trip(c.detail)
        else:
            tr = 1.0
        if tr != 1.0:
            loops[f"{c.path}/"] = tr
    if not loops:
        return {c.path: 1.0 for c in commands}
    return {
        c.path: math.prod((t for pfx, t in loops.items() if c.path.startswith(pfx)), start=1.0)
        for c in commands
    }


def paired_sfr_paths(commands: Sequence[RlirCommand]) -> frozenset[str]:
    ren = {
        (c.path.rsplit("/", 1)[0], c.context, c.begin, c.end)
        for c in commands
        if c.kind == "RenegadeCommand"
    }
    return frozenset(
        c.path
        for c in commands
        if c.kind == "LoadSfr" and (c.path.rsplit("/", 1)[0], c.context, c.begin, c.end) in ren
    )


def command_hay(name: str, source: tuple[str, ...], detail: str) -> str:
    return f"{name} {' '.join(source) if source else detail[:160]}".lower()


def is_else_path(path: str) -> bool:
    return "/else/" in path or path.endswith("/else")
