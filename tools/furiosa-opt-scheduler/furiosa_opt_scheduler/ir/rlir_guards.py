"""Complementary sibling if-only guard and runtime-prefix detectors for RLIR commands."""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

from .program import Engine, OpRole

_ANONYM_BCAST_RE = re.compile(r"anonymbroadcast(?:\(\d+\))?[_=:]?(\d+)(?:=(\d+))?")
_GUARD_TID_RE = re.compile(r"guard\s*=\s*T(\d+)")
_OUTPUTS_RE = re.compile(r"outputs:\s*\[([^\]]+)\]")
_INPUTS_RE = re.compile(r"inputs:\s*\[([^\]]*)\]")
_TID_RE = re.compile(r"T(\d+)")
_TERM_IF_RE = re.compile(
    r"(?:Declare\s*\{\s*ty:\s*Scalar\([^)]+\),\s*name:\s*\"(__scalar_tmp\d+)\","
    r"\s*init:\s*None\s*\},\s*)?"
    r"If\s*\{\s*cond:\s*Unary\s*\{\s*op:\s*Copy,\s*operand:\s*Var\(\"(__scalar_tmp\d+)\"\)\s*\},"
    r"\s*then_body:\s*\[Assign\s*\{\s*target:\s*Var\(\"(__scalar_tmp\d+)\"\),"
    r"\s*value:\s*Unary\s*\{\s*op:\s*Copy,\s*operand:\s*Const\((?:Int|UInt)\(B\d+,\s*([01])\)\)\s*\}\s*\}\],"
    r"\s*else_body:\s*\[Assign\s*\{\s*target:\s*Var\(\"\3\"\),"
    r"\s*value:\s*Unary\s*\{\s*op:\s*Copy,\s*operand:\s*Const\((?:Int|UInt)\(B\d+,\s*([01])\)\)\s*\}\s*\}\]\s*\}"
)
_BIN_OP_RE = re.compile(
    r"Binary\s*\{\s*op:\s*(\w+),\s*lhs:\s*([^,}]+(?:\([^)]*\))?),\s*rhs:\s*([^}]+)\}"
)
_DIRECT_CMP_RE = re.compile(r"^\s*([A-Za-z0-9_.]+)\s*(==|!=|<=|>=|<|>)\s*([A-Za-z0-9_.]+)\s*$")
_PREFIX_TOKENS = (
    "commit_prefix",
    "to_trf_prefix",
    "to_dm_prefix",
    "to_hbm_prefix",
    "contract_time_prefix",
    "prefix_spm",
    " below t",
    "validlen: some",
)
_OPPOSITE_CMP = frozenset(
    {
        ("Eq", "Ne"),
        ("Ne", "Eq"),
        ("Lt", "Ge"),
        ("Ge", "Lt"),
        ("Le", "Gt"),
        ("Gt", "Le"),
        ("==", "!="),
        ("!=", "=="),
        ("<", ">="),
        (">=", "<"),
        ("<=", ">"),
        (">", "<="),
    }
)


class RlirCmdLike(Protocol):
    @property
    def path(self) -> str: ...
    @property
    def kind(self) -> str: ...
    @property
    def name(self) -> str: ...
    @property
    def begin(self) -> int: ...
    @property
    def end(self) -> int: ...
    @property
    def outputs(self) -> tuple[int, ...]: ...
    @property
    def detail(self) -> str: ...


def bcast_factor(kind: str, detail: str) -> int:
    low = detail.lower()
    if "dma" not in kind.lower() or ("dram -> sram" not in low and "dram_to_sram" not in low):
        return 0
    m = _ANONYM_BCAST_RE.search(detail)
    return int(m.group(2) or m.group(1)) if m else 0


def is_prefix_command(kind: str, name: str, detail: str) -> bool:
    """Return True when an RLIR command executes a runtime-length prefix transfer or commit."""
    hay = f"{kind} {name} {detail}".lower()
    return any(tok in hay for tok in _PREFIX_TOKENS)


def wall_category(eng: Engine, detail: str, us: float) -> str:
    if eng == Engine.SYNC and us > 0.0:
        return "core_sync_barriers"
    if eng == Engine.SUB and "tuexec" in detail.lower():
        return "sub_tuexec_cmds"
    if eng == Engine.COLLECTIVE and us > 0.0:
        return "pcie_dma_transfers"
    return ""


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
    if "dma" in kl:
        return OpRole.GATHER
    return OpRole.SYNC if "sync" in kl else OpRole.OTHER


@dataclass(frozen=True, slots=True)
class _GuardSig:
    branch_path: str
    in_ids: tuple[str, ...] = ()
    prefix: str = ""
    cond_var: str = ""
    polarity: int = 0
    body: str = ""
    cmp_op: tuple[str, str, str] | None = None
    direct_expr: str = ""


def _parse_direct_guard(detail: str) -> str:
    txt = detail.strip()
    for pfx in ("guard=", "cond=", "cond:"):
        if txt.lower().startswith(pfx):
            txt = txt[len(pfx) :].strip()
            break
    return "" if re.fullmatch(r"T\d+", txt) else txt


def _zero_complementary(a: tuple[str, str, str], b: tuple[str, str, str]) -> bool:
    for (op1, l1, r1), (op2, l2, r2) in ((a, b), (b, a)):
        pos1 = (op1 in ("Lt", "<") and l1 == "0") or (op1 in ("Gt", ">", "Ne", "!=") and r1 == "0")
        var1 = r1 if op1 in ("Lt", "<") and l1 == "0" else l1
        zero2 = (op2 in ("Eq", "==", "Le", "<=") and r2 == "0" and l2 == var1) or (
            op2 in ("Eq", "==") and l2 == "0" and r2 == var1
        )
        if pos1 and zero2:
            return True
    return False


def _cmp_complementary(a: tuple[str, str, str], b: tuple[str, str, str]) -> bool:
    if (a[0], b[0]) in _OPPOSITE_CMP and (a[1], a[2]) == (b[1], b[2]):
        return True
    if a[0] in ("Eq", "Ne", "==", "!=") and (a[0], b[0]) in _OPPOSITE_CMP:
        if (a[1], a[2]) == (b[2], b[1]):
            return True
    return _zero_complementary(a, b)


def _norm_atom(tok: str) -> str:
    m = re.search(r"Const\((?:Int|UInt)\(B\d+,\s*(\d+)\)\)", tok)
    return m.group(1) if m else tok.strip()


def _guards_complementary(a: _GuardSig, b: _GuardSig) -> bool:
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
        if a.polarity == 1 and b.polarity == 1 and a.cmp_op and b.cmp_op:
            if _cmp_complementary(a.cmp_op, b.cmp_op):
                return True
    if a.direct_expr and b.direct_expr:
        ea, eb = a.direct_expr.strip(), b.direct_expr.strip()
        if ea == f"!{eb}" or eb == f"!{ea}":
            return True
        ma, mb = _DIRECT_CMP_RE.match(ea), _DIRECT_CMP_RE.match(eb)
        if ma and mb:
            return _cmp_complementary(
                (ma.group(2), ma.group(1), ma.group(3)),
                (mb.group(2), mb.group(1), mb.group(3)),
            )
    return False


def _extract_imp_sig(br_path: str, cmd: RlirCmdLike) -> _GuardSig:
    det = cmd.detail
    end = det.find(", metadata:")
    stmt = det[:end] if end != -1 else det
    in_m = _INPUTS_RE.search(stmt)
    in_ids = tuple(_TID_RE.findall(in_m.group(1))) if in_m else ()
    b_idx = stmt.find("body:")
    body = stmt[b_idx:] if b_idx != -1 else ""
    matches = list(_TERM_IF_RE.finditer(body))
    if not matches:
        return _GuardSig(br_path, in_ids=in_ids, body=body)
    m = matches[-1]
    pol = (
        1
        if (m.group(4), m.group(5)) == ("1", "0")
        else (-1 if (m.group(4), m.group(5)) == ("0", "1") else 0)
    )
    prefix = body[: m.start()]
    bops = list(_BIN_OP_RE.finditer(prefix))
    cmp_op: tuple[str, str, str] | None = None
    if len(bops) == 1:
        bm = bops[0]
        cmp_op = (bm.group(1), _norm_atom(bm.group(2)), _norm_atom(bm.group(3)))
    return _GuardSig(br_path, in_ids, prefix, m.group(2), pol, body, cmp_op)


def detect_exclusive_groups(commands: Sequence[RlirCmdLike]) -> tuple[tuple[str, ...], ...]:
    """Pair mutually exclusive sibling if-only guards from RLIR branch/CoreImpCmd metadata."""
    by_out: dict[int, RlirCmdLike] = {}
    loop_one: set[str] = set()
    timed_else: set[str] = set()
    for c in commands:
        for o in c.outputs:
            by_out[o] = c
        om = _OUTPUTS_RE.search(c.detail)
        if om:
            for tid in _TID_RE.findall(om.group(1)):
                by_out[int(tid)] = c
        if c.kind.lower() == "loop" and ("limit: 1," in c.detail or "limit: 1 }" in c.detail):
            loop_one.add(c.path)
        if c.end > c.begin and "/else/" in c.path:
            parts = c.path.split("/")
            for i, tok in enumerate(parts):
                if tok == "else":
                    timed_else.add("/".join(parts[:i]))

    by_scope: dict[str, list[_GuardSig]] = defaultdict(list)
    for c in commands:
        if c.kind.lower() != "branch" or c.path in timed_else:
            continue
        is_l1 = c.path.endswith("/2") and c.path[:-2] in loop_one
        scope_src = c.path[:-2] if is_l1 else c.path
        scope = scope_src.rsplit("/", 1)[0] if "/" in scope_src else ""
        gm = _GUARD_TID_RE.search(c.detail)
        if gm:
            prod = by_out.get(int(gm.group(1)))
            if prod is None:
                continue
            in_m = _INPUTS_RE.search(prod.detail)
            ins = [int(x) for x in _TID_RE.findall(in_m.group(1))] if in_m else []
            rhs = by_out.get(ins[1]) if (is_l1 and len(ins) >= 2) else prod
            if rhs is not None and rhs.kind.lower() == "coreimpcmd":
                by_scope[scope].append(_extract_imp_sig(c.path, rhs))
        else:
            expr = _parse_direct_guard(c.detail)
            if expr:
                by_scope[scope].append(_GuardSig(c.path, direct_expr=expr))

    groups: list[tuple[str, ...]] = []
    for sigs in by_scope.values():
        used: set[int] = set()
        for i, sa in enumerate(sigs):
            if i in used:
                continue
            for j in range(i + 1, len(sigs)):
                if j not in used and _guards_complementary(sa, sigs[j]):
                    used.add(i)
                    used.add(j)
                    groups.append((sa.branch_path, sigs[j].branch_path))
                    break
    return tuple(groups)
