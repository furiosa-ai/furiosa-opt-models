"""Lexical SSA-scope, control-flow, and op-path soundness verifier for ScheduleIr."""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from typing import Final

from ...ir import program as ir
from . import schedule_ir as si

IDENT_RE: Final[re.Pattern[str]] = re.compile(r"\b[A-Za-z_][A-Za-z0-9_]*\b")
RAW_VISA_PATH_RE: Final[re.Pattern[str]] = re.compile(
    r"(?:^|\.)(?:lowlevelreshape|lowlevelslice|dma|dmagather|dmascatter|"
    r"tu|stovrf|stotrf|memset|bufferselect|bufferwrite|spmwrite)_\d+$|\.attend$"
)
RUST_SKIP: Final[frozenset[str]] = frozenset(
    "device model state true false self Self crate super core std mut ref in as "
    "let if else for match Some None Ok Err PhantomData HbmTensor DmTensor new "
    "m bf16 f32 f16 i32 u32 usize isize bool".split()
)


def strip_mut(bind: str) -> tuple[str, bool]:
    if bind.startswith("mut "):
        return bind[4:], True
    return bind, False


def extract_root_idents(expr: str) -> list[str]:
    """Extract root variable identifiers referenced by a Rust expression."""
    out: list[str] = []
    n = len(expr)
    for m in IDENT_RE.finditer(expr):
        tok, start, end = m.group(0), m.start(), m.end()
        if tok in RUST_SKIP:
            continue
        if start > 0 and expr[start - 1] == ".":
            continue
        if start >= 2 and expr[start - 2 : start] == "::":
            continue
        if end + 1 < n and expr[end : end + 2] == "::":
            continue
        if end < n and expr[end] == "!":
            continue
        if tok[0].isupper():
            continue
        out.append(tok)
    return out


def path_idents(path: str) -> list[str]:
    """Extract root identifiers referenced inside bracketed path index expressions."""
    out: list[str] = []
    depth, start = 0, -1
    for i, ch in enumerate(path):
        if ch == "[":
            start = i + 1 if depth == 0 else start
            depth += 1
        elif ch == "]" and depth > 0:
            depth -= 1
            if depth == 0 and start >= 0:
                out.extend(extract_root_idents(path[start:i]))
                start = -1
    return out


def collect_idents(stmts: Sequence[si.ScheduleStmt]) -> set[str]:
    """Collect root identifiers referenced across a statement sequence."""
    used: set[str] = set()
    for st in stmts:
        if isinstance(st, si.RunStmt):
            used.update(path_idents(st.path))
            used.update(i for ex in (st.state_expr, *st.args) for i in extract_root_idents(ex))
        elif isinstance(st, si.ConvertStmt):
            used.update(extract_root_idents(st.arg))
        elif isinstance(st, si.BeginStmt):
            used.update(path_idents(st.path))
            used.update(i for ex in st.args for i in extract_root_idents(ex))
        elif isinstance(st, si.ForStmt):
            used.update(extract_root_idents(st.bound), collect_idents(st.body) - {st.var})
        elif isinstance(st, si.BranchStmt):
            used.update(
                extract_root_idents(st.cond),
                collect_idents(st.then_body),
                collect_idents(st.else_body),
            )
    return used


def path_errors(path: str, kind: str, defined: set[str]) -> list[str]:
    depth = 0
    for ch in path:
        depth += (ch == "[") - (ch == "]")
        if depth < 0:
            return [f"unbalanced brackets in {kind} path {path!r}"]
    if depth != 0:
        return [f"unbalanced brackets in {kind} path {path!r}"]
    return [
        f"undefined index variable {ident!r} in {kind} path {path!r}"
        for ident in path_idents(path)
        if ident not in defined
    ]


def branch_writes(stmts: Sequence[si.ScheduleStmt]) -> set[str]:
    """Collect outer mutable variables written along every path through a statement sequence."""
    written: set[str] = set()
    for st in stmts:
        if isinstance(st, si.RunStmt):
            if st.assign:
                written.add(strip_mut(st.bind)[0])
            if st.state_expr.startswith("&mut "):
                written.update(extract_root_idents(st.state_expr[5:]))
        elif isinstance(st, si.ConvertStmt) and st.assign:
            written.add(strip_mut(st.bind)[0])
        elif isinstance(st, si.BranchStmt):
            written.update(branch_writes(st.then_body) & branch_writes(st.else_body))
    return written


def verify_stmts(
    stmts: Sequence[si.ScheduleStmt],
    defined: set[str],
    mutable: set[str],
    errors: list[str],
    *,
    forbid_raw_visa_paths: bool,
) -> None:
    for st in stmts:
        if isinstance(st, si.RunStmt):
            if forbid_raw_visa_paths and RAW_VISA_PATH_RE.search(st.path):
                errors.append(f"raw vISA op path leaked into RunStmt: {st.path!r}")
            errors.extend(path_errors(st.path, "Run", defined))
            for expr in (st.state_expr, *st.args):
                for ident in extract_root_idents(expr):
                    if ident not in defined:
                        errors.append(
                            f"undefined variable {ident!r} in Run({st.path}) expr {expr!r}"
                        )
            name, is_mut = strip_mut(st.bind)
            if st.assign:
                if name not in defined:
                    errors.append(f"assign to undefined variable {name!r} in Run({st.path})")
                elif name not in mutable:
                    errors.append(f"assign to immutable variable {name!r} in Run({st.path})")
            else:
                defined.add(name)
                if is_mut:
                    mutable.add(name)
                else:
                    mutable.discard(name)
        elif isinstance(st, si.ConvertStmt):
            for ident in extract_root_idents(st.arg):
                if ident not in defined:
                    errors.append(f"undefined variable {ident!r} in Convert arg {st.arg!r}")
            name, is_mut = strip_mut(st.bind)
            if st.assign:
                if name not in defined:
                    errors.append(f"assign to undefined variable {name!r} in Convert")
                elif name not in mutable:
                    errors.append(f"assign to immutable variable {name!r} in Convert")
            else:
                defined.add(name)
                if is_mut:
                    mutable.add(name)
                else:
                    mutable.discard(name)
        elif isinstance(st, si.BeginStmt):
            if forbid_raw_visa_paths and RAW_VISA_PATH_RE.search(st.path):
                errors.append(f"raw vISA op path leaked into BeginStmt: {st.path!r}")
            errors.extend(path_errors(st.path, "Begin", defined))
            for expr in st.args:
                for ident in extract_root_idents(expr):
                    if ident not in defined:
                        errors.append(f"undefined variable {ident!r} in Begin({st.path})")
            for raw_b in (st.bind, st.state_bind):
                name, is_mut = strip_mut(raw_b)
                defined.add(name)
                if is_mut:
                    mutable.add(name)
                else:
                    mutable.discard(name)
        elif isinstance(st, si.ForStmt):
            b_str = st.bound.strip()
            if not b_str.isdigit():
                for ident in extract_root_idents(b_str):
                    if ident not in defined:
                        errors.append(f"undefined loop bound variable {ident!r} in For({st.var})")
            child_def, child_mut = set(defined), set(mutable)
            child_def.add(st.var)
            child_mut.discard(st.var)
            verify_stmts(
                st.body, child_def, child_mut, errors, forbid_raw_visa_paths=forbid_raw_visa_paths
            )
        elif isinstance(st, si.BranchStmt):
            c_str = st.cond.strip()
            if c_str in ("true", "false"):
                errors.append(f"trivial literal branch condition {c_str!r} is forbidden")
            else:
                for ident in extract_root_idents(c_str):
                    if ident not in defined:
                        errors.append(f"undefined branch condition variable {ident!r} in {c_str!r}")
            verify_stmts(
                st.then_body,
                set(defined),
                set(mutable),
                errors,
                forbid_raw_visa_paths=forbid_raw_visa_paths,
            )
            verify_stmts(
                st.else_body,
                set(defined),
                set(mutable),
                errors,
                forbid_raw_visa_paths=forbid_raw_visa_paths,
            )
            t_w, e_w = branch_writes(st.then_body), branch_writes(st.else_body)
            for v in sorted(((t_w ^ e_w) & mutable) - {"device", "state"}):
                errors.append(f"branch join variable {v!r} not written by both arms of {c_str!r}")


def make_noop_convert(bind: str, mp: str, arg: str, *, assign: bool = False) -> si.ConvertStmt:
    return si.ConvertStmt(
        bind=bind, assign=True if assign else None, from_map=mp, to_map=mp, transfer="Noop", arg=arg
    )


def make_carry_convert(
    bind: str,
    src_map: si.ScheduleMapping | None,
    dst_map: si.ScheduleMapping | None,
    dst_name: str,
    arg: str,
) -> si.ConvertStmt:
    cm = src_map.name if src_map is not None else dst_name
    xfer: si.ScheduleTransfer = (
        si.resolve_transfer(None, src_map, dst_map)
        if (src_map is not None and dst_map is not None)
        else ("Noop" if cm == dst_name else "Tdma")
    )
    return si.ConvertStmt(
        bind=bind, assign=True, from_map=cm, to_map=dst_name, transfer=xfer, arg=arg
    )


def resolve_fold_bound(
    nd: ir.Fold, fresh: Callable[..., str], params: list[si.ScheduleParam]
) -> str:
    if not nd.dynamic_bound:
        return str(nd.count)
    bvar = fresh(f"{nd.name}_len", "len")
    params.append(si.ScheduleParam(name=bvar, ty="usize"))
    return bvar


def verify_schedule_ir(
    spec: si.ScheduleIr, *, forbid_raw_visa_paths: bool = False
) -> tuple[str, ...]:
    """Verify lexical SSA scope, non-trivial branch conditions, and clean module paths."""
    defined: set[str] = {"device", "model", "state"}
    mutable: set[str] = {"device", "state"}
    for param in spec.params:
        name, is_mut = strip_mut(param.name)
        defined.add(name)
        if is_mut:
            mutable.add(name)
        else:
            mutable.discard(name)
    errors: list[str] = []
    verify_stmts(spec.stmts, defined, mutable, errors, forbid_raw_visa_paths=forbid_raw_visa_paths)
    if spec.result.strip():
        for ident in extract_root_idents(spec.result):
            if ident not in defined:
                errors.append(f"undefined variable {ident!r} in ScheduleIr.result {spec.result!r}")
    return tuple(errors)
