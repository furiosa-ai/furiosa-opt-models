"""Cross-iteration Begin/Finish weight-slab prefetch shifting across static ForStmt loops."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import NamedTuple, assert_never

from . import schedule_ir as si
from .schedule_verify import extract_root_idents, strip_mut


class ShiftTarget(NamedTuple):
    idx: int
    stmt: si.BeginStmt
    src_name: str
    use_state: bool


def replace_ident(expr: str, rename: Mapping[str, str]) -> str:
    if not rename or not expr:
        return expr

    def sub_one(match: re.Match[str]) -> str:
        tok, start, end = match.group(0), match.start(), match.end()
        if tok not in rename or (start > 0 and expr[start - 1] == "."):
            return tok
        if (start >= 2 and expr[start - 2 : start] == "::") or expr[end : end + 2] == "::":
            return tok
        return rename[tok]

    return re.sub(r"\b[A-Za-z_][A-Za-z0-9_]*\b", sub_one, expr)


def stmt_idents(st: si.ScheduleStmt) -> set[str]:
    match st:
        case si.RunStmt():
            return {i for ex in (st.state_expr, *st.args) for i in extract_root_idents(ex)}
        case si.ConvertStmt():
            return set(extract_root_idents(st.arg))
        case si.BeginStmt():
            return {i for ex in st.args for i in extract_root_idents(ex)}
        case si.ForStmt():
            return set(extract_root_idents(st.bound)).union(*(stmt_idents(s) for s in st.body))
        case si.BranchStmt():
            return set(extract_root_idents(st.cond)).union(
                *(stmt_idents(s) for s in (*st.then_body, *st.else_body))
            )
        case unreachable:
            assert_never(unreachable)


def record_defs(st: si.ScheduleStmt, dst: set[str]) -> None:
    if isinstance(st, (si.RunStmt, si.ConvertStmt)) and not st.assign:
        dst.add(strip_mut(st.bind)[0])
    elif isinstance(st, si.BeginStmt):
        dst.add(strip_mut(st.bind)[0])
        dst.add(strip_mut(st.state_bind)[0])


def collect_all_idents(spec: si.ScheduleIr) -> set[str]:
    used: set[str] = {"device", "model", "state"} | {strip_mut(p.name)[0] for p in spec.params}
    stack = list(spec.stmts)
    while stack:
        st = stack.pop()
        if isinstance(st, (si.RunStmt, si.ConvertStmt)):
            used.add(strip_mut(st.bind)[0])
        elif isinstance(st, si.BeginStmt):
            used.update((strip_mut(st.bind)[0], strip_mut(st.state_bind)[0]))
        elif isinstance(st, si.ForStmt):
            used.add(st.var)
            stack.extend(st.body)
        elif isinstance(st, si.BranchStmt):
            stack.extend((*st.then_body, *st.else_body))
    return used


def fresh_name(used: set[str], raw: str, fallback: str, *, unused: bool = False) -> str:
    base = si.sanitize_ident(raw, fallback)
    cand = f"_{base}" if unused and not base.startswith("_") else base
    name, idx = cand, 2
    while name in used:
        name, idx = f"{cand}_{idx}", idx + 1
    used.add(name)
    return name


def rewrite_stmts(
    stmts: Sequence[si.ScheduleStmt],
    rename: Mapping[str, str],
    used: set[str],
    *,
    freshen_lets: bool,
) -> list[si.ScheduleStmt]:
    cur, out = dict(rename), []

    def bind_out(raw_b: str, assign: bool | None) -> str:
        nm, is_mut = strip_mut(raw_b)
        if assign:
            return cur.get(nm, nm)
        if not freshen_lets:
            return raw_b
        nn = fresh_name(used, nm, "v", unused=nm.startswith("_"))
        cur[nm] = nn
        return f"mut {nn}" if is_mut else nn

    for st in stmts:
        match st:
            case si.RunStmt():
                upd = {
                    "state_expr": replace_ident(st.state_expr, cur),
                    "args": [replace_ident(a, cur) for a in st.args],
                    "bind": bind_out(st.bind, st.assign),
                }
                out.append(st.model_copy(update=upd))
            case si.ConvertStmt():
                upd = {
                    "arg": replace_ident(st.arg, cur),
                    "bind": bind_out(st.bind, st.assign),
                }
                out.append(st.model_copy(update=upd))
            case si.BeginStmt():
                upd = {
                    "args": [replace_ident(a, cur) for a in st.args],
                    "bind": bind_out(st.bind, None),
                    "state_bind": bind_out(st.state_bind, None),
                }
                out.append(st.model_copy(update=upd))
            case si.ForStmt():
                upd = {
                    "bound": replace_ident(st.bound, cur),
                    "body": rewrite_stmts(st.body, cur, used, freshen_lets=freshen_lets),
                }
                out.append(st.model_copy(update=upd))
            case si.BranchStmt():
                upd = {
                    "cond": replace_ident(st.cond, cur),
                    "then_body": rewrite_stmts(st.then_body, cur, used, freshen_lets=freshen_lets),
                    "else_body": rewrite_stmts(st.else_body, cur, used, freshen_lets=freshen_lets),
                }
                out.append(st.model_copy(update=upd))
            case unreachable:
                assert_never(unreachable)
    return out


def shift_for_stmt(
    st: si.ForStmt, defined: set[str], used: set[str], carry_map: str
) -> list[si.ScheduleStmt] | None:
    b_str = st.bound.strip()
    if not b_str.isdigit() or (trips := int(b_str)) < 2:
        return None
    targets: list[ShiftTarget] = []
    for idx, sub in enumerate(st.body):
        if not isinstance(sub, si.BeginStmt):
            continue
        if not {i for a in sub.args for i in extract_root_idents(a)}.issubset(defined):
            continue
        b_nm, s_nm = strip_mut(sub.bind)[0], strip_mut(sub.state_bind)[0]
        after = set().union(*(stmt_idents(x) for x in st.body[idx + 1 :]))
        if (use_s := s_nm in after) != (b_nm in after):
            targets.append(ShiftTarget(idx, sub, s_nm if use_s else b_nm, use_s))
    if not targets:
        return None
    shift_idxs = {t.idx for t in targets}
    rename: dict[str, str] = {}
    pre, tail_bg, tail_rb = [], [], []
    for t in targets:
        bg, use_s = t.stmt, t.use_state
        carry_v = fresh_name(used, f"{t.src_name}_carry", "slab")
        next_v = fresh_name(used, f"{t.src_name}_next", "slab")
        o_init = fresh_name(used, f"{bg.path}_init", "begin", unused=True)
        o_next = fresh_name(used, f"{bg.path}_next", "begin", unused=True)
        rename[t.src_name] = carry_v
        pre.append(
            si.BeginStmt(
                bind=o_init if use_s else f"mut {carry_v}",
                state_bind=f"mut {carry_v}" if use_s else o_init,
                path=bg.path,
                context=bg.context,
                transfer=bg.transfer,
                args=list(bg.args),
            )
        )
        tail_bg.append(
            si.BeginStmt(
                bind=o_next if use_s else next_v,
                state_bind=next_v if use_s else o_next,
                path=bg.path,
                context=bg.context,
                transfer=bg.transfer,
                args=list(bg.args),
            )
        )
        tail_rb.append(
            si.ConvertStmt(
                bind=carry_v,
                assign=True,
                from_map=carry_map,
                to_map=carry_map,
                transfer="Noop",
                arg=next_v,
            )
        )
    kept = [s for idx, s in enumerate(st.body) if idx not in shift_idxs]
    body_rw = rewrite_stmts(kept, rename, used, freshen_lets=False)
    carried = set(rename.values())
    last_use = max((i for i, s in enumerate(body_rw) if stmt_idents(s) & carried), default=-1)
    at = len(body_rw)
    while at > last_use + 1 and isinstance(prev := body_rw[at - 1], si.ConvertStmt) and prev.assign:
        at -= 1
    ins = at - 1 if at - 1 > last_use else at
    shifted = [*body_rw[:ins], *tail_bg, *body_rw[ins:at], *tail_rb, *body_rw[at:]]
    epi = rewrite_stmts(kept, rename, used, freshen_lets=True)
    return [*pre, st.model_copy(update={"bound": str(trips - 1), "body": shifted}), *epi]


def shift_fold_prefetches(spec: si.ScheduleIr) -> si.ScheduleIr:
    """Shift loop-invariant Begin prefetches into pre-loop init and iteration i -> i+1 tails."""
    used, mappings = collect_all_idents(spec), list(spec.mappings)
    carry_map, added_map, changed = mappings[0].name if mappings else "HbmIo", False, False
    defined = {"device", "model", "state"} | {strip_mut(p.name)[0] for p in spec.params}

    def walk(stmts: Sequence[si.ScheduleStmt], cur_def: set[str]) -> list[si.ScheduleStmt]:
        nonlocal changed, added_map
        out: list[si.ScheduleStmt] = []
        for st in stmts:
            if isinstance(st, si.ForStmt):
                if (shifted := shift_for_stmt(st, cur_def, used, carry_map)) is not None:
                    changed = True
                    if not mappings and not added_map:
                        mappings.append(
                            si.ScheduleMapping(
                                name=carry_map,
                                sequence="1",
                                chip="1",
                                cluster="1",
                                slice="1",
                                in_slice="1",
                            )
                        )
                        added_map = True
                    out.extend(shifted)
                    for sub in shifted:
                        record_defs(sub, cur_def)
                    continue
                out.append(st.model_copy(update={"body": walk(st.body, set(cur_def) | {st.var})}))
            elif isinstance(st, si.BranchStmt):
                out.append(
                    st.model_copy(
                        update={
                            "then_body": walk(st.then_body, set(cur_def)),
                            "else_body": walk(st.else_body, set(cur_def)),
                        }
                    )
                )
            else:
                out.append(st)
                record_defs(st, cur_def)
        return out

    new_stmts = walk(spec.stmts, defined)
    return spec.model_copy(update={"stmts": new_stmts, "mappings": mappings}) if changed else spec
