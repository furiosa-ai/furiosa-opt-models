"""Deterministic DM-feasible list-scheduling warm start for CP-SAT modulo scheduling."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING

from ortools.sat.python import cp_model

from .modulo import ModelVars
from .objective import ScaledCap, peak_over
from .probe import build_probes, lazy_load_order, run_probes, seed_hints, seed_outer_shifts

if TYPE_CHECKING:
    from . import CspSpec

__all__ = ["add_warmstart_hint"]


def add_warmstart_hint(
    model: cp_model.CpModel, spec: CspSpec, mv: ModelVars, z: cp_model.IntVar, floors: Sequence[int]
) -> cp_model.CpSolver | None:  # fmt: skip
    """Seeds CP-SAT with a DM-feasible overlapped schedule hoisting independent loads."""
    n, hc = spec.num_ops, spec.hint_choices
    preds: dict[int, set[int]] = {op: set() for op in range(n)}
    succs: dict[int, set[int]] = {op: set() for op in range(n)}
    for prec in spec.precedences:
        if prec.shape == 0 and prec.distance == 0 and prec.producer != prec.consumer:
            preds[prec.consumer].add(prec.producer)
            succs[prec.producer].add(prec.consumer)
    durs = {
        (dur.operation, dur.shape): ticks for dur in spec.durations
        if (ticks := dict(dur.table).get(hc[dur.operation])) is not None
    }  # fmt: skip
    is_load = {i for i in spec.deferred_ops if 0 <= i < n and succs[i]}
    deferred = {i for i in is_load if not preds[i]}
    while add := {
        i for i in range(n) if i not in deferred and succs[i] and preds[i] and preds[i] <= deferred
    }:
        deferred |= add
    out_b = [0] * n
    cap_dm = max(
        (c for c in spec.capacities if c.shape == 0 and c.limit > 1),
        key=lambda c: c.limit, default=None,
    )  # fmt: skip
    for d in cap_dm.demands if cap_dm is not None else ():
        ow = d.owner
        live_out = len(d.ends) > 1 or (bool(d.ends) and d.ends != (ow,))
        if ow is not None and live_out and (d.choice is None or d.choice == hc[ow]):
            out_b[ow] = max(out_b[ow], d.amount)
    rem = {op: set(ps) - deferred for op, ps in preds.items()}
    rem_c = [len(succs[i]) for i in range(n)]
    ready_c = {i for i in range(n) if i not in deferred and i not in is_load and not rem[i]}
    ready_l = {i for i in range(n) if i not in deferred and i in is_load and not rem[i]}
    main_order, serial_order, done = list[int](), list[int](), set[int]()

    def deferred_postorder(root: int, skip: Callable[[int], bool]) -> list[int]:
        order, seen, stack = list[int](), set[int](), [(root, False)]
        while stack:
            node, expanded = stack.pop()
            if skip(node):
                continue
            if expanded:
                order.append(node)
            elif node not in seen:
                seen.add(node)
                stack.append((node, True))
                kids = sorted(preds[node] & deferred, reverse=True)
                stack.extend((p, False) for p in kids if not skip(p) and p not in seen)
        return order

    def score(i: int) -> tuple[int, int]:
        freed = sum(out_b[p] for p in preds[i] if p not in deferred and rem_c[p] == 1)
        return (out_b[i] - freed, i)

    def finish(u: int) -> None:
        for dep in sorted(preds[u] & deferred):
            for node in deferred_postorder(dep, done.__contains__):
                done.add(node)
                serial_order.append(node)
        done.add(u)
        main_order.append(u)
        serial_order.append(u)
        for p in preds[u]:
            rem_c[p] = max(0, rem_c[p] - 1)
        for v in succs[u]:
            rem[v].discard(u)
            if not rem[v] and v not in deferred and v not in done:
                (ready_l if v in is_load else ready_c).add(v)

    while ready_c or ready_l:
        if ready_c:
            u = min(ready_c, key=score)
            ready_c.remove(u)
            finish(u)
            continue
        unb = [
            (len(rem[c]), c) for c in range(n)
            if c not in done and c not in deferred and c not in is_load and rem[c] <= ready_l
        ]  # fmt: skip
        for ld in sorted(rem[min(unb)[1]]) if unb else (min(ready_l),):
            ready_l.discard(ld)
            finish(ld)
    rest = [i for i in range(n) if i not in done]
    main_order.extend(rest)
    serial_order.extend(rest)
    if len(serial_order) != n:
        return None

    def serial_for(
        s: int, chs: Sequence[int], ord_seq: Sequence[int] | None = None
    ) -> tuple[list[int], list[int], int]:
        d_map = durs if chs is hc else {
            (d.operation, s): t0 for d in spec.durations if d.shape == s
            for cid, t0 in d.table if cid == chs[d.operation]
        }  # fmt: skip
        ser_s, ser_e, t = [0] * n, [0] * n, 0
        for i in ord_seq if ord_seq is not None else serial_order:
            dur = d_map.get((i, s), 0)
            ser_s[i], ser_e[i], t = t, t + dur, t + dur
        return ser_s, ser_e, max(1, t)

    def schedule_shape(s: int) -> tuple[list[int], list[int], int]:
        d_s = [durs.get((i, s), 0) for i in range(n)]
        no_ov, cum_caps = list[set[int]](), list[ScaledCap]()
        for rule in (r for r in spec.capacities if r.shape == s):
            if rule.limit == 1:
                mems = {
                    d.begin for d in rule.demands
                    if d.amount > 0 and d.begin is not None
                    and (d.choice is None or d.owner is None or d.choice == hc[d.owner])
                }  # fmt: skip
                if len(mems) >= 2:
                    no_ov.append(mems)
            elif rule.limit > 1:
                cum_caps.append(ScaledCap.from_rule(rule, hc))
        op_units = [tuple(idx for idx, mem in enumerate(no_ov) if i in mem) for i in range(n)]
        busy: list[list[tuple[int, int]]] = [[] for _ in no_ov]
        starts, ends = [-1] * n, [-1] * n

        def fits_at(op: int, t: int, horizon: int) -> bool:
            e = t + d_s[op]
            if any(t < be and e > bs for u_idx in op_units[op] for bs, be in busy[u_idx]):
                return False
            for cap in cum_caps:
                loc, spans = cap.local_demands.get(op, 0), cap.by_begin.get(op, ())
                if not loc and not spans:
                    continue
                ivs = [(t, e, loc)] if loc and e > t else []
                ivs.extend((t, se, a) for _, a in spans if (se := max(e, horizon)) > t)
                for j in range(n):
                    if starts[j] < 0:
                        continue
                    if (jl := cap.local_demands.get(j, 0)) and ends[j] > starts[j]:
                        ivs.append((starts[j], ends[j], jl))
                    for es, amt in cap.by_begin.get(j, ()):
                        se = max((ends[k] for k in es if ends[k] >= 0), default=ends[j])
                        se = max(se, horizon, e) if any(ends[k] < 0 for k in es) else se
                        if se > starts[j]:
                            ivs.append((starts[j], se, amt))
                if cap.static_load + peak_over(ivs) > cap.limit:
                    return False
            return True

        def place(op: int, min_t: int, horizon: int) -> None:
            cands = {
                min_t, *(end for end in ends if end >= min_t),
                *(be for u_idx in op_units[op] for _, be in busy[u_idx] if be >= min_t),
            }  # fmt: skip
            tail = max(min_t, max((end for end in ends if end >= 0), default=0))
            t = next((c for c in sorted(cands) if fits_at(op, c, max(horizon, c + d_s[op]))), tail)
            starts[op], ends[op] = t, t + d_s[op]
            for u_idx in op_units[op]:
                busy[u_idx].append((t, t + d_s[op]))

        def est_of(op: int) -> int:
            return max((ends[p] for p in preds[op] if ends[p] >= 0), default=0)

        def place_def(dep: int, horizon: int) -> None:
            for node in deferred_postorder(dep, lambda k: starts[k] >= 0):
                place(node, est_of(node), horizon)

        def root_deps(op: int) -> list[int]:
            out, stack, seen_d = list[int](), list(preds[op] & deferred), set[int]()
            while stack:
                if (cur := stack.pop()) not in seen_d:
                    seen_d.add(cur)
                    stack.extend(sub) if (sub := preds[cur] & deferred) else out.append(cur)
            return sorted(out)

        for u in main_order:
            est = est_of(u)
            for dep in sorted(preds[u] & deferred):
                place_def(dep, est)
            if op_units[u]:
                u_set = set(op_units[u])
                for dep in (d for c in sorted(succs[u]) for d in root_deps(c)):
                    if starts[dep] < 0 and (set(op_units[dep]) & u_set):
                        place_def(dep, est)
            place(u, (min_t := est_of(u)), min_t + d_s[u])
        for i in (k for k in serial_order if starts[k] < 0):
            place(i, (min_t := est_of(i)), min_t + d_s[i])

        per = max(ends, default=0)
        ok = not any(
            p.shape == s and p.distance == 0 and ends[p.producer] > starts[p.consumer]
            for p in spec.precedences
        ) and all(
            not any(ivs[k][1] > ivs[k + 1][0] for k in range(len(ivs) - 1))
            for mem in no_ov
            for ivs in (sorted((starts[i], ends[i]) for i in mem if ends[i] > starts[i]),)
        )
        for cap in cum_caps:
            ivs = [
                (starts[i], ends[i], a) for i, a in cap.local_demands.items() if ends[i] > starts[i]
            ]
            ivs.extend(
                (st_t, en_t, a) for b, bs, es, a in cap.span_demands
                if (en_t := per if not es else max(ends[k] for k in es))
                > (st_t := min(starts[k] for k in bs) if bs else (0 if b is None else starts[b]))
            )  # fmt: skip
            ok = ok and cap.static_load + peak_over(ivs) <= cap.limit
        return (starts, ends, max(1, per)) if ok else serial_for(s, hc)

    scheds = [schedule_shape(s) for s in range(spec.num_shapes)]
    csm, ins, sh_rng = spec.choice_shift_max, spec.inner_shift_ops, range(spec.num_shapes)
    shifts = [csm[i][hc[i]] if i in ins else 0 for i in range(n)]
    pipe_sh, added = seed_outer_shifts(spec, preds, succs, scheds, shifts)
    z_hc = [
        next((c for c, sm in enumerate(csm[i]) if sm == 0), hc[i]) if i in ins else hc[i]
        for i in range(n)
    ]
    z_sh, m_ord = [0] * n, lazy_load_order(n, preds, succs, is_load)
    ser_m = [serial_for(s, hc, m_ord) for s in sh_rng]
    ser_d = [serial_for(s, hc) for s in sh_rng]
    ser_z = (
        ([serial_for(s, z_hc, m_ord) for s in sh_rng], z_hc, z_sh)
        if (z_hc, z_sh) != (list(hc), shifts)
        else None
    )
    p_list = build_probes(spec, scheds, (ser_m, ser_d, ser_z), (shifts, pipe_sh, added))
    if (solved := run_probes(model, mv, p_list, spec.budget_seconds)) is not None:
        return solved
    seed_hints(model, mv, spec, scheds, (z, floors, pipe_sh if (added and n > 6) else shifts))
    return None
