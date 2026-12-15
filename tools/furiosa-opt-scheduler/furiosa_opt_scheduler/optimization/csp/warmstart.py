"""Deterministic DM-feasible list-scheduling warm start for CP-SAT modulo scheduling."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

from ortools.sat.python import cp_model

from .modulo import ModelVars
from .objective import ScaledCap, peak_over

if TYPE_CHECKING:
    from . import CspSpec

__all__ = ["add_warmstart_hint"]


def add_warmstart_hint(
    model: cp_model.CpModel,
    spec: CspSpec,
    mv: ModelVars,
    z: cp_model.IntVar,
    floors: Sequence[int],
) -> None:
    """Seeds CP-SAT with a DM-feasible overlapped schedule hoisting independent loads."""
    n = spec.num_ops
    preds: dict[int, set[int]] = {op: set() for op in range(n)}
    succs: dict[int, set[int]] = {op: set() for op in range(n)}
    for prec in spec.precedences:
        if prec.shape == 0 and prec.distance == 0:
            preds[prec.consumer].add(prec.producer)
            succs[prec.producer].add(prec.consumer)

    durs = {
        (dur.operation, dur.shape): ticks
        for dur in spec.durations
        if (ticks := dict(dur.table).get(spec.hint_choices[dur.operation])) is not None
    }
    deferred = {i for i in spec.deferred_ops if 0 <= i < n and succs[i]}
    while add := {
        i for i in range(n) if i not in deferred and succs[i] and preds[i] and preds[i] <= deferred
    }:
        deferred |= add

    out_b = [0] * n
    cap_dm = max(
        (c for c in spec.capacities if c.shape == 0 and c.limit > 1),
        key=lambda c: c.limit,
        default=None,
    )
    for d in cap_dm.demands if cap_dm is not None else ():
        ow = d.owner
        live_out = len(d.ends) > 1 or (bool(d.ends) and d.ends != (ow,))
        if ow is not None and live_out and (d.choice is None or d.choice == spec.hint_choices[ow]):
            out_b[ow] = max(out_b[ow], d.amount)

    rem, rem_c = (
        {op: set(ps) - deferred for op, ps in preds.items()},
        [len(succs[i]) for i in range(n)],
    )
    ready = {i for i in range(n) if i not in deferred and not rem[i]}
    main_order, serial_order, done = list[int](), list[int](), set[int]()

    def emit_def(x: int) -> None:
        if x not in done:
            for p in sorted(preds[x] & deferred):
                emit_def(p)
            done.add(x)
            serial_order.append(x)

    def score(i: int) -> tuple[int, int]:
        freed = sum(out_b[p] for p in preds[i] if p not in deferred and rem_c[p] == 1)
        return (out_b[i] - freed, i)

    while ready:
        u = min(ready, key=score)
        ready.remove(u)
        for dep in sorted(preds[u] & deferred):
            emit_def(dep)
        done.add(u)
        main_order.append(u)
        serial_order.append(u)
        for p in preds[u]:
            rem_c[p] = max(0, rem_c[p] - 1)
        for v in succs[u]:
            rem[v].discard(u)
            if not rem[v] and v not in deferred and v not in done:
                ready.add(v)
    rest = [i for i in range(n) if i not in done]
    main_order.extend(rest)
    serial_order.extend(rest)
    if len(serial_order) != n:
        return

    def schedule_shape(s: int) -> tuple[list[int], list[int], int]:
        d_s = [durs.get((i, s), 0) for i in range(n)]
        no_ov, cum_caps = list[set[int]](), list[ScaledCap]()
        picks = spec.hint_choices
        for rule in spec.capacities:
            if rule.shape != s:
                continue
            if rule.limit == 1:
                mems = {
                    d.begin for d in rule.demands
                    if d.amount > 0 and d.begin is not None
                    and (d.choice is None or d.owner is None or d.choice == picks[d.owner])
                }  # fmt: skip
                if len(mems) >= 2:
                    no_ov.append(mems)
            elif rule.limit > 1:
                cum_caps.append(ScaledCap.from_rule(rule, spec.hint_choices))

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
            cands = {min_t, *(end for end in ends if end >= min_t)}
            cands.update(be for u_idx in op_units[op] for _, be in busy[u_idx] if be >= min_t)
            tail = max(min_t, max((end for end in ends if end >= 0), default=0))
            t = next((c for c in sorted(cands) if fits_at(op, c, max(horizon, c + d_s[op]))), tail)
            starts[op], ends[op] = t, t + d_s[op]
            for u_idx in op_units[op]:
                busy[u_idx].append((t, t + d_s[op]))

        def place_def(dep: int, horizon: int) -> None:
            if starts[dep] >= 0:
                return
            for sub in sorted(preds[dep] & deferred):
                place_def(sub, horizon)
            place(dep, max((ends[pr] for pr in preds[dep] if ends[pr] >= 0), default=0), horizon)

        def root_deps(op: int) -> list[int]:
            out, stack, seen_d = list[int](), list(preds[op] & deferred), set[int]()
            while stack:
                if (cur := stack.pop()) not in seen_d:
                    seen_d.add(cur)
                    stack.extend(sub) if (sub := preds[cur] & deferred) else out.append(cur)
            return sorted(out)

        for u in main_order:
            est = max((ends[pr] for pr in preds[u] if ends[pr] >= 0), default=0)
            for dep in sorted(preds[u] & deferred):
                place_def(dep, est)
            if op_units[u]:
                u_set = set(op_units[u])
                for dep in (d for c in sorted(succs[u]) for d in root_deps(c)):
                    if starts[dep] < 0 and (set(op_units[dep]) & u_set):
                        place_def(dep, est)
            min_t = max((ends[pr] for pr in preds[u] if ends[pr] >= 0), default=0)
            place(u, min_t, min_t + d_s[u])
        for i in serial_order:
            if starts[i] < 0:
                min_t = max((ends[pr] for pr in preds[i] if ends[pr] >= 0), default=0)
                place(i, min_t, min_t + d_s[i])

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
                (st_t, en_t, a) for b, es, a in cap.span_demands
                if (en_t := per if not es else max(ends[k] for k in es))
                > (st_t := 0 if b is None else starts[b])
            )  # fmt: skip
            ok = ok and cap.static_load + peak_over(ivs) <= cap.limit
        if ok:
            return starts, ends, max(1, per)
        ser_s, ser_e, t = [0] * n, [0] * n, 0
        for i in serial_order:
            ser_s[i], ser_e[i], t = t, t + d_s[i], t + d_s[i]
        return ser_s, ser_e, max(1, t)

    scheds = [schedule_shape(s) for s in range(spec.num_shapes)]
    shifts = [
        spec.choice_shift_max[i][spec.hint_choices[i]] if i in spec.inner_shift_ops else 0
        for i in range(n)
    ]
    probe = cp_model.CpModel()
    probe.proto.copy_from(model.proto)
    for i in range(n):
        probe.add(mv.choices[i] == spec.hint_choices[i])
        probe.add(mv.shifts[i] == shifts[i])
    for s, (st_s, en_s, per_v) in enumerate(scheds):
        for i in range(n):
            probe.add(mv.starts[(i, s)] == st_s[i])
            probe.add(mv.ends[(i, s)] == en_s[i])
        probe.add(mv.periods[s] == per_v)
    p_solver = cp_model.CpSolver()
    p_solver.parameters.max_time_in_seconds = min(0.15, max(0.05, spec.budget_seconds * 0.15))
    p_solver.parameters.num_workers = 1
    p_solver.parameters.cp_model_probing_level = 0
    if p_solver.solve(probe) in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        for v_idx in range(100_000):
            try:
                var = model.get_int_var_from_proto_index(v_idx)
            except (IndexError, ValueError):
                return
            model.add_hint(var, p_solver.value(probe.get_int_var_from_proto_index(v_idx)))
        return

    for i, picked in enumerate(spec.hint_choices):
        model.add_hint(mv.choices[i], picked)
        model.add_hint(mv.shifts[i], shifts[i])
        for cid in range(len(spec.choice_shift_max[i])):
            model.add_hint(mv.choice_lits[(i, cid)], int(cid == picked))
    z_hint = 0
    for s, (st_s, en_s, per_v) in enumerate(scheds):
        for i in range(n):
            model.add_hint(mv.starts[(i, s)], st_s[i])
            model.add_hint(mv.durs[(i, s)], en_s[i] - st_s[i])
            model.add_hint(mv.ends[(i, s)], en_s[i])
        model.add_hint(mv.periods[s], per_v)
        z_hint = max(z_hint, (per_v * spec.scale + floors[s] - 1) // floors[s])
    model.add_hint(z, z_hint)
