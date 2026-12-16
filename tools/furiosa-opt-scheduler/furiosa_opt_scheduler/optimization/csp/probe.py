"""CP-SAT warm-start feasibility probing copying complete feasible witness hints."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from itertools import count
from typing import TYPE_CHECKING

from ortools.sat.python import cp_model

from .modulo import ModelVars
from .objective import peak_over

if TYPE_CHECKING:
    from . import CspSpec

__all__ = [
    "ProbeItem", "build_probes", "lazy_load_order", "probe_hint", "run_probes",
    "seed_hints", "seed_outer_shifts",
]  # fmt: skip

ProbeItem = tuple[
    Sequence[tuple[list[int], list[int], int]] | None,
    Sequence[int],
    Sequence[int] | None,
]


def build_probes(
    spec: CspSpec,
    scheds: Sequence[tuple[list[int], list[int], int]],
    serial_bundle: tuple[
        Sequence[tuple[list[int], list[int], int]],
        Sequence[tuple[list[int], list[int], int]],
        tuple[Sequence[tuple[list[int], list[int], int]], Sequence[int], Sequence[int]] | None,
    ],
    shift_bundle: tuple[Sequence[int], Sequence[int], Sequence[int]],
) -> list[ProbeItem]:
    """Builds ordered warm-start probe sequence prioritizing legal outer-shift incumbents."""
    hc, (ser_m, ser_d, ser_z) = spec.hint_choices, serial_bundle
    shifts, pipe_sh, added = shift_bundle
    probes: list[ProbeItem] = []
    if added and spec.num_ops > 6:
        probes.append((scheds, hc, pipe_sh))
        if len(added) > 1:
            top1 = [1 if i == added[0] else shifts[i] for i in range(spec.num_ops)]
            probes.append((scheds, hc, top1))
    probes.extend(((scheds, hc, shifts), (ser_m, hc, shifts), (ser_d, hc, shifts)))
    if ser_z is not None:
        probes.append(ser_z)
    if spec.budget_seconds >= 0.6:
        probes.append((None, hc, None))
    return probes


def run_probes(
    model: cp_model.CpModel,
    mv: ModelVars,
    probes: Sequence[ProbeItem],
    budget_seconds: float,
) -> cp_model.CpSolver | None:
    """Runs candidate warm-start probes in order, returning the first feasible `CpSolver`."""
    for p_sc, p_c, p_s in probes:
        if (solved := probe_hint(model, mv, p_sc, (p_c, p_s), budget_seconds)) is not None:
            return solved
    return None


def seed_outer_shifts(
    spec: CspSpec,
    preds: Mapping[int, set[int]],
    succs: Mapping[int, set[int]],
    scheds: Sequence[tuple[list[int], list[int], int]],
    base_shifts: Sequence[int],
) -> tuple[list[int], list[int]]:
    """Greedily seeds `shift=1` on legal outer invariant loads when all capacity margins allow."""
    hc, csm, ins = spec.hint_choices, spec.choice_shift_max, spec.inner_shift_ops
    has_pred = {p.consumer for p in spec.precedences if p.producer != p.consumer}
    cands = [
        i
        for i in range(spec.num_ops)
        if i in spec.deferred_ops
        and i not in ins
        and csm[i][hc[i]] >= 1
        and i not in has_pred
        and not preds[i]
        and succs[i]
    ]
    if not cands:
        return list(base_shifts), []
    durs: dict[int, int] = {}
    for dur in spec.durations:
        if (ticks := dict(dur.table).get(hc[dur.operation])) is not None:
            durs[dur.operation] = max(durs.get(dur.operation, 0), ticks)
    cand_set = frozenset(cands)
    pools: list[tuple[int, int, list[tuple[int | None, int, int, int, bool]]]] = []
    for rule in spec.capacities:
        if rule.limit <= 1 or not any(d.wrap for d in rule.demands):
            continue
        st_s, en_s, per = scheds[rule.shape]
        static_u, entries = 0, list[tuple[int | None, int, int, int, bool]]()
        has_cand = False
        for d in rule.demands:
            ow = d.owner
            if d.amount <= 0 or (d.choice is not None and ow is not None and d.choice != hc[ow]):
                continue
            if d.is_static:
                static_u += d.amount
                continue
            b = (
                min(st_s[k] for k in d.begins)
                if d.begins
                else (0 if d.begin is None else st_s[d.begin])
            )
            e = per if not d.ends else max(en_s[k] for k in d.ends)
            is_w = bool(d.wrap and ow is not None and ow in cand_set)
            has_cand = has_cand or is_w
            if e > b or is_w:
                entries.append((ow, b, e, d.amount, is_w))
        if has_cand:
            pools.append((rule.limit, static_u, entries))

    def fits(chosen: set[int]) -> bool:
        for lim, static_u, entries in pools:
            st_load, ivs = static_u, list[tuple[int, int, int]]()
            for ow, b, e, amt, is_w in entries:
                if is_w and ow in chosen:
                    st_load += amt
                elif e > b:
                    ivs.append((b, e, amt))
            if st_load + peak_over(ivs) > lim:
                return False
        return True

    pipelined, chosen, added = list(base_shifts), set[int](), list[int]()
    for op in sorted(cands, key=lambda i: (-durs.get(i, 0), i)):
        trial = chosen | {op}
        if fits(trial):
            chosen = trial
            pipelined[op] = 1
            added.append(op)
    return pipelined, added


def lazy_load_order(
    n: int, preds: Mapping[int, set[int]], succs: Mapping[int, set[int]], is_load: set[int]
) -> list[int]:
    """Computes compute-first, lazy-load-just-in-time topological order matching `choose_hints`."""
    ind = [len(preds[i]) for i in range(n)]
    rc = {i for i in range(n) if ind[i] == 0 and i not in is_load}
    rl = {i for i in range(n) if ind[i] == 0 and i in is_load}
    ord_l, dn = list[int](), set[int]()
    while rc or rl:
        if rc:
            u = min(rc)
            rc.remove(u)
            batch: Sequence[int] = (u,)
        else:
            unb = [
                (len(preds[c] - dn), c)
                for c in range(n)
                if c not in dn and c not in is_load and (preds[c] - dn) <= rl
            ]
            batch = sorted(preds[min(unb)[1]] - dn) if unb else (min(rl),)
        for x in batch:
            rl.discard(x)
            dn.add(x)
            ord_l.append(x)
            for v in succs[x]:
                ind[v] -= 1
                if ind[v] == 0 and v not in dn:
                    (rl if v in is_load else rc).add(v)
    ord_l.extend(i for i in range(n) if i not in dn)
    return ord_l


def seed_hints(
    model: cp_model.CpModel,
    mv: ModelVars,
    spec: CspSpec,
    scheds: Sequence[tuple[list[int], list[int], int]],
    z_floors: tuple[cp_model.IntVar, Sequence[int], Sequence[int]],
) -> None:
    """Seeds CP-SAT variable hints directly when pinned-choice probing did not hit."""
    z, floors, shifts = z_floors
    for i, picked in enumerate(spec.hint_choices):
        model.add_hint(mv.choices[i], picked)
        model.add_hint(mv.shifts[i], shifts[i])
        for cid in range(len(spec.choice_shift_max[i])):
            model.add_hint(mv.choice_lits[(i, cid)], int(cid == picked))
    z_hint = 0
    for s, (st_s, en_s, per_v) in enumerate(scheds):
        for i in range(spec.num_ops):
            model.add_hint(mv.starts[(i, s)], st_s[i])
            model.add_hint(mv.durs[(i, s)], en_s[i] - st_s[i])
            model.add_hint(mv.ends[(i, s)], en_s[i])
        model.add_hint(mv.periods[s], per_v)
        z_hint = max(z_hint, (per_v * spec.scale + floors[s] - 1) // floors[s])
    model.add_hint(z, z_hint)


def probe_hint(
    model: cp_model.CpModel,
    mv: ModelVars,
    cand_scheds: Sequence[tuple[list[int], list[int], int]] | None,
    choices_shifts: tuple[Sequence[int], Sequence[int] | None],
    budget_seconds: float,
) -> cp_model.CpSolver | None:
    """Probes pinned choices (and optional shifts/timings) and copies hints on hit."""
    p_hc, p_sh = choices_shifts
    probe = cp_model.CpModel()
    probe.proto.copy_from(model.proto)
    for i, ch in enumerate(p_hc):
        probe.add(mv.choices[i] == ch)
        if p_sh is not None:
            probe.add(mv.shifts[i] == p_sh[i])
    if cand_scheds is not None:
        for s, (st_s, en_s, per_v) in enumerate(cand_scheds):
            for i in range(len(p_hc)):
                probe.add(mv.starts[(i, s)] == st_s[i])
                probe.add(mv.ends[(i, s)] == en_s[i])
            probe.add(mv.periods[s] == per_v)
    p_solver = cp_model.CpSolver()
    p_solver.parameters.max_time_in_seconds = min(0.35, max(0.08, budget_seconds * 0.18))
    p_solver.parameters.random_seed = 0
    p_solver.parameters.num_workers, p_solver.parameters.cp_model_probing_level = 1, 0
    if p_solver.solve(probe) not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return None
    m_var, p_var = model.get_int_var_from_proto_index, probe.get_int_var_from_proto_index
    for v_idx in count():
        try:
            model.add_hint(m_var(v_idx), p_solver.value(p_var(v_idx)))
        except (IndexError, ValueError):
            return p_solver
    return p_solver
