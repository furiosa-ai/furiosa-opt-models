"""`SequenceMapping`-based realization equivalence checker and `Violation` diagnostics."""

from __future__ import annotations

from collections import Counter

from ...ir import schedule as sc
from ...ir.schedule.layout import TrfTensor, VrfTensor
from ..program import Assignment, Program
from ..program import spacetime as st
from ..solver.synthesize.materialize import choose_method, needs_hbm_multicast
from .carry import check_each_carries
from .checks import (
    OpExpectation,
    PathMatch,
    RealizeContext,
    check_extra_run,
    check_steady_run,
    match_path,
    required_epilogues,
    required_prologues,
)
from .collect import GuardFrame, LoopFrame, RealizedRun, Violation, Violations
from .drain import expected_loop_plans
from .header import operand_aliases
from .multicast import verify_hbm_multicast

__all__ = ["RealizedRun", "Violation", "Violations", "check_realization"]

SYNTH_TAGS = frozenset({"next", "init", "last", "a", "b"})


def check_realization(
    program: Program,
    assignment: Assignment,
    emitted: sc.ScheduleIr,
    source: sc.ScheduleIr | None = None,
) -> Violations:
    """Verifies `emitted` via `SequenceMapping`: ops, units, tiles, shifts, loops, and guards."""
    realized, emitted_tiles, has_loop, emitted_eaches = RealizedRun.collect(emitted)
    empty_s: tuple[tuple[RealizedRun, ...], set[tuple[str, int]], bool, tuple[sc.Each, ...]] = (
        (), set(), False, (),
    )  # fmt: skip
    loop_plans = expected_loop_plans(source, program, assignment) if source is not None else {}
    src_drains = {k: v.drain for k, v in loop_plans.items()} if source is not None else None
    aliases = operand_aliases(source) if source is not None else {}
    src_runs, _, _, src_eaches = (
        RealizedRun.collect(source, src_drains) if source is not None else empty_s
    )
    exact_outputs = frozenset(
        program.parameters.tensors[int(op.output)].name for op in program.parameters.operations
    )

    def matches_output(actual: str, expected: str) -> bool:
        if actual == expected:
            return True
        if actual in exact_outputs or not actual.startswith(f"{expected}_"):
            return False
        return all(t in SYNTH_TAGS or t.isdigit() for t in actual[len(expected) + 1 :].split("_"))

    max_shift = max((dec.shift for dec in assignment.operations), default=0)
    has_any_shift = max_shift > 0
    has_inner_shift = any(
        d.shift > 0 and program.parameters.operations[d.operation].inner_shift
        for d in assignment.operations
    )
    max_outer_shift = max(
        (
            d.shift
            for d in assignment.operations
            if not program.parameters.operations[d.operation].inner_shift
        ),
        default=0,
    )
    violations: list[Violation] = []

    def fail(kind: str, tag: str, reason: str) -> None:
        violations.append(Violation(reason, f"realization.{kind}.{tag}"))

    exp_tiles: dict[str, set[int]] = {}
    for axis, tile in assignment.tiles:
        exp_tiles.setdefault(axis, set()).add(tile)
    for axis, tile in sorted(emitted_tiles):
        allowed = exp_tiles.get(axis)
        if allowed is None:
            if not (has_inner_shift and tile == 2):
                fail("tile", axis, f"unexpected tiled axis {axis} with tile {tile}")
            continue
        valid = allowed | {2} if has_inner_shift and allowed == {1} else allowed
        if tile not in valid:
            fail("tile", axis, f"tile mismatch on {axis}: {tile} not in {sorted(valid)}")

    caps = {a.name: a.capacity for a in program.parameters.axes}
    cnt_caps = {a: b for a, _, b in emitted.counts if b is not None}
    got_ax = frozenset(a for a, _ in emitted_tiles)
    for axis, tile in assignment.tiles:
        if tile > 1 and caps.get(axis, cnt_caps.get(axis, 0)) > tile and axis not in got_ax:
            fail("tile", axis, f"tiled axis {axis} (tile={tile}) dropped from emitted schedule")

    ctx = RealizeContext(
        got_ax, {k: frozenset(v) for k, v in exp_tiles.items()},
        max_shift, has_inner_shift, max_outer_shift, aliases, loop_plans,
    )  # fmt: skip

    def loop_sig(loops: tuple[LoopFrame, ...]) -> tuple[tuple[str, str], ...]:
        return tuple((f.axis, f.count) for f in loops if f.tile is None or f.axis in got_ax)

    src_layouts = {t.name: t for t in source.tensors} if source is not None else {}
    emitted_layouts = {t.name: t for t in emitted.tensors}
    matched_emitted: set[int] = set()
    for dec in assignment.operations:
        op = program.parameters.operations[dec.operation]
        nm, out_nm = op.named, program.parameters.tensors[int(op.output)].name
        ch = program.parameters.choices[dec.operation][int(dec.choice)]
        matched_idx = [
            i for i, e in enumerate(realized)
            if e.run.named == nm and matches_output(e.run.output, out_nm)
        ]  # fmt: skip
        matched_emitted.update(matched_idx)
        matched = [realized[i] for i in matched_idx]
        if not matched:
            fail("op", nm, f"operation {nm!r} missing from emitted schedule")
            continue
        src_m = (
            [e for e in src_runs if e.run.named == nm and matches_output(e.run.output, out_nm)]
            if source is not None else []
        )  # fmt: skip
        is_mc = bool(src_m) and needs_hbm_multicast(src_m[0].run, ch, src_layouts)
        exp_m = choose_method(src_m[0].run, ch, len(op.legal_units) == 2) if src_m else None
        mc_ops: dict[str, tuple[sc.Operand, ...]] = {}
        if is_mc:
            dst_reg = isinstance(src_layouts.get(out_nm), TrfTensor | VrfTensor)
            mc_v, mc_idx, mc_ops = verify_hbm_multicast(
                nm, matched, realized, emitted_layouts, dst_reg
            )
            violations.extend(mc_v)
            matched_emitted.update(mc_idx)
        op_exp = OpExpectation(
            nm, dec.shift, op.inner_shift, ch.hoisted, ch.unit, exp_m, is_mc, mc_ops
        )
        for entry in matched:
            m = entry.run.method
            if isinstance(m, sc.DirectMethod | sc.SwitchMethod) and m.tu != ch.unit:
                fail("unit", nm, f"unit mismatch for {nm!r}: {m.tu} != {ch.unit}")
        if dec.shift > 0 and (op.inner_shift or has_loop):
            r_sh = max(
                (
                    d[2]
                    for e in matched
                    for c in st.flatten_sequence(e.mapping.sequence)
                    if (d := st.decode_loop(c)) is not None
                ),
                default=0,
            )
            if r_sh < dec.shift:
                fail("shift", nm, f"shift mismatch for {nm!r}: {r_sh} < {dec.shift}")
        if not src_m:
            continue
        src_g: set[tuple[GuardFrame, ...]] = {e.guards for e in src_m}
        got_g: set[tuple[GuardFrame, ...]] = {e.guards for e in matched}
        if got_g != src_g:
            fail("guard", nm, f"guard context mismatch for {nm!r}: {got_g} != {src_g}")
        allow_u = ch.hoisted or has_any_shift
        bad_got = [
            e.loops
            for e in matched
            if not any(match_path(e.loops, se.loops, ctx, allow_u) is not None for se in src_m)
        ]
        if bad_got:
            fail("loop", nm, f"loop path mismatch for {nm!r}: {bad_got[0]}")
            continue
        for gd in src_g:
            s_grp = [se for se in src_m if se.guards == gd]
            g_grp = [e for e in matched if e.guards == gd]
            s_sigs: dict[tuple[tuple[str, str], ...], int] = {}
            for se in s_grp:
                sig = loop_sig(se.loops)
                s_sigs[sig] = s_sigs.get(sig, 0) + 1
            steady: dict[tuple[tuple[str, str], ...], list[int]] = {}
            st_pairs: list[tuple[RealizedRun, RealizedRun, PathMatch]] = []
            extra: list[tuple[RealizedRun, RealizedRun, PathMatch, dict[str, int]]] = []
            for e in g_grp:
                hit: tuple[RealizedRun, PathMatch] | None = None
                for se in s_grp:
                    if (pm := match_path(e.loops, se.loops, ctx, False, False)) is not None:
                        hit = (se, pm)
                        break
                if hit is not None:
                    se, pm = hit
                    steady.setdefault(loop_sig(se.loops), []).append(pm.pp_count)
                    st_pairs.append((e, se, pm))
                    if (v := check_steady_run(e, se, pm, op_exp, ctx)) is not None:
                        violations.append(v)
                else:
                    for se in s_grp:
                        if (pm := match_path(e.loops, se.loops, ctx, allow_u, True)) is not None:
                            v, d_ats = check_extra_run(e, se, pm, op_exp, ctx)
                            extra.append((e, se, pm, d_ats))
                            if v is not None:
                                violations.append(v)
                            break
            for sig, cnt in s_sigs.items():
                pps = steady.get(sig, [])
                m_pp = max(pps, default=0)
                wt, need = sum(1 << (m_pp - k) for k in pps), cnt * (1 << m_pp)
                if (wt > need) if ch.hoisted else (wt != need):
                    fail("loop", nm, f"loop multiplicity mismatch for {nm!r}: {wt} != {need}")
            if not has_any_shift:
                if (not ch.hoisted and extra) or (ch.hoisted and len(g_grp) != len(s_grp)):
                    fail("loop", nm, f"extra occurrence for {nm!r}: {len(g_grp)} != {len(s_grp)}")
            elif not ch.hoisted:
                if any(
                    not any(isinstance(p, sc.At) for p in e.run.position) for e, _, _, _ in extra
                ):
                    fail("loop", nm, f"non-pipeline extra occurrence for {nm!r}")
                got_epis: Counter[tuple[int, ...]] = Counter()
                got_pros: Counter[tuple[int, ...]] = Counter()
                for _, _, pm, d_ats in extra:
                    steps = tuple(d_ats[df.var] for df in pm.dropped if df.var in d_ats)
                    negs = tuple(s for s in steps if s < 0)
                    if negs:
                        got_epis[negs] += 1
                    else:
                        got_pros[tuple(s for s in steps if s >= 0)] += 1
                req_epis = required_epilogues(st_pairs)
                if got_epis != req_epis:
                    msg = (
                        f"epilogue stage mismatch for {nm!r}: {dict(got_epis)} != {dict(req_epis)}"
                    )
                    fail("loop", nm, msg)
                req_pros = required_prologues(st_pairs, op_exp)
                if got_pros != req_pros:
                    msg = (
                        f"prologue stage mismatch for {nm!r}: {dict(got_pros)} != {dict(req_pros)}"
                    )
                    fail("loop", nm, msg)

    for idx, entry in enumerate(realized):
        if idx not in matched_emitted:
            fail("extra", entry.run.bind, f"unexpected emitted run '{entry.run.named}'")

    if source is not None:
        violations.extend(check_each_carries(emitted_eaches, src_eaches, ctx))
    if source is not None and not has_any_shift:
        for e in emitted_eaches:
            offs = {se.trip_offset for se in src_eaches if se.axis == e.axis}
            if offs and e.trip_offset not in offs:
                msg = f"trip_offset mismatch on {e.axis}: {e.trip_offset} not in {sorted(offs)}"
                fail("loop", e.axis, msg)
    return Violations(tuple(violations))
