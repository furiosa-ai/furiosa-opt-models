"""Per-operation realization checks: loop paths, exact positions, shifts, and exact epilogues."""

from __future__ import annotations

from ...ir import schedule as sc
from . import stages as st
from .collect import LoopFrame, RealizedRun, Violation
from .header import OpExpectation, RealizeContext, check_op_header, op_matches
from .stages import FramePair, PathMatch, StageContext, required_epilogues, required_prologues

__all__ = [
    "FramePair", "OpExpectation", "PathMatch", "RealizeContext",
    "check_extra_run", "check_steady_run", "match_path", "op_matches",
    "required_epilogues", "required_prologues",
]  # fmt: skip


def match_path(
    got: tuple[LoopFrame, ...], src: tuple[LoopFrame, ...], ctx: RealizeContext,
    allow_u: bool, allow_t: bool = True,
) -> PathMatch | None:  # fmt: skip
    """Aligns emitted `got` loop frames against `src` frames using assignment-derived `drain`."""
    idx, pp_n = 0, 0
    pairs, dropped, elided = list[FramePair](), list[LoopFrame](), set[str]()
    for sf in src:
        if idx < len(got):
            gf = got[idx]
            is_pp = sf.tile is None and ctx.has_inner_shift and gf.tile == 2
            tile_ok = (gf.tile is None or is_pp) if sf.tile is None else gf.tile is not None
            same = gf.axis == sf.axis and gf.count == sf.count and tile_ok
            if same and gf.trip_offset == sf.trip_offset - sf.drain:
                pairs.append(FramePair(gf, sf, is_pp))
                pp_n += int(is_pp)
                idx += 1
                continue
        if sf.tile is None:
            if not allow_u:
                return None
            dropped.append(sf)
        elif sf.axis in ctx.got_ax:
            if not allow_t:
                return None
            dropped.append(sf)
        else:
            elided.add(sf.var)
    pm = PathMatch(tuple(pairs), tuple(dropped), frozenset(elided), pp_n)
    return pm if idx == len(got) else None


def allowed_shifts(
    pairs: tuple[FramePair, ...], src: RealizedRun,
    op_exp: OpExpectation, ctx: RealizeContext,
) -> tuple[dict[str, frozenset[int]], int]:  # fmt: skip
    """Computes legal `Index.shift` values for every matched loop frame and owner index."""
    src_sh = {p.var: p.shift for p in src.run.position if isinstance(p, sc.Index)}
    out: dict[str, frozenset[int]] = {}
    last = len(pairs) - 1
    own_idx = (
        last
        if op_exp.inner_shift
        else next(
            (
                k
                for k, fp in enumerate(pairs)
                if (lp := ctx.loop_plans.get(fp.src.tree_path)) is not None
                and src.run.bind in lp.shifted_ops
            ),
            0,
        )  # fmt: skip
    )
    for idx, fp in enumerate(pairs):
        base = src_sh.get(fp.src.var, 0)
        is_own = idx == own_idx
        if fp.is_pp:
            vals = (
                {op_exp.shift, op_exp.shift + 1}
                if op_exp.inner_shift and idx == last and op_exp.shift > 0
                else {base, base + 1}
            )
        elif is_own:
            vals = (
                {base}
                if op_exp.shift == 0
                else {base, op_exp.shift if base == 0 else base + op_exp.shift}
            )
        elif op_exp.inner_shift and idx == 0 and ctx.max_outer_shift > 0:
            vals = {base, max(1, base)}
        else:
            vals = {base}
        out[fp.got.var] = frozenset(vals)
    return out, own_idx


def check_steady_run(
    entry: RealizedRun, src: RealizedRun, pm: PathMatch,
    op_exp: OpExpectation, ctx: RealizeContext,
) -> Violation | None:  # fmt: skip
    """Verifies header, exact full position tuple, operand stages, and legal shifts."""
    if (err := check_op_header(entry, src, op_exp, ctx)) is not None:
        return err
    if err := st.check_operand_stages(entry, src, StageContext(pm.pairs, (), {}), op_exp, ctx):
        return err
    nm, g_pos = op_exp.named, entry.run.position
    pos_site, sh_site = f"realization.position.{nm}", f"realization.shift.{nm}"
    src_to_got = {fp.src.var: fp.got.var for fp in pm.pairs}
    allowed, own_idx = allowed_shifts(pm.pairs, src, op_exp, ctx)
    indexed = src.run.call is not None and src.run.call.endswith("_at")
    kept_src = tuple(
        sc.At(step=p.shift)
        if (indexed and isinstance(p, sc.Index) and p.var in pm.elided_vars)
        else p  # fmt: skip
        for p in src.run.position
        if indexed or not (isinstance(p, sc.Index) and p.var in pm.elided_vars)
    )
    if not kept_src and src.run.position and pm.elided_vars:
        return (
            None
            if g_pos in ((sc.At(step=0),), ())
            else Violation(f"position mismatch for {nm!r}: {g_pos}", pos_site)
        )
    if len(g_pos) == len(kept_src) + 1 and op_exp.shift > 0 and isinstance(g_pos[-1], sc.Index):
        sh_var = pm.pairs[own_idx].got.var
        seen = {src_to_got.get(p.var, p.var) for p in kept_src if isinstance(p, sc.Index)}
        if g_pos[-1].var == sh_var and sh_var not in seen:
            if g_pos[-1].shift not in allowed.get(sh_var, frozenset()):
                msg = f"shift mismatch for {nm!r} on {sh_var}: {g_pos[-1].shift}"
                return Violation(msg, sh_site)
            g_pos = g_pos[:-1]
    if len(g_pos) != len(kept_src):
        return Violation(f"position mismatch for {nm!r}: {entry.run.position}", pos_site)
    for gp, sp in zip(g_pos, kept_src, strict=True):
        if isinstance(sp, sc.At):
            if gp != sp:
                return Violation(f"position mismatch for {nm!r}: {gp} != {sp}", pos_site)
            continue
        exp_var = src_to_got.get(sp.var, sp.var)
        if not isinstance(gp, sc.Index) or gp.var != exp_var:
            return Violation(f"position mismatch for {nm!r}: {gp} != Index({exp_var!r})", pos_site)
        if gp.shift not in (vals := allowed.get(exp_var, frozenset({sp.shift}))):
            msg = f"shift mismatch for {nm!r} on {exp_var}: {gp.shift} not in {sorted(vals)}"
            return Violation(msg, sh_site)
    return None


def check_extra_run(
    entry: RealizedRun, src: RealizedRun, pm: PathMatch,
    op_exp: OpExpectation, ctx: RealizeContext,
) -> tuple[Violation | None, dict[str, int]]:  # fmt: skip
    """Verifies header, exact full position length/coords, `At` bounds, and operand stages."""
    if (err := check_op_header(entry, src, op_exp, ctx)) is not None:
        return err, {}
    nm, g_pos = op_exp.named, entry.run.position
    pos_site, sh_site = f"realization.position.{nm}", f"realization.shift.{nm}"
    src_to_got = {fp.src.var: fp.got.var for fp in pm.pairs}
    allowed, own_idx = allowed_shifts(pm.pairs, src, op_exp, ctx)
    indexed = src.run.call is not None and src.run.call.endswith("_at")
    kept_src = tuple(
        sc.At(step=p.shift)
        if (indexed and isinstance(p, sc.Index) and p.var in pm.elided_vars)
        else p  # fmt: skip
        for p in src.run.position
        if indexed or not (isinstance(p, sc.Index) and p.var in pm.elided_vars)
    )
    drop_vars = {df.var for df in pm.dropped}
    lo_st, hi_st = -ctx.max_shift, max(1, ctx.max_shift)
    dropped_ats: dict[str, int] = {}

    def bad_at(gp: sc.Position) -> Violation | None:
        if not isinstance(gp, sc.At) or gp.step < lo_st or gp.step >= hi_st:
            return Violation(f"pipeline step out of range for {nm!r}: {gp}", pos_site)
        return None

    def check_pair(gp: sc.Position, sp: sc.Position, pipe_drop: set[str]) -> Violation | None:
        if isinstance(sp, sc.At):
            return None if gp == sp else Violation(f"position mismatch for {nm!r}: {gp}", pos_site)
        if sp.var in pipe_drop:
            if (v := bad_at(gp)) is not None:
                return v
            assert isinstance(gp, sc.At)
            dropped_ats[sp.var] = gp.step
            return None
        exp_var = src_to_got.get(sp.var, sp.var)
        if not isinstance(gp, sc.Index) or gp.var != exp_var:
            return Violation(f"position mismatch for {nm!r}: {gp} != {sp}", pos_site)
        if gp.shift not in (vals := allowed.get(exp_var, frozenset({sp.shift}))):
            msg = f"shift mismatch for {nm!r} on {exp_var}: {gp.shift} not in {sorted(vals)}"
            return Violation(msg, sh_site)
        return None

    if op_exp.hoisted:
        has_u = any(d.tile is None for d in pm.dropped)
        if has_u and g_pos in ((sc.At(step=0),), (sc.At(step=-1),)):
            step_val = g_pos[0].step if isinstance(g_pos[0], sc.At) else 0
            for d in pm.dropped:
                dropped_ats[d.var] = step_val
            st_ctx = StageContext(pm.pairs, pm.dropped, dropped_ats)
            return st.check_operand_stages(entry, src, st_ctx, op_exp, ctx), dropped_ats
        h_drop = {d.var for d in pm.dropped if d.tile is not None}
        u_drop = drop_vars - h_drop
        exp_src = tuple(
            sc.At(step=p.shift) if (indexed and isinstance(p, sc.Index) and p.var in h_drop) else p
            for p in kept_src if indexed or not (isinstance(p, sc.Index) and p.var in h_drop)
        )  # fmt: skip
        if len(g_pos) != len(exp_src):
            return Violation(f"position mismatch for {nm!r}: {g_pos}", pos_site), {}
        for gp, sp in zip(g_pos, exp_src, strict=True):
            if (v := check_pair(gp, sp, u_drop)) is not None:
                return v, {}
        st_ctx = StageContext(pm.pairs, pm.dropped, dropped_ats)
        return st.check_operand_stages(entry, src, st_ctx, op_exp, ctx), dropped_ats
    has_outer = any(f.tile is None for f in (*(fp.src for fp in pm.pairs), *pm.dropped))
    hoist_drop = (
        {df.var for df in pm.dropped if df.tile is not None}
        if (not op_exp.inner_shift and op_exp.shift > 0 and has_outer)
        else set[str]()
    )
    pipe_drop = drop_vars - hoist_drop
    base_src = tuple(p for p in kept_src if not (isinstance(p, sc.Index) and p.var in hoist_drop))
    present_pipe = {p.var for p in base_src if isinstance(p, sc.Index) and p.var in pipe_drop}
    missing_pipe = [df.var for df in pm.dropped if df.var in (pipe_drop - present_pipe)]
    prepends = len(missing_pipe)
    if (
        len(g_pos) == prepends + len(base_src) + 1
        and op_exp.shift > 0
        and pm.pairs
        and isinstance(g_pos[-1], sc.Index)
    ):
        sh_var = pm.pairs[own_idx].got.var
        seen = {src_to_got.get(p.var, p.var) for p in base_src if isinstance(p, sc.Index)}
        if g_pos[-1].var == sh_var and sh_var not in seen:
            if g_pos[-1].shift not in allowed.get(sh_var, frozenset()):
                msg = f"shift mismatch for {nm!r} on {sh_var}: {g_pos[-1].shift}"
                return Violation(msg, sh_site), {}
            g_pos = g_pos[:-1]
    if len(g_pos) != prepends + len(base_src):
        return Violation(f"position mismatch for {nm!r}: {entry.run.position}", pos_site), {}
    for var, gp in zip(missing_pipe, g_pos[:prepends], strict=True):
        if (v := bad_at(gp)) is not None:
            return v, {}
        assert isinstance(gp, sc.At)
        dropped_ats[var] = gp.step
    for gp, sp in zip(g_pos[prepends:], base_src, strict=True):
        if (v := check_pair(gp, sp, pipe_drop)) is not None:
            return v, {}
    st_ctx = StageContext(pm.pairs, pm.dropped, dropped_ats)
    return st.check_operand_stages(entry, src, st_ctx, op_exp, ctx), dropped_ats
