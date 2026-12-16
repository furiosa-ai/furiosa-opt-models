"""Per-run header verification: op, call, leaf, type_args, method, and ordered operands."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

from ...ir import schedule as sc
from ...ir.schedule.layout import rewrite_tile
from ...ir.work import ComputeUnit
from ..solver.synthesize.project import unpack_names
from .collect import LoopFrame, RealizedRun, Violation
from .drain import LoopPlan

__all__ = [
    "OpExpectation", "RealizeContext", "check_op_header", "match_operand_tags", "match_suffix",
    "op_matches", "operand_aliases", "operand_matches",
]  # fmt: skip

SYNTH_TAGS = frozenset({"next", "init", "last", "a", "b"})


@dataclass(frozen=True, slots=True)
class RealizeContext:
    """Shared schedule-level parameters for per-operation realization checks."""

    got_ax: frozenset[str]
    exp_tiles: Mapping[str, frozenset[int]]
    max_shift: int
    has_inner_shift: bool
    max_outer_shift: int
    aliases: Mapping[str, frozenset[str]] = field(default_factory=dict[str, frozenset[str]])
    loop_plans: Mapping[tuple[int, ...], LoopPlan] = field(
        default_factory=dict[tuple[int, ...], LoopPlan]
    )


@dataclass(frozen=True, slots=True)
class OpExpectation:
    """Per-operation assignment contract checked against emitted runs."""

    named: str
    shift: int
    inner_shift: bool
    hoisted: bool
    unit: ComputeUnit = ComputeUnit.MAIN
    method: sc.ExecMethod | None = None
    hbm_multicast: bool = False
    mc_operands: Mapping[str, tuple[sc.Operand, ...]] = field(
        default_factory=dict[str, tuple[sc.Operand, ...]]
    )


def op_matches(
    got_op: str, src_op: str, src_loops: tuple[LoopFrame, ...],
    exp_tiles: Mapping[str, frozenset[int]],
) -> bool:  # fmt: skip
    """Returns `True` iff `got_op` equals `src_op` or a tile-rescaled rewrite of `src_op`."""
    if got_op == src_op:
        return True
    tiled = tuple(
        (sf.tile, sf.tile_axis, exp_tiles.get(sf.axis, frozenset()))
        for sf in src_loops
        if sf.tile is not None
    )
    if not tiled:
        return False
    cur = {src_op}
    for base, t_ax, choices in tiled:
        cur = cur | {rewrite_tile(text, tile, base, t_ax) for text in cur for tile in choices}
    return got_op in cur


def operand_aliases(source: sc.ScheduleIr) -> dict[str, frozenset[str]]:
    """Computes legal carry/init/result/bind/hoisted-carry operand aliases from `source`."""
    adj: dict[str, set[str]] = {}

    def link(src: str, dst: str) -> None:
        if src and dst:
            adj.setdefault(src, {src}).add(dst)

    def walk(steps: tuple[sc.Step, ...], enclosing: tuple[sc.Each, ...]) -> None:
        for s in steps:
            if isinstance(s, sc.Run):
                link(s.bind, s.output)
                link(s.output, s.bind)
            elif isinstance(s, sc.Each):
                c_t, i_t = unpack_names(s.carry), unpack_names(s.init)
                r_t, b_t = unpack_names(s.result), unpack_names(s.bind)
                for c in c_t:
                    for dst in (*i_t, *r_t, *b_t):
                        link(c, dst)
                for b in b_t:
                    for dst in r_t:
                        link(b, dst)
                last_run = next((x for x in reversed(s.body) if isinstance(x, sc.Run)), None)
                if not r_t and last_run is not None:
                    for b in b_t:
                        link(b, last_run.bind)
                for child in s.body:
                    if isinstance(child, sc.Run):
                        if len(child.operands) == 1 and child.operands[0].name == s.carry:
                            for c in c_t:
                                link(c, child.bind)
                        if (
                            child.bind == s.result
                            and len(child.operands) == 2
                            and child.operands[1].name == s.carry
                        ):
                            src_o = child.operands[0].name
                            for b in (*b_t, *r_t):
                                link(b, src_o)
                            for enc in (*enclosing, s):
                                for dst in (*unpack_names(enc.bind), *unpack_names(enc.result)):
                                    link(src_o, dst)
                            link(src_o, "layer_out")
                walk(s.body, (*enclosing, s))
            else:
                walk(s.then_body, enclosing)
                walk(s.else_body, enclosing)

    walk(source.body, ())
    return {k: frozenset(v) for k, v in adj.items()}


def match_suffix(actual: str, base: str) -> tuple[str, ...] | None:
    """Returns legal pipeline suffix tags of `actual` beyond `base`, or `None`."""
    if actual == base:
        return ()
    if not actual.startswith(f"{base}_"):
        return None
    tags = tuple(actual[len(base) + 1 :].split("_"))
    ok = all(
        t in SYNTH_TAGS
        or t.isdigit()
        or (len(t) >= 2 and t[0] == "p" and t[1:].isdigit() and int(t[1:]) >= 1)
        for t in tags
    )
    return tags if ok else None


def match_operand_tags(
    got_name: str, src_name: str, aliases: Mapping[str, frozenset[str]]
) -> tuple[str, tuple[str, ...]] | None:
    """Matches `got_name` against `src_name` (or carry alias), returning `(base, tags)`."""
    bases = aliases.get(src_name, frozenset({src_name}))
    if src_name.endswith("_next"):
        bases = bases | {src_name.removesuffix("_next")}
    best: tuple[str, tuple[str, ...]] | None = None
    for base in sorted(bases, key=len, reverse=True):
        if (tags := match_suffix(got_name, base)) is not None and (
            best is None or len(tags) < len(best[1])
        ):
            best = (base, tags)
    return best


def operand_matches(got_name: str, src_name: str, aliases: Mapping[str, frozenset[str]]) -> bool:
    """Checks `got_name` matches `src_name` (or its legal carry alias) with pipeline suffixes."""
    return match_operand_tags(got_name, src_name, aliases) is not None


def check_op_header(
    entry: RealizedRun, src: RealizedRun, op_exp: OpExpectation, ctx: RealizeContext
) -> Violation | None:
    """Verifies op, call, leaf, type_args, method, outputs, and ordered operands against `src`."""
    named, gr, sr = op_exp.named, entry.run, src.run
    op_ok = op_matches(gr.op, sr.op, src.loops, ctx.exp_tiles) or (
        op_exp.hbm_multicast and gr.op_kind is sc.OpKind.TRANSFER
    )
    if not op_ok:
        msg = f"op mismatch for {named!r}: {gr.op!r} != {sr.op!r}"
        return Violation(msg, f"realization.op.{named}")
    if gr.call != sr.call:
        msg = f"call mismatch for {named!r}: {gr.call!r} != {sr.call!r}"
        return Violation(msg, f"realization.call.{named}")
    if gr.leaf != sr.leaf:
        msg = f"leaf mismatch for {named!r}: {gr.leaf!r} != {sr.leaf!r}"
        return Violation(msg, f"realization.leaf.{named}")
    targs_skip = gr.synthesized_dst and not gr.type_args
    if not targs_skip and (
        len(gr.type_args) != len(sr.type_args)
        or any(
            not op_matches(ga, sa, src.loops, ctx.exp_tiles)
            for ga, sa in zip(gr.type_args, sr.type_args, strict=True)
        )
    ):
        msg = f"type_args mismatch for {named!r}: {gr.type_args!r} != {sr.type_args!r}"
        return Violation(msg, f"realization.type_args.{named}")
    if op_exp.method is not None:
        exp_m = op_exp.method
    else:
        match sr.method:
            case sc.DirectMethod():
                exp_m = sc.DirectMethod(tu=op_exp.unit)
            case sc.SwitchMethod(switch=sw):
                exp_m = sc.SwitchMethod(tu=op_exp.unit, switch=sw)
            case other:
                exp_m = other
    if gr.method != exp_m:
        msg = f"method mismatch for {named!r}: {gr.method} != {exp_m}"
        return Violation(msg, f"realization.method.{named}")
    if len(gr.outputs) != len(sr.outputs):
        msg = f"outputs count mismatch for {named!r}: {len(gr.outputs)} != {len(sr.outputs)}"
        return Violation(msg, f"realization.outputs.{named}")
    for idx, (go_nm, so_nm) in enumerate(zip(gr.outputs, sr.outputs, strict=True)):
        base_o = so_nm.removesuffix("_next")
        if match_suffix(go_nm, so_nm) is None and match_suffix(go_nm, base_o) is None:
            msg = f"output mismatch for {named!r}[{idx}]: {go_nm!r} != {so_nm!r}"
            return Violation(msg, f"realization.outputs.{named}")
    if not gr.outputs:
        base_b = sr.bind.removesuffix("_next")
        if match_suffix(gr.bind, sr.bind) is None and match_suffix(gr.bind, base_b) is None:
            msg = f"bind mismatch for {named!r}: {gr.bind!r} != {sr.bind!r}"
            return Violation(msg, f"realization.outputs.{named}")
        if sr.bind == sr.output and gr.bind != gr.output:
            msg = f"bind/output mismatch for {named!r}: {gr.bind!r} != {gr.output!r}"
            return Violation(msg, f"realization.outputs.{named}")
    eff_ops = op_exp.mc_operands.get(gr.bind, gr.operands)
    if len(eff_ops) != len(sr.operands):
        msg = f"operand count mismatch for {named!r}: {len(eff_ops)} != {len(sr.operands)}"
        return Violation(msg, f"realization.operands.{named}")
    for idx, (go, so) in enumerate(zip(eff_ops, sr.operands, strict=True)):
        if go.access != so.access:
            msg = f"operand access mismatch for {named!r}[{idx}]: {go.access} != {so.access}"
            return Violation(msg, f"realization.operands.{named}")
        if not operand_matches(go.name, so.name, ctx.aliases):
            msg = f"operand mismatch for {named!r}[{idx}]: {go.name!r} != {so.name!r}"
            return Violation(msg, f"realization.operands.{named}")
    return None
