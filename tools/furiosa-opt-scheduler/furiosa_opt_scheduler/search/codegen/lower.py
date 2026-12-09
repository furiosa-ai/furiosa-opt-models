"""Pass 1 lowering (Program + CutCandidates -> ScheduleBlock) and Pass 2 SSA/Mapping typechecker."""

from __future__ import annotations

import re
from collections.abc import Mapping as PyMapping, Sequence
from dataclasses import dataclass, field

from ...ir.program import Branch, Fold, Node, Op, Program, ShapeTemplate, Space, SsaError, Window
from ..space.cuts import CutCandidate, infer_rows
from . import algebra as alg


@dataclass(frozen=True, slots=True)
class ValueBinding:
    name: str
    mapping: alg.Mapping


@dataclass(slots=True)
class LowerState:
    program: Program
    chosen: PyMapping[str, str]
    by_op: dict[str, dict[str, CutCandidate]]
    order_rank: dict[str, int]
    edge_bridges: PyMapping[str, str]
    used_names: set[str] = field(default_factory=set)
    counter: int = 0

    def fresh(self, hint: str) -> str:
        base = safe_ident(hint)
        cand = base
        while cand in self.used_names:
            cand = f"{base}_{self.counter}"
            self.counter += 1
        self.used_names.add(cand)
        return cand


def safe_ident(raw: str) -> str:
    clean = re.sub(r"[^A-Za-z0-9]+", "_", raw).strip("_").lower()
    return f"v_{clean}" if (not clean or clean[0].isdigit()) else clean


def lower_op(
    st: LowerState, op: Op, env: dict[int, ValueBinding], out: list[alg.ScheduleStmt]
) -> None:
    if (cand := st.by_op.get(op.name, {}).get(st.chosen.get(op.name, ""))) is None:
        raise SsaError(f"missing chosen candidate for op {op.name!r}")
    seq = alg.SequenceMapping(max(1, cand.tile_rows), min(3, max(1, cand.buffering)))
    args: list[str] = []
    for port, vid in enumerate(op.inputs):
        if (src := env.get(vid)) is None:
            raise SsaError(f"op {op.name!r} references undefined value {vid}")
        if port < len(cand.in_cuts) and src.mapping != (
            in_m := alg.mapping_from_template(cand.in_cuts[port], seq)
        ):
            tr = alg.transfer_for_edge(src.mapping, in_m, st.edge_bridges.get(f"{op.name}:{port}"))
            c_bind = st.fresh(f"conv_{op.name}_{port}")
            out.append(alg.ConvertStmt(c_bind, in_m, tr, src.name))
            args.append(c_bind)
        else:
            args.append(src.name)
    out_tpl = cand.out_cuts[0] if cand.out_cuts else ShapeTemplate(Space.DM)
    out_m, bind = alg.mapping_from_template(out_tpl, seq), st.fresh(op.name)
    out.append(alg.RunStmt(bind, op.name, out_m, alg.method_from_candidate(op, cand), tuple(args)))
    for port, vid in enumerate(op.outputs):
        pm = (
            alg.mapping_from_template(cand.out_cuts[port], seq)
            if port < len(cand.out_cuts)
            else out_m
        )
        env[vid] = ValueBinding(bind, pm)


def lower_fold(
    st: LowerState, node: Fold, env: dict[int, ValueBinding], out: list[alg.ScheduleStmt]
) -> None:
    if not node.init or (init_v := env.get(node.init[0])) is None:
        raise SsaError(f"Fold {node.name!r} has missing or undefined carry init")
    idx_v, carry_v = st.fresh(f"i_{node.name}"), st.fresh(f"c_{node.name}")
    b_env = dict(env)
    b_env[node.carry_in[0]] = ValueBinding(carry_v, init_v.mapping)
    for k in range(1, len(node.init)):
        b_env[node.carry_in[k]] = env[node.init[k]]
    b_stmts: list[alg.ScheduleStmt] = []
    lower_nodes(st, node.body, b_env, b_stmts)
    if (c_res := b_env.get(node.carry_out[0])) is None:
        raise SsaError(f"Fold {node.name!r} carry_out {node.carry_out[0]} is undefined")
    res_nm = c_res.name
    if c_res.mapping != init_v.mapping:
        res_nm = st.fresh(f"conv_{node.name}_carry")
        tr = alg.transfer_for_edge(c_res.mapping, init_v.mapping, None)
        b_stmts.append(alg.ConvertStmt(res_nm, init_v.mapping, tr, c_res.name))
    body_blk = alg.ScheduleBlock(safe_ident(node.name), (), tuple(b_stmts), res_nm)
    bind = st.fresh(node.name)
    out.append(alg.EachStmt(bind, node.axis, node.count, init_v.name, idx_v, carry_v, body_blk))
    env[node.outputs[0]] = ValueBinding(bind, init_v.mapping)
    for k in range(1, len(node.outputs)):
        env[node.outputs[k]] = b_env[node.carry_out[k]]


def lower_nodes(
    st: LowerState, nodes: Sequence[Node], env: dict[int, ValueBinding], out: list[alg.ScheduleStmt]
) -> None:
    run_ops, fb = [], len(st.order_rank)

    def flush() -> None:
        for op in sorted(run_ops, key=lambda o: st.order_rank.get(o.name, fb)):
            lower_op(st, op, env, out)
        run_ops.clear()

    for node in nodes:
        if isinstance(node, Op):
            run_ops.append(node)
            continue
        flush()
        if isinstance(node, Fold):
            lower_fold(st, node, env, out)
        elif isinstance(node, Branch):
            arm = node.arms[node.active_arm if node.active_arm is not None else 0]
            lower_nodes(st, arm.body, env, out)
            for o_vid, a_vid in zip(node.outputs, arm.outputs, strict=True):
                if a_vid in env:
                    env[o_vid] = env[a_vid]
        elif isinstance(node, Window):
            for blk in (node.prologue, node.body, node.epilogue):
                lower_nodes(st, blk, env, out)
    flush()


def lower_to_schedule(
    program: Program,
    chosen: PyMapping[str, str],
    domains: PyMapping[str, Sequence[CutCandidate]],
    *,
    op_order: Sequence[str] | None = None,
    edge_bridges: PyMapping[str, str] | None = None,
) -> alg.ScheduleBlock:
    by_op = {nm: {c.name: c for c in cs} for nm, cs in domains.items()}
    rank = {nm: i for i, nm in enumerate(op_order or ())}
    st = LowerState(program, chosen, by_op, rank, edge_bridges or {})
    first_seq: dict[int, alg.SequenceMapping] = {}
    for op in program.active_ops():
        if (cand := by_op.get(op.name, {}).get(chosen.get(op.name, ""))) is not None:
            sq = alg.SequenceMapping(max(1, cand.tile_rows), min(3, max(1, cand.buffering)))
            for vid in op.inputs:
                first_seq.setdefault(vid, sq)
    produced: set[int] = set()
    used_ext: list[int] = list(program.inputs)
    seen_ext: set[int] = set(used_ext)

    def collect_ext(nodes: Sequence[Node]) -> None:
        for node in nodes:
            if isinstance(node, Op):
                for vid in node.inputs:
                    if vid not in produced and vid not in seen_ext:
                        used_ext.append(vid)
                        seen_ext.add(vid)
                produced.update(node.outputs)
            elif isinstance(node, Fold):
                for vid in node.init:
                    if vid not in produced and vid not in seen_ext:
                        used_ext.append(vid)
                        seen_ext.add(vid)
                produced.update(node.carry_in)
                collect_ext(node.body)
                produced.update(node.outputs)
            elif isinstance(node, Branch):
                arm = node.arms[node.active_arm if node.active_arm is not None else 0]
                collect_ext(arm.body)
                produced.update(node.outputs)
            elif isinstance(node, Window):
                for blk in (node.prologue, node.body, node.epilogue):
                    collect_ext(blk)
                produced.update(node.outputs)

    collect_ext(program.nodes)
    params, env = [], {}
    for vid in used_ext:
        ts = program.tensors.get(vid)
        pn = st.fresh(ts.name if ts is not None else f"in_{vid}")
        tpl = (
            ShapeTemplate(
                ts.space, ts.dtype, tuple(ts.axes.items()), (), 512, 256, False, ts.nbytes or None
            )
            if ts is not None
            else ShapeTemplate(Space.HBM)
        )
        sq = first_seq.get(vid, alg.SequenceMapping(infer_rows(ts), 1))
        pm = alg.mapping_from_template(tpl, sq)
        params.append(alg.ParamBinding(pn, pm))
        env[vid] = ValueBinding(pn, pm)
    stmts: list[alg.ScheduleStmt] = []
    lower_nodes(st, program.nodes, env, stmts)
    out_vid = program.outputs[-1] if program.outputs else None
    if out_vid is not None and out_vid in env:
        res = env[out_vid].name
    elif stmts or params:
        res = stmts[-1].bind if stmts else params[0].name
    else:
        raise SsaError(f"program {program.name!r} has no outputs or parameters")
    blk = alg.ScheduleBlock(safe_ident(program.name), tuple(params), tuple(stmts), res)
    return typecheck_schedule(blk)


def check_block(
    block: alg.ScheduleBlock, scope: dict[str, alg.Mapping], seen: set[str]
) -> alg.Mapping:
    if not block.fn_name:
        raise SsaError("ScheduleBlock.fn_name must be non-empty")
    for p in block.params:
        if not p.name or p.name in seen:
            raise SsaError(f"duplicate or empty parameter binding: {p.name!r}")
        alg.validate_mapping(p.mapping)
        seen.add(p.name)
        scope[p.name] = p.mapping
    for stmt in block.stmts:
        if not stmt.bind or stmt.bind in seen:
            raise SsaError(f"duplicate or empty SSA binding: {stmt.bind!r}")
        match stmt:
            case alg.RunStmt(bind, op, mapping, _, args):
                if not op or any(a not in scope for a in args):
                    bad = next((a for a in args if a not in scope), op)
                    raise SsaError(f"RunStmt {bind!r} ({op}) invalid op or undefined arg {bad!r}")
                alg.validate_mapping(mapping)
                seen.add(bind)
                scope[bind] = mapping
            case alg.ConvertStmt(bind, to_m, tr, arg):
                if arg not in scope:
                    raise SsaError(f"ConvertStmt {bind!r} uses undefined binding {arg!r}")
                alg.validate_mapping(to_m)
                if tr == alg.Transfer.Noop and scope[arg] != to_m:
                    raise SsaError(f"ConvertStmt {bind!r}: Transfer.Noop rejected on mismatch")
                seen.add(bind)
                scope[bind] = to_m
            case alg.EachStmt(bind, axis, count, init, idx_v, carry_v, body):
                if not axis or count < 1 or init not in scope:
                    raise SsaError(f"EachStmt {bind!r} invalid header or undefined init {init!r}")
                if (
                    not idx_v
                    or not carry_v
                    or idx_v == carry_v
                    or ({idx_v, carry_v} & (seen | {bind}))
                ):
                    raise SsaError(f"EachStmt {bind!r}: duplicate or invalid loop variables")
                seen.update((idx_v, carry_v))
                inner = dict(scope)
                inner[carry_v] = scope[init]
                res_m = check_block(body, inner, seen)
                seen.add(bind)
                scope[bind] = res_m
    if block.result not in scope:
        raise SsaError(f"ScheduleBlock {block.fn_name!r}: result {block.result!r} is not in scope")
    return scope[block.result]


def typecheck_schedule(block: alg.ScheduleBlock) -> alg.ScheduleBlock:
    check_block(block, {}, set())
    return block


def infer_result_mapping(block: alg.ScheduleBlock) -> alg.Mapping:
    return check_block(block, {}, set())
