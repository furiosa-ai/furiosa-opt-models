"""Loop-as-mapping: cross-op tile-loop fusion and modulo-scheduled rotated wave pipelines."""

from __future__ import annotations

import math
from collections.abc import Sequence

from ...ir import program as pr
from ...ir.program import AxisCut, Engine, Op, OpRole, Program, ShapeTemplate, Space
from ...machine.spec import Machine
from .cuts import CutCandidate, Step
from .layout import infer_rows


def _region_op_runs(nodes: Sequence[pr.Node]) -> list[list[Op]]:
    runs: list[list[Op]] = []
    cur: list[Op] = []
    for n in nodes:
        if isinstance(n, Op):
            cur.append(n)
            continue
        if cur:
            runs.append(cur)
            cur = []
        if isinstance(n, pr.Fold):
            runs.extend(_region_op_runs(n.body))
        elif isinstance(n, pr.Branch):
            for a in n.arms:
                runs.extend(_region_op_runs(a.body))
        elif isinstance(n, pr.Window):
            for part in (n.prologue, n.body, n.epilogue):
                runs.extend(_region_op_runs(part))
    if cur:
        runs.append(cur)
    return runs


def detect_tile_chains(program: Program) -> list[tuple[Op, ...]]:
    """Detect consecutive tile-compatible single-consumer producer->consumer SSA chains."""
    ext_outs = set(program.outputs)
    chains: list[tuple[Op, ...]] = []
    for run in _region_op_runs(program.nodes):
        if len(run) < 2:
            continue
        cons: dict[int, list[Op]] = {}
        for o in run:
            for v in o.inputs:
                cons.setdefault(v, []).append(o)
        used: set[str] = set()

        def _sole(op: Op, cmap: dict[int, list[Op]] = cons) -> Op | None:
            if not op.outputs or op.outputs[0] in ext_outs:
                return None
            cs = cmap.get(op.outputs[0], ())
            return (
                cs[0]
                if (len(cs) == 1 and cs[0].inputs and cs[0].inputs[0] == op.outputs[0])
                else None
            )

        for op in run:
            if op.name in used or op.role != OpRole.PROJ or op.shape is None:
                continue
            nxt = _sole(op)
            if nxt is None or nxt.name in used:
                continue
            dn = _sole(nxt) if nxt.role == OpRole.ACT else nxt
            if (
                dn is not None
                and dn.name not in used
                and dn.role == OpRole.PROJ
                and dn.shape is not None
                and dn.shape.m == op.shape.m
                and dn.shape.groups == op.shape.groups
            ):
                ch = (op, nxt, dn) if nxt.role == OpRole.ACT else (op, dn)
                chains.append(ch)
                used.update(o.name for o in ch)

        for op in run:
            if op.name in used or op.role not in (OpRole.ADD, OpRole.VE, OpRole.NORM):
                continue
            seq = [op]
            cur = op
            while (nxt := _sole(cur)) is not None and nxt.name not in used:
                ok_edge = (
                    (cur.role in (OpRole.ADD, OpRole.VE) and nxt.role == OpRole.NORM)
                    or (cur.role == OpRole.NORM and nxt.role in (OpRole.QUANT, OpRole.PROJ))
                    or (cur.role == OpRole.QUANT and nxt.role == OpRole.PROJ)
                )
                if not ok_edge:
                    break
                seq.append(nxt)
                cur = nxt
                if cur.role == OpRole.PROJ:
                    break
            if len(seq) >= 2 and seq[-1].role == OpRole.PROJ:
                chains.append(tuple(seq))
                used.update(o.name for o in seq)
    return chains


def _with_pipe(tpl: ShapeTemplate, buf: int, waves: int) -> ShapeTemplate:
    ring_b = (
        min(tpl.nbytes, buf * max(32, math.ceil(tpl.nbytes / max(1, waves))))
        if tpl.nbytes > 0
        else 0
    )
    cuts = (*tuple(c for c in tpl.cuts if c.level != "time"), AxisCut("TilePipe", buf, "time"))
    return ShapeTemplate(
        Space.DM, tpl.dtype, tpl.dims, cuts, tpl.active_slices, tpl.run_bytes, False, ring_b or None
    )


def _split_proj(
    base: CutCandidate, waves: int, *, early_out: bool, save_us: float
) -> tuple[tuple[Step, ...], int]:
    """Split a contraction candidate into tile-0 prologue and overlapped pipelined body."""
    by_n = {
        k: (
            sum(s.us for s in base.steps if s.engine == Engine.DMA and s.name == k),
            sum(s.hbm_bytes for s in base.steps if s.engine == Engine.DMA and s.name == k),
        )
        for k in ("w_dma", "a_dma", "o_store")
    }
    sub_u, main_u = base.engine_us(Engine.SUB), max(0.1, base.engine_us(Engine.MAIN) - save_us)
    f0, f1 = 1.0 / waves, (waves - 1.0) / waves
    st: list[Step] = []
    pro_d: list[int] = []
    body_d: list[int] = []
    for nm, port in (("w_dma", (1,)), ("a_dma", (0,))):
        du, hb = by_n[nm]
        if du > 0.0:
            b0 = math.ceil(hb * f0)
            st.append(Step(f"{nm}_pro", Engine.DMA, du * f0, (), port, hbm_bytes=b0))
            pro_d.append(len(st) - 1)
            st.append(
                Step(
                    f"{nm}_body", Engine.DMA, du * f1, (pro_d[-1],), port, hbm_bytes=max(0, hb - b0)
                )
            )
            body_d.append(len(st) - 1)
    if sub_u > 0.0:
        st.append(Step("sto_pro", Engine.SUB, sub_u * f0, tuple(pro_d), (1,)))
        pro_d.append(len(st) - 1)
        st.append(Step("sto_body", Engine.SUB, sub_u * f1, tuple(body_d), (1,)))
        body_d.append(len(st) - 1)
    mp = (0, 1) if len(base.in_cuts) >= 2 else (0,)
    st.append(Step("mac_pro", Engine.MAIN, main_u * f0, tuple(pro_d), mp))
    i_mp = len(st) - 1
    st.append(Step("mac_body", Engine.MAIN, main_u * f1, (i_mp, *body_d), mp))
    i_mb = len(st) - 1
    oi = i_mp if early_out else i_mb
    if by_n["o_store"][0] > 0.0:
        st.append(
            Step(
                "o_store", Engine.DMA, by_n["o_store"][0], (i_mb,), (), hbm_bytes=by_n["o_store"][1]
            )
        )
        oi = len(st) - 1
    return tuple(st), oi


def _pick_base(
    cands: Sequence[CutCandidate], topo: str, *, dm_out: bool, dm_in: bool
) -> CutCandidate | None:
    def _filt(allowed: tuple[str, ...]) -> list[CutCandidate]:
        return [
            c
            for c in cands
            if c.topology in allowed
            and c.loop_mode == "sequential"
            and (not dm_out or (c.out_cuts and c.out_cuts[0].space == Space.DM))
            and (not dm_in or (c.in_cuts and c.in_cuts[0].space == Space.DM))
        ]

    pool = _filt((topo,)) or _filt((topo, "", "repl"))
    return min(pool, key=lambda c: (c.cp_us(), c.sram_pages, c.name)) if pool else None


def _build_chain_mode(
    chain: tuple[Op, ...],
    bases: Sequence[CutCandidate],
    waves: int,
    lmode: str,
    buf: int,
    m: Machine,
) -> list[tuple[str, CutCandidate]] | None:
    tag = "rot" if lmode == "rotated_pipe" else "tfuse"
    cap, fac = (0.10, 0.5) if lmode == "rotated_pipe" else (0.05, 0.25)
    built: list[tuple[str, CutCandidate]] = []
    prev_pipe: ShapeTemplate | None = None
    for i, (op, b) in enumerate(zip(chain, bases, strict=True)):
        sram = b.sram_pages + max(0, buf - b.buffering)
        if sram > m.sram_pages:
            return None
        in_c = (prev_pipe, *b.in_cuts[1:]) if (prev_pipe and b.in_cuts) else b.in_cuts
        is_mid = i < len(chain) - 1
        pipe_out = _with_pipe(b.out_cuts[0], buf, waves) if (is_mid and b.out_cuts) else None
        out_c = (pipe_out, *b.out_cuts[1:]) if pipe_out is not None else b.out_cuts
        if op.role == OpRole.PROJ:
            save = min(cap * b.engine_us(Engine.MAIN), (waves - 1) * fac * m.tu_start_us)
            steps, oi = _split_proj(b, waves, early_out=is_mid, save_us=save)
        else:
            mu = max(0.1, b.engine_us(Engine.MAIN) - 0.5 * m.tu_start_us)
            ip = tuple(range(len(op.inputs)))
            steps = (
                Step(f"{op.role.value}_pro", Engine.MAIN, mu / waves, (), ip),
                Step(f"{op.role.value}_body", Engine.MAIN, mu * (waves - 1) / waves, (0,), ip),
            )
            oi = 0 if is_mid else 1
        cn = f"{b.name}_{tag}_b{buf}"
        c_obj = CutCandidate(
            cn,
            op.name,
            in_c,
            out_c,
            steps,
            tuple(oi for _ in out_c),
            sram,
            b.trf_kib,
            b.vrf_kib,
            b.tile_rows,
            buf,
            f"{b.policy_key}_{tag}_b{buf}",
            b.topology,
            "generated",
            lmode,
        )
        built.append((op.name, c_obj))
        prev_pipe = pipe_out
    return built


def add_loop_fused_candidates(
    program: Program, raw_map: dict[str, list[CutCandidate]], machine: Machine
) -> None:
    """Append tile_fused (buf=2) and rotated_pipe (buf=3) candidates for detected SSA chains."""
    for chain in detect_tile_chains(program):
        first, last = chain[0], chain[-1]
        if first.role == OpRole.PROJ and first.shape is not None:
            waves = first.shape.groups if first.shape.groups > 1 else math.ceil(first.shape.m / 64)
        else:
            ts = program.tensors.get(first.outputs[0]) if first.outputs else None
            waves = max(1, math.ceil(infer_rows(ts) / 64))
        if waves < 2:
            continue
        is_mlp = first.role == OpRole.PROJ and last.role == OpRole.PROJ
        modes = [("tile_fused", 2)] + ([("rotated_pipe", 3)] if (is_mlp and waves >= 3) else [])
        topos = sorted(
            {c.topology for c in raw_map[first.name]} & {c.topology for c in raw_map[last.name]}
        )
        for topo in topos:
            opt = [
                _pick_base(raw_map[o.name], topo, dm_out=(i < len(chain) - 1), dm_in=(i > 0))
                for i, o in enumerate(chain)
            ]
            bases = [b for b in opt if b is not None]
            if len(bases) != len(chain):
                continue
            for lmode, buf in modes:
                built = _build_chain_mode(chain, bases, waves, lmode, buf, machine) or ()
                for oname, cand in built:
                    if all(x.name != cand.name for x in raw_map[oname]):
                        raw_map[oname].append(cand)
