"""Loop-as-mapping: cross-op tile-loop fusion and modulo-scheduled rotated wave pipelines."""

from __future__ import annotations

import math
from collections.abc import Sequence

from ...ir.program import AxisCut, Engine, Op, OpRole, Program, ShapeTemplate, Space
from ...machine.spec import Machine
from .collective import StepChain
from .cuts import CutCandidate, Step, infer_rows


def detect_tile_chains(program: Program) -> list[tuple[Op, ...]]:
    ext_outs = set(program.outputs)
    chains: list[tuple[Op, ...]] = []
    for run in program.op_runs():
        if len(run) < 2:
            continue
        cons: dict[int, list[Op]] = {}
        for o in run:
            for v in o.inputs:
                cons.setdefault(v, []).append(o)
        used: set[str] = set()

        def sole(op: Op, cmap: dict[int, list[Op]] = cons) -> Op | None:
            if not op.outputs or op.outputs[0] in ext_outs:
                return None
            cs = cmap.get(op.outputs[0], ())
            return (
                cs[0]
                if len(cs) == 1 and cs[0].inputs and cs[0].inputs[0] == op.outputs[0]
                else None
            )

        for op in run:
            if op.name in used or op.role != OpRole.PROJ or op.shape is None:
                continue
            if (nxt := sole(op)) is None or nxt.name in used:
                continue
            dn = sole(nxt) if nxt.role == OpRole.ACT else nxt
            if (
                dn
                and dn.name not in used
                and dn.role == OpRole.PROJ
                and dn.shape
                and dn.shape.m == op.shape.m
                and dn.shape.groups == op.shape.groups
            ):
                ch = (op, nxt, dn) if nxt.role == OpRole.ACT else (op, dn)
                chains.append(ch)
                used.update(o.name for o in ch)

        for op in run:
            if op.name in used or op.role not in (OpRole.ADD, OpRole.VE, OpRole.NORM):
                continue
            seq, cur = [op], op
            while (nxt := sole(cur)) is not None and nxt.name not in used:
                ok = (
                    (cur.role in (OpRole.ADD, OpRole.VE) and nxt.role == OpRole.NORM)
                    or (cur.role == OpRole.NORM and nxt.role in (OpRole.QUANT, OpRole.PROJ))
                    or (cur.role == OpRole.QUANT and nxt.role == OpRole.PROJ)
                )
                if not ok:
                    break
                seq.append(nxt)
                cur = nxt
                if cur.role == OpRole.PROJ:
                    break
            if len(seq) >= 2 and seq[-1].role == OpRole.PROJ:
                chains.append(tuple(seq))
                used.update(o.name for o in seq)
    return chains


def pipe_cut(tpl: ShapeTemplate, buf: int, w: int) -> ShapeTemplate:
    rb = min(tpl.nbytes, buf * max(32, math.ceil(tpl.nbytes / max(1, w)))) if tpl.nbytes > 0 else 0
    cs = (*tuple(c for c in tpl.cuts if c.level != "time"), AxisCut("TilePipe", buf, "time"))
    return ShapeTemplate(
        Space.DM, tpl.dtype, tpl.dims, cs, tpl.active_slices, tpl.run_bytes, False, rb or None
    )


def split_proj(base: CutCandidate, w: int, early_out: bool, save_us: float) -> StepChain:
    by_n = {
        k: (
            sum(s.us for s in base.steps if s.engine == Engine.DMA and s.name == k),
            sum(s.hbm_bytes for s in base.steps if s.engine == Engine.DMA and s.name == k),
        )
        for k in ("w_dma", "a_dma", "o_store")
    }
    sub_u, main_u = base.engine_us(Engine.SUB), max(0.1, base.engine_us(Engine.MAIN) - save_us)
    f0, f1 = 1.0 / w, (w - 1.0) / w
    st, pd, bd = [], [], []
    for nm, port in (("w_dma", (1,)), ("a_dma", (0,))):
        du, hb = by_n[nm]
        if du > 0.0:
            b0 = math.ceil(hb * f0)
            st.append(Step(f"{nm}_pro", Engine.DMA, du * f0, (), port, 0, b0))
            pd.append(len(st) - 1)
            st.append(Step(f"{nm}_body", Engine.DMA, du * f1, (pd[-1],), port, 0, max(0, hb - b0)))
            bd.append(len(st) - 1)
    if sub_u > 0.0:
        st.append(Step("sto_pro", Engine.SUB, sub_u * f0, tuple(pd), (1,)))
        pd.append(len(st) - 1)
        st.append(Step("sto_body", Engine.SUB, sub_u * f1, tuple(bd), (1,)))
        bd.append(len(st) - 1)
    mp = (0, 1) if len(base.in_cuts) >= 2 else (0,)
    st.append(Step("mac_pro", Engine.MAIN, main_u * f0, tuple(pd), mp))
    imp = len(st) - 1
    if w >= 3 and bd:
        st.append(Step("mac_body", Engine.MAIN, main_u * (w - 2.0) / w, (imp,), mp))
        st.append(Step("mac_tail", Engine.MAIN, main_u * f0, (len(st) - 1, *bd), mp))
    else:
        st.append(Step("mac_body", Engine.MAIN, main_u * f1, (imp, *bd), mp))
    imb = len(st) - 1
    oi = imp if early_out else imb
    if by_n["o_store"][0] > 0.0:
        st.append(
            Step("o_store", Engine.DMA, by_n["o_store"][0], (imb,), (), 0, by_n["o_store"][1])
        )
        oi = len(st) - 1
    return StepChain(tuple(st), oi)


def pick_base(
    cands: Sequence[CutCandidate], topo: str, dm_out: bool, dm_in: bool
) -> CutCandidate | None:
    def filt(allowed: tuple[str, ...]) -> list[CutCandidate]:
        return [
            c
            for c in cands
            if c.topology in allowed
            and c.loop_mode == "sequential"
            and (not dm_out or (c.out_cuts and c.out_cuts[0].space == Space.DM))
            and (not dm_in or (c.in_cuts and c.in_cuts[0].space == Space.DM))
        ]

    pool = filt((topo,)) or filt((topo, "", "repl"))
    return min(pool, key=lambda c: (c.cp_us(), c.sram_pages, c.name)) if pool else None


def add_loop_fused_candidates(
    program: Program, raw_map: dict[str, list[CutCandidate]], m: Machine
) -> None:
    for chain in detect_tile_chains(program):
        first, last = chain[0], chain[-1]
        if first.role == OpRole.PROJ and first.shape is not None:
            w = first.shape.groups if first.shape.groups > 1 else math.ceil(first.shape.m / 64)
        else:
            ts = program.tensors.get(first.outputs[0]) if first.outputs else None
            w = max(1, math.ceil(infer_rows(ts) / 64))
        if w < 2:
            continue
        is_mlp = first.role == OpRole.PROJ and last.role == OpRole.PROJ
        modes = [("tile_fused", 2)] + ([("rotated_pipe", 3)] if (is_mlp and w >= 3) else [])
        topos = sorted(
            {c.topology for c in raw_map[first.name]} & {c.topology for c in raw_map[last.name]}
        )
        for topo in topos:
            bs = [
                b
                for i, o in enumerate(chain)
                if (b := pick_base(raw_map[o.name], topo, i < len(chain) - 1, i > 0))
            ]
            if len(bs) != len(chain):
                continue
            for lmode, buf in modes:
                tag = "rot" if lmode == "rotated_pipe" else "tfuse"
                cap, fac = (0.10, 0.5) if lmode == "rotated_pipe" else (0.05, 0.25)
                built, prev, ok = [], None, True
                for i, (op, b) in enumerate(zip(chain, bs, strict=True)):
                    sr = b.sram_pages + max(0, buf - b.buffering)
                    if sr > m.sram_pages:
                        ok = False
                        break
                    inc = (prev, *b.in_cuts[1:]) if (prev and b.in_cuts) else b.in_cuts
                    mid = i < len(chain) - 1
                    po = pipe_cut(b.out_cuts[0], buf, w) if (mid and b.out_cuts) else None
                    outc = (po, *b.out_cuts[1:]) if po is not None else b.out_cuts
                    if op.role == OpRole.PROJ:
                        sv = min(cap * b.engine_us(Engine.MAIN), (w - 1) * fac * m.tu_start_us)
                        sc = split_proj(b, w, mid, sv)
                        st, oi = sc.steps, sc.out_idx
                    else:
                        mu, ip = (
                            max(0.1, b.engine_us(Engine.MAIN) - 0.5 * m.tu_start_us),
                            tuple(range(len(op.inputs))),
                        )
                        st = (
                            Step(f"{op.role.value}_pro", Engine.MAIN, mu / w, (), ip),
                            Step(f"{op.role.value}_body", Engine.MAIN, mu * (w - 1) / w, (0,), ip),
                        )
                        oi = 0 if mid else 1
                    ost = tuple(oi for _ in outc)
                    cn, pk = f"{b.name}_{tag}_b{buf}", f"{b.policy_key}_{tag}_b{buf}"
                    c = CutCandidate(
                        cn,
                        op.name,
                        inc,
                        outc,
                        st,
                        ost,
                        sr,
                        b.trf_kib,
                        b.vrf_kib,
                        b.tile_rows,
                        buf,
                        pk,
                        b.topology,
                        "generated",
                        lmode,
                    )
                    built.append((op.name, c))
                    prev = po
                if ok:
                    for onm, cand in built:
                        if all(x.name != cand.name for x in raw_map[onm]):
                            raw_map[onm].append(cand)
