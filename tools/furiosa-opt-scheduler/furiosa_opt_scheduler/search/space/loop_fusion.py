"""Loop-as-mapping: cross-op tile-loop fusion and modulo-scheduled rotated wave pipelines."""

from __future__ import annotations

import math
from collections.abc import Sequence

from ...ir.program import Engine, Op, OpRole, Program, Space
from ...machine.spec import Machine
from .cuts import CutCandidate, Step, infer_rows
from .loop_steps import (
    cross_repl_dma,
    cross_repl_edge,
    pipe_cut as pipe_cut,
    pipe_store_dma,
    split_proj as split_proj,
)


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
                and (
                    dn.shape.groups == op.shape.groups
                    or (
                        op.shape.groups > 1
                        and dn.shape.groups == 1
                        and op.shape.groups * op.shape.n == dn.shape.k
                    )
                )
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
        same_g = bool(first.shape and last.shape and first.shape.groups == last.shape.groups)
        if first.role == OpRole.PROJ and first.shape is not None:
            w0 = (
                first.shape.groups
                if (first.shape.groups > 1 and same_g)
                else math.ceil(first.shape.m / 64)
            )
        else:
            ts = program.tensors.get(first.outputs[0]) if first.outputs else None
            w0 = max(1, math.ceil(infer_rows(ts) / 64))
        if w0 < 2:
            continue
        is_mlp = first.role == OpRole.PROJ and last.role == OpRole.PROJ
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
            w = (
                first.shape.groups
                if (first.shape and first.shape.groups > 1 and same_g)
                else max(w0, math.ceil(first.shape.m / max(1, min(64, bs[0].tile_rows))))
                if first.shape
                else w0
            )
            ce = [
                cross_repl_edge(bs[i].out_cuts[0], bs[i + 1].in_cuts[0])
                if (bs[i].out_cuts and bs[i + 1].in_cuts)
                else 0
                for i in range(len(chain) - 1)
            ]
            modes = [("tile_fused", 2, False)]
            if is_mlp and w >= 3:
                modes.append(("rotated_pipe", 3, False))
                if any(ce):
                    modes.append(("rotated_pipe", 3, True))
            for lmode, buf, hbm in modes:
                tag = "rot" if lmode == "rotated_pipe" else "tfuse"
                sfx = f"{tag}_b{buf}_hbm" if hbm else f"{tag}_b{buf}"
                cap, fac = (0.10, 0.5) if lmode == "rotated_pipe" else (0.05, 0.25)
                built, prev, ok = [], None, True
                for i, (op, b) in enumerate(zip(chain, bs, strict=True)):
                    dm_n = sum(
                        1 for t in (*b.in_cuts, *b.out_cuts) if t.space == Space.DM and t.nbytes > 0
                    )
                    sr = (
                        b.sram_pages
                        + max(1, dm_n) * max(0, buf - b.buffering)
                        + (1 if buf >= 3 else 0)
                    )
                    if sr > m.sram_pages:
                        ok = False
                        break
                    inc = (prev, *b.in_cuts[1:]) if (prev and b.in_cuts) else b.in_cuts
                    mid = i < len(chain) - 1
                    r_in, r_out = (ce[i - 1] if i > 0 else 0), (ce[i] if mid else 0)
                    h_out = hbm and r_out > 0
                    po = (
                        pipe_cut(
                            b.out_cuts[0],
                            buf,
                            w,
                            space=Space.HBM if h_out else Space.DM,
                            axis="TilePipeHbm" if h_out else "TilePipe",
                        )
                        if (mid and b.out_cuts)
                        else None
                    )
                    outc = (po, *b.out_cuts[1:]) if po is not None else b.out_cuts
                    if op.role == OpRole.PROJ:
                        nb_in = (
                            bs[i - 1].out_cuts[0].nbytes if (i > 0 and bs[i - 1].out_cuts) else 0
                        )
                        ex_a = cross_repl_dma(m, nb_in, r_in, w, use_hbm=hbm)
                        p_st = pipe_store_dma(
                            m, b.out_cuts[0] if b.out_cuts else None, enabled=h_out
                        )
                        sv = min(cap * b.engine_us(Engine.MAIN), (w - 1) * fac * m.tu_start_us)
                        sc = split_proj(
                            b,
                            w,
                            mid and (hbm or r_out == 0),
                            sv,
                            extra_a_dma=ex_a,
                            pipe_o_store=p_st,
                        )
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
                    c = CutCandidate(
                        f"{b.name}_{sfx}",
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
                        f"{b.policy_key}_{sfx}",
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
