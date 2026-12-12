"""Independent TCB timeline lower bound over EngineClock and DagPoset."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from ...cost.clock import ZERO_CLOCK, EngineClock, EngineJob, jackson_clock
from ...ir.dag import DagPoset
from ...ir.program import Op, Program
from ...ir.unroll import UnrollTrace, unroll_program
from ...machine.spec import Machine
from ..space import bridge as br
from ..space.cuts import CutCandidate
from . import bound_fold as bf, bound_state as bs
from .bound_fold import BlockAcc, BlockCtx
from .dual import INF, LB_TOL, compute_engine_lbs

__all__ = ["LB_TOL", "compute_engine_lbs", "compute_timeline_lb"]

ExtMap = dict[tuple[int, int], tuple[bs.EngineBridgeAlt, ...]]
ExtOut = tuple[tuple[int, tuple[bs.EngineBridgeAlt, ...]], ...]
CaseSpec = tuple[tuple[str, ...] | None, str | None]


class BoundRunner:
    __slots__ = ("tr", "grps", "internal", "clim", "luse", "it", "m", "cap", "ein_c", "eout_c")

    def __init__(
        self, tr: UnrollTrace, doms: Mapping[str, Sequence[CutCandidate]], m: Machine, cap: int
    ) -> None:
        self.tr, self.m, self.cap = tr, m, cap
        self.internal = {v for uo in tr.ops for v in uo.op.outputs}
        self.clim: dict[int, int] = {}
        for cc in tr.carries:
            self.clim[cc.vid] = min(self.clim.get(cc.vid, cc.max_pages), cc.max_pages)
        self.luse = {v: i for i, uo in enumerate(tr.ops) for v in uo.op.inputs}
        self.it = bs.CutInterner()
        self.grps = bs.build_groups(doms, m, self.it, sorted({uo.op_name for uo in tr.ops}))
        self.ein_c: dict[tuple[str, tuple[int, ...]], ExtMap | None] = {}
        self.eout_c: dict[object, ExtOut | None] = {}

    def ext_in(self, op: Op, g: bs.CutGroup) -> ExtMap | None:
        k = (op.name, g.in_ids)
        if k not in self.ein_c:
            ein = br.dedup_external_input_bridges(
                op, g.in_cuts, self.internal, self.tr.tensors, self.m
            )
            if ein is None:
                self.ein_c[k] = None
            else:
                self.ein_c[k] = {
                    (e.vid, g.in_ids[e.port]): bs.collapse_steps(e.option.steps) for e in ein
                }
        return self.ein_c[k]

    def ext_out(self, op: Op, g: bs.CutGroup) -> ExtOut | None:
        k = (op.name, g.out_ids)
        if k in self.eout_c:
            return self.eout_c[k]
        if not any(ov in self.tr.ext_outputs for ov in op.outputs):
            res: ExtOut | None = ()
        else:
            eo = br.dedup_external_output_bridges(
                op, g.out_cuts, self.tr.ext_outputs, self.tr.tensors, self.m
            )
            res = (
                None
                if eo is None
                else tuple((op.outputs.index(e.vid), bs.collapse_steps(e.option.steps)) for e in eo)
            )
        self.eout_c[k] = res
        return res

    def pick_groups(
        self, op: Op, nm: str, rdy: Mapping[int, Mapping[int, float]], case: CaseSpec
    ) -> Sequence[bs.CutGroup]:
        gs, (spf, tpf) = self.grps.get(nm, ()), case
        if spf is not None or tpf is not None:
            return [g for g in gs if spf in (None, g.out_spaces) and tpf in (None, g.topo)]
        tgs = self.it.topo_tags
        rtags = [(p, {tgs[sk] for sk in rdy[v]}) for p, v in enumerate(op.inputs) if v in rdy]
        if any(len(tg) == 1 and next(iter(tg)) for _, tg in rtags):
            return [
                g
                for g in gs
                if all(p >= len(g.in_ids) or tgs[g.in_ids[p]] in tg for p, tg in rtags)
            ]
        return gs

    def eval_op(
        self, idx: int, anc: frozenset[int], acc: BlockAcc, case: CaseSpec, ctx: BlockCtx
    ) -> bool:
        uo = self.tr.ops[idx]
        op, tin = uo.op, ctx.tin
        ta = jackson_clock(tin, acc.ends, acc.jobs, anc) if anc else tin
        oc = [(oi, self.clim[ov]) for oi, ov in enumerate(op.outputs) if ov in self.clim]
        mw, mr, me = [INF] * 5, [INF] * 5, [INF] * 5
        oz, out_r, feas, pc = [False] * 5, {}, False, {}
        for g in self.pick_groups(op, uo.op_name, acc.rdy, case):
            if oc and any(oi < len(g.out_pages) and g.out_pages[oi] > lm for oi, lm in oc):
                continue
            if (ein := self.ext_in(op, g)) is None or (eout := self.ext_out(op, g)) is None:
                continue
            pr: dict[int, float] = {}
            bw, br_r, be = [0.0] * 5, [INF] * 5, [0.0] * 5
            loc, bt, ok = set(), list(ta), True
            for p, vid in enumerate(op.inputs):
                if p >= len(g.in_ids):
                    continue
                dk = g.in_ids[p]
                if vid in acc.rdy:
                    if ctx.is_s:
                        if (
                            sr := bf.eval_single_port(acc.rdy[vid], dk, bt, self.m, self.it)
                        ) is None:
                            ok = False
                            break
                        pr[p], bt = sr
                        for e in range(5):
                            if bt[e] > ta[e] and bt[e] > be[e]:
                                be[e] = bt[e]
                    else:
                        if (p, dk) not in pc:
                            pc[(p, dk)] = bs.eval_internal_port(
                                acc.rdy[vid], dk, ta, self.m, self.it
                            )
                        if (pb := pc[(p, dk)]) is None:
                            ok = False
                            break
                        pr[p] = pb.ready_us
                        pw, prt, pet = pb.work.values(), pb.release.values(), pb.end.values()
                        for e in range(5):
                            if pw[e] > 0.0:
                                bw[e] += pw[e]
                                br_r[e], be[e] = min(br_r[e], prt[e]), max(be[e], pet[e])
                else:
                    er_e = bf.eval_ext_port(
                        vid,
                        dk,
                        ein,
                        ta,
                        bt,
                        bw,
                        br_r,
                        be,
                        loc,
                        acc,
                        ctx,
                        self.m,
                        self.it,
                        self.luse.get(vid, -1),
                    )
                    if er_e is not None:
                        pr[p], bt = er_e
            if not ok:
                continue
            for mem in g.members:
                feas = True
                wc, rc, ec = list(bw), list(br_r), list(be)
                cur, ends = bs.run_member(bt if ctx.is_s else ta, pr, mem, eout, wc, rc, ec)
                for e in range(5):
                    if ctx.is_s and cur[e] < me[e]:
                        me[e] = cur[e]
                    if wc[e] <= 0.0:
                        oz[e] = True
                    else:
                        if wc[e] < mw[e]:
                            mw[e] = wc[e]
                        if rc[e] < mr[e]:
                            mr[e] = rc[e]
                        if not ctx.is_s and ec[e] < me[e]:
                            me[e] = ec[e]
                for oi, ov in enumerate(op.outputs):
                    if oi < len(g.out_ids):
                        rt = ends[mem.output_steps[oi]] if mem.steps else 0.0
                        d = out_r.setdefault(ov, {})
                        oid = g.out_ids[oi]
                        if oid not in d or rt < d[oid]:
                            d[oid] = rt
        if not feas:
            return False
        acc.rdy.update(out_r)
        jr = [EngineJob(mr[e], mw[e]) if not oz[e] and 0 < mw[e] < INF else None for e in range(5)]
        er = [me[e] if me[e] < INF and (ctx.is_s or jr[e]) else tin[e] for e in range(5)]
        acc.jobs.append(jr)
        acc.ends.append(er)
        return True

    def step_block(
        self, blk: tuple[int, ...], states: list[bs.BoundState], nlive: set[int]
    ) -> list[bs.BoundState]:
        mx, is_s = max(blk), len(blk) == 1
        ancs = DagPoset.from_ops([self.tr.ops[i].op for i in blk]).ancestor_map()
        ext_c: dict[int, int] = {}
        for i in blk:
            for v in sorted(set(self.tr.ops[i].op.inputs) - self.internal):
                ext_c[v] = ext_c.get(v, 0) + 1
        sp, cases = (0, [(None, None)]) if is_s else (None, [(None, None)])
        if is_s:
            gs0 = self.grps.get(self.tr.ops[blk[0]].op_name, ())
            cases = sorted({(g.out_spaces, g.topo) for g in gs0}) or [(None, None)]
        else:
            for pos, i in enumerate(blk):
                tps = sorted({g.topo for g in self.grps.get(self.tr.ops[i].op_name, ()) if g.topo})
                if len(tps) > 1:
                    sp, cases = pos, [(None, t) for t in tps]
                    break
        pre_e, nxt, all_i = sp or 0, [], range(len(blk))
        for st in states:
            tin = st.clock.values()
            ctx = BlockCtx(tin, st, ext_c, mx, is_s)
            ll = {k: v for k, v in st.loaded.items() if self.luse.get(k[0], -1) > mx}
            pre = BlockAcc({v: dict(mp) for v, mp in st.ready.items()}, dict(ll), [], [])
            if any(not self.eval_op(blk[p], ancs[p], pre, (None, None), ctx) for p in range(pre_e)):
                continue
            for cs in cases:
                r0 = {v: dict(mp) for v, mp in pre.rdy.items()}
                acc = BlockAcc(r0, dict(pre.lout), list(pre.jobs), list(pre.ends))
                ok_b = True
                for p in range(pre_e, len(blk)):
                    if not self.eval_op(blk[p], ancs[p], acc, cs if p == sp else (None, None), ctx):
                        ok_b = False
                        break
                if ok_b:
                    evs = jackson_clock(tin, acc.ends, acc.jobs, all_i)
                    rk = {v: acc.rdy[v] for v in sorted(nlive) if v in acc.rdy}
                    nxt.append(bs.BoundState(EngineClock(*evs), rk, acc.lout))
        return bs.cap_states(nxt, nlive, self.cap) if nxt else []


def compute_timeline_lb(
    program: Program,
    domains: Mapping[str, Sequence[CutCandidate]],
    machine: Machine,
    *,
    state_cap: int = 16,
    order_mode: str = "dag",
) -> float:
    ckey = (id(program), id(domains), machine, order_mode, state_cap)
    if (cached := bf.tlb_cache_get(ckey, program, domains)) is not None:
        return cached
    tr = unroll_program(program, for_lb=True)
    if not tr.ops:
        return 0.0
    run = BoundRunner(tr, domains, machine, state_cap)
    blks: list[tuple[int, ...]] = []
    if order_mode == "dag":
        for s, e in tr.run_spans:
            blks.extend(DagPoset.from_ops([u.op for u in tr.ops[s:e]]).series_blocks(s))
    else:
        blks = [(i,) for i in range(len(tr.ops))]
    f_end = bf.build_fold_table(tr, blks)
    states, live, prev, bi = [bs.BoundState(ZERO_CLOCK, {}, {})], set(), {}, 0
    while bi < len(blks):
        blk = blks[bi]
        mx = max(blk)
        nl = {v for v in live if run.luse.get(v, -1) > mx}
        nl.update(ov for i in blk for ov in tr.ops[i].op.outputs if run.luse.get(ov, -1) > mx)
        if not (states := run.step_block(blk, states, nl)):
            return 0.0
        live = nl
        if (jumped := bf.try_fold_jump(mx, f_end, prev, states, live)) is not None:
            states, live, bi = jumped
            continue
        bi += 1
    return bf.tlb_cache_put(ckey, program, domains, min(s.clock.makespan for s in states))
