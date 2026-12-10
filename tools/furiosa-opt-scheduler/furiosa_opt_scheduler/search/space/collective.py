"""Panel-pipelined ReduceScatter and overlapped AllGather step-DAG builders."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import NamedTuple

from ...ir.program import AxisCut, Engine, Op, Program, ShapeTemplate, Space
from ...machine import laws
from ...machine.spec import Machine
from .cuts import CutCandidate, Step, make_candidate
from .fusion import build_io_cuts
from .topology import TopoMap


class StepChain(NamedTuple):
    steps: tuple[Step, ...]
    out_idx: int


@dataclass(frozen=True, slots=True)
class SpCollectiveSpec:
    base_steps: tuple[Step, ...]
    ctag: str
    eff_c: int
    a_bytes: int
    o_bytes: int
    n_c: int


def reattach_tail(steps: list[Step], tail: tuple[Step, ...], old_i: int, new_d: int) -> StepChain:
    sh = new_d - old_i
    for s in tail:
        deps = tuple(new_d if d == old_i else d + sh for d in s.deps)
        steps.append(replace(s, deps=deps))
    return StepChain(tuple(steps), len(steps) - 1)


def mac_idx(steps: tuple[Step, ...]) -> int:
    return next(
        (i for i, s in enumerate(steps) if s.name == "mac" and s.engine == Engine.MAIN),
        len(steps) - 1,
    )


def reduce_us(m: Machine, nbytes: int, chips: int, scatter: bool) -> float:
    if nbytes <= 0:
        return 0.0
    inn = min(chips, m.pair_chips)
    return laws.chip_reduce(m, nbytes, inn, max(1, chips // inn), scatter=scatter)


def monolithic_allreduce_steps(
    m: Machine, base: tuple[Step, ...], ob: int, chips: int
) -> StepChain:
    mi = mac_idx(base)
    st = list(base[: mi + 1])
    st.append(Step("allreduce", Engine.COLLECTIVE, reduce_us(m, ob, chips, False), (mi,), (), ob))
    return reattach_tail(st, base[mi + 1 :], mi, len(st) - 1)


def panel_reduce_scatter_steps(
    m: Machine, base: tuple[Step, ...], ob: int, chips: int, panels: int
) -> StepChain:
    mi, p = mac_idx(base), max(2, panels)
    ms = base[mi]
    rs_u = reduce_us(m, ob, chips, True)
    pb = round(ob * (p - 1) / p)
    st = list(base[:mi])
    p0 = len(st)
    st.append(Step("mac_p0", Engine.MAIN, ms.us / p, ms.deps, ms.input_ports))
    st.append(Step("mac_rest", Engine.MAIN, ms.us * (p - 1) / p, (p0,), ms.input_ports))
    st.append(Step("rs_pipe", Engine.COLLECTIVE, rs_u * (p - 1) / p, (p0,), (), pb))
    st.append(Step("rs_tail", Engine.COLLECTIVE, rs_u / p, (p0 + 1, p0 + 2), (), max(0, ob - pb)))
    return reattach_tail(st, base[mi + 1 :], mi, p0 + 3)


def overlapped_allgather_steps(
    m: Machine, base: tuple[Step, ...], ab: int, chips: int
) -> StepChain:
    mi = mac_idx(base)
    ms = base[mi]
    st = list(base[:mi])
    ad = tuple(i for i, s in enumerate(st) if 0 in s.input_ports)
    ag = len(st)
    st.append(Step("ag_remote", Engine.COLLECTIVE, reduce_us(m, ab, chips, True), ad, (0,), ab))
    st.append(Step("mac_local", Engine.MAIN, ms.us / chips, ms.deps, ms.input_ports))
    st.append(
        Step("mac_remote", Engine.MAIN, ms.us * (chips - 1) / chips, (ag + 1, ag), ms.input_ports)
    )
    return reattach_tail(st, base[mi + 1 :], mi, ag + 2)


def add_sp_cut(tpl: ShapeTemplate, chips: int) -> ShapeTemplate:
    return replace(tpl, cuts=(AxisCut("Rows", chips, "chip"), *tpl.cuts))


def build_sp_collective_variants(
    m: Machine, base: CutCandidate, sp: SpCollectiveSpec
) -> list[CutCandidate]:
    if sp.eff_c < 2 or base.sram_pages + 1 > m.sram_pages:
        return []
    out: list[CutCandidate] = []
    sfx = base.name.removeprefix(base.policy_key)
    if sp.ctag == "tp_k" and sp.n_c >= 512:
        ch = panel_reduce_scatter_steps(
            m, sp.base_steps, sp.o_bytes, sp.eff_c, min(5, max(2, sp.n_c // 1024))
        )
        oc = tuple(add_sp_cut(base.out_cuts[0], sp.eff_c) for _ in base.out_cuts)
        out.append(
            replace(
                base,
                name=f"{base.policy_key}_pipe{sfx}",
                out_cuts=oc,
                steps=ch.steps,
                output_steps=tuple(ch.out_idx for _ in oc),
                sram_pages=base.sram_pages + 1,
                policy_key=f"{base.policy_key}_pipe",
                topology="sp_rs",
            )
        )
    elif sp.ctag == "tp_n" and sp.a_bytes > 0:
        ch = overlapped_allgather_steps(m, sp.base_steps, sp.a_bytes, sp.eff_c)
        ic = (add_sp_cut(base.in_cuts[0], sp.eff_c), *base.in_cuts[1:])
        out.append(
            replace(
                base,
                name=f"{base.policy_key}_spag{sfx}",
                in_cuts=ic,
                steps=ch.steps,
                output_steps=tuple(ch.out_idx for _ in base.out_cuts),
                sram_pages=base.sram_pages + 1,
                policy_key=f"{base.policy_key}_spag",
                topology="sp_ag",
            )
        )
    return out


def pcie_candidates(
    op: Op, prog: Program, m: Machine, eff_c: int, tmap: TopoMap
) -> tuple[CutCandidate, ...]:
    ins, outs = [prog.tensors.get(v) for v in op.inputs], [prog.tensors.get(v) for v in op.outputs]
    ip = tuple(range(len(op.inputs)))
    in0_b = ins[0].nbytes if (ins and ins[0]) else 0
    ot = outs[0] if outs else None
    out0_b = ot.nbytes if ot else 0
    pay = (
        max(in0_b, out0_b)
        if (in0_b or out0_b)
        else max((t.nbytes for t in (*ins, *outs) if t), default=0)
    )
    tms = tmap.op_modes.get(op.name)
    comm = 4 if tms else (ot.comm_chips if (ot and ot.comm_chips is not None) else eff_c)
    ck = str(op.attrs.get("collective", ""))
    dedup_ep = bool(op.attrs.get("dedup_ep", False)) or ck == "all_to_all"
    if tms:
        specs: list[tuple[str, str, AxisCut | None]] = [(t.name, t.tag, t.cut) for t in tms]
    elif comm >= 4:
        specs = [("2xTP2", "2xtp2", None), ("TP4", "tp4", None), ("EP4", "ep4", None)]
    else:
        specs = [("2xTP2", "pair", None)]
    res = []
    for topo, tag, cut in specs:
        for sp in (Space.HBM, Space.DM):
            hbm = sp == Space.HBM
            if ck in ("reduce_scatter", "all_gather") and comm >= 2 and topo != "EP4":
                inn = min(comm, m.pair_chips)
                us = laws.chip_reduce(m, pay, inn, max(1, comm // inn), scatter=True)
                if hbm and pay > 0:
                    us += m.pdma_hbm_bounce_us
            elif comm >= 4:
                us = laws.collective_topology_us(m, pay, topo, to_hbm=hbm, dedup_dispatch=dedup_ep)  # type: ignore[arg-type]
                if hbm and pay > 0:
                    if topo == "TEP4":
                        us += m.pdma_hbm_bounce_us
                    else:
                        small_extra = (
                            (m.pdma_hbm_bounce_us + m.multi_chip_sync_us)
                            * max(0.0, (2_097_152 - pay) / 2_097_152.0)
                            * 1.5
                        )
                        us += m.pdma_hbm_bounce_us + m.multi_chip_sync_us + small_extra
            else:
                us = laws.pcie_pair(m, pay) if hbm else laws.pcie_p2p(m, pay, to_hbm=False)
                if hbm and comm >= 2 and pay > 0:
                    us += m.pdma_hbm_bounce_us
            cn = f"pcie_{tag}_{sp.lower()}"
            io = build_io_cuts(op, ins, outs, sp, cut, tmap.tagged_vids)
            st = (Step(cn, Engine.COLLECTIVE, us, (), ip, pay),)
            res.append(
                make_candidate(cn, op, io.in_cuts, io.out_cuts, st, 1, 0.0, 0.0, 64, 1, cn, topo)
            )
    return tuple(res)
