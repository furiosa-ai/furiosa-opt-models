"""Silicon-calibrated attention and indexer cut generator (BF16 PV vs 64-way FP8 PV PPC=2)."""

from __future__ import annotations

import math

from ...ir.program import Engine, Op, Program, ShapeTemplate, Space, TensorSpec, dtype_bytes
from ...machine import laws
from ...machine.spec import Machine
from .cuts import CutCandidate, Step
from .layout import infer_rows, make_candidate, make_tpl


def _key_vrf_handoff_us(machine: Machine, restore_elems: int) -> float:
    if restore_elems <= 0:
        return 0.0
    pass_elems = max(1, int(machine.slices_per_chip * machine.vrf_kib * 1024))
    passes = max(1, math.ceil(restore_elems / pass_elems))
    return passes * (machine.tu_start_us + machine.sync_us + machine.core_sync_us)


def _infer_attend_macs(
    op: Op, ins: list[TensorSpec | None], o_t: TensorSpec | None, rows: int, kv_b: int
) -> int:
    if o_t and o_t.macs > 0:
        return o_t.macs
    q_t = ins[0] if ins else None
    q_dim = 4096
    if q_t is not None:
        if q_t.axes:
            non_row = [v for k, v in q_t.axes.items() if k not in ("Rows", "B", "M", "D0")]
            if non_row:
                q_dim = max(1, math.prod(non_row))
        elif q_t.nbytes > 0:
            q_dim = max(1, int(q_t.nbytes / max(1.0, rows * dtype_bytes(q_t.dtype))))
    causal = bool(op.attrs.get("causal", False))
    ctx_attr = op.attrs.get("ctx")
    if isinstance(ctx_attr, int) and ctx_attr > 0:
        ctx = ctx_attr
    elif causal and kv_b == 0:
        ctx = rows
    else:
        ctx = 512
    # Causal self-attention masks the upper triangle, halving QK and PV MAC volume.
    return max(1, rows * q_dim * ctx) if causal else max(1, 2 * rows * q_dim * ctx)


def _attend_tile_dma(
    m: Machine, kv_b: int, q_b: int, o_b: int, rows: int, w: int, is_rand: bool
) -> tuple[float, float]:
    rw = max(1, math.ceil(rows / w))
    du_kv = laws.gather(m, kv_b, rows, trusted=True, random_512b=is_rand) if kv_b > 0 else 0.0
    du_q = w * laws.gather(m, math.ceil(q_b / w), trusted=True) if q_b > 0 else 0.0
    du_o = (
        w * (m.scatter_start_us + rw * m.scatter_entry_us + laws.burst(m, math.ceil(o_b / w)))
        if o_b > 0
        else 0.0
    )
    du_tot = du_kv + du_q + du_o
    pro_kv = (
        laws.gather(m, math.ceil(kv_b / w), rw, trusted=True, random_512b=is_rand)
        if kv_b > 0
        else 0.0
    )
    return du_tot, pro_kv + (du_q + du_o) / w


def _pipelined_steps(
    tag: str,
    du: float,
    du_pro: float,
    mu: float,
    kv_b: int,
    w: int,
    ip: tuple[int, ...],
    su: float,
    o_t: TensorSpec | None,
) -> tuple[Step, ...]:
    steps: list[Step] = []
    if du > 0 and w > 1:
        pro_b = math.ceil(kv_b / w) if kv_b > 0 else 0
        du_body = max(0.0, du - du_pro)
        steps.append(Step("kv_gather_pro", Engine.DMA, du_pro, (), ip, hbm_bytes=pro_b))
        steps.append(
            Step(
                "kv_gather_hoist",
                Engine.DMA,
                du_body,
                (0,),
                ip,
                hbm_bytes=max(0, kv_b - pro_b),
            )
        )
        steps.append(Step(f"{tag}_body", Engine.MAIN, mu * (w - 1) / w, (0,), ip))
        steps.append(Step(f"{tag}_tail", Engine.MAIN, mu / w, (1, 2), ip))
    else:
        if du > 0:
            steps.append(Step("kv_gather", Engine.DMA, du, (), ip, hbm_bytes=kv_b))
        steps.append(Step(tag, Engine.MAIN, mu, (0,) if steps else (), ip))
    if su > 0 and o_t:
        steps.append(
            Step("attend_store", Engine.DMA, su, (len(steps) - 1,), (), hbm_bytes=o_t.nbytes)
        )
    return tuple(steps)


def _mk(
    name: str,
    op: Op,
    ic: tuple[ShapeTemplate, ...],
    oc: tuple[ShapeTemplate, ...],
    steps: tuple[Step, ...],
    sram: int,
    tile: tuple[int, int],
) -> CutCandidate:
    return make_candidate(name, op, (ic, oc), steps, sram, (32.0, 8.0), tile)


def attend_candidates(op: Op, prog: Program, m: Machine) -> tuple[CutCandidate, ...]:
    """Generate silicon-calibrated attention/indexer cuts (BF16 b1/b2 and FP8 PV PPC=2)."""
    ins = [prog.tensors.get(v) for v in op.inputs]
    outs = [prog.tensors.get(v) for v in op.outputs]
    ip = tuple(range(len(op.inputs)))
    o_t = outs[0] if outs else None
    rows = infer_rows(o_t or (ins[0] if ins else None))
    kv_b = sum(t.nbytes for t in ins if t and t.space == Space.HBM)
    q_t = ins[0] if ins else None
    q_b = (
        q_t.nbytes
        if (q_t and q_t.space == Space.DM and q_t.dtype not in ("i32", "u32", "int32"))
        else 0
    )
    o_b = o_t.nbytes if o_t else 0
    ops_c = _infer_attend_macs(op, ins, o_t, rows, kv_b)
    rest = o_t.restore_elems if o_t else 0
    is_rand = bool(op.attrs.get("random_512b", True))
    is_idx = bool(o_t and o_t.dtype in ("i32", "u32", "int32"))
    ic = tuple(make_tpl(t, Space.HBM if (t and t.space == Space.HBM) else Space.DM) for t in ins)
    vrf_ho = _key_vrf_handoff_us(m, rest)
    res: list[CutCandidate] = []

    for tr in (32, 64):
        w = max(1, math.ceil(rows / tr))
        du_kv = laws.gather(m, kv_b, rows, trusted=True, random_512b=is_rand) if kv_b > 0 else 0.0
        du_att, du_pro = _attend_tile_dma(m, kv_b, q_b, o_b, rows, w, is_rand)
        for sp in (Space.DM, Space.HBM):
            oc = tuple(make_tpl(t, sp) for t in outs) or (make_tpl(None, sp),)
            su = (
                laws.store(m, o_t.nbytes, 256, active_slices=512)
                if (sp == Space.HBM and o_t and o_t.nbytes > 0)
                else 0.0
            )
            if is_idx:
                mu = (
                    laws.mac(m, ops_c, fp8=bool(o_t and o_t.fp8), tu_cmds=w)
                    + laws.fp4_restore(m, rest)
                    + vrf_ho
                )
                st = (
                    [Step("kv_gather", Engine.DMA, du_kv, (), ip, hbm_bytes=kv_b)]
                    if du_kv > 0
                    else []
                )
                st.append(Step("attend_idx", Engine.MAIN, mu, (0,) if st else (), ip))
                if su > 0 and o_t:
                    st.append(
                        Step(
                            "attend_store", Engine.DMA, su, (len(st) - 1,), (), hbm_bytes=o_t.nbytes
                        )
                    )
                res.append(
                    _mk(
                        f"attend_idx_t{tr}_{sp.lower()}",
                        op,
                        ic,
                        oc,
                        tuple(st),
                        4,
                        (min(rows, tr), 1),
                    )
                )
                continue

            qk_ops = ops_c // 2
            pv_ops = ops_c - qk_ops
            mu_bf16 = (
                laws.mac(m, qk_ops, fp8=bool(o_t and o_t.fp8), tu_cmds=w)
                + laws.mac(m, pv_ops, fp8=False, tu_cmds=w)
                + laws.fp4_restore(m, rest)
                + vrf_ho
            )
            st_b1 = (
                [Step("kv_gather", Engine.DMA, du_att, (), ip, hbm_bytes=kv_b)]
                if du_att > 0
                else []
            )
            st_b1.append(Step("attend_bf16_pv", Engine.MAIN, mu_bf16, (0,) if st_b1 else (), ip))
            if su > 0 and o_t:
                st_b1.append(
                    Step(
                        "attend_store", Engine.DMA, su, (len(st_b1) - 1,), (), hbm_bytes=o_t.nbytes
                    )
                )
            res.append(
                _mk(
                    f"attend_bf16_pv_t{tr}_{sp.lower()}",
                    op,
                    ic,
                    oc,
                    tuple(st_b1),
                    4,
                    (min(rows, tr), 1),
                )
            )

            if du_att > 0 and w > 1:
                st_b2 = _pipelined_steps(
                    "attend_bf16", du_att, du_pro, mu_bf16, kv_b, w, ip, su, o_t
                )
                res.append(
                    _mk(
                        f"attend_bf16_pv_b2_t{tr}_{sp.lower()}",
                        op,
                        ic,
                        oc,
                        st_b2,
                        7,
                        (min(rows, tr), 2),
                    )
                )

            flits_w = max(1, math.ceil(max(kv_b, 4096) / (w * m.slices_per_chip * 8)))
            tv_us = w * laws.transpose(
                m, flits_w, 1, 1, inner_stride_bytes=512, fetch_bytes=8, ppc=2
            )
            ppc2_bank_us = w * m.bank_conflict_512b_factor * (m.tu_start_us + m.core_sync_us)
            mu_fp8 = (
                laws.mac(m, qk_ops, fp8=True, tu_cmds=w)
                + laws.mac(m, pv_ops, fp8=True, tu_cmds=w)
                + tv_us
                + ppc2_bank_us
                + vrf_ho
            )
            st_f = _pipelined_steps("attend_fp8", du_att, du_pro, mu_fp8, kv_b, w, ip, su, o_t)
            res.append(
                _mk(
                    f"attend_fp8_pv_ppc2_t{tr}_{sp.lower()}",
                    op,
                    ic,
                    oc,
                    st_f,
                    6 if (du_att > 0 and w > 1) else 4,
                    (min(rows, tr), 2 if w > 1 else 1),
                )
            )
    return tuple(res)
