"""Recursive ScheduleStmt emission for lifted Call, Fold, and Branch module blocks."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import assert_never

from ...ir import program as ir
from . import module_blocks as mb, schedule_ir as si
from .module_groups import LiftedCall
from .schedule_verify import make_noop_convert, resolve_fold_bound


def emit_lifted_items(
    seq: Sequence[mb.LiftedItem],
    env: mb.LiftEnv,
    emit_call: Callable[[LiftedCall, mb.LiftEnv], list[si.ScheduleStmt]],
    fresh: Callable[..., str],
    params: list[si.ScheduleParam],
    used_vids: frozenset[int] = frozenset(),
    default_map: str = "HbmIo",
) -> list[si.ScheduleStmt]:
    """Recursively emit RunStmt, ForStmt, and BranchStmt for lifted module blocks."""
    out_s: list[si.ScheduleStmt] = []

    def emit_sub(s: Sequence[mb.LiftedItem], e: mb.LiftEnv) -> list[si.ScheduleStmt]:
        return emit_lifted_items(s, e, emit_call, fresh, params, used_vids, default_map)

    for it in seq:
        match it:
            case mb.CallItem(call=c):
                out_s.extend(emit_call(c, env))
            case mb.FoldItem(node=nd, body=body):
                sub, acc_by_ov = env.copy(), {}
                for iv, cv, ov in zip(nd.init, nd.carry_in, nd.outputs, strict=True):
                    if iv in env.names:
                        acc = fresh(f"{nd.name}_acc", "acc")
                        im_map = env.maps.get(iv)
                        im = im_map.name if im_map is not None else default_map
                        out_s.append(make_noop_convert(f"mut {acc}", im, env.names[iv]))
                        sub.names[cv], sub.refs[cv] = acc, False
                        mb.copy_vid_meta(sub, cv, env, iv)
                        acc_by_ov[ov] = (acc, im, im_map)
                bstmts = emit_sub(body, sub)
                for cov, ov in zip(nd.carry_out, nd.outputs, strict=True):
                    if ov in acc_by_ov and cov in sub.names:
                        acc, im, im_map = acc_by_ov[ov]
                        if (cv_nm := sub.names[cov]) != acc:
                            cm_map = sub.maps.get(cov)
                            cm = cm_map.name if cm_map is not None else im
                            xfer: si.ScheduleTransfer = (
                                si.resolve_transfer(None, cm_map, im_map)
                                if cm_map is not None and im_map is not None and cm_map != im_map
                                else "Noop"
                            )
                            st = si.ConvertStmt(
                                bind=acc,
                                assign=True,
                                from_map=cm,
                                to_map=im,
                                transfer=xfer,
                                arg=cv_nm,
                            )
                            bstmts.append(st)
                        env.names[ov], env.refs[ov] = acc, False
                        mb.copy_vid_meta(env, ov, sub, cov)
                bound = resolve_fold_bound(nd, fresh, params)
                out_s.append(
                    si.ForStmt(var=fresh(nd.name, "layer", unused=True), bound=bound, body=bstmts)
                )
            case mb.BranchItem(node=nd, then_items=ti, else_items=ei):
                if nd.active_arm is not None:
                    out_s.extend(emit_sub(ti if nd.active_arm == 0 else ei, env))
                    arm = nd.arms[nd.active_arm]
                    for idx, ov in enumerate(nd.outputs):
                        if idx < len(arm.outputs) and (av := arm.outputs[idx]) in env.names:
                            env.names[ov], env.refs[ov] = env.names[av], env.refs.get(av, False)
                            mb.copy_vid_meta(env, ov, env, av)
                    continue
                t_env, e_env = env.copy(), env.copy()
                t_body, e_body = emit_sub(ti, t_env), emit_sub(ei, e_env) if ei else []
                a0_o = nd.arms[0].outputs if nd.arms else ()
                a1_o = nd.arms[1].outputs if len(nd.arms) > 1 else ()
                fb = next(iter(env.names.values()), "()")
                for idx, ov in enumerate(nd.outputs):
                    if used_vids and ov not in used_vids:
                        continue
                    v0 = a0_o[idx] if idx < len(a0_o) else -1
                    v1 = a1_o[idx] if idx < len(a1_o) else -1
                    t_nm, e_nm = t_env.names.get(v0), e_env.names.get(v1)
                    if t_nm is None or e_nm is None:
                        raise ir.SsaError(
                            f"dynamic Branch {nd.name!r} output {ov} missing arm binding"
                        )
                    t_mp, e_mp = t_env.maps.get(v0), e_env.maps.get(v1)
                    if t_nm == e_nm and t_mp == e_mp:
                        env.names[ov], env.refs[ov] = t_nm, t_env.refs.get(v0, False)
                        mb.copy_vid_meta(env, ov, t_env, v0)
                        continue
                    init_a = env.names.get(v1) or env.names.get(v0) or fb
                    mp = t_mp or e_mp or env.maps.get(v0)
                    mn = mp.name if mp else default_map
                    bvar = fresh(f"{nd.name}_out", "branch_out")
                    out_s.append(make_noop_convert(f"mut {bvar}", mn, init_a))
                    t_xf = (
                        si.resolve_transfer(None, t_mp, mp)
                        if t_mp and mp and t_mp != mp
                        else "Noop"
                    )
                    e_xf = (
                        si.resolve_transfer(None, e_mp, mp)
                        if e_mp and mp and e_mp != mp
                        else "Noop"
                    )
                    t_body.append(
                        si.ConvertStmt(
                            bind=bvar,
                            assign=True,
                            from_map=t_mp.name if t_mp else mn,
                            to_map=mn,
                            transfer=t_xf,
                            arg=t_nm,
                        )
                    )
                    e_body.append(
                        si.ConvertStmt(
                            bind=bvar,
                            assign=True,
                            from_map=e_mp.name if e_mp else mn,
                            to_map=mn,
                            transfer=e_xf,
                            arg=e_nm,
                        )
                    )
                    env.names[ov], env.refs[ov] = bvar, False
                    if mp is not None:
                        env.maps[ov] = mp
                    if (sg := t_env.sigs.get(v0) or e_env.sigs.get(v1)) is not None:
                        env.sigs[ov] = sg
                if t_body or e_body:
                    cond = fresh(f"{nd.name}_cond", "cond")
                    params.append(si.ScheduleParam(name=cond, ty="bool"))
                    out_s.append(si.BranchStmt(cond=cond, then_body=t_body, else_body=e_body))
            case unreachable:
                assert_never(unreachable)
    return out_s
