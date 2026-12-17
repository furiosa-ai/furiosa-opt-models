"""Generalized Axis-1 `Fuse` rewrite lowering with HBM `TileStore`/`TileLoad` bypass."""

from __future__ import annotations

from collections.abc import Mapping as PyMapping

from ...result import Err, Ok, Result
from . import layout as ly
from .method import is_dma_method
from .names import collect_locals, collect_uses, pack_tuple, raw_slots, sub_packed, unpack_names
from .rules import Fuse, Violation
from .terms import Access, Index, IndexEq, IteratorKind, Operand, OpKind, OpRole
from .tree import UNIT_CARRY, Branch, Each, Run, ScheduleIr, Step

__all__ = ["fuse_each"]


def fuse_each(ir: ScheduleIr, rule: Fuse) -> Result[ScheduleIr, Violation]:
    """Fuses two adjacent parallel `Each` loops, bypassing tile-local HBM store/load bridges."""
    layouts = {t.name: t for t in ir.tensors}
    seen, done, err = [0], [False], list[Violation]()

    def flat_runs(steps: tuple[Step, ...]) -> list[Run]:
        return [
            r for s in steps for r in (
                (s,) if isinstance(s, Run) else flat_runs(s.body) if isinstance(s, Each)
                else (*flat_runs(s.then_body), *flat_runs(s.else_body))
            )
        ]  # fmt: skip

    def rename_var(steps: tuple[Step, ...], old: str, new: str) -> tuple[Step, ...]:
        out: list[Step] = []
        for s in steps:
            if isinstance(s, Run):
                pos = tuple(
                    Index(var=new, shift=p.shift) if isinstance(p, Index) and p.var == old else p
                    for p in s.position
                )
                out.append(s.model_copy(update={"position": pos}))
            elif isinstance(s, Each):
                nb = s.body if s.var == old else rename_var(s.body, old, new)
                out.append(s.model_copy(update={"body": nb}))
            else:
                gd = IndexEq(var=new, slot=s.guard.slot) if (
                    isinstance(s.guard, IndexEq) and s.guard.var == old
                ) else s.guard  # fmt: skip
                out.append(s.model_copy(update={
                    "guard": gd, "then_body": rename_var(s.then_body, old, new),
                    "else_body": rename_var(s.else_body, old, new),
                }))  # fmt: skip
        return tuple(out)

    def rename_ops(steps: tuple[Step, ...], subs: PyMapping[str, str]) -> tuple[Step, ...]:
        if not subs:
            return steps
        out: list[Step] = []
        for s in steps:
            if isinstance(s, Run):
                ops = tuple(
                    Operand(name=subs.get(o.name, o.name), access=o.access) for o in s.operands
                )
                mvs = tuple(subs.get(m, m) for m in s.move_operands)
                out.append(s.model_copy(update={"operands": ops, "move_operands": mvs}))
            elif isinstance(s, Each):
                cset = frozenset(unpack_names(s.carry))
                inner = {k: v for k, v in subs.items() if k not in cset}
                out.append(s.model_copy(update={
                    "init": sub_packed(s.init, subs), "result": sub_packed(s.result, inner),
                    "body": rename_ops(s.body, inner),
                }))  # fmt: skip
            else:
                out.append(s.model_copy(update={
                    "then_body": rename_ops(s.then_body, subs),
                    "else_body": rename_ops(s.else_body, subs),
                }))  # fmt: skip
        return tuple(out)

    def slots_of(e: Each) -> list[tuple[str, str, str, str]] | None:
        if not e.has_carry:
            return []
        cs, rs = raw_slots(e.carry), raw_slots(e.result)
        ins = raw_slots(e.init if e.init is not None else e.carry)
        bs = raw_slots(e.bind) if e.bind else ("_",) * len(cs)
        if not (len(cs) == len(ins) == len(rs) == len(bs)):
            return None
        return list(zip(cs, ins, rs, bs, strict=True))

    def is_tstore(r: Run, var: str) -> bool:
        hbm_out = isinstance(layouts.get(r.output), ly.HbmTensor)
        kind_ok = r.op_kind is OpKind.TILE_STORE or r.role is OpRole.STORE or (
            is_dma_method(r.method) and len(r.operands) == 2 and hbm_out
        )  # fmt: skip
        idx_ok = any(isinstance(p, Index) and p.var == var and p.shift == 0 for p in r.position)
        return kind_ok and idx_ok and all(o.access == Access.AFFINE for o in r.operands)

    def is_tload(r: Run, var: str, src: str) -> bool:
        kind_ok = r.op_kind is OpKind.TILE_LOAD or r.role is OpRole.LOAD or (
            is_dma_method(r.method) and isinstance(layouts.get(r.output), ly.DmTensor)
        )  # fmt: skip
        op_ok = len(r.operands) == 1 and r.operands[0].name == src
        acc_ok = op_ok and r.operands[0].access == Access.AFFINE
        idx_ok = any(isinstance(p, Index) and p.var == var and p.shift == 0 for p in r.position)
        return kind_ok and acc_ok and idx_ok

    def layout_compat(a_nm: str, b_nm: str) -> bool:
        la, lb = layouts.get(a_nm), layouts.get(b_nm)
        return la is None or lb is None or (
            la.model_copy(update={"name": ""}) == lb.model_copy(update={"name": ""})
        )  # fmt: skip

    def fuse_pair(a: Each, b: Each, tail_uses: frozenset[str]) -> Each | Violation:
        a_runs, b_runs = flat_runs(a.body), flat_runs(b.body)
        if any(
            ax == rule.axis and k == IteratorKind.REDUCTION
            for r in (*a_runs, *b_runs) for ax, k in r.axes
        ):  # fmt: skip
            return Violation("Fuse", f"reduction on {rule.axis!r}")
        if any(
            isinstance(p, Index) and p.var == v and p.shift
            for runs, v in ((a_runs, a.var), (b_runs, b.var)) for r in runs for p in r.position
        ):  # fmt: skip
            return Violation("Fuse", f"shifted cross-tile access on {rule.axis!r}")
        if a.var == b.var and (a.carry, a.init, a.bind, a.result) == (
            b.carry, b.init, b.bind, b.result,
        ):  # fmt: skip
            return a.model_copy(update={"body": (*a.body, *b.body)})
        b_body = rename_var(b.body, b.var, a.var) if b.var != a.var else b.body
        a_slots, b_slots = slots_of(a), slots_of(b)
        if a_slots is None or b_slots is None:
            return Violation("Fuse", "mismatched carry tuple arity")
        bridges: dict[str, tuple[int, int, str, str, str]] = {}
        for s_idx, (c_a, i_a, r_a, b_a) in enumerate(a_slots):
            st_i = next(
                (
                    k for k, x in enumerate(a.body)
                    if isinstance(x, Run) and (x.bind == r_a or r_a in x.all_outputs())
                ),
                None,
            )  # fmt: skip
            if st_i is None or not isinstance(st := a.body[st_i], Run):
                continue
            if not is_tstore(st, a.var) or len(st.operands) != 2:
                continue
            o0, o1 = st.operands[0].name, st.operands[1].name
            dm_v = o1 if o0 == c_a else (o0 if o1 == c_a else None)
            if dm_v is None or any(
                c_a in collect_uses((x,)) for k, x in enumerate(a.body) if k != st_i
            ):
                continue
            bridges[b_a] = (s_idx, st_i, dm_v, c_a, i_a)
        b_init_names, b_body_uses = frozenset(unpack_names(b.init)), collect_uses(b_body)
        drop_a, drop_b, b_subs = set[int](), set[int](), dict[str, str]()
        drop_a_slots, drop_b_slots = set[int](), set[int]()
        merged_slots: list[tuple[str, str, str, str]] = []
        for nm in unpack_names(a.bind):
            if nm not in b_init_names and nm not in b_body_uses:
                continue
            if nm not in bridges:
                return Violation("Fuse", f"non-tile-local dependency on {nm!r}")
            a_si, st_i, dm_v, c_a, i_a = bridges[nm]
            if nm in b_init_names:
                b_hits = [k for k, sl in enumerate(b_slots) if sl[1] == nm]
                if len(b_hits) != 1 or nm in tail_uses:
                    return Violation("Fuse", f"illegal in-place bridge on {nm!r}")
                b_si = b_hits[0]
                c_b, _, r_b, b_b = b_slots[b_si]
                for k, x in enumerate(b_body):
                    uses = collect_uses((x,))
                    if nm not in uses and c_b not in uses:
                        continue
                    if isinstance(x, Run) and (is_tload(x, a.var, c_b) or is_tload(x, a.var, nm)):
                        if not layout_compat(dm_v, x.output):
                            return Violation("Fuse", f"layout mismatch bypassing {nm!r}")
                        drop_b.add(k)
                        b_subs[x.bind], b_subs[x.output] = dm_v, dm_v
                    elif isinstance(x, Run) and is_tstore(x, a.var) and c_b in uses:
                        b_subs[c_b] = c_a
                    else:
                        return Violation("Fuse", f"illegal cross-tile use of {nm!r}")
                drop_a.add(st_i)
                drop_a_slots.add(a_si)
                drop_b_slots.add(b_si)
                merged_slots.append((c_a, i_a, r_b, b_b))
            else:
                for k, x in enumerate(b_body):
                    if nm not in collect_uses((x,)):
                        continue
                    if (
                        isinstance(x, Run)
                        and is_tload(x, a.var, nm)
                        and layout_compat(dm_v, x.output)
                    ):
                        drop_b.add(k)
                        b_subs[x.bind], b_subs[x.output] = dm_v, dm_v
                    else:
                        return Violation("Fuse", f"illegal cross-tile use of {nm!r}")
                if nm not in tail_uses:
                    drop_a.add(st_i)
                    drop_a_slots.add(a_si)
        kept_a = tuple(x for k, x in enumerate(a.body) if k not in drop_a)
        kept_b = rename_ops(tuple(x for k, x in enumerate(b_body) if k not in drop_b), b_subs)
        if collect_locals(kept_a) & collect_locals(kept_b):
            return Violation("Fuse", "conflicting local names in fused body")
        kept_slots = [
            *(sl for k, sl in enumerate(a_slots) if k not in drop_a_slots),
            *merged_slots,
            *(sl for k, sl in enumerate(b_slots) if k not in drop_b_slots),
        ]
        if not kept_slots:
            carry, init, res, bind = UNIT_CARRY, None, None, None
        else:
            cs, ins, rs, bs = zip(*kept_slots, strict=True)
            carry, init, res = pack_tuple(cs), pack_tuple(ins), pack_tuple(rs)
            bind = None if all(k == "_" for k in bs) else pack_tuple(bs)
        return a.model_copy(update={
            "carry": carry, "init": init, "result": res, "bind": bind,
            "tile_axis": a.tile_axis or b.tile_axis, "body": (*kept_a, *kept_b),
        })  # fmt: skip

    def walk(seq: tuple[Step, ...], outer_uses: frozenset[str]) -> tuple[Step, ...]:
        for i in range(len(seq) - 1):
            a, b = seq[i], seq[i + 1]
            if (
                not done[0] and isinstance(a, Each) and isinstance(b, Each)
                and a.axis == rule.axis and b.axis == rule.axis
                and a.count == b.count and a.tile == b.tile and a.trip_offset == b.trip_offset
                and (a.tile_axis == b.tile_axis or a.tile_axis is None or b.tile_axis is None)
            ):  # fmt: skip
                if seen[0] == rule.index:
                    fused = fuse_pair(a, b, collect_uses(seq[i + 2 :]) | outer_uses)
                    if isinstance(fused, Violation):
                        err.append(fused)
                        return seq
                    done[0] = True
                    return (*seq[:i], fused, *seq[i + 2 :])
                seen[0] += 1
        return tuple(
            s.model_copy(update={"body": walk(s.body, frozenset(unpack_names(s.result)))})
            if isinstance(s, Each) else s.model_copy(update={
                "then_body": walk(s.then_body, outer_uses),
                "else_body": walk(s.else_body, outer_uses),
            }) if isinstance(s, Branch) else s for s in seq
        )  # fmt: skip

    body = walk(ir.body, frozenset())
    if err:
        return Err(err[0])
    if not done[0]:
        return Err(Violation("Fuse", f"no pair #{rule.index}"))
    return Ok(ir.model_copy(update={"body": body}))
