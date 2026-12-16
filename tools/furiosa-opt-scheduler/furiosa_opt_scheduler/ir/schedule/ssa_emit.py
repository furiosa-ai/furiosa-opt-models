"""Lossless emitter projecting solved `ScheduleIr` back onto canonical v1 `SsaSchedule`."""

from __future__ import annotations

from dataclasses import dataclass

from . import ssa
from . import terms as tm
from .format import strip_pipeline_suffix
from .layout import Tensor
from .names import SKIP_TOKS, ZERO_INIT_TOKS, collect_uses, raw_slots
from .ssa import SsaSchedule, SsaStep, SsaTensor, StepId, ValId
from .ssa_index import SourceIndex, merge_source_tensors, used_vids
from .tree import Branch, Each, Run, ScheduleIr, Step

__all__ = ["SsaEmitter", "to_ssa"]


@dataclass(slots=True)
class SsaEmitter:
    """Projects a rewritten `ScheduleIr` back into a schema-valid v1 `SsaSchedule`."""

    schedule: ScheduleIr
    source: SsaSchedule
    index: SourceIndex
    name_to_src: dict[str, ValId]
    sched_tensors: dict[str, Tensor]
    tensors: dict[ValId, SsaTensor]
    claimed: set[ValId]
    next_vid: int
    next_sid: int

    @classmethod
    def of(cls, schedule: ScheduleIr, source: SsaSchedule) -> SsaEmitter:
        """Builds emitter state, applying `schedule.tensors` layout and residency updates."""
        index = SourceIndex.of(source)
        smap, tensors = merge_source_tensors(source, schedule, index)
        name_to_src = {nm: v for v, nm in index.val_name.items()}
        claimed = set(source.inputs) | set(index.empty_vids)
        return cls(
            schedule, source, index, name_to_src, smap, tensors, claimed,
            max(source.tensors, default=-1) + 1, 0,
        )  # fmt: skip

    def resolve_tensor(self, name: str, fallback: ValId | str | None = None) -> SsaTensor:
        if (src_v := self.name_to_src.get(name)) is not None:
            return self.tensors[src_v].model_copy(update={"name": name})
        if (st := self.sched_tensors.get(name)) is not None:
            sc = self.sched_tensors.get(f"{name}_scales") or self.sched_tensors.get(f"{name}_scale")
            if sc is not None:
                return ssa.ScaledTensor(name=name, data=st, scale=sc)
            return st.model_copy(update={"name": name})
        if (base := strip_pipeline_suffix(name)) != name:
            hit = (
                self.tensors[self.name_to_src[base]]
                if base in self.name_to_src else self.sched_tensors.get(base)
            )  # fmt: skip
            if hit is not None:
                return hit.model_copy(update={"name": name})
        if isinstance(fallback, int):
            return self.tensors[ValId(fallback)].model_copy(update={"name": name})
        if isinstance(fallback, str) and fallback and fallback != name:
            return self.resolve_tensor(fallback).model_copy(update={"name": name})
        return next(iter(self.tensors.values())).model_copy(update={"name": name})

    def alloc_val(
        self, name: str, fallback: ValId | str | None = None, *, reuse_source: bool = True
    ) -> ValId:
        if reuse_source and (o := self.name_to_src.get(name)) is not None and o not in self.claimed:
            self.claimed.add(o)
            return o
        vid, self.next_vid = ValId(self.next_vid), self.next_vid + 1
        self.tensors[vid] = self.resolve_tensor(name, fallback)
        self.claimed.add(vid)
        return vid

    def resolve_use(
        self, name: str, env: dict[str, ValId], fallback: ValId | str | None = None
    ) -> ValId:
        if name in env:
            return env[name]
        if name in ZERO_INIT_TOKS:
            return self.alloc_val(f"empty_{self.next_vid}", fallback, reuse_source=False)
        return self.name_to_src.get(name) or self.alloc_val(name, fallback, reuse_source=False)

    def convert_pos(
        self, pos: tm.Position, idx: int, op_axes: tuple[str, ...], axes: tuple[str, ...]
    ) -> ssa.LoopIndex:
        if isinstance(pos, tm.Index):
            return ssa.Loop(var=pos.var, off=pos.shift)
        axis = (
            op_axes[idx] if idx < len(op_axes)
            else axes[-1] if axes
            else self.schedule.counts[-1].axis if self.schedule.counts else "Axis"
        )  # fmt: skip
        return (
            ssa.Start(axis=axis, off=pos.step)
            if pos.step >= 0
            else ssa.End(axis=axis, off=pos.step)
        )

    def convert_run(self, run: Run, env: dict[str, ValId], axes: tuple[str, ...]) -> ssa.OpStep:
        cand = self.index.ops.get(run.named)
        src_op = cand if cand is not None and run.op.partition("<")[0] == cand.op else None
        sid, self.next_sid = StepId(self.next_sid), self.next_sid + 1
        cargs = (
            tuple((k, v) for (k, _), v in zip(src_op.const_args, run.type_args, strict=True))
            if src_op is not None and len(run.type_args) == len(src_op.const_args)
            else tuple((f"T{i}", v) for i, v in enumerate(run.type_args))
            if run.type_args else (src_op.const_args if src_op is not None else ())
        )  # fmt: skip
        t_it = iter(ssa.TensorRef(val=self.resolve_use(o.name, env)) for o in run.operands)
        op_ax = self.index.op_axes.get(run.named, ()) if src_op is not None else ()
        i_it = iter(
            ssa.IndexRef(index=self.convert_pos(p, i, op_ax, axes))
            for i, p in enumerate(run.position)
        )
        args: list[ssa.StepOperand] = []
        if src_op is not None:
            for a in src_op.args:
                if (nxt := next(t_it if isinstance(a, ssa.TensorRef) else i_it, None)) is not None:
                    args.append(nxt)
        args.extend((*t_it, *i_it))
        names: tuple[str, ...] = () if (src_op is not None and not src_op.outs) else (
            run.outputs if run.outputs else ((run.output,) if run.output else ())
        )  # fmt: skip
        outs: list[ValId] = []
        for idx, nm in enumerate(names):
            fb: ValId | str | None = run.dst_tensor or (
                src_op.outs[idx] if src_op is not None and idx < len(src_op.outs) else None
            )
            env[nm] = (vid := self.alloc_val(nm, fb))
            outs.append(vid)
        if len(outs) == 1 and names and run.bind and run.bind != names[0]:
            env[run.bind] = outs[0]
        return ssa.OpStep(
            id=sid, op=src_op.op if src_op is not None else run.op, const_args=cargs,
            method=run.method, args=tuple(args), outs=tuple(outs),
        )  # fmt: skip

    def convert_block(
        self, steps: tuple[Step, ...], env: dict[str, ValId],
        axes: tuple[str, ...], needed: frozenset[str],
    ) -> tuple[SsaStep, ...]:  # fmt: skip
        out: list[SsaStep] = []
        for idx, step in enumerate(steps):
            match step:
                case Run():
                    out.append(self.convert_run(step, env, axes))
                case Each():
                    out.append(self.convert_each(step, env, axes))
                case Branch():
                    after = collect_uses(steps[idx + 1 :]) | needed
                    out.append(self.convert_branch(step, env, axes, after))
        return tuple(out)

    def convert_each(
        self, each: Each, env: dict[str, ValId], axes: tuple[str, ...]
    ) -> ssa.FoldStep:
        b_env, p_s = dict(env), raw_slots(each.carry) if each.has_carry else ()
        i_s = raw_slots(each.init) if each.init is not None else p_s
        r_s = raw_slots(each.result) if each.result is not None else p_s
        b_s = raw_slots(each.bind) if each.bind is not None else ("_",) * len(p_s)
        prep: list[tuple[ValId, str, ValId, str, str]] = []
        for idx, p_nm in enumerate(p_s):
            iv = self.resolve_use(i_s[idx] if idx < len(i_s) else "_", env, fallback=p_nm)
            b_env[p_nm] = (pv := self.alloc_val(p_nm, fallback=iv))
            r_nm, b_nm = r_s[idx] if idx < len(r_s) else "_", b_s[idx] if idx < len(b_s) else "_"
            prep.append((iv, p_nm, pv, r_nm, b_nm))
        res_need = frozenset(n for n in r_s if n not in SKIP_TOKS)
        body = self.convert_block(each.body, b_env, (*axes, each.axis), res_need)
        carries: list[ssa.CarryEdge] = []
        for iv, p_nm, pv, r_nm, b_nm in prep:
            rv = self.resolve_use(r_nm, b_env, fallback=pv)
            if b_nm in SKIP_TOKS:
                ov = self.alloc_val(f"{p_nm}_out", fallback=rv, reuse_source=False)
            else:
                env[b_nm] = (ov := self.alloc_val(b_nm, fallback=rv))
            carries.append(ssa.CarryEdge(init=iv, param=pv, result=rv, out=ov))
        return ssa.FoldStep(
            axis=each.axis, tile=each.tile, start=ssa.Start(axis=each.axis, off=0),
            end=ssa.End(axis=each.axis, off=each.trip_offset), var=each.var,
            carries=tuple(carries), body=body,
        )  # fmt: skip

    def convert_branch(
        self, br: Branch, env: dict[str, ValId], axes: tuple[str, ...], needed: frozenset[str]
    ) -> ssa.BranchStep:
        t_env, e_env = dict(env), dict(env)
        tb = self.convert_block(br.then_body, t_env, axes, needed)
        eb = self.convert_block(br.else_body, e_env, axes, needed)
        used = used_vids((*tb, *eb))
        inps = tuple(
            dict.fromkeys(v for v in env.values() if v in used and v not in self.index.empty_vids)
        )
        merges: list[ssa.MergeEdge] = []
        for nm in sorted(needed):
            if (
                nm in t_env
                and nm in e_env
                and (t_env[nm] != env.get(nm) or e_env[nm] != env.get(nm))
            ):
                tv, ev = t_env[nm], e_env[nm]
                if tv == ev:
                    env[nm] = tv
                else:
                    ov = self.alloc_val(f"{nm}_merged", fallback=tv, reuse_source=False)
                    env[nm] = ov
                    merges.append(ssa.MergeEdge(then_val=tv, else_val=ev, out=ov))
        return ssa.BranchStep(
            axis=br.axis, threshold=br.threshold, inputs=inps, merges=tuple(merges),
            then_body=tb, else_body=eb,
        )  # fmt: skip

    def emit(self) -> SsaSchedule:
        env = {self.index.val_name[v]: v for v in self.source.inputs}
        out_names = tuple(self.index.val_name[v] for v in self.source.outputs)
        body = self.convert_block(self.schedule.body, env, (), frozenset(out_names))
        outputs = tuple(
            env.get(nm, env.get(f"{nm}_last", vid))
            for vid, nm in zip(self.source.outputs, out_names, strict=True)
        )
        live = set(self.source.inputs) | set(outputs) | used_vids(body)
        return SsaSchedule(
            family=self.schedule.family, chips=self.schedule.chips, inputs=self.source.inputs,
            outputs=outputs, tensors={v: t for v, t in self.tensors.items() if v in live},
            body=body,
        )  # fmt: skip


def to_ssa(schedule: ScheduleIr, source: SsaSchedule) -> SsaSchedule:
    """Converts a solved `ScheduleIr` back into a schema-valid v1 `SsaSchedule`."""
    return SsaEmitter.of(schedule, source).emit()
