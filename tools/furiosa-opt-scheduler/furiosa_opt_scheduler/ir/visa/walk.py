"""Statement-body walker for VISA JSON lowering and SSA DM liveness tracking."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, replace

from ..work import Allocation, Dpe, Edge, Hbm, Item, Link, Sram, Switch, Te, Ve, scale_count
from .liveness import RETURN_ORIGIN, DmLive, LiveTracker
from .lower import lower_op, sram_alloc
from .schema import RawBranch, RawFor, RawStatement, RawTensorOp, VisaOpKind
from .span import CallerSpan, OriginKey, extract_origin

__all__ = ["WalkState"]


@dataclass(slots=True)
class WalkState:
    """Lowering accumulator populated while walking one VISA function body."""

    fn_name: str
    chips: int
    origin_map: Mapping[OriginKey, str] | None
    items: list[Item] = field(default_factory=list)
    spans: list[tuple[CallerSpan, ...]] = field(default_factory=list)
    edges: list[Edge] = field(default_factory=list)
    allocs: list[Allocation] = field(default_factory=list)
    producers: dict[int, str] = field(default_factory=dict)
    live: LiveTracker = field(default_factory=LiveTracker)
    stmt_idx: int = 0

    def walk(self, stmts: tuple[RawStatement, ...]) -> None:
        """Walks VISA statements in order, emitting work items, edges, allocations, and lives."""
        for stmt in stmts:
            si = self.stmt_idx
            self.stmt_idx += 1
            origin, spans = extract_origin(stmt.metadata, self.fn_name, self.origin_map)
            kind = stmt.kind
            alias = kind.alias or kind.alias_mut
            if alias is not None:
                if alias.src is not None:
                    self.live.use(alias.src, si, origin)
                    if alias.var is not None:
                        self.live.alias(alias.var, alias.src)
                        if alias.src in self.producers:
                            self.producers[alias.var] = self.producers[alias.src]
            elif kind.decl is not None:
                var_id = kind.decl.var
                alloc = sram_alloc(origin, kind.decl.shape, kind.decl.element_type)
                if alloc is not None:
                    self.allocs.append(alloc)
                if var_id is not None:
                    self.producers[var_id] = origin
                    if alloc is not None:
                        self.live.define(var_id, alloc, si)
            elif kind.tensor_op is not None and len(kind.tensor_op) == 1:
                self.walk_tensor_op(kind.tensor_op, origin, spans, si)
            elif kind.scalar_from_tensor is not None:
                self.live.use(kind.scalar_from_tensor.tensor, si, origin)
            elif kind.ret is not None:
                for rv in kind.ret.values:
                    self.live.use(rv, si, RETURN_ORIGIN)
            elif kind.for_loop is not None:
                self.walk_for(kind.for_loop, si)
            elif kind.branch is not None:
                self.walk_branch(kind.branch)

    def walk_tensor_op(
        self,
        op_wrap: dict[VisaOpKind | str, RawTensorOp],
        origin: str,
        spans: tuple[CallerSpan, ...],
        si: int,
    ) -> None:
        """Lowers one `TensorOp` statement and updates dataflow edges and SSA liveness."""
        op_tag, op = next(iter(op_wrap.items()))
        for var in op.input_vars():
            self.live.use(var, si, origin)
            if (src_origin := self.producers.get(var)) is not None:
                self.edges.append(Edge(src_origin, origin, "data"))
        lowered = lower_op(op_tag, op, origin, self.chips)
        self.items.extend(lowered.items)
        self.spans.extend((spans,) * len(lowered.items))
        if lowered.alloc is not None:
            self.allocs.append(lowered.alloc)
        if lowered.scratch is not None:
            self.allocs.append(lowered.scratch)
            tmp_var = -(si + 1)
            self.live.define(tmp_var, lowered.scratch, si)
            self.live.use(tmp_var, si, origin)
        out_v = op.output_var()
        if op_tag is VisaOpKind.LOW_LEVEL_RESHAPE:
            if op.input is not None and out_v is not None:
                self.live.alias(out_v, op.input)
        elif (tgt := op.write_view_target()) is not None and out_v is not None:
            self.live.alias(out_v, tgt)
        elif lowered.defined is not None:
            self.live.define(lowered.defined.var, lowered.defined.alloc, si)
        if out_v is not None:
            self.producers[out_v] = origin

    def walk_for(self, loop: RawFor, si: int) -> None:
        """Walks a VISA `For` loop, scaling static inner-loop work by trip count."""
        for phi in loop.phi_functions:
            if phi.rhs1 is not None:
                self.live.use(phi.rhs1, si, self.fn_name)
                if phi.lhs is not None:
                    self.live.alias(phi.lhs, phi.rhs1)
        start_inner = self.stmt_idx
        item_start = len(self.items)
        self.walk(loop.inner)
        trips = loop.static_trips()
        if trips > 1 and item_start < len(self.items):
            body_items = self.items[item_start:]
            body_spans = self.spans[item_start:]
            if not (any(body_spans) and len({it.origin for it in body_items}) > 1):
                fac = float(trips)
                self.items[item_start:] = [
                    replace(it, macs=scale_count(it.macs, fac))
                    if isinstance(it, Dpe)
                    else it.scale(fac)
                    for it in body_items
                ]
        end_inner = max(start_inner, self.stmt_idx - 1)
        handed_off: set[int] = set()
        for phi in loop.phi_functions:
            killed = self.live.handoff_phi(phi.lhs, phi.rhs1, phi.rhs2, start_inner)
            if killed is not None:
                handed_off.add(killed)
            else:
                self.live.use(phi.rhs1, end_inner, self.fn_name)
            self.live.use(phi.rhs2, end_inner, self.fn_name)
        self.live.extend_loop(start_inner, end_inner, frozenset(handed_off))

    def walk_branch(self, branch: RawBranch) -> None:
        """Walks mutually exclusive `Branch` arms, keeping the heavier arm per origin."""
        start_idx = self.stmt_idx
        pre_defs = frozenset(self.live.defs)

        def item_weight(item: Item) -> int:
            match item:
                case Dpe():
                    return item.macs
                case Ve():
                    return item.ops
                case Te() | Hbm() | Sram() | Switch() | Link():
                    return item.bytes_count

        def fork_arm(stmts: tuple[RawStatement, ...]) -> WalkState:
            live = LiveTracker(
                dict(self.live.aliases),
                dict(self.live.defs),
                dict(self.live.last_use),
                {k: set(v) for k, v in self.live.uses.items()},
            )
            arm = WalkState(
                self.fn_name, self.chips, self.origin_map,
                producers=dict(self.producers), live=live, stmt_idx=start_idx,
            )  # fmt: skip
            arm.walk(stmts)
            return arm

        def arm_rank(arm: WalkState) -> tuple[int, int, int]:
            lives = tuple(
                DmLive(
                    buf.origin,
                    buf.allocated,
                    buf.live,
                    buf.def_stmt,
                    arm.live.last_use[var],
                    tuple(sorted(arm.live.uses[var])),
                    buf.axes,
                )  # fmt: skip
                for var, buf in arm.live.defs.items()
                if var not in pre_defs
            )
            return (
                DmLive.sweep_peak(lives),
                sum(item_weight(it) for it in arm.items),
                len(arm.items),
            )

        then_st, else_st = fork_arm(branch.then_branch), fork_arm(branch.else_branch)
        self.stmt_idx = max(then_st.stmt_idx, else_st.stmt_idx)

        t_items: dict[str, list[tuple[Item, tuple[CallerSpan, ...]]]] = {}
        e_items: dict[str, list[tuple[Item, tuple[CallerSpan, ...]]]] = {}
        for item, span in zip(then_st.items, then_st.spans, strict=True):
            t_items.setdefault(item.origin, []).append((item, span))
        for item, span in zip(else_st.items, else_st.spans, strict=True):
            e_items.setdefault(item.origin, []).append((item, span))
        for orig in dict.fromkeys(it.origin for it in (*then_st.items, *else_st.items)):
            tl, el = t_items.get(orig, []), e_items.get(orig, [])
            tk = (sum(item_weight(it) for it, _ in tl), len(tl))
            ek = (sum(item_weight(it) for it, _ in el), len(el))
            for item, span in tl if tk >= ek else el:
                self.items.append(item)
                self.spans.append(span)

        t_allocs: dict[str, list[Allocation]] = {}
        e_allocs: dict[str, list[Allocation]] = {}
        for alloc in then_st.allocs:
            t_allocs.setdefault(alloc.origin, []).append(alloc)
        for alloc in else_st.allocs:
            e_allocs.setdefault(alloc.origin, []).append(alloc)
        for orig in dict.fromkeys(a.origin for a in (*then_st.allocs, *else_st.allocs)):
            ta, ea = t_allocs.get(orig, []), e_allocs.get(orig, [])
            self.allocs.extend(
                ta if sum(a.allocated for a in ta) >= sum(a.allocated for a in ea) else ea
            )

        self.edges.extend(dict.fromkeys((*then_st.edges, *else_st.edges)))
        for var in pre_defs:
            self.live.last_use[var] = max(then_st.live.last_use[var], else_st.live.last_use[var])
            self.live.uses[var] = then_st.live.uses[var] | else_st.live.uses[var]

        pick_then = arm_rank(then_st) >= arm_rank(else_st)
        win = then_st if pick_then else else_st
        for var, buf in win.live.defs.items():
            if var not in pre_defs:
                self.live.defs[var] = buf
                self.live.last_use[var] = win.live.last_use[var]
                self.live.uses[var] = set(win.live.uses[var])
        self.live.aliases.update(win.live.aliases)
        self.producers.update(win.producers)

        end_br = max(start_idx, self.stmt_idx - 1)
        for phi in branch.phi_functions:
            primary, fallback = (phi.rhs1, phi.rhs2) if pick_then else (phi.rhs2, phi.rhs1)
            chosen = (
                primary
                if primary is not None and self.live.root(primary) in self.live.defs
                else fallback
                if fallback is not None and self.live.root(fallback) in self.live.defs
                else primary
                if primary is not None
                else fallback
            )
            self.live.use(chosen, end_br, self.fn_name)
            if chosen is not None and phi.lhs is not None:
                self.live.alias(phi.lhs, chosen)
                if chosen in self.producers:
                    self.producers[phi.lhs] = self.producers[chosen]
