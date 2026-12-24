"""Statement-body walker for VISA JSON lowering and SSA DM liveness tracking."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

from ..work import Allocation, Dpe, Edge, Item, MemorySpace, Ve
from . import schema as vs
from .arms import for_static_trips
from .liveness import RETURN_ORIGIN
from .lower import lower_op, sram_alloc
from .meta import CallerSpan, OriginKey, extract_origin, lookup_axis_size
from .tracker import LiveTracker

__all__ = ["WalkState", "lookup_axis_size"]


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
    trf_live: LiveTracker = field(default_factory=lambda: LiveTracker(space=MemorySpace.TRF))
    vrf_live: LiveTracker = field(default_factory=lambda: LiveTracker(space=MemorySpace.VRF))
    stmt_idx: int = 0
    for_depth: int = 0
    item_outer_trips: list[int] = field(default_factory=list)
    origin_axes: dict[str, dict[str, int]] = field(default_factory=dict)

    @property
    def trackers(self) -> tuple[LiveTracker, LiveTracker, LiveTracker]:
        return (self.live, self.trf_live, self.vrf_live)

    @staticmethod
    def item_weight(it: Item) -> int:
        return (
            it.macs if isinstance(it, Dpe) else (it.ops if isinstance(it, Ve) else it.bytes_count)
        )

    def walk(self, stmts: tuple[vs.RawStatement, ...]) -> None:
        """Walks VISA statements in order, emitting work items, edges, allocations, and lives."""
        rt_arms: dict[str, list[tuple[int, int]]] = {}
        for stmt in stmts:
            si, self.stmt_idx = self.stmt_idx, self.stmt_idx + 1
            origin, spans = extract_origin(stmt.metadata, self.fn_name, self.origin_map)
            match stmt.kind:
                case vs.RawAlias(src=src, var=var):
                    if src is not None:
                        for tr in self.trackers:
                            tr.use(src, si, origin)
                        if var is not None:
                            for tr in self.trackers:
                                tr.alias(var, src)
                            if src in self.producers:
                                self.producers[var] = self.producers[src]
                case vs.RawDecl(shape=shape, element_type=elem_type, var=var_id):
                    if (alloc := sram_alloc(origin, shape, elem_type)) is not None:
                        self.allocs.append(alloc)
                    if var_id is not None:
                        self.producers[var_id] = origin
                        if alloc is not None:
                            for tr in self.trackers:
                                tr.define(var_id, alloc, si)
                case vs.RawTensorOpStmt(ops=ops):
                    if len(ops) == 1:
                        self.walk_tensor_op(ops, origin, spans, si)
                case vs.RawScalarLoad(src=src):
                    if src is not None:
                        for tr in self.trackers:
                            tr.use(src, si, origin)
                case vs.RawScalarFromTensor(tensor=tensor):
                    for tr in self.trackers:
                        tr.use(tensor, si, origin)
                case vs.RawScalarExpr():
                    pass
                case vs.RawReturn(values=values):
                    for rv in values:
                        for tr in self.trackers:
                            tr.use(rv, si, RETURN_ORIGIN)
                case vs.RawFor() as loop:
                    s_it = len(self.items)
                    self.walk_for(loop, si)
                    if for_static_trips(loop) is None and len(self.items) > s_it:
                        origs = {x.origin for x in self.items[s_it:] if x.origin != self.fn_name}
                        if len(origs) == 1:
                            rt_arms.setdefault(next(iter(origs)), []).append(
                                (s_it, len(self.items))
                            )
                case vs.RawBranch() as branch:
                    self.walk_branch(branch)
                case vs.RawOtherStmt():
                    pass
        drop: set[int] = set()
        for arms in rt_arms.values():
            if len(arms) > 1:
                best = max(
                    arms,
                    key=lambda r: (
                        sum(self.item_weight(x) for x in self.items[r[0] : r[1]]),
                        r[1] - r[0],
                    ),
                )
                for s, e in arms:
                    if (s, e) != best:
                        drop.update(range(s, e))
        if drop:
            self.items = [x for i, x in enumerate(self.items) if i not in drop]
            self.spans = [x for i, x in enumerate(self.spans) if i not in drop]
            self.item_outer_trips = [
                x for i, x in enumerate(self.item_outer_trips) if i not in drop
            ]

    def walk_tensor_op(
        self, op_wrap: dict[vs.VisaOpKind | str, vs.RawTensorOp],
        origin: str, spans: tuple[CallerSpan, ...], si: int,
    ) -> None:  # fmt: skip
        """Lowers one `TensorOp` statement and updates dataflow edges and SSA liveness."""
        op_tag, op = next(iter(op_wrap.items()))
        for var in op.input_vars():
            for tr in self.trackers:
                tr.use(var, si, origin)
            if (src_origin := self.producers.get(var)) is not None:
                self.edges.append(Edge(src_origin, origin, "data"))
        lowered = lower_op(op_tag, op, origin, self.chips)
        if lowered.axes:
            cur = self.origin_axes.setdefault(origin, {})
            for sym, sz in lowered.axes.items():
                cur[sym] = max(cur.get(sym, 0), sz)
        self.items.extend(lowered.items)
        self.spans.extend((spans,) * len(lowered.items))
        self.item_outer_trips.extend((1,) * len(lowered.items))
        if lowered.alloc is not None:
            self.allocs.append(lowered.alloc)
        if lowered.scratch is not None:
            self.allocs.append(lowered.scratch)
            tmp_var = -(si + 1)
            for tr in self.trackers:
                tr.define(tmp_var, lowered.scratch, si)
                tr.use(tmp_var, si, origin)
        out_v = op.output_var()
        if op_tag is vs.VisaOpKind.LOW_LEVEL_RESHAPE and op.input is not None and out_v is not None:
            for tr in self.trackers:
                tr.alias(out_v, op.input)
        elif (tgt := op.write_view_target()) is not None and out_v is not None:
            for tr in self.trackers:
                tr.alias(out_v, tgt)
        elif lowered.defined is not None:
            for tr in self.trackers:
                tr.define(lowered.defined.var, lowered.defined.alloc, si)
        if out_v is not None:
            self.producers[out_v] = origin

    def walk_for(self, loop: vs.RawFor, si: int) -> None:
        """Walks a VISA `For` loop, scaling static-trip bodies and extending loop-carried lives."""
        for phi in loop.phi_functions:
            if phi.rhs1 is not None:
                for tr in self.trackers:
                    tr.use(phi.rhs1, si, self.fn_name)
                    if phi.lhs is not None:
                        tr.alias(phi.lhs, phi.rhs1)
        if (trips := for_static_trips(loop)) == 0:
            return
        start_item, start_inner = len(self.items), self.stmt_idx
        self.for_depth += 1
        self.walk(loop.inner)
        self.for_depth -= 1
        if trips is not None and trips > 1:
            inner_origins = {self.items[idx].origin for idx in range(start_item, len(self.items))}
            if len(inner_origins) <= 1:
                for idx in range(start_item, len(self.items)):
                    self.items[idx] = self.items[idx].scale(trips)
                    if self.for_depth == 0:
                        self.item_outer_trips[idx] *= trips
        end_inner = max(start_inner, self.stmt_idx - 1)
        for tr in self.trackers:
            handed_off: set[int] = set()
            for phi in loop.phi_functions:
                if (killed := tr.handoff_phi(phi.lhs, phi.rhs1, phi.rhs2, start_inner)) is None:
                    tr.use(phi.rhs1, end_inner, self.fn_name)
                else:
                    handed_off.add(killed)
                tr.use(phi.rhs2, end_inner, self.fn_name)
            tr.extend_loop(start_inner, end_inner, frozenset(handed_off))

    def walk_branch(self, branch: vs.RawBranch) -> None:
        """Walks mutually exclusive `Branch` arms, keeping both arms at disjoint indices."""
        start_idx = self.stmt_idx

        def fork_arm(stmts: tuple[vs.RawStatement, ...], arm_start: int) -> WalkState:
            arm = WalkState(
                self.fn_name, self.chips, self.origin_map, producers=dict(self.producers),
                live=self.live.clone(), trf_live=self.trf_live.clone(),
                vrf_live=self.vrf_live.clone(), stmt_idx=arm_start, for_depth=self.for_depth,
            )  # fmt: skip
            arm.walk(stmts)
            return arm

        then_st = fork_arm(branch.then_branch, start_idx)
        else_st = fork_arm(branch.else_branch, then_st.stmt_idx)
        self.stmt_idx = else_st.stmt_idx

        t_i: dict[str, list[tuple[Item, tuple[CallerSpan, ...], int]]] = {}
        e_i: dict[str, list[tuple[Item, tuple[CallerSpan, ...], int]]] = {}
        t_a, e_a = dict[str, list[Allocation]](), dict[str, list[Allocation]]()
        for arm, di, da in ((then_st, t_i, t_a), (else_st, e_i, e_a)):
            for row in zip(arm.items, arm.spans, arm.item_outer_trips, strict=True):
                di.setdefault(row[0].origin, []).append(row)
            for alloc in arm.allocs:
                da.setdefault(alloc.origin, []).append(alloc)
        for orig in dict.fromkeys(it.origin for it in (*then_st.items, *else_st.items)):
            tl, el = t_i.get(orig, []), e_i.get(orig, [])
            tk = (sum(self.item_weight(it) for it, _, _ in tl), len(tl))
            ek = (sum(self.item_weight(it) for it, _, _ in el), len(el))
            for item, span, ot in tl if tk >= ek else el:
                self.items.append(item)
                self.spans.append(span)
                self.item_outer_trips.append(ot)
        for orig in dict.fromkeys(a.origin for a in (*then_st.allocs, *else_st.allocs)):
            ta, ea = t_a.get(orig, []), e_a.get(orig, [])
            sa, se = sum(a.allocated for a in ta), sum(a.allocated for a in ea)
            self.allocs.extend(ta if sa >= se else ea)
        for orig, ax_m in (*then_st.origin_axes.items(), *else_st.origin_axes.items()):
            cur = self.origin_axes.setdefault(orig, {})
            for sym, sz in ax_m.items():
                cur[sym] = max(cur.get(sym, 0), sz)
        self.edges.extend(dict.fromkeys((*then_st.edges, *else_st.edges)))
        self.producers.update(else_st.producers | then_st.producers)
        bounds = (start_idx, then_st.stmt_idx, self.stmt_idx)
        phis = tuple((p.lhs, p.rhs1, p.rhs2) for p in branch.phi_functions)
        joined = False
        for tr, t_tr, e_tr in zip(self.trackers, then_st.trackers, else_st.trackers, strict=True):
            joined = tr.merge_branch(t_tr, e_tr, bounds, phis, self.fn_name) or joined
        for phi in branch.phi_functions:
            src_p = next(
                (
                    p for v, arm in ((phi.rhs1, then_st), (phi.rhs2, else_st))
                    if v is not None and (p := arm.producers.get(v)) is not None
                ), None,
            )  # fmt: skip
            if phi.lhs is not None and src_p is not None:
                self.producers[phi.lhs] = src_p
        if joined:
            self.stmt_idx += 1
