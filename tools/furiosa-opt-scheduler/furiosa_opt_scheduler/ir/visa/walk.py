"""Statement-body walker for VISA JSON lowering and SSA DM liveness tracking."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

from ..work import Allocation, Dpe, Edge, Item, MemorySpace, Ve
from .arms import for_static_trips
from .liveness import RETURN_ORIGIN
from .lower import lower_op, sram_alloc
from .schema import RawBranch, RawFor, RawStatement, RawTensorOp, VisaOpKind
from .span import CallerSpan, OriginKey, extract_origin
from .tracker import LiveTracker

__all__ = ["WalkState", "lookup_axis_size"]


def lookup_axis_size(ax_map: Mapping[str, int] | None, tile_axis: str | None) -> int | None:
    """Resolves dumped extent of `tile_axis` (exact, case-insensitive, or numeric-suffix stem)."""
    if not tile_axis or not ax_map:
        return None
    if (exact := ax_map.get(tile_axis)) is not None and exact > 0:
        return exact
    low = tile_axis.lower()
    if (
        ci := next((sz for k, sz in ax_map.items() if k.lower() == low and sz > 0), None)
    ) is not None:
        return ci
    stem = low.rstrip("0123456789")
    if stem and stem != low:
        return next(
            (
                sz
                for k, sz in ax_map.items()
                if sz > 0 and k.lower().startswith(stem) and k[len(stem) :].isdigit()
            ),
            None,
        )
    return None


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

    def walk(self, stmts: tuple[RawStatement, ...]) -> None:
        """Walks VISA statements in order, emitting work items, edges, allocations, and lives."""
        for stmt in stmts:
            si, self.stmt_idx = self.stmt_idx, self.stmt_idx + 1
            origin, spans = extract_origin(stmt.metadata, self.fn_name, self.origin_map)
            kind = stmt.kind
            if (alias := kind.alias or kind.alias_mut) is not None:
                if alias.src is not None:
                    for tr in self.trackers:
                        tr.use(alias.src, si, origin)
                    if alias.var is not None:
                        for tr in self.trackers:
                            tr.alias(alias.var, alias.src)
                        if alias.src in self.producers:
                            self.producers[alias.var] = self.producers[alias.src]
            elif kind.decl is not None:
                alloc = sram_alloc(origin, kind.decl.shape, kind.decl.element_type)
                if alloc is not None:
                    self.allocs.append(alloc)
                if (var_id := kind.decl.var) is not None:
                    self.producers[var_id] = origin
                    if alloc is not None:
                        for tr in self.trackers:
                            tr.define(var_id, alloc, si)
            elif kind.tensor_op is not None and len(kind.tensor_op) == 1:
                self.walk_tensor_op(kind.tensor_op, origin, spans, si)
            elif kind.scalar_from_tensor is not None:
                for tr in self.trackers:
                    tr.use(kind.scalar_from_tensor.tensor, si, origin)
            elif kind.ret is not None:
                for rv in kind.ret.values:
                    for tr in self.trackers:
                        tr.use(rv, si, RETURN_ORIGIN)
            elif kind.for_loop is not None:
                self.walk_for(kind.for_loop, si)
            elif kind.branch is not None:
                self.walk_branch(kind.branch)

    def walk_tensor_op(
        self, op_wrap: dict[VisaOpKind | str, RawTensorOp],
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
        if op_tag is VisaOpKind.LOW_LEVEL_RESHAPE and op.input is not None and out_v is not None:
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

    def walk_for(self, loop: RawFor, si: int) -> None:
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

    def walk_branch(self, branch: RawBranch) -> None:
        """Walks mutually exclusive `Branch` arms, keeping both arms at disjoint indices."""
        start_idx = self.stmt_idx

        def item_weight(it: Item) -> int:
            if isinstance(it, Dpe):
                return it.macs
            return it.ops if isinstance(it, Ve) else it.bytes_count

        def fork_arm(stmts: tuple[RawStatement, ...], arm_start: int) -> WalkState:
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
            tk = (sum(item_weight(it) for it, _, _ in tl), len(tl))
            ek = (sum(item_weight(it) for it, _, _ in el), len(el))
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
