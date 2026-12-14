"""Statement-body walker for VISA JSON lowering and SSA DM liveness tracking."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

from ..work import Allocation, Edge, Item
from .liveness import RETURN_ORIGIN, LiveTracker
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
        """Walks a VISA `For` loop, tracking phi aliases and extending loop-carried lives."""
        for phi in loop.phi_functions:
            if phi.rhs1 is not None:
                self.live.use(phi.rhs1, si, self.fn_name)
                if phi.lhs is not None:
                    self.live.alias(phi.lhs, phi.rhs1)
        start_inner = self.stmt_idx
        self.walk(loop.inner)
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
        """Walks both arms of a VISA `Branch` and records join phi uses and aliases."""
        self.walk(branch.then_branch)
        self.walk(branch.else_branch)
        end_br = max(0, self.stmt_idx - 1)
        for phi in branch.phi_functions:
            self.live.use(phi.rhs1, end_br, self.fn_name)
            self.live.use(phi.rhs2, end_br, self.fn_name)
            if phi.rhs1 is not None and phi.lhs is not None:
                self.live.alias(phi.lhs, phi.rhs1)
