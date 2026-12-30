"""Parse both choice arms and resolve views to their storage roots."""

from __future__ import annotations

from collections.abc import Mapping as PyMapping
from dataclasses import dataclass, field, replace

from pydantic import ValidationError

from ...result import Err, Ok, Result
from .. import work
from . import program_tree as pt
from . import schema as vs
from .access import Layout, Views
from .arms import BoundEnv, loop_bounds
from .checks import inspect_op
from .control import Var, parse_expr, scalar_vars
from .dma import bind_gather
from .lower import lower_op_strict, output_allocation, sram_alloc
from .meta import RawStatementMeta, extract_origin
from .program_tree import Phi, ProgBranch, ProgCmd, ProgFor, ProgStmt, VisaProgram, resolve_program
from .tu import Registers

__all__ = [
    "Phi", "ProgBranch", "ProgCmd", "ProgFor", "ProgStmt", "VisaProgram",
    "parse_visa_program", "resolve_program",
]  # fmt: skip

CHOICE_PREFIX = "choice:"
VIEW_OPS = frozenset({
    vs.VisaOpKind.LOW_LEVEL_RESHAPE, vs.VisaOpKind.LOW_LEVEL_SLICE,
    vs.VisaOpKind.BUFFER_SELECT, vs.VisaOpKind.BUFFER_WRITE,
})  # fmt: skip


@dataclass(slots=True)
class Parser:
    """Walks statements in program order, tracking choice scalars and view roots."""

    function: str
    chips: int
    trips: PyMapping[int, int]
    scalars: dict[int, int] = field(default_factory=dict)
    params: PyMapping[int, int] = field(default_factory=dict[int, int])
    inputs: set[int] = field(default_factory=set)
    tensors: set[int] = field(default_factory=set)
    extents: dict[int, int] = field(default_factory=dict)
    loops: set[int] = field(default_factory=set)
    enclosing: set[int] = field(default_factory=set)
    roots: pt.Roots = field(default_factory=dict)
    declarations: dict[int, vs.RawDecl] = field(default_factory=dict)
    views: Views = field(default_factory=Views)
    registers: Registers = field(default_factory=Registers)
    choice_vars: dict[int, str] = field(default_factory=dict)
    choices: dict[str, None] = field(default_factory=dict)
    next_id: int = 0
    branch_depth: int = 0
    tensor_names: dict[int, str] = field(default_factory=dict)
    scalar_names: dict[int, str] = field(default_factory=dict)

    def choice_of(self, meta: RawStatementMeta | None) -> str | None:
        """Returns and registers the innermost `choice:<name>` scope of a statement."""
        scopes = meta.operator.scopes if meta is not None and meta.operator is not None else ()
        tags = (
            s.removeprefix(CHOICE_PREFIX) for s in reversed(scopes) if s.startswith(CHOICE_PREFIX)
        )
        if (name := next(tags, None)) is not None:
            self.choices[name] = None
        return name

    def body(self, stmts: tuple[vs.RawStatement, ...]) -> Result[tuple[ProgStmt, ...], str]:
        out: list[ProgStmt] = []
        for st in stmts:
            match self.statement(st):
                case Err() as err:
                    return err
                case Ok(value=parsed):
                    out.extend(parsed)
        return Ok(tuple(out))

    def statement(self, st: vs.RawStatement) -> Result[tuple[ProgStmt, ...], str]:
        """Parses one statement; a view yields no statement, only a root entry."""
        meta = st.metadata
        scopes = meta.operator.scopes if meta is not None and meta.operator is not None else ()
        cmd = ProgCmd(self.next_id, extract_origin(meta, self.function)[0], scopes, ())
        self.next_id += 1
        match st.kind:
            case vs.RawScalarLoad(var=var, src=src):
                if (name := self.choice_of(meta)) is not None and var is not None:
                    self.choice_vars[var] = name
                elif var is not None and src is not None:
                    self.bind(var, src, cmd.origin)
                return Ok((replace(cmd, uses=pt.rooted(self.roots, (src,))),))
            case vs.RawScalarFromTensor(var=var, tensor=src, limit=limit):
                if var is not None and src is not None:
                    self.bind(var, src, cmd.origin)
                    self.extents[var] = src
                    if limit is not None and not 0 <= self.scalars.get(var, 0) <= limit:
                        return Err(f"scalar {var}: value {self.scalars[var]} outside [0, {limit}]")
                return Ok((replace(cmd, uses=pt.rooted(self.roots, (src,))),))
            case vs.RawReturn(values=values):
                return Ok((replace(cmd, uses=pt.rooted(self.roots, values)),))
            case vs.RawAlias(kind=tag, var=var, src=src):
                if var is None or src is None:
                    return Err(f"{tag} at statement {cmd.stmt_id} lacks var or src")
                self.roots[var] = pt.rooted(self.roots, (src,))
                return Ok(())
            case vs.RawDecl(var=var, shape=shape, element_type=dtype):
                if var is not None and shape and shape.region == vs.VisaRegion.DRAM:
                    self.declarations[var] = st.kind
                    self.views.layouts[var] = Layout.of(shape)
                alloc = sram_alloc(cmd.origin, shape, dtype)
                return Ok((self.create(cmd, var, alloc),))
            case vs.RawScalarExpr():
                return Ok(())
            case vs.RawTensorOpStmt(ops=ops):
                cmd = replace(cmd, reads=st.reads, writes=st.writes, waits=st.order())
                return self.tensor_op(cmd, ops)
            case vs.RawFor() as loop:
                return self.loop(loop)
            case vs.RawBranch() as branch:
                return self.branch(branch, meta)
            case vs.RawOtherStmt(tag=sync) if sync in vs.SYNCS:
                return Ok((replace(cmd, sync=sync),))
            case vs.RawOtherStmt(tag=tag):
                return Err(f"unknown VISA statement {tag!r} at statement {cmd.stmt_id}")

    def bind(self, var: int, src: int, origin: str = "") -> None:
        self.inputs.add(var)
        self.tensors.add(src)
        if name := self.tensor_names.get(src) or origin:
            self.scalar_names.setdefault(var, name)
        if src in self.params:
            self.scalars.setdefault(var, self.params[src])

    def create(self, cmd: ProgCmd, var: int | None, alloc: work.Allocation | None) -> ProgCmd:
        self.registers.record(var, alloc)
        in_dm = alloc is not None and alloc.memory is work.MemorySpace.DM
        size = alloc.allocated if alloc is not None and in_dm else 0
        return replace(cmd, defs=() if var is None else (var,), dm_bytes=size)

    def tensor_op(
        self, cmd: ProgCmd, ops: dict[vs.VisaOpKind | str, vs.RawTensorOp]
    ) -> Result[tuple[ProgStmt, ...], str]:
        """Lowers one operation, splitting its result into a fresh tensor or an in-place write."""
        if len(ops) != 1:
            return Err(f"TensorOp at statement {cmd.stmt_id} holds {len(ops)} operations")
        tag, op = next(iter(ops.items()))
        ind, chks = self.views.record(op, self.roots), inspect_op(tag, op, cmd.origin)
        cmd = replace(cmd, indirect=ind, checks=chks)
        if tag is vs.VisaOpKind.TENSOR_DMA_DRAM_CHIP_SHUFFLE and not op.args.input_shape:
            sources = pt.rooted(self.roots, (op.input,))
            if len(sources) != 1 or (decl := self.declarations.get(sources[0])) is None:
                return Err(f"shuffle at statement {cmd.stmt_id} lacks a DRAM declaration")
            args = vs.RawOpArgs(input_shape=decl.shape, input_element_type=decl.element_type or "")
            op = op.model_copy(update={"args": args})
        if isinstance(items := lower_op_strict(tag, op, cmd.origin, self.chips), Err):
            return items
        out = op.output_id()
        if tag in VIEW_OPS:
            source = op.candidates.tensors() if op.candidates is not None else (op.input, op.table)
            if out is None or not (roots := pt.rooted(self.roots, source)):
                return Err(f"{tag} at statement {cmd.stmt_id} lacks a source or a result")
            self.roots[out] = roots
            return Ok(())
        if not items.value:
            return Err(f"{tag} at statement {cmd.stmt_id} lowers to no work")
        if any(isinstance(i, work.Ve) and i.run and i.vrf_slots for i in items.value):
            if (reads := self.registers.resolve(op, self.roots)) is None:
                return Err(f"unresolved VRF allocation at statement {cmd.stmt_id}")
            items = Ok(self.registers.bind(items.value, reads))
        elif (
            any(isinstance(i, work.Ve) and i.vrf_slots >= 2 for i in items.value)
            and (reads := self.registers.resolve(op, self.roots)) is not None
        ):
            items = Ok(self.registers.bind(items.value, reads))
        cmd = replace(cmd, items=items.value, uses=pt.rooted(self.roots, op.read_vars(tag)))
        if tag is vs.VisaOpKind.DMA_GATHER:
            if isinstance(gather := bind_gather(self, cmd, op), Err):
                return gather
            cmd = gather.value
        target = op.table if tag is vs.VisaOpKind.DMA_SCATTER else op.write_view_target()
        if target is None:
            return Ok((self.create(cmd, out, output_allocation(op, cmd.origin)),))
        written = pt.rooted(self.roots, (target,))
        if out is not None:
            self.roots[out] = written
        return Ok((replace(cmd, mutates=written),))

    def phis(self, raw: tuple[vs.RawPhi, ...]) -> Result[tuple[Phi, ...], str]:
        out: list[Phi] = []
        for p in raw:
            if p.lhs is None or p.rhs1 is None or p.rhs2 is None:
                return Err(f"incomplete phi {p.lhs} = ({p.rhs1}, {p.rhs2})")
            out.extend(pt.rooted_phis(self.roots, p.lhs, p.rhs1, p.rhs2))
        return Ok(tuple(out))

    def loop(self, raw: vs.RawFor) -> Result[tuple[ProgStmt, ...], str]:
        """Parses a loop, taking runtime trips from the caller's binding for its variable."""
        if raw.variable is not None:
            self.loops.add(raw.variable)
        env = BoundEnv(
            self.trips, self.scalars, self.enclosing, self.scalar_names, self.branch_depth > 0
        )
        bounds = loop_bounds(raw, env)
        if isinstance(bounds, Err):
            return bounds
        start, trips, deferred = bounds.value
        for raw_bound in (raw.extent, raw.end):
            if isinstance(raw_bound, vs.RawForBound):
                self.inputs.update(scalar_vars(raw_bound.model_dump(mode="json", by_alias=True)))
        if raw.variable is not None:
            self.enclosing.add(raw.variable)
        if isinstance(body := self.body(raw.inner), Err):
            return body
        if raw.variable is not None:
            self.enclosing.remove(raw.variable)
        if isinstance(phis := self.phis(raw.phi_functions), Err):
            return phis
        return Ok((ProgFor(raw.variable, trips, body.value, phis.value, start, deferred),))

    def branch(
        self, raw: vs.RawBranch, meta: RawStatementMeta | None
    ) -> Result[tuple[ProgStmt, ...], str]:
        cond = parse_expr(raw.condition)
        var = cond.id if isinstance(cond, Var) else None
        choice = self.choice_of(meta) or (self.choice_vars.get(var) if var is not None else None)
        used = frozenset[int]()
        if choice is None and isinstance(raw.condition, vs.RawForBound):
            used = scalar_vars(raw.condition.model_dump(mode="json", by_alias=True))
            self.inputs.update(used)
            if mixed := sorted(self.choice_vars[v] for v in used & self.choice_vars.keys()):
                return Err(f"branch condition computes on choices {mixed}")
        self.branch_depth += 1
        if isinstance(yes := self.body(raw.then_branch), Err):
            return yes
        if isinstance(no := self.body(raw.else_branch), Err):
            return no
        self.branch_depth -= 1
        if isinstance(phis := self.phis(raw.phi_functions), Err):
            return phis
        params = tuple((v, self.extents[v]) for v in sorted(used & self.extents.keys()))
        return Ok((ProgBranch(choice, var, yes.value, no.value, phis.value, cond, params),))


def parse_visa_program(
    raw: bytes | bytearray | str,
    trip_bindings: PyMapping[int, int] | None = None,
    *,
    scalars: PyMapping[int, int] | None = None,
    params: PyMapping[int, int] | None = None,
) -> Result[VisaProgram, str]:
    """Parses the launched function; `trip_bindings` gives runtime trips by loop variable."""
    try:
        doc = vs.RawVisaDocument.model_validate_json(raw)
    except ValidationError as exc:
        return Err(str(exc))
    name, chips = next(iter(doc.functions)), 1
    if doc.launches:
        launched, config = doc.launches[0]
        name, chips = launched if launched in doc.functions else name, max(1, config.chip)
    fn = doc.functions[name]
    t_names = {v: nm for p in fn.params if (pair := p.named()) for v, nm in (pair,)}
    parser = Parser(
        name, chips, trip_bindings or {}, dict(scalars or {}), params or {}, tensor_names=t_names
    )
    if isinstance(body := parser.body(fn.body), Err):
        return body
    if unknown := parser.trips.keys() - parser.loops:
        return Err(f"unknown loop variables: {sorted(unknown)}")
    if unknown := parser.params.keys() - parser.tensors:
        return Err(f"unknown parameter tensors: {sorted(unknown)}")
    if unknown := parser.scalars.keys() - (parser.inputs - parser.loops):
        return Err(f"unknown scalar variables: {sorted(unknown)}")
    sc_items = tuple(parser.scalars.items())
    nm_items = tuple(sorted(parser.scalar_names.items()))
    return Ok(VisaProgram(name, chips, tuple(parser.choices), body.value, sc_items, nm_items))
