"""Choice-preserving `VisaProgram` tree parsed directly from `--dump-visa` JSON.

- A scalar load scoped `choice:<name>` names a choice; the branch it selects keeps both arms.
- Views resolve to the tensors whose storage they share, so commands and phis name only roots.
- Scalar and tensor ids are separate namespaces; uses, defs, and phis hold tensor ids only.
"""

from __future__ import annotations

from collections.abc import Mapping as PyMapping
from dataclasses import dataclass, field, replace

from pydantic import ValidationError

from ...result import Err, Ok, Result
from .. import work
from . import schema as vs
from .arms import for_static_trips
from .control import Const, Var, parse_expr, scalar_vars
from .lower import lower_op, lower_op_strict, sram_alloc
from .meta import RawStatementMeta, extract_origin
from .program_tree import (
    Phi,
    ProgBranch,
    ProgCmd,
    ProgFor,
    ProgStmt,
    Roots,
    VisaProgram,
    resolve_program,
    rooted,
    rooted_phis,
)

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
    roots: Roots = field(default_factory=dict)
    choice_vars: dict[int, str] = field(default_factory=dict)
    choices: dict[str, None] = field(default_factory=dict)
    next_id: int = 0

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
                return Ok((replace(cmd, uses=rooted(self.roots, (src,))),))
            case vs.RawScalarFromTensor(tensor=src):
                return Ok((replace(cmd, uses=rooted(self.roots, (src,))),))
            case vs.RawReturn(values=values):
                return Ok((replace(cmd, uses=rooted(self.roots, values)),))
            case vs.RawAlias(kind=tag, var=var, src=src):
                if var is None or src is None:
                    return Err(f"{tag} at statement {cmd.stmt_id} lacks var or src")
                self.roots[var] = rooted(self.roots, (src,))
                return Ok(())
            case vs.RawDecl(var=var, shape=shape, element_type=dtype):
                alloc = sram_alloc(cmd.origin, shape, dtype)
                return Ok((self.create(cmd, var, alloc),))
            case vs.RawScalarExpr():
                return Ok(())
            case vs.RawTensorOpStmt(ops=ops):
                return self.tensor_op(cmd, ops)
            case vs.RawFor() as loop:
                return self.loop(loop)
            case vs.RawBranch() as branch:
                return self.branch(branch, meta)
            case vs.RawOtherStmt(tag=tag):
                return Err(f"unknown VISA statement {tag!r} at statement {cmd.stmt_id}")

    def create(self, cmd: ProgCmd, var: int | None, alloc: work.Allocation | None) -> ProgCmd:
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
        if isinstance(items := lower_op_strict(tag, op, cmd.origin, self.chips), Err):
            return items
        out = op.output_var()
        if tag in VIEW_OPS:
            source = op.candidates.tensors() if op.candidates is not None else (op.input, op.table)
            if out is None or not (roots := rooted(self.roots, source)):
                return Err(f"{tag} at statement {cmd.stmt_id} lacks a source or a result")
            self.roots[out] = roots
            return Ok(())
        if not items.value:
            return Err(f"{tag} at statement {cmd.stmt_id} lowers to no work")
        cmd = replace(cmd, items=items.value, uses=rooted(self.roots, op.read_vars()))
        target = op.table if tag is vs.VisaOpKind.DMA_SCATTER else op.write_view_target()
        if target is None:
            return Ok((self.create(cmd, out, lower_op(tag, op, cmd.origin, self.chips).alloc),))
        written = rooted(self.roots, (target,))
        if out is not None:
            self.roots[out] = written
        return Ok((replace(cmd, mutates=written),))

    def phis(self, raw: tuple[vs.RawPhi, ...]) -> Result[tuple[Phi, ...], str]:
        out: list[Phi] = []
        for p in raw:
            if p.lhs is None or p.rhs1 is None or p.rhs2 is None:
                return Err(f"incomplete phi {p.lhs} = ({p.rhs1}, {p.rhs2})")
            out.extend(rooted_phis(self.roots, p.lhs, p.rhs1, p.rhs2))
        return Ok(tuple(out))

    def loop(self, raw: vs.RawFor) -> Result[tuple[ProgStmt, ...], str]:
        """Parses a loop, taking runtime trips from the caller's binding for its variable."""
        span = for_static_trips(raw.model_copy(update={"extent": None}))
        trips = for_static_trips(raw)
        dynamic = raw.extent is not None and not isinstance(parse_expr(raw.extent), Const)
        if dynamic or trips is None:
            bound = self.trips.get(raw.variable) if raw.variable is not None else None
            if bound is None or bound < 0 or (span is not None and bound > span):
                limit = "unknown" if span is None else span
                return Err(f"loop variable {raw.variable}: trips {bound} for range {limit}")
            trips = bound
        if isinstance(body := self.body(raw.inner), Err):
            return body
        if isinstance(phis := self.phis(raw.phi_functions), Err):
            return phis
        return Ok((ProgFor(raw.variable, trips, body.value, phis.value),))

    def branch(
        self, raw: vs.RawBranch, meta: RawStatementMeta | None
    ) -> Result[tuple[ProgStmt, ...], str]:
        """Parses both arms, naming the choice when its scalar alone is the condition."""
        cond = parse_expr(raw.condition)
        var = cond.id if isinstance(cond, Var) else None
        choice = self.choice_of(meta) or (self.choice_vars.get(var) if var is not None else None)
        if choice is None and isinstance(raw.condition, vs.RawForBound):
            used = scalar_vars(raw.condition.model_dump(mode="json", by_alias=True))
            if mixed := sorted(self.choice_vars[v] for v in used & self.choice_vars.keys()):
                return Err(f"branch condition computes on choices {mixed}")
        if isinstance(yes := self.body(raw.then_branch), Err):
            return yes
        if isinstance(no := self.body(raw.else_branch), Err):
            return no
        if isinstance(phis := self.phis(raw.phi_functions), Err):
            return phis
        return Ok((ProgBranch(choice, var, yes.value, no.value, phis.value),))


def parse_visa_program(
    raw: bytes | str, trip_bindings: PyMapping[int, int] | None = None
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
    parser = Parser(name, chips, trip_bindings or {})
    return parser.body(doc.functions[name].body).map(
        lambda body: VisaProgram(name, chips, tuple(parser.choices), body)
    )
