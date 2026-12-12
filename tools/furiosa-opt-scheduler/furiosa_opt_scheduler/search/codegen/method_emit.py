"""Method context/transfer derivation and 2-phase Begin/Finish statement lowering."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

from ...ir import program as ir
from ..space.cuts import CutCandidate
from . import schedule_ir as si

CONTEXT_MAP: dict[str, si.ScheduleContext] = {
    "Main": "Main",
    "Sub": "Sub",
    "Tdma": "Tdma",
    "Pdma": "Pdma",
}


def parse_context_attr(raw: object) -> si.ScheduleContext | None:
    return CONTEXT_MAP.get(raw) if isinstance(raw, str) else None


def is_tdma_collective(step_name: str) -> bool:
    low = step_name.lower()
    return ("tdma" in low or "chip_shuffle" in low) and "hbm_chip_shuffle" not in low


def op_context_and_quant(op: ir.Op, cand: CutCandidate) -> si.OpMethod:
    explicit = parse_context_attr(op.attrs.get("context"))
    if explicit is not None:
        ctx: si.ScheduleContext = explicit
    else:
        engs = {s.engine for s in cand.steps}
        has_tdma_coll = any(is_tdma_collective(s.name) for s in cand.steps)
        has_main_comp = any(
            s.engine == ir.Engine.MAIN and ("mac" in s.name or "ve_main" in s.name)
            for s in cand.steps
        )
        if op.role == ir.OpRole.PCIE:
            ctx = "Tdma" if (op.attrs.get("transfer") == "Tdma" or has_tdma_coll) else "Pdma"
        elif ir.Engine.SUB in engs and not has_main_comp:
            ctx = "Sub"
        elif ir.Engine.MAIN in engs:
            ctx = "Main"
        elif ir.Engine.COLLECTIVE in engs:
            ctx = "Tdma" if has_tdma_coll else "Pdma"
        else:
            ctx = "Tdma" if ir.Engine.DMA in engs else "Main"
    ref = cand.in_cuts[1] if len(cand.in_cuts) >= 2 else (cand.in_cuts[0] if cand.in_cuts else None)
    dt, sh = ref.dtype.lower().strip() if ref else "bf16", op.shape
    quant: si.ScheduleQuant = "Bf16"
    if (sh and sh.fp4) or dt in ("fp4", "f4", "e2m1"):
        quant = "Nvfp4"
    elif (sh and sh.fp8) or dt in ("fp8", "f8", "e4m3", "e5m2"):
        quant = "Fp8"
    return si.OpMethod(ctx, quant)


def op_transfer(op: ir.Op, cand: CutCandidate, ctx: si.ScheduleContext) -> si.ScheduleTransfer:
    """Derive Method Transfer from candidate steps, allowing (Main, Tdma) and Switch."""
    if op.role == ir.OpRole.PCIE:
        return "Tdma" if ctx == "Tdma" else "Pdma"
    if ctx == "Pdma":
        return "Pdma"
    coll_steps = [s for s in cand.steps if s.engine == ir.Engine.COLLECTIVE]
    if coll_steps:
        if any(is_tdma_collective(s.name) for s in coll_steps):
            return "Tdma"
        return "Pdma"
    if ctx == "Tdma" or any(s.engine == ir.Engine.DMA or s.hbm_bytes > 0 for s in cand.steps):
        return "Tdma"
    if op.role != ir.OpRole.NORM and any(s.switch_active for s in cand.steps):
        return "Switch"
    return "Noop"


def op_module_path(op: ir.Op) -> str:
    explicit = op.attrs.get("module_path")
    if isinstance(explicit, str) and explicit:
        return explicit
    stage = op.attrs.get("fold_stage")
    if isinstance(stage, str) and stage and op.name.endswith(f".{stage}"):
        return op.name[: -(len(stage) + 1)]
    return op.name


@dataclass
class PhaseTracker:
    handles: dict[str, str] = field(default_factory=dict)
    scopes: dict[str, int] = field(default_factory=dict)
    pair_convs: dict[str, str] = field(default_factory=dict)
    handle_vars: set[str] = field(default_factory=set)
    scope_id: int = 0
    next_scope: int = 1

    def enter_branch(self) -> int:
        prev = self.scope_id
        self.scope_id = self.next_scope
        self.next_scope += 1
        return prev

    def leave_branch(self, prev: int) -> None:
        self.scope_id = prev

    def is_handle_var(self, name: str) -> bool:
        return name in self.handle_vars

    def emit_op(
        self,
        op: ir.Op,
        path: str,
        ctx: si.ScheduleContext,
        xfer: si.ScheduleTransfer,
        quant: si.ScheduleQuant,
        state_expr: str,
        args: list[str],
        fresh: Callable[..., str],
        *,
        unused: bool,
    ) -> tuple[si.ScheduleStmt, str]:
        phase = str(op.attrs.get("phase", "")).lower()
        pair = str(op.attrs.get("pair_with") or path)
        stage = str(op.attrs.get("fold_stage", ""))
        key = f"{pair}@{stage}" if stage else pair
        if phase == "begin":
            handle = fresh(f"{pair}_peer", "handle")
            bind = fresh(f"{pair}_begin", "begin", unused=True)
            self.handles[key] = handle
            self.handles[pair] = handle
            self.scopes[key] = self.scope_id
            self.handle_vars.add(handle)
            stmt: si.ScheduleStmt = si.BeginStmt(
                bind=bind,
                state_bind=handle,
                path=si.sanitize_path(pair),
                context=ctx,
                transfer=xfer if xfer != "Noop" else None,
                args=args,
            )
            return (stmt, handle)
        if phase == "finish":
            if key in self.scopes and self.scopes[key] != self.scope_id:
                raise ir.SsaError(f"Begin/Finish pair {pair!r} cannot cross a BranchStmt boundary")
            in_handles = {a.lstrip("&") for a in args if self.is_handle_var(a.lstrip("&"))}
            h = None if in_handles else (self.handles.get(key) or self.handles.get(pair))
            eff_args = [
                a.lstrip("&") if (a.lstrip("&") in in_handles or a.lstrip("&") == h) else a
                for a in args
            ]
            if h is not None and h not in eff_args:
                eff_args.append(h)
            bind = fresh(path, "op", unused=unused)
            stmt = si.RunStmt(
                bind=bind,
                path=si.sanitize_path(pair),
                context=ctx,
                transfer=xfer,
                quantization=quant,
                state_expr=state_expr,
                args=eff_args,
            )
            return (stmt, bind)
        bind = fresh(path, "op", unused=unused)
        stmt = si.RunStmt(
            bind=bind,
            path=si.sanitize_path(path),
            context=ctx,
            transfer=xfer,
            quantization=quant,
            state_expr=state_expr,
            args=args,
        )
        return (stmt, bind)
