"""RLIR structure parser, scoped trip weighting, and factual per-command wall audit."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..machine.laws import pcie_cross_pair, pcie_pair
from ..machine.spec import Machine
from .program import Engine, FrozenMapping, Op, OpRole, Program, Space, SsaError, TensorSpec
from .trace import TraceData

_PDMA_LEN_RE = re.compile(r"len:\s*(\d+)")
_PDMA_CHIP_RE = re.compile(r"(?:src|dst)_chip:\s*(\d+)")
_ANONYM_BCAST_RE = re.compile(r"anonymbroadcast(?:\(\d+\))?[_=:]?(\d+)(?:=(\d+))?")
_LOOP_TRIP_RE = re.compile(r"(?:trips?|bound|limit|count)[=:\s]+(\d+)", re.IGNORECASE)


@dataclass(frozen=True, slots=True)
class RlirCommand:
    index: int
    path: str
    kind: str
    context: str
    name: str
    begin: int
    end: int
    inputs: tuple[int, ...]
    outputs: tuple[int, ...]
    deps: tuple[str, ...]
    reads: tuple[Mapping[str, Any], ...]
    writes: tuple[Mapping[str, Any], ...]
    source: tuple[str, ...]
    detail: str
    waiter: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class RlirGraph:
    schema: str
    commands: tuple[RlirCommand, ...]
    source_path: str = ""


@dataclass(frozen=True, slots=True)
class WallFinding:
    category: str
    path: str
    source: str
    command_kind: str
    engine: Engine
    us: float
    trips: float
    detail: str


@dataclass(frozen=True, slots=True)
class RlirAudit:
    schema: str
    total_commands: int
    engine_us: FrozenMapping[str, float]
    schedule_us: float
    walls: tuple[WallFinding, ...]
    bcast1_candidates: tuple[WallFinding, ...]
    warnings: tuple[str, ...]


def _parse_cmd(idx: int, c: Mapping[str, Any]) -> RlirCommand:
    rs, rw = c.get("source") or (), c.get("waiter") or ()
    src_t = (rs,) if isinstance(rs, str) else tuple(str(s) for s in rs)
    w_t = (str(rw),) if isinstance(rw, (int, str)) else tuple(str(x) for x in rw)
    ins = tuple(int(x) for x in (c.get("inputs") or ()) if isinstance(x, int))
    outs = tuple(int(x) for x in (c.get("outputs") or ()) if isinstance(x, int))
    deps = tuple(str(x) for x in (c.get("deps") or ()))
    p, k, ctx, nm = (
        str(c.get("path", f"root/{idx}")),
        str(c.get("kind", "")),
        str(c.get("context", "")),
        str(c.get("name", "")),
    )
    b, e, rds, wrs, det = (
        int(c.get("begin", 0)),
        int(c.get("end", 0)),
        tuple(c.get("reads") or ()),
        tuple(c.get("writes") or ()),
        str(c.get("detail", "")),
    )
    return RlirCommand(idx, p, k, ctx, nm, b, e, ins, outs, deps, rds, wrs, src_t, det, w_t)


def load_rlir(path_or_data: str | Path | Mapping[str, Any]) -> RlirGraph:
    is_path = isinstance(path_or_data, (str, Path))
    raw = json.loads(Path(path_or_data).read_text(encoding="utf-8")) if is_path else path_or_data
    if not isinstance(raw, Mapping) or "commands" not in raw:
        raise SsaError("expected RLIR structure JSON with 'commands'")
    cmds = tuple(_parse_cmd(i, c) for i, c in enumerate(raw["commands"]))
    return RlirGraph(
        str(raw.get("schema", "rlir-structure/v2")), cmds, str(path_or_data) if is_path else ""
    )


def price_rlir_command_us(machine: Machine, cmd: RlirCommand) -> float:
    """Price one lowered RLIR command with PdmaDesc, CoreSync, and TU startup laws."""
    static_us = max(0, cmd.end - cmd.begin) / 1000.0
    low = cmd.kind.lower()
    if "coresync" in low or "CoreSync" in cmd.detail:
        return max(static_us, machine.core_sync_us)
    if "sync" in low or "barrier" in low or "Sync(" in cmd.detail:
        return max(static_us, machine.sync_us)
    if "pcie" in low or "PdmaDesc" in cmd.detail or "PcieDma" in cmd.detail:
        total_b = sum(int(m) for m in _PDMA_LEN_RE.findall(cmd.detail))
        if total_b > 0:
            ch = [int(m) for m in _PDMA_CHIP_RE.findall(cmd.detail)]
            cross = len(ch) >= 2 and (ch[0] // machine.pair_chips) != (ch[1] // machine.pair_chips)
            law = (
                pcie_cross_pair(machine, total_b, machine.pair_chips)
                if cross
                else pcie_pair(machine, total_b)
            )
            return max(static_us, law)
    if cmd.context.lower() == "main" and ("renegade" in low or "tuexec" in cmd.detail.lower()):
        return max(static_us, machine.tu_start_us)
    return max(static_us, machine.core_imp_cmd_us) if "coreimp" in low else static_us


def _command_engine(cmd: RlirCommand) -> Engine:
    ctx, low = cmd.context.lower(), cmd.kind.lower()
    if "pcie" in low or "pdma" in low or "PcieDma" in cmd.detail:
        return Engine.COLLECTIVE
    if "sync" in low or "barrier" in low:
        return Engine.SYNC
    if "dma" in ctx or "dma" in low:
        return Engine.DMA
    return Engine.SUB if "sub" in ctx else Engine.MAIN


def _is_else_arm(path: str) -> bool:
    return "/else/" in path or path.endswith("/else")


def resolve_trip_weights(
    graph: RlirGraph,
    *,
    trip_counts: Mapping[str, float] | None = None,
    trace: TraceData | None = None,
    exact_trips: Mapping[str, float] | None = None,
) -> tuple[dict[str, float], tuple[str, ...]]:
    """Compute per-command trips without multiplying dead arms or zeroing truncated traces."""
    if exact_trips is not None:
        return {c.path: max(0.0, float(exact_trips.get(c.path, 0.0))) for c in graph.commands}, ()
    warns: list[str] = []
    weights: dict[str, float] = {}
    if trace is not None:
        matched = 0
        for c in graph.commands:
            hits = trace.index_hits.get(c.index, 0)
            if hits > 0:
                matched += 1
                weights[c.path] = float(hits)
            else:
                weights[c.path] = (0.0 if _is_else_arm(c.path) else 1.0) if trace.truncated else 0.0
        if trace.truncated:
            warns.append(f"trace truncated (lost_hits={trace.lost_hits}); fallback on gaps")
        if matched == 0 and graph.commands:
            warns.append("trace_mismatch: 0% of trace indices matched RLIR commands")
        return weights, tuple(warns)

    ov = {str(k): max(0.0, float(v)) for k, v in (trip_counts or {}).items()}
    for c in graph.commands:
        scope = c.path.rsplit("/", 1)[0] if "/" in c.path else "root"
        if c.path in ov:
            weights[c.path] = ov[c.path]
        elif scope in ov:
            weights[c.path] = ov[scope]
        elif _is_else_arm(c.path):
            weights[c.path] = 0.0
        else:
            hay = f"{c.path} {c.name} {' '.join(c.source)} {c.detail[:160]}".lower()
            hit = next((v for k, v in ov.items() if k.lower() in hay), None)
            if hit is not None:
                weights[c.path] = hit
            else:
                m = _LOOP_TRIP_RE.search(c.detail)
                weights[c.path] = float(int(m.group(1))) if m and int(m.group(1)) > 0 else 1.0
    return weights, ()


def _bcast_factor(cmd: RlirCommand) -> int:
    low = cmd.detail.lower()
    if "dma" not in cmd.kind.lower() or ("dram -> sram" not in low and "dram_to_sram" not in low):
        return 0
    m = _ANONYM_BCAST_RE.search(cmd.detail)
    return int(m.group(2) or m.group(1)) if m else 0


def audit_rlir(
    graph: RlirGraph,
    machine: Machine,
    *,
    trip_counts: Mapping[str, float] | None = None,
    trace: TraceData | None = None,
    exact_trips: Mapping[str, float] | None = None,
) -> RlirAudit:
    """Compute factual per-engine busy times and exact command-level wall findings."""
    weights, warns = resolve_trip_weights(
        graph, trip_counts=trip_counts, trace=trace, exact_trips=exact_trips
    )
    eng_tot = {e.value: 0.0 for e in Engine}
    walls: list[WallFinding] = []
    bcast1: list[WallFinding] = []
    for c in graph.commands:
        trips = weights.get(c.path, 0.0)
        if trips <= 0.0:
            continue
        us = price_rlir_command_us(machine, c) * trips
        eng = _command_engine(c)
        eng_tot[eng.value] += us
        src = c.source[0] if c.source else c.path
        cat = (
            "core_sync_barriers"
            if (eng == Engine.SYNC and us > 0.0)
            else "sub_tuexec_cmds"
            if (eng == Engine.SUB and "tuexec" in c.detail.lower())
            else "pcie_dma_transfers"
            if (eng == Engine.COLLECTIVE and us > 0.0)
            else ""
        )
        if cat:
            walls.append(WallFinding(cat, c.path, src, c.kind, eng, us, trips, c.name))
        if (bf := _bcast_factor(c)) >= 16:
            walls_b = WallFinding(
                "pe_local_bcast1", c.path, src, c.kind, Engine.DMA, us, trips, f"factor={bf}"
            )
            bcast1.append(walls_b)
    walls.sort(key=lambda w: w.us, reverse=True)
    bcast1.sort(key=lambda w: w.us, reverse=True)
    ov = max(eng_tot["Main"] + eng_tot["Sub"] * 0.15, eng_tot["DMA"], eng_tot["Collective"])
    return RlirAudit(
        graph.schema,
        len(graph.commands),
        FrozenMapping(eng_tot),
        ov + eng_tot["Sync"],
        tuple(walls[:32]),
        tuple(bcast1),
        warns,
    )


def rlir_to_program(graph: RlirGraph) -> Program:
    """Convert RLIR commands into an unshaped Program (shape=None so solve --exact fails fast)."""
    ops: list[Op] = []
    ts: dict[int, TensorSpec] = {}
    for c in graph.commands:
        if c.context.lower() == "control" and c.kind.lower() == "pages":
            continue
        det = c.detail
        role = (
            OpRole.PCIE
            if ("PcieDma" in det or "pcie" in c.kind.lower())
            else OpRole.PROJ
            if ("operation_unit: Some" in det or "MatMul" in det or "Contraction" in det)
            else OpRole.VE
            if "pass_op: Some" in det
            else OpRole.MULTICAST
            if ("multicast" in c.name.lower() or "multicast" in det.lower())
            else OpRole.GATHER
            if "dma" in c.kind.lower()
            else (OpRole.SYNC if "sync" in c.kind.lower() else OpRole.OTHER)
        )
        for vid in (*c.inputs, *c.outputs):
            ts.setdefault(vid, TensorSpec(vid, f"r{vid}", Space.DM, "bf16", FrozenMapping(), 0))
        att = FrozenMapping({"from_rlir": True, "source": c.source})
        eff = role in (OpRole.PCIE, OpRole.SYNC)
        ops.append(Op(c.path, c.kind, role, c.inputs, c.outputs, eff, None, att))
    nm = Path(graph.source_path).stem if graph.source_path else "rlir_program"
    ins, outs = (ops[0].inputs if ops else ()), (ops[-1].outputs if ops else ())
    return Program(nm, ins, outs, tuple(ops), FrozenMapping(ts), source_kind="rlir")
