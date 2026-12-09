"""RLIR structure parser, branch-max aggregation, trip weighting, and factual wall audit."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, NamedTuple

from ..machine.laws import pcie_cross_pair, pcie_pair
from ..machine.spec import Machine
from . import program as pr, rlir_guards as rg
from .trace import TraceData

PDMA_LEN_RE = re.compile(r"len:\s*(\d+)")
PDMA_CHIP_RE = re.compile(r"(?:src|dst)_chip:\s*(\d+)")
ARM_RE = re.compile(r"(?:arm|case|branch)_?\d+")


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
    engine: pr.Engine
    us: float
    trips: float
    detail: str


@dataclass(frozen=True, slots=True)
class RlirAudit:
    schema: str
    total_commands: int
    engine_us: pr.FrozenMapping[str, float]
    schedule_us: float
    walls: tuple[WallFinding, ...]
    bcast1_candidates: tuple[WallFinding, ...]
    warnings: tuple[str, ...]


class TripResolution(NamedTuple):
    weights: dict[str, float]
    warnings: tuple[str, ...]


@dataclass(slots=True)
class BranchScope:
    direct: dict[str, float] = field(default_factory=lambda: {e.value: 0.0 for e in pr.Engine})
    walls: list[WallFinding] = field(default_factory=list)
    bcast1: list[WallFinding] = field(default_factory=list)
    branches: dict[str, dict[str, BranchScope]] = field(default_factory=dict)

    def fold(self) -> tuple[dict[str, float], list[WallFinding], list[WallFinding]]:
        tot, ws, b1 = dict(self.direct), list(self.walls), list(self.bcast1)
        for arms in self.branches.values():
            fld = {a: ch.fold() for a, ch in arms.items()}
            for eng in tot:
                tot[eng] += max(ft[0][eng] for ft in fld.values())
            dom = max(fld.items(), key=lambda kv: (sum(kv[1][0].values()), kv[0] == "then", kv[0]))
            ws.extend(dom[1][1])
            b1.extend(dom[1][2])
        return tot, ws, b1


def load_rlir(path_or_data: str | Path | Mapping[str, Any]) -> RlirGraph:
    is_p = isinstance(path_or_data, (str, Path))
    raw = json.loads(Path(path_or_data).read_text(encoding="utf-8")) if is_p else path_or_data
    if not isinstance(raw, Mapping) or "commands" not in raw:
        raise pr.SsaError("expected RLIR structure JSON with 'commands'")
    cmds = []
    for i, c in enumerate(raw["commands"]):
        rs, rw, det = c.get("source") or (), c.get("waiter") or (), str(c.get("detail", ""))
        src_t = (rs,) if isinstance(rs, str) else tuple(str(s) for s in rs)
        src_t = src_t or rg.extract_sources(det)
        w_t = (str(rw),) if isinstance(rw, (int, str)) else tuple(str(x) for x in rw)
        ins = tuple(int(x) for x in (c.get("inputs") or ()) if isinstance(x, int))
        outs = tuple(int(x) for x in (c.get("outputs") or ()) if isinstance(x, int))
        a = (i, str(c.get("path", f"root/{i}")), str(c.get("kind", "")), str(c.get("context", "")))
        b = (str(c.get("name", "")), int(c.get("begin", 0)), int(c.get("end", 0)), ins, outs)
        deps = tuple(str(x) for x in (c.get("deps") or ()))
        rw_t = (tuple(c.get("reads") or ()), tuple(c.get("writes") or ()))
        cmds.append(RlirCommand(*a, *b, deps, *rw_t, src_t, det, w_t))
    sch = str(raw.get("schema", "rlir-structure/v2"))
    return RlirGraph(sch, tuple(cmds), str(path_or_data) if is_p else "")


def price_rlir_command_us(m: Machine, cmd: RlirCommand) -> float:
    st_us, low = max(0, cmd.end - cmd.begin) / 1000.0, cmd.kind.lower()
    if "coresync" in low or "CoreSync" in cmd.detail:
        return max(st_us, m.core_sync_us)
    if "sync" in low or "barrier" in low or "Sync(" in cmd.detail:
        return max(st_us, m.sync_us)
    if "pcie" in low or "PdmaDesc" in cmd.detail or "PcieDma" in cmd.detail:
        if tot_b := sum(int(x) for x in PDMA_LEN_RE.findall(cmd.detail)):
            ch = [int(x) for x in PDMA_CHIP_RE.findall(cmd.detail)]
            cross = len(ch) >= 2 and (ch[0] // m.pair_chips) != (ch[1] // m.pair_chips)
            p_us = pcie_cross_pair(m, tot_b, m.pair_chips) if cross else pcie_pair(m, tot_b)
            return max(st_us, p_us)
    if cmd.context.lower() == "main" and ("renegade" in low or "tuexec" in cmd.detail.lower()):
        return max(st_us, m.tu_start_us)
    imp = "coreimp" in low or "coreimp" in cmd.detail.lower()
    return min(st_us, m.core_imp_cmd_us) if imp else st_us


def command_engine(cmd: RlirCommand) -> pr.Engine:
    ctx, low = cmd.context.lower(), cmd.kind.lower()
    if "pcie" in low or "pdma" in low or "PcieDma" in cmd.detail:
        return pr.Engine.COLLECTIVE
    if "sync" in low or "barrier" in low:
        return pr.Engine.SYNC
    if "dma" in ctx or "dma" in low:
        return pr.Engine.DMA
    return pr.Engine.SUB if "sub" in ctx else pr.Engine.MAIN


def resolve_trip_weights(
    graph: RlirGraph,
    *,
    trip_counts: Mapping[str, float] | None = None,
    trace: TraceData | None = None,
    exact_trips: Mapping[str, float] | None = None,
) -> TripResolution:
    if exact_trips is not None:
        return TripResolution(
            {c.path: max(0.0, float(exact_trips.get(c.path, 0.0))) for c in graph.commands}, ()
        )
    warns, weights = [], {}
    if trace is not None:
        matched = 0
        for c in graph.commands:
            if (hits := trace.index_hits.get(c.index, 0)) > 0:
                matched, weights[c.path] = matched + 1, float(hits)
            else:
                weights[c.path] = (
                    (0.0 if rg.is_else_path(c.path) else 1.0) if trace.truncated else 0.0
                )
        if trace.truncated:
            warns.append(f"trace truncated (lost_hits={trace.lost_hits}); fallback on gaps")
        if matched == 0 and graph.commands:
            warns.append("trace_mismatch: 0% of trace indices matched RLIR commands")
            for c in graph.commands:
                weights[c.path] = 0.0 if rg.is_else_path(c.path) else rg.static_trip(c.detail)
        return TripResolution(weights, tuple(warns))
    ov = {str(k): max(0.0, float(v)) for k, v in (trip_counts or {}).items()}
    path_ov = {k: v for k, v in ov.items() if k == "root" or k.startswith("root/")}
    src_ov = {k.lower(): v for k, v in ov.items() if k not in path_ov}
    loops = sorted(
        (c.path for c in graph.commands if c.kind.lower() == "loop"), key=len, reverse=True
    )
    src_sc: dict[str, set[str]] = {k: set() for k in src_ov}
    if src_ov:
        for c in graph.commands:
            if not rg.is_else_path(c.path):
                h, sc = (
                    rg.command_hay(c.name, c.source, c.detail),
                    c.path.rsplit("/", 1)[0] if "/" in c.path else "root",
                )
                for k in src_ov:
                    if k in h:
                        src_sc[k].add(sc)
    for c in graph.commands:
        sc = c.path.rsplit("/", 1)[0] if "/" in c.path else "root"
        lp = next((h for h in loops if c.path.startswith(f"{h}/")), "")
        if c.path in path_ov:
            weights[c.path] = path_ov[c.path]
        elif sc in path_ov:
            weights[c.path] = path_ov[sc]
        elif lp in path_ov:
            weights[c.path] = path_ov[lp]
        elif ov and rg.is_else_path(c.path):
            weights[c.path] = 0.0
        else:
            h = rg.command_hay(c.name, c.source, c.detail)
            hit = next((v / max(1, len(src_sc[k])) for k, v in src_ov.items() if k in h), None)
            weights[c.path] = hit if hit is not None else rg.static_trip(c.detail)
    return TripResolution(weights, ())


def audit_rlir(
    graph: RlirGraph,
    machine: Machine,
    *,
    trip_counts: Mapping[str, float] | None = None,
    trace: TraceData | None = None,
    exact_trips: Mapping[str, float] | None = None,
    prefix_duty: float | None = None,
    exclusive_groups: Sequence[Sequence[str]] | None = None,
) -> RlirAudit:
    if prefix_duty is not None and not (0.0 < prefix_duty <= 1.0):
        raise ValueError("prefix_duty must be in (0, 1]")
    tr = resolve_trip_weights(graph, trip_counts=trip_counts, trace=trace, exact_trips=exact_trips)
    weights, warns = tr
    static = trip_counts is None and trace is None and exact_trips is None
    alias: dict[str, tuple[str, str]] = {}
    if static:
        all_g = (*rg.detect_exclusive_groups(graph.commands), *(exclusive_groups or ()))
        for gi, grp in enumerate(all_g):
            clean = [p[:-5] if p.endswith("/then") else p.rstrip("/") for p in grp]
            if len(clean) >= 2:
                for mi, mem in enumerate(clean):
                    alias.setdefault(mem, (f"__excl_{gi}", f"m{mi}"))
    root = BranchScope()
    for c in graph.commands:
        if (trips := weights.get(c.path, 0.0)) <= 0.0:
            continue
        us = price_rlir_command_us(machine, c) * trips
        if prefix_duty is not None and rg.is_prefix_command(c.kind, c.name, c.detail):
            us *= prefix_duty
        eng, src = command_engine(c), c.source[0] if c.source else c.path
        node = root
        if static:
            parts, start = c.path.split("/"), 0
            for idx, tok in enumerate(parts):
                if tok in ("then", "else") or ARM_RE.fullmatch(tok):
                    fp = "/".join(parts[:idx])
                    hit = tok == "then" and fp in alias
                    gk, arm = alias[fp] if hit else ("/".join(parts[start:idx]), tok)
                    node = node.branches.setdefault(gk, {}).setdefault(arm, BranchScope())
                    start = idx + 1
        node.direct[eng.value] += us
        if cat := rg.wall_category(eng, c.detail, us):
            node.walls.append(WallFinding(cat, c.path, src, c.kind, eng, us, trips, c.name))
        if (bf := rg.bcast_factor(c.kind, c.detail)) >= 16:
            wf = WallFinding(
                "pe_local_bcast1", c.path, src, c.kind, pr.Engine.DMA, us, trips, f"factor={bf}"
            )
            node.bcast1.append(wf)
    et, walls, bcast1 = root.fold()
    walls.sort(key=lambda w: w.us, reverse=True)
    bcast1.sort(key=lambda w: w.us, reverse=True)
    ov = max(et["Main"] + et["Sub"] * 0.15, et["DMA"], et["Collective"]) + et["Sync"]
    em, ws, b1 = pr.FrozenMapping(et), tuple(walls[:32]), tuple(bcast1)
    return RlirAudit(graph.schema, len(graph.commands), em, ov, ws, b1, warns)


def rlir_to_program(graph: RlirGraph) -> pr.Program:
    ops, ts = [], {}
    for c in graph.commands:
        if c.context.lower() == "control" and c.kind.lower() == "pages":
            continue
        role = rg.command_role(c.kind, c.name, c.detail)
        for v in (*c.inputs, *c.outputs):
            ts.setdefault(v, pr.TensorSpec(v, f"r{v}", pr.Space.DM, "bf16", pr.FrozenMapping(), 0))
        eff = role in (pr.OpRole.PCIE, pr.OpRole.SYNC)
        attrs = pr.FrozenMapping({"from_rlir": True, "source": c.source})
        ops.append(pr.Op(c.path, c.kind, role, c.inputs, c.outputs, eff, None, attrs))
    nm = Path(graph.source_path).stem if graph.source_path else "rlir_program"
    ins, outs = (ops[0].inputs if ops else ()), (ops[-1].outputs if ops else ())
    return pr.Program(nm, ins, outs, tuple(ops), pr.FrozenMapping(ts), source_kind="rlir")
