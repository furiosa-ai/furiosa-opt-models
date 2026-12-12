"""TCB-pure RLIR enclosure verifier and compiler-defect detector (ZERO solver imports)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import NamedTuple

from ...ir import rlir_guards as rg
from ...ir.program import Engine
from ...ir.rlir import RlirCommand, RlirGraph, audit_rlir, command_engine, price_rlir_command_us
from ...ir.schemas import strided_store_geom
from ...machine.spec import Machine
from .cert import HierarchicalCertificate, ProofCertificate
from .rlir_checks import detect_compiler_defects
from .rlir_defects import (
    GATHER_LSE_STALL_NS,
    DefectKind as DefectKind,
    RlirDefect as RlirDefect,
    cmd_hay,
    cmd_scope,
    defect_floor_us,
    parse_tag,
)
from .rlir_extra_checks import detect_extra_defects
from .rlir_loop_checks import detect_loop_defects


class RlirVerdict(NamedTuple):
    enclosed: bool
    compiled_us: float
    lb_us: float
    ub_us: float
    defects: Sequence[RlirDefect]


def is_gather_cmd(cmd: RlirCommand) -> bool:
    hay = cmd_hay(cmd)
    return command_engine(cmd) == Engine.DMA and (
        "gather" in hay or "dram -> sram" in hay or "dram_to_sram" in hay
    )


def detect_defects(graph: RlirGraph, machine: Machine) -> list[RlirDefect]:
    """Scan RLIR commands for compiler-induced sync, gather-drain, split, DMA, and branch walls."""
    defects: list[RlirDefect] = []
    by_path = {cmd.path: cmd for cmd in graph.commands}
    last_main_end: dict[str, int] = {}
    saw_branch: set[str] = set()
    task_seen = 0

    for cmd in graph.commands:
        eng = command_engine(cmd)
        hay = cmd_hay(cmd)
        scope = cmd_scope(cmd.path)
        cmd_us = price_rlir_command_us(machine, cmd)
        low_kind = cmd.kind.lower()

        if "coresync" in hay or "clustersync" in hay or "cluster_sync" in hay:
            defects.append(
                RlirDefect(DefectKind.CLUSTER_SYNC, cmd.path, cmd_us, cmd.name or cmd.kind)
            )

        if low_kind == "task":
            task_seen += 1
            if task_seen >= 2:
                defects.append(
                    RlirDefect(
                        DefectKind.TASK_SPLIT,
                        cmd.path,
                        max(cmd_us, defect_floor_us(DefectKind.TASK_SPLIT, machine)),
                        f"task boundary #{task_seen}: {cmd.name or cmd.path}",
                    )
                )
        elif "task_split" in hay or "split_task" in hay:
            defects.append(
                RlirDefect(
                    DefectKind.TASK_SPLIT,
                    cmd.path,
                    max(cmd_us, defect_floor_us(DefectKind.TASK_SPLIT, machine)),
                    cmd.name or cmd.kind,
                )
            )

        bf = rg.bcast_factor(cmd.kind, cmd.detail.lower())
        sg = strided_store_geom(cmd.detail) if "dma" in low_kind else None
        if (
            bf >= 16
            or (sg is not None and sg[1] < 256)
            or "dma_amplify" in hay
            or "unaligned_rmw" in hay
        ):
            reason = (
                f"bcast_factor={bf}"
                if bf >= 16
                else (f"strided_run={sg[1]}B" if sg is not None else (cmd.name or cmd.kind))
            )
            defects.append(RlirDefect(DefectKind.DMA_AMPLIFY, cmd.path, cmd_us, reason))

        if low_kind == "branch":
            saw_branch.add(scope)
        is_branch_path = "/then" in cmd.path or "/else" in cmd.path
        if (
            "branch_drain" in hay
            or "branch_exit" in hay
            or (
                eng == Engine.SYNC
                and (is_branch_path or scope in saw_branch)
                and "coresync" not in hay
            )
        ):
            defects.append(
                RlirDefect(
                    DefectKind.BRANCH_DRAIN,
                    cmd.path,
                    max(cmd_us, machine.branch_exit_drain_us),
                    cmd.name or cmd.kind,
                )
            )

        if "gather_drain" in hay:
            defects.append(
                RlirDefect(
                    DefectKind.GATHER_DRAIN,
                    cmd.path,
                    max(cmd_us, machine.sync_us),
                    cmd.name or cmd.kind,
                )
            )
        elif eng == Engine.MAIN:
            prev_end = last_main_end.get(scope)
            if prev_end is not None and cmd.begin > prev_end:
                gap_us = (cmd.begin - prev_end) / 1000.0
                waited_gather = any(
                    (dep_cmd := by_path.get(dep)) is not None
                    and is_gather_cmd(dep_cmd)
                    and dep_cmd.end > prev_end
                    for dep in cmd.deps
                )
                if waited_gather and gap_us > machine.sync_us:
                    defects.append(
                        RlirDefect(
                            DefectKind.GATHER_DRAIN,
                            cmd.path,
                            gap_us,
                            f"main stalled {gap_us:.2f} us behind gather drain",
                        )
                    )
            if cmd.end > last_main_end.get(scope, -1):
                last_main_end[scope] = cmd.end

    defects.extend(detect_extra_defects(graph, machine))
    defects.extend(detect_compiler_defects(graph, machine))
    defects.extend(detect_transfer_defects(graph, machine))
    defects.extend(detect_loop_defects(graph, machine))
    return defects


def detect_transfer_defects(graph: RlirGraph, machine: Machine) -> list[RlirDefect]:
    """Detect Main->DmaCommandGather reduction stalls, TDMA shuffle HOL, and split DM shuffles."""
    out: list[RlirDefect] = []
    by_path = {cmd.path: cmd for cmd in graph.commands}
    for cmd in graph.commands:
        eng = command_engine(cmd)
        hay = cmd_hay(cmd)
        cmd_us = price_rlir_command_us(machine, cmd)
        if is_gather_cmd(cmd) or "dmacommandgather" in hay:
            lse_ns = parse_tag(hay, "lse_stall_ns")
            dep_mains = [
                by_path[d]
                for d in cmd.deps
                if d in by_path
                and command_engine(by_path[d]) == Engine.MAIN
                and any(k in cmd_hay(by_path[d]) for k in ("lse", "to_trf", "reduce"))
            ]
            bad_lse = (lse_ns is not None and lse_ns >= GATHER_LSE_STALL_NS) or (
                bool(dep_mains)
                and (lse_ns is None or lse_ns >= GATHER_LSE_STALL_NS)
                and any((cmd.begin - dm.begin) >= GATHER_LSE_STALL_NS for dm in dep_mains)
            )
            if bad_lse:
                stall_u = max(
                    lse_ns / 1000.0 if lse_ns is not None else 0.0,
                    max(((dm.end - dm.begin) / 1000.0 for dm in dep_mains), default=0.0),
                    defect_floor_us(DefectKind.GATHER_DRAIN, machine),
                )
                out.append(
                    RlirDefect(
                        DefectKind.GATHER_DRAIN,
                        cmd.path,
                        stall_u,
                        cmd.name or "Main->DmaCommandGather barrier stalls reduction",
                    )
                )
        if "hbm_chip_shuffle" in hay or (eng == Engine.COLLECTIVE and "chip_shuffle" in hay):
            bs = parse_tag(hay, "bs")
            slab_deps = [
                by_path[d]
                for d in cmd.deps
                if d in by_path
                and command_engine(by_path[d]) == Engine.DMA
                and any(k in cmd_hay(by_path[d]) for k in ("slab", "preload"))
            ]
            if "tdma_hol" in hay or (
                slab_deps
                and (
                    bs == 1
                    or any(
                        k in cmd_hay(d)
                        for d in slab_deps
                        for k in ("slab2", "slab3", "before_shuffle")
                    )
                )
            ):
                lag_u = max(
                    sum(price_rlir_command_us(machine, d) for d in slab_deps),
                    defect_floor_us(DefectKind.TDMA_SHUFFLE_HOL, machine),
                )
                out.append(
                    RlirDefect(
                        DefectKind.TDMA_SHUFFLE_HOL,
                        cmd.path,
                        lag_u,
                        cmd.name or "slab preload delays hbm_chip_shuffle on TDMA",
                    )
                )
        if "chip_shuffle" in hay and ("to_dm" in hay or "dm_chip_shuffle" in hay):
            splits = parse_tag(hay, "split_dm_shuffle")
            onces = parse_tag(hay, "chip_once")
            if (splits is not None and splits >= 2) or (onces is not None and onces >= 4):
                cnt = max(splits or 2, (onces or 4) // 2) * 2
                out.append(
                    RlirDefect(
                        DefectKind.SPLIT_DM_SHUFFLE,
                        cmd.path,
                        max(cmd_us, defect_floor_us(DefectKind.SPLIT_DM_SHUFFLE, machine)),
                        f"split DM chip_shuffle emits {cnt}x ChipOnce",
                    )
                )
    return out


def verify_rlir(
    cert: ProofCertificate | HierarchicalCertificate,
    graph: RlirGraph,
    machine: Machine,
    *,
    tol: float = 0.05,
) -> RlirVerdict:
    """Verify compiled RLIR latency against certificate [L, U] and diagnose compiler defects."""
    if tol < 0.0:
        raise ValueError(f"tol must be non-negative, got {tol}")
    aud = audit_rlir(graph, machine)
    compiled_us = aud.schedule_us
    lb_us, ub_us = cert.lower_bound_us, cert.upper_bound_us
    enclosed = lb_us * (1.0 - tol) - 1e-9 <= compiled_us <= ub_us * (1.0 + tol) + 1e-9
    defects = detect_defects(graph, machine)
    return RlirVerdict(enclosed, compiled_us, lb_us, ub_us, defects)
