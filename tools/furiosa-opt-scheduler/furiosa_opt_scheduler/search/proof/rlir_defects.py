"""TCB-pure compiler and fixed-scheduler RLIR defect detectors (ZERO solver imports)."""

from __future__ import annotations

import re
from enum import StrEnum
from typing import NamedTuple, assert_never

from ...ir.program import Engine
from ...ir.rlir import RlirCommand, RlirGraph, command_engine, price_rlir_command_us
from ...machine.spec import Machine

DM_BANK_CYCLE_BYTES = 128
DM_NOC_UTIL_CAP_PCT = 100
SPM_REUSE_MIN_NS = 2_500
PERT_CODE_LIMIT_BYTES = 2_286_848


class DefectKind(StrEnum):
    CLUSTER_SYNC = "cluster_sync"
    GATHER_DRAIN = "gather_drain"
    TASK_SPLIT = "task_split"
    DMA_AMPLIFY = "dma_amplify"
    BRANCH_DRAIN = "branch_drain"
    DM_BANK_TIMEOUT = "dm_bank_timeout"
    MERGE_SYNC = "merge_sync"
    SUB_TDMA_STALL = "sub_tdma_stall"
    SOURCE_BARRIER = "source_barrier"
    SPM_REUSE_WAIT = "spm_reuse_wait"
    CODE_WALL = "code_wall"


class RlirDefect(NamedTuple):
    kind: DefectKind
    path: str
    us: float
    detail: str


def defect_floor_us(kind: DefectKind, machine: Machine) -> float:
    match kind:
        case DefectKind.CLUSTER_SYNC:
            return machine.sync_us
        case DefectKind.GATHER_DRAIN:
            return machine.sync_us
        case DefectKind.TASK_SPLIT:
            return machine.core_sync_us
        case DefectKind.DMA_AMPLIFY:
            return 0.0
        case DefectKind.BRANCH_DRAIN:
            return machine.branch_exit_drain_us
        case DefectKind.DM_BANK_TIMEOUT:
            return 0.70
        case DefectKind.MERGE_SYNC:
            return machine.loop_barrier_drain_us
        case DefectKind.SUB_TDMA_STALL:
            return machine.sync_us
        case DefectKind.SOURCE_BARRIER:
            return machine.sync_us
        case DefectKind.SPM_REUSE_WAIT:
            return SPM_REUSE_MIN_NS / 1000.0
        case DefectKind.CODE_WALL:
            return machine.loop_barrier_drain_us
        case unreachable:
            assert_never(unreachable)


def cmd_hay(cmd: RlirCommand) -> str:
    return f"{cmd.kind} {cmd.name} {cmd.detail}".lower()


def cmd_scope(path: str) -> str:
    return path.rsplit("/", 1)[0] if "/" in path else "root"


def parse_tag(text: str, key: str) -> int | None:
    m = re.search(rf"\b{key}\s*=\s*(\d+)\b", text)
    return int(m.group(1)) if m else None


def overlaps(lhs: RlirCommand, rhs: RlirCommand) -> bool:
    return lhs.begin < rhs.end and rhs.begin < lhs.end


def detect_extra_defects(graph: RlirGraph, machine: Machine) -> list[RlirDefect]:
    """Detect DM bank NoC-timeout, CF-entry drain, merge-sync, Sub/TDMA, and source barriers."""
    defects: list[RlirDefect] = []
    by_path = {cmd.path: cmd for cmd in graph.commands}
    mains = [c for c in graph.commands if command_engine(c) == Engine.MAIN]
    sram_dmas = [
        c
        for c in graph.commands
        if command_engine(c) == Engine.DMA
        and any(k in cmd_hay(c) for k in ("sram -> sram", "sram_to_sram", "tdma"))
    ]
    has_scatter = any("scatter" in cmd_hay(c) for c in graph.commands)

    for cmd in graph.commands:
        eng = command_engine(cmd)
        hay = cmd_hay(cmd)
        cmd_us = price_rlir_command_us(machine, cmd)
        low_kind = cmd.kind.lower()

        # DM bank NoC-timeout and 128-B bank-spread check.
        m_util = parse_tag(hay, "main_dmn_util")
        s_util = parse_tag(hay, "sub_dmn_util")
        stride = parse_tag(hay, "inner_stride")
        triple_ov = (
            eng == Engine.SUB
            and any(overlaps(cmd, m_c) for m_c in mains)
            and any(overlaps(cmd, d_c) for d_c in sram_dmas)
        )
        if (
            "dm_noc_timeout" in hay
            or "bank_conflict" in hay
            or (
                m_util is not None
                and s_util is not None
                and (m_util + s_util) >= DM_NOC_UTIL_CAP_PCT
            )
            or (stride is not None and stride > 0 and stride % DM_BANK_CYCLE_BYTES == 0)
            or triple_ov
        ):
            why = (
                f"inner_stride={stride}B hits {DM_BANK_CYCLE_BYTES}B bank cycle"
                if (stride is not None and stride > 0 and stride % DM_BANK_CYCLE_BYTES == 0)
                else (cmd.name or cmd.kind)
            )
            defects.append(RlirDefect(DefectKind.DM_BANK_TIMEOUT, cmd.path, max(cmd_us, 0.70), why))

        # Branch-entry / control-flow in-flight DMA drain.
        inflight_cf = low_kind in ("branch", "if") and any(
            (dep_c := by_path.get(dep)) is not None
            and command_engine(dep_c) == Engine.DMA
            and dep_c.end > cmd.begin
            for dep in cmd.deps
        )
        if "cf_entry_drain" in hay or "main_before_if" in hay or inflight_cf:
            defects.append(
                RlirDefect(
                    DefectKind.BRANCH_DRAIN,
                    cmd.path,
                    max(cmd_us, machine.branch_exit_drain_us),
                    cmd.name or "in-flight DMA drain at branch entry",
                )
            )

        # Unsafe merge-pending DramReuse ClusterSync inside loop or scatter scope.
        loop_lim = parse_tag(hay, "loop_limit") or 1
        in_loop = "/loop" in cmd.path.lower() or loop_lim > 1
        if "merge_pending_sync" in hay or ("dram_reuse" in hay and (in_loop or has_scatter)):
            defects.append(
                RlirDefect(
                    DefectKind.MERGE_SYNC,
                    cmd.path,
                    max(cmd_us, machine.loop_barrier_drain_us),
                    cmd.name or "merge-pending DramReuse ClusterSync",
                )
            )

        # Sub-preload serialized behind TDMA FIFO or Sub CustomBroadcast vs Main VRU ring.
        sub_tdma_dep = eng == Engine.SUB and any(
            (dep_c := by_path.get(dep)) is not None
            and command_engine(dep_c) == Engine.DMA
            and (cmd.begin - dep_c.begin) / 1000.0 > machine.sync_us
            for dep in cmd.deps
        )
        sub_bcast_vru = (
            eng == Engine.SUB
            and "custombroadcast" in hay.replace("_", "")
            and any(
                overlaps(cmd, m_c)
                and any(k in cmd_hay(m_c) for k in ("reduce", "vru", "interslice"))
                for m_c in mains
            )
        )
        if "sub_across_tdma" in hay or "sub_bcast_vru" in hay or sub_tdma_dep or sub_bcast_vru:
            defects.append(
                RlirDefect(
                    DefectKind.SUB_TDMA_STALL,
                    cmd.path,
                    max(cmd_us, machine.sync_us),
                    cmd.name or "Sub serialized behind TDMA or ring-contended with Main VRU",
                )
            )

        # Source-order barrier: ClusterSync waiting on DMA ahead of TU, VE HOL, PDMA/TDMA WAW.
        dma_deps = [
            by_path[dep]
            for dep in cmd.deps
            if dep in by_path and command_engine(by_path[dep]) == Engine.DMA
        ]
        main_deps = [
            by_path[dep]
            for dep in cmd.deps
            if dep in by_path and command_engine(by_path[dep]) == Engine.MAIN
        ]
        sync_dma_stall = (
            eng == Engine.SYNC
            and bool(dma_deps)
            and bool(main_deps)
            and max(d.end for d in dma_deps) > max(m_c.end for m_c in main_deps)
            and (max(d.end for d in dma_deps) - max(m_c.end for m_c in main_deps)) / 1000.0
            > machine.sync_us
        )
        if (
            "source_order_barrier" in hay
            or "sub_after_dma" in hay
            or "ve_sink_before_fill" in hay
            or "pdma_tdma_waw" in hay
            or sync_dma_stall
        ):
            stall_us = (
                (max(d.end for d in dma_deps) - max(m_c.end for m_c in main_deps)) / 1000.0
                if sync_dma_stall
                else max(cmd_us, machine.sync_us)
            )
            defects.append(
                RlirDefect(
                    DefectKind.SOURCE_BARRIER,
                    cmd.path,
                    stall_us,
                    cmd.name or "source-order barrier exposes DMA/VE stall",
                )
            )

        # First-fit SPM reuse wait on an in-flight MainContext op (50-67 us stall).
        long_mains = [mc for mc in main_deps if (mc.end - mc.begin) >= SPM_REUSE_MIN_NS]
        spm_reuse_tag = "spm_reuse" in hay or (
            "reuse" in hay and "spm" in hay and ("main" in hay or bool(long_mains))
        )
        if spm_reuse_tag or (bool(long_mains) and "spm" in hay and "reuse" in hay):
            dep_u = max(((mc.end - mc.begin) / 1000.0 for mc in long_mains), default=0.0)
            stall = max(cmd_us, dep_u, defect_floor_us(DefectKind.SPM_REUSE_WAIT, machine))
            defects.append(
                RlirDefect(
                    DefectKind.SPM_REUSE_WAIT,
                    cmd.path,
                    stall,
                    cmd.name or "SPM reuse wait on in-flight MainContext op",
                )
            )

        # PERT code-region limit (> 2.28 MB) or forced-roll loop regression.
        code_b = parse_tag(hay, "code_bytes") or parse_tag(hay, "pert_code_bytes")
        cl_syncs = parse_tag(hay, "cluster_syncs") or 0
        code_over = code_b is not None and code_b > PERT_CODE_LIMIT_BYTES
        forced_roll = (
            "code_wall" in hay
            or "pert_code_wall" in hay
            or "forced_roll" in hay
            or (in_loop and (cl_syncs > 20 or ("stovrf" in hay and cmd_us > 30.0)))
        )
        if code_over or forced_roll:
            why = (
                f"code_bytes={code_b} exceeds {PERT_CODE_LIMIT_BYTES}B PERT limit"
                if code_over
                else (cmd.name or "PERT code wall or forced-roll loop regression")
            )
            defects.append(
                RlirDefect(
                    DefectKind.CODE_WALL,
                    cmd.path,
                    max(cmd_us, defect_floor_us(DefectKind.CODE_WALL, machine)),
                    why,
                )
            )
    return defects
