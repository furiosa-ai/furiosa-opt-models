"""TCB-pure compiler and fixed-scheduler RLIR defect detectors (ZERO solver imports)."""

from __future__ import annotations

import re
from enum import StrEnum
from typing import NamedTuple, assert_never

from ...ir.rlir import RlirCommand, RlirGraph, price_rlir_command_us
from ...machine.spec import Machine

DM_BANK_CYCLE_BYTES = 128
DM_NOC_UTIL_CAP_PCT = 100
SPM_REUSE_MIN_NS = 3_000
SPM_REUSE_SEVERE_NS = 5_000
PERT_CODE_LIMIT_BYTES = 2_286_848
VECTOR_FP_DIV_MIN_US = 1.0
GATHER_LSE_STALL_NS = 1_000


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
    MULTICHIP_SYNC_SERIAL = "multichip_sync_serial"
    LOOP_PHI_COPY = "loop_phi_copy"
    VECTOR_FP_DIV = "vector_fp_div"
    SPM_FRAGMENTATION = "spm_fragmentation"
    RETURNING_MC_SYNC = "returning_mc_sync"
    EXTENT_RANK_HBM = "extent_rank_hbm"
    SLICE_MAPPING_ILLEGAL = "slice_mapping_illegal"
    TDMA_SHUFFLE_HOL = "tdma_shuffle_hol"
    SPLIT_DM_SHUFFLE = "split_dm_shuffle"
    WAR_CORESYNC_MISSING = "war_coresync_missing"
    SCATTER_SYNC_STORM = "scatter_sync_storm"
    TINY_TDMA_HOL = "tiny_tdma_hol"
    MULTI_IF_DRAIN = "multi_if_drain"
    PREFETCH_MAIN_SERIAL = "prefetch_main_serial"
    DM_LIVE_ACROSS_IF = "dm_live_across_if"
    HBM2HBM_STAIRCASE = "hbm2hbm_staircase"
    CROSS_PE_SLICE_TILE = "cross_pe_slice_tile"
    BROADCAST_DMA_SERIAL = "broadcast_dma_serial"
    ROLLED_DEAD_ARM = "rolled_dead_arm"
    DISJOINT_CLUSTER_TDMA = "disjoint_cluster_tdma"
    STOS_SHARED_ALIAS = "stos_shared_alias"
    VRF_SCRATCH_EXCEEDED = "vrf_scratch_exceeded"
    LOOP_STORE_CLUSTERSYNC = "loop_store_clustersync"
    PARTIAL_TILE_WAR = "partial_tile_war"
    GATHER_SYMBOL_AXIS = "gather_symbol_axis"
    HBM_RESHAPE_AFTER_TILE = "hbm_reshape_after_tile"
    SPLIT_K_PREPARE_SERIAL = "split_k_prepare_serial"
    WAR_MULTICHIP_SYNC = "war_multichip_sync"
    BRANCH_DEAD_SYNC = "branch_dead_sync"
    PDMA_LOOP_BARRIER = "pdma_loop_barrier"
    PDMA_STOTAB_SERIAL = "pdma_stotab_serial"
    SRAM_TAIL_8B_ALIGN = "sram_tail_8b_align"
    SUB_BARRIER_PIN = "sub_barrier_pin"
    SLICE_REDUCE_PAD1 = "slice_reduce_pad1"
    RUNTIME_TILE_ACC_STALL = "runtime_tile_acc_stall"
    STRIDED_HBM_READ_CLIFF = "strided_hbm_read_cliff"
    SEQ_ACCUM_1024 = "seq_accum_1024"
    INTRA_REDUCE_VOL_8 = "intra_reduce_vol_8"
    MAX_2_LIVE_TRF = "max_2_live_trf"
    SUB_VRF_FILL_CONTEND = "sub_vrf_fill_contend"


class RlirDefect(NamedTuple):
    kind: DefectKind
    path: str
    us: float
    detail: str


def defect_floor_us(kind: DefectKind, machine: Machine) -> float:
    match kind:
        case (
            DefectKind.CLUSTER_SYNC
            | DefectKind.GATHER_DRAIN
            | DefectKind.SUB_TDMA_STALL
            | DefectKind.SOURCE_BARRIER
            | DefectKind.SLICE_MAPPING_ILLEGAL
            | DefectKind.CROSS_PE_SLICE_TILE
            | DefectKind.DISJOINT_CLUSTER_TDMA
            | DefectKind.STOS_SHARED_ALIAS
            | DefectKind.VRF_SCRATCH_EXCEEDED
            | DefectKind.LOOP_STORE_CLUSTERSYNC
            | DefectKind.PARTIAL_TILE_WAR
            | DefectKind.GATHER_SYMBOL_AXIS
            | DefectKind.HBM_RESHAPE_AFTER_TILE
            | DefectKind.SPLIT_K_PREPARE_SERIAL
            | DefectKind.BRANCH_DEAD_SYNC
            | DefectKind.SRAM_TAIL_8B_ALIGN
            | DefectKind.SUB_BARRIER_PIN
            | DefectKind.SEQ_ACCUM_1024
            | DefectKind.INTRA_REDUCE_VOL_8
            | DefectKind.MAX_2_LIVE_TRF
        ):
            return machine.sync_us
        case DefectKind.RUNTIME_TILE_ACC_STALL | DefectKind.STRIDED_HBM_READ_CLIFF:
            return machine.loop_barrier_drain_us
        case DefectKind.SLICE_REDUCE_PAD1:
            return 2.0 * machine.sync_us
        case DefectKind.SUB_VRF_FILL_CONTEND:
            return 2.25 * (2.0 / machine.clock_ghz)
        case DefectKind.TASK_SPLIT | DefectKind.SPM_FRAGMENTATION | DefectKind.WAR_CORESYNC_MISSING:
            return machine.core_sync_us
        case DefectKind.DMA_AMPLIFY:
            return 0.0
        case DefectKind.BRANCH_DRAIN | DefectKind.MULTI_IF_DRAIN | DefectKind.DM_LIVE_ACROSS_IF:
            return machine.branch_exit_drain_us
        case DefectKind.DM_BANK_TIMEOUT:
            return 0.70
        case (
            DefectKind.MERGE_SYNC
            | DefectKind.CODE_WALL
            | DefectKind.LOOP_PHI_COPY
            | DefectKind.ROLLED_DEAD_ARM
        ):
            return machine.loop_barrier_drain_us
        case DefectKind.SPM_REUSE_WAIT:
            return SPM_REUSE_MIN_NS / 1000.0
        case (
            DefectKind.MULTICHIP_SYNC_SERIAL
            | DefectKind.RETURNING_MC_SYNC
            | DefectKind.TDMA_SHUFFLE_HOL
            | DefectKind.SPLIT_DM_SHUFFLE
            | DefectKind.BROADCAST_DMA_SERIAL
            | DefectKind.WAR_MULTICHIP_SYNC
            | DefectKind.PDMA_LOOP_BARRIER
            | DefectKind.PDMA_STOTAB_SERIAL
        ):
            return machine.multi_chip_once_us
        case DefectKind.VECTOR_FP_DIV:
            return VECTOR_FP_DIV_MIN_US
        case DefectKind.EXTENT_RANK_HBM:
            return machine.core_imp_cmd_us
        case DefectKind.SCATTER_SYNC_STORM | DefectKind.HBM2HBM_STAIRCASE:
            return 8.0 * machine.sync_us
        case DefectKind.TINY_TDMA_HOL | DefectKind.PREFETCH_MAIN_SERIAL:
            return machine.branch_exit_drain_us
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


def check_dm_liveness(
    cmd: RlirCommand, graph: RlirGraph, by_path: dict[str, RlirCommand], machine: Machine
) -> RlirDefect | None:
    """Flag same-cluster DM lifetime crossing a conditional branch that allocates DM."""
    hay = cmd_hay(cmd)
    if cmd.kind.lower() not in ("branch", "if") and "dm_live_across_if" not in hay:
        return None
    alloc_cl, live_tag = parse_tag(hay, "alloc_cluster"), parse_tag(hay, "dm_live_across_if")
    has_live = alloc_cl is not None and any(
        (p := by_path.get(d)) is not None
        and p.end <= cmd.begin
        and parse_tag(cmd_hay(p), "dm_cluster") == alloc_cl
        for post in graph.commands
        if post.begin >= cmd.end
        for d in post.deps
    )
    if live_tag != 1 and "dm_live_across_if" not in hay and not has_live:
        return None
    us = max(price_rlir_command_us(machine, cmd), machine.branch_exit_drain_us)
    msg = cmd.name or "cluster DM tensor live across conditional branch allocating DM"
    return RlirDefect(DefectKind.DM_LIVE_ACROSS_IF, cmd.path, us, msg)


def check_hw_constraints(cmd: RlirCommand, machine: Machine) -> list[RlirDefect]:
    """Flag runtime-tiled DM accum stalls, strided HBM reads, seq-accum/reduce/TRF limits."""
    hay, out = cmd_hay(cmd), []
    cmd_us = price_rlir_command_us(machine, cmd)
    in_loop = "/loop" in cmd.path.lower() or (parse_tag(hay, "loop_limit") or 1) > 1
    if "runtime_tile_acc" in hay or (in_loop and parse_tag(hay, "runtime_tile_acc") == 1):
        out.append(
            RlirDefect(
                DefectKind.RUNTIME_TILE_ACC_STALL,
                cmd.path,
                max(cmd_us, defect_floor_us(DefectKind.RUNTIME_TILE_ACC_STALL, machine)),
                cmd.name or "runtime-indexed .tile() write to loop-carried DM accumulator stalls",
            )
        )
    run_b = parse_tag(hay, "inner_run_bytes")
    rep_g = parse_tag(hay, "repl_groups") or 0
    is_rd = "dram -> sram" in hay or "dram_to_sram" in hay or "gather" in hay
    if "strided_hbm_read_cliff" in hay or (
        is_rd and run_b is not None and 0 < run_b < 128 and rep_g >= 4
    ):
        out.append(
            RlirDefect(
                DefectKind.STRIDED_HBM_READ_CLIFF,
                cmd.path,
                max(cmd_us, defect_floor_us(DefectKind.STRIDED_HBM_READ_CLIFF, machine)),
                cmd.name or "strided <128 B DRAM->DM read replicated >=4x hits HBM cliff",
            )
        )
    pl, it = parse_tag(hay, "padded_lane") or 0, parse_tag(hay, "inner_time") or 0
    if "seq_accum_1024" in hay or (pl > 0 and it > 0 and pl * it * 32 > 1024):
        out.append(
            RlirDefect(
                DefectKind.SEQ_ACCUM_1024,
                cmd.path,
                max(cmd_us, defect_floor_us(DefectKind.SEQ_ACCUM_1024, machine)),
                cmd.name or "sequential contraction accumulator exceeds 1024 cells",
            )
        )
    nrv = parse_tag(hay, "non_reduce_vol") or 0
    if "intra_reduce_vol_8" in hay or nrv > 8:
        out.append(
            RlirDefect(
                DefectKind.INTRA_REDUCE_VOL_8,
                cmd.path,
                max(cmd_us, defect_floor_us(DefectKind.INTRA_REDUCE_VOL_8, machine)),
                cmd.name or "intra-slice reduce non_reduce_volume_before_pop exceeds 8",
            )
        )
    trf_n = parse_tag(hay, "live_trf_banks") or 0
    if "max_2_live_trf" in hay or trf_n > 2:
        out.append(
            RlirDefect(
                DefectKind.MAX_2_LIVE_TRF,
                cmd.path,
                max(cmd_us, defect_floor_us(DefectKind.MAX_2_LIVE_TRF, machine)),
                cmd.name or "more than 2 simultaneous live TRF banks",
            )
        )
    return out


def check_sub_fill(cmd: RlirCommand, graph: RlirGraph, machine: Machine) -> RlirDefect | None:
    """Flag Sub::to_vrf serialized after land_panel/load_tile_into right before fill_trf."""
    hay = cmd_hay(cmd)
    vrf = "sub" in cmd.context.lower() and any(k in hay for k in ("stovrf", "to_vrf", "load_scale"))
    after_lp = vrf and any(
        any(k in cmd_hay(lp) for k in ("land_panel", "land_all", "load_tile_into"))
        and (lp.path in cmd.deps or lp.end <= cmd.begin)
        for lp in graph.commands
    )
    hit = after_lp and any(
        ("fill_trf" in cmd_hay(f) or "to_trf" in cmd_hay(f))
        and (overlaps(cmd, f) or cmd.path in f.deps or 0 <= f.begin - cmd.end <= 5_000)
        for f in graph.commands
    )
    if not (hit or "sub_vrf_fill_contend" in hay or "scale_after_land_panel" in hay):
        return None
    fl = defect_floor_us(DefectKind.SUB_VRF_FILL_CONTEND, machine)
    msg = cmd.name or "Sub::to_vrf serialized after land_panel contends with fill_trf"
    return RlirDefect(
        DefectKind.SUB_VRF_FILL_CONTEND, cmd.path, max(price_rlir_command_us(machine, cmd), fl), msg
    )
