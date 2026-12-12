"""TCB-pure RLIR loop, broadcast DMA-ID, dead-arm, cluster TDMA, alias, VRF, and view checks."""

from __future__ import annotations

from typing import NamedTuple

from ...ir.program import Engine
from ...ir.rlir import RlirCommand, RlirGraph, command_engine, price_rlir_command_us
from ...machine.spec import Machine
from .rlir_defects import DefectKind, RlirDefect, cmd_hay, cmd_scope, defect_floor_us, parse_tag

DEAD_ARM_MIN_LINES = 64
VRF_SLICE_SAFE_BYTES = 6_144
VRF_TOTAL_SAFE_BYTES = 1_572_864
TU_LOGIC_CHAIN_MAX = 2
ZERO_TRIP_LOOP_BARRIER_US = 0.95


class ClusterEtos(NamedTuple):
    cluster: int
    cmd: RlirCommand


def detect_loop_defects(graph: RlirGraph, machine: Machine) -> list[RlirDefect]:
    """Detect rolled-loop DMA-ID, dead-arm, disjoint TDMA, StoS alias, VRF, WAR, and view bugs."""
    out: list[RlirDefect] = []
    by_path = {cmd.path: cmd for cmd in graph.commands}
    last_etos_cl: dict[str, ClusterEtos] = {}
    hbm_store_dm: dict[str, str] = {}

    for cmd in graph.commands:
        eng, hay, scope = command_engine(cmd), cmd_hay(cmd), cmd_scope(cmd.path)
        cmd_us = price_rlir_command_us(machine, cmd)
        in_loop = "/loop" in cmd.path.lower() or (parse_tag(hay, "loop_limit") or 1) > 1
        in_branch = "/then" in cmd.path or "/else" in cmd.path or parse_tag(hay, "nested_if") == 1

        # Broadcast<4> / MultiChipOnce DMA-ID serialization inside rolled loops.
        is_bcast = eng == Engine.COLLECTIVE or "broadcast" in hay or "multichiponce" in hay
        if "broadcast_dma_serial" in hay or (
            is_bcast
            and in_loop
            and ("dma_id_serial" in hay or parse_tag(hay, "dma_id_serial") == 1)
        ):
            us = max(cmd_us, defect_floor_us(DefectKind.BROADCAST_DMA_SERIAL, machine))
            out.append(
                RlirDefect(
                    DefectKind.BROADCAST_DMA_SERIAL,
                    cmd.path,
                    us,
                    cmd.name or "rolled-loop Broadcast serialized by adjacent TDMA DMA-ID",
                )
            )

        # Statically unreached dead arm in rolled loop or non-DCE if-const branches.
        dead_ln = parse_tag(hay, "dead_arm_lines") or 0
        dead_b = parse_tag(hay, "dead_code_bytes") or 0
        if_arms = parse_tag(hay, "if_const_arms") or 0
        unchained_if = if_arms >= 2 and parse_tag(hay, "else_if_chain") != 1
        if (
            "rolled_dead_arm" in hay
            or "if_const_fallthrough" in hay
            or "if_const_early_return" in hay
            or unchained_if
            or (in_loop and dead_ln >= DEAD_ARM_MIN_LINES)
            or dead_b > 0
        ):
            us = max(cmd_us, defect_floor_us(DefectKind.ROLLED_DEAD_ARM, machine))
            out.append(
                RlirDefect(
                    DefectKind.ROLLED_DEAD_ARM,
                    cmd.path,
                    us,
                    cmd.name or "unreached dead arm inflates rolled-loop code size",
                )
            )

        # Consecutive disjoint cluster_tile Dma.EtoS serialized on single device.tdma.
        cl_tile = parse_tag(hay, "cluster_tile")
        is_etos = eng == Engine.DMA and (
            "dma.etos" in hay or "to_dm_view" in hay or "dram -> sram" in hay
        )
        if "disjoint_cluster_tdma" in hay:
            us = max(cmd_us, defect_floor_us(DefectKind.DISJOINT_CLUSTER_TDMA, machine))
            out.append(RlirDefect(DefectKind.DISJOINT_CLUSTER_TDMA, cmd.path, us, cmd.name))
        elif is_etos and cl_tile is not None:
            prev = last_etos_cl.get(scope)
            if prev is not None and prev.cluster != cl_tile and cmd.begin >= prev.cmd.end:
                us = max(cmd_us, defect_floor_us(DefectKind.DISJOINT_CLUSTER_TDMA, machine))
                out.append(
                    RlirDefect(
                        DefectKind.DISJOINT_CLUSTER_TDMA,
                        cmd.path,
                        us,
                        f"disjoint cluster_tile({prev.cluster}, {cl_tile}) serialized on tdma",
                    )
                )
            last_etos_cl[scope] = ClusterEtos(cl_tile, cmd)

        # Dma.StoS writing mutable DmTensorViewMut inside nested runtime if.
        is_stos = eng == Engine.DMA and (
            "dma.stos" in hay or "sram -> sram" in hay or "sram_to_sram" in hay
        )
        if "stos_shared_alias" in hay or (
            is_stos and in_branch and ("view_mut" in hay or "shared_input" in hay)
        ):
            us = max(cmd_us, defect_floor_us(DefectKind.STOS_SHARED_ALIAS, machine))
            out.append(
                RlirDefect(
                    DefectKind.STOS_SHARED_ALIAS,
                    cmd.path,
                    us,
                    cmd.name or "Dma.StoS to mutable view inside branch risks SRAM alias",
                )
            )

        # VRF scratch margin (>6,144 B/slice fails TuExec) and cluster_tile pad asymmetry.
        vrf_sl = parse_tag(hay, "vrf_slice_bytes") or 0
        vrf_tot = parse_tag(hay, "vrf_bytes") or 0
        if (
            "vrf_scratch_exceeded" in hay
            or "cluster_tile_pad_mismatch" in hay
            or vrf_sl > VRF_SLICE_SAFE_BYTES
            or vrf_tot > VRF_TOTAL_SAFE_BYTES
        ):
            us = max(cmd_us, defect_floor_us(DefectKind.VRF_SCRATCH_EXCEEDED, machine))
            out.append(
                RlirDefect(
                    DefectKind.VRF_SCRATCH_EXCEEDED,
                    cmd.path,
                    us,
                    cmd.name or f"VRF request ({vrf_sl or vrf_tot} B) exceeds TuExec scratch cap",
                )
            )

        # Loop-carried disjoint to_hbm_view per-iteration ClusterSync.
        if (
            "loop_store_clustersync" in hay
            or "write_only_disjoint_loop" in hay
            or (
                in_loop
                and ("clustersync" in hay or "cluster_sync" in hay)
                and parse_tag(hay, "disjoint_store_tiles") == 1
            )
        ):
            us = max(cmd_us, defect_floor_us(DefectKind.LOOP_STORE_CLUSTERSYNC, machine))
            out.append(
                RlirDefect(
                    DefectKind.LOOP_STORE_CLUSTERSYNC,
                    cmd.path,
                    us,
                    cmd.name or "per-iteration ClusterSync on disjoint loop-carried HBM store",
                )
            )

        # Whole-DmTensor partial-tile WAR: to_hbm_view before commit_view on same DmTensor.
        dm_id = parse_tag(hay, "dm_tensor")
        if "partial_tile_war" in hay:
            us = max(cmd_us, defect_floor_us(DefectKind.PARTIAL_TILE_WAR, machine))
            out.append(RlirDefect(DefectKind.PARTIAL_TILE_WAR, cmd.path, us, cmd.name))
        elif dm_id is not None and "to_hbm_view" in hay:
            hbm_store_dm[f"{scope}:{dm_id}"] = cmd.path
        elif dm_id is not None and "commit_view" in hay and f"{scope}:{dm_id}" in hbm_store_dm:
            us = max(cmd_us, defect_floor_us(DefectKind.PARTIAL_TILE_WAR, machine))
            out.append(
                RlirDefect(
                    DefectKind.PARTIAL_TILE_WAR,
                    cmd.path,
                    us,
                    f"commit_view after partial to_hbm_view on dm_tensor={dm_id} creates WAR stall",
                )
            )

        # Multicast DmaGather Symbol<...> axis rejection.
        if "gather_symbol_axis" in hay or (
            ("dmagather" in hay or "gather" in hay)
            and (parse_tag(hay, "symbol_axis") == 1 or "symbol<" in hay)
        ):
            us = max(cmd_us, defect_floor_us(DefectKind.GATHER_SYMBOL_AXIS, machine))
            out.append(
                RlirDefect(
                    DefectKind.GATHER_SYMBOL_AXIS,
                    cmd.path,
                    us,
                    cmd.name or "multicast DmaGather requires pure Broadcast axis, not Symbol",
                )
            )

        # HbmTensorView .reshape() after non-zero-offset .tile().
        tile_off = parse_tag(hay, "tile_offset") or 0
        if "hbm_reshape_after_tile" in hay or (
            "reshape" in hay and ("tile_after" in hay or tile_off > 0)
        ):
            us = max(cmd_us, defect_floor_us(DefectKind.HBM_RESHAPE_AFTER_TILE, machine))
            out.append(
                RlirDefect(
                    DefectKind.HBM_RESHAPE_AFTER_TILE,
                    cmd.path,
                    us,
                    cmd.name or "HbmTensorView reshape after non-zero tile drops chunk offset",
                )
            )

        # split_k prepare_* index-prep inside double-buffered gather + attend loop.
        if "split_k_prepare_serial" in hay or (
            in_loop
            and ("prepare_quad" in hay or "prepare_idx" in hay)
            and any(
                (dp := by_path.get(d)) is not None
                and ("gather" in cmd_hay(dp) or "attend" in cmd_hay(dp))
                for d in cmd.deps
            )
        ):
            us = max(cmd_us, defect_floor_us(DefectKind.SPLIT_K_PREPARE_SERIAL, machine))
            out.append(
                RlirDefect(
                    DefectKind.SPLIT_K_PREPARE_SERIAL,
                    cmd.path,
                    us,
                    cmd.name
                    or "index prepare inside double-buffered gather/attend loop serializes",
                )
            )

        if "war_multichip_sync" in hay or (
            ("multichipsync" in hay or "chipsync" in hay)
            and "dram" in hay
            and parse_tag(hay, "missing_war_cluster_sync") == 1
        ):
            us = max(cmd_us, defect_floor_us(DefectKind.WAR_MULTICHIP_SYNC, machine))
            out.append(
                RlirDefect(
                    DefectKind.WAR_MULTICHIP_SYNC,
                    cmd.path,
                    us,
                    cmd.name or "missing WAR ClusterSync before non-returning DRAM MultiChipSync",
                )
            )

        if (
            "branch_dead_sync" in hay
            or (in_branch and parse_tag(hay, "dead_branch_sync") == 1)
            or (
                in_loop
                and "coresync" in hay
                and "spm" in hay
                and parse_tag(hay, "same_branch_table") == 1
            )
        ):
            us = max(cmd_us, defect_floor_us(DefectKind.BRANCH_DEAD_SYNC, machine))
            out.append(
                RlirDefect(
                    DefectKind.BRANCH_DEAD_SYNC,
                    cmd.path,
                    us,
                    cmd.name
                    or "dead branch-exit ClusterSync or unpromoted inner-loop CoreSync(Spm)",
                )
            )

        if "zero_trip_loop" in hay or parse_tag(hay, "loop_trips") == 0:
            us = max(cmd_us, ZERO_TRIP_LOOP_BARRIER_US * (2.0 / machine.clock_ghz))
            out.append(
                RlirDefect(
                    DefectKind.BRANCH_DEAD_SYNC,
                    cmd.path,
                    us,
                    cmd.name or "zero-trip loop incurs CoreImpCmd + ClusterSync barrier",
                )
            )

        # >2 chained vector_logic ops in one TuExec fails lowering.
        logic_n = parse_tag(hay, "tu_logic_chain") or 0
        if logic_n > TU_LOGIC_CHAIN_MAX:
            us = max(cmd_us, defect_floor_us(DefectKind.SLICE_MAPPING_ILLEGAL, machine))
            out.append(
                RlirDefect(
                    DefectKind.SLICE_MAPPING_ILLEGAL,
                    cmd.path,
                    us,
                    f"tu_logic_chain={logic_n} exceeds {TU_LOGIC_CHAIN_MAX} ops per TuExec",
                )
            )
    return out
