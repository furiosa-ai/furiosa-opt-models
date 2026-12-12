"""TCB-pure compiler defect detectors: SPM reuse/fragmentation, sync, phi-copy, fp-div, code."""

from __future__ import annotations

from ...ir.program import Engine
from ...ir.rlir import RlirGraph, command_engine, price_rlir_command_us
from ...machine.spec import Machine
from .rlir_defects import (
    PERT_CODE_LIMIT_BYTES,
    SPM_REUSE_MIN_NS,
    SPM_REUSE_SEVERE_NS,
    DefectKind,
    RlirDefect,
    cmd_hay,
    defect_floor_us,
    parse_tag,
)
from .rlir_sync_checks import detect_sync_defects


def detect_compiler_defects(graph: RlirGraph, machine: Machine) -> list[RlirDefect]:
    """Detect SPM reuse/fragmentation, code walls, MultiChipOnce:sync, loop phi-copy, fp_div."""
    defects: list[RlirDefect] = []
    by_path = {cmd.path: cmd for cmd in graph.commands}
    for cmd in graph.commands:
        eng = command_engine(cmd)
        hay = cmd_hay(cmd)
        cmd_us = price_rlir_command_us(machine, cmd)
        loop_lim = parse_tag(hay, "loop_limit") or 1
        in_loop = "/loop" in cmd.path.lower() or loop_lim > 1
        main_deps = [
            by_path[dep]
            for dep in cmd.deps
            if dep in by_path and command_engine(by_path[dep]) == Engine.MAIN
        ]
        long_mains = [mc for mc in main_deps if (mc.end - mc.begin) >= SPM_REUSE_MIN_NS]
        main_ns = parse_tag(hay, "main_ns") or 0
        if "spm_reuse" in hay or ("reuse" in hay and "spm" in hay):
            has_long = (
                bool(long_mains)
                or (cmd.end - cmd.begin) >= SPM_REUSE_MIN_NS
                or main_ns >= SPM_REUSE_MIN_NS
                or (not main_deps and "spm_reuse" in hay)
            )
            if has_long:
                dep_u = max(
                    max(((mc.end - mc.begin) / 1000.0 for mc in long_mains), default=0.0),
                    main_ns / 1000.0,
                )
                raw_stall = max(cmd_us, dep_u, defect_floor_us(DefectKind.SPM_REUSE_WAIT, machine))
                waiters = [u for u in graph.commands if cmd.path in u.deps]
                blocks_non_main = (
                    eng in (Engine.DMA, Engine.SUB)
                    or "blocks_non_main" in hay
                    or any(command_engine(u) in (Engine.DMA, Engine.SUB) for u in waiters)
                )
                main_sat = (not blocks_non_main) and ("main_saturated" in hay or bool(waiters))
                stall = raw_stall * 0.25 if main_sat else raw_stall
                sev = "severe>=5us" if raw_stall * 1000.0 >= SPM_REUSE_SEVERE_NS else ">=3us"
                tag = "main_saturated" if main_sat else "non_main_blocked"
                defects.append(
                    RlirDefect(
                        DefectKind.SPM_REUSE_WAIT, cmd.path, stall, f"{cmd.name} ({sev}, {tag})"
                    )
                )
        req_b = parse_tag(hay, "spm_req_bytes") or parse_tag(hay, "req_bytes")
        gap_b = parse_tag(hay, "spm_largest_gap") or parse_tag(hay, "largest_gap")
        free_b = parse_tag(hay, "spm_free_bytes") or parse_tag(hay, "free_bytes")
        frag = (
            req_b is not None
            and gap_b is not None
            and free_b is not None
            and req_b > 0
            and gap_b < req_b <= free_b
        )
        if "spm_fragmentation" in hay or "find_cold_spm" in hay or frag:
            why = (
                f"spm_req={req_b}B > largest_gap={gap_b}B with free={free_b}B"
                if frag
                else (cmd.name or "SPM allocator fragmentation")
            )
            defects.append(
                RlirDefect(
                    DefectKind.SPM_FRAGMENTATION,
                    cmd.path,
                    max(cmd_us, defect_floor_us(DefectKind.SPM_FRAGMENTATION, machine)),
                    why,
                )
            )
        is_ret_sync = ("synctensordmadata" in hay or "multichipsync" in hay) and (
            "is_returning=1" in hay or "is_returning: true" in hay or "returning" in hay
        )
        if is_ret_sync:
            has_ic = (
                any(
                    (dp := by_path.get(d)) is not None and command_engine(dp) == Engine.COLLECTIVE
                    for d in cmd.deps
                )
                or "interchiptransfer" in hay
            )
            ready_mains = [
                u
                for u in graph.commands
                if command_engine(u) == Engine.MAIN
                and u.begin >= cmd.end
                and cmd.path not in u.deps
                and not any(
                    (dp := by_path.get(d)) is not None and command_engine(dp) == Engine.COLLECTIVE
                    for d in u.deps
                )
            ]
            if has_ic and (ready_mains or "blocks_ready_main" in hay):
                blk_u = sum(price_rlir_command_us(machine, u) for u in ready_mains)
                stall = max(cmd_us, blk_u, defect_floor_us(DefectKind.RETURNING_MC_SYNC, machine))
                defects.append(
                    RlirDefect(
                        DefectKind.RETURNING_MC_SYNC,
                        cmd.path,
                        stall,
                        cmd.name or "independent Main scheduled after returning multi-chip sync",
                    )
                )
        hbm_rk = parse_tag(hay, "hbm_rank") or parse_tag(hay, "extent_rank")
        if ("coreimpcmd" in hay or "extent(" in hay or "extent_rank" in hay) and (
            (hbm_rk is not None and hbm_rk > 1) or "multidim_hbm_extent" in hay
        ):
            defects.append(
                RlirDefect(
                    DefectKind.EXTENT_RANK_HBM,
                    cmd.path,
                    max(cmd_us, defect_floor_us(DefectKind.EXTENT_RANK_HBM, machine)),
                    f"hbm_rank={hbm_rk or 2} requires 1-D flatten before extent()",
                )
            )
        sw_s0 = parse_tag(hay, "switch_slice0")
        red_in = parse_tag(hay, "reduce_innermost")
        bad_reduce = (
            "vector_inter_slice_reduce" in hay or "vector_intra_slice_reduce" in hay
        ) and (red_in == 0 or "non_innermost" in hay or "outermost" in hay)
        bad_sw = (
            ("switchconfig" in hay or "intertranspose" in hay) and sw_s0 is not None and sw_s0 != 1
        )
        if bad_reduce or bad_sw:
            why = (
                "vector_inter_slice_reduce requires innermost reduced slice axes"
                if bad_reduce
                else f"SwitchConfig requires slice0=1, got {sw_s0}"
            )
            defects.append(
                RlirDefect(
                    DefectKind.SLICE_MAPPING_ILLEGAL,
                    cmd.path,
                    max(cmd_us, defect_floor_us(DefectKind.SLICE_MAPPING_ILLEGAL, machine)),
                    why,
                )
            )
        is_mc_sync = (
            "multichiponce:sync" in hay
            or "multichip_sync" in hay
            or ("multichiponce" in hay and (eng == Engine.SYNC or "sync" in hay))
        )
        if is_mc_sync:
            blocked = [
                u
                for u in graph.commands
                if command_engine(u) in (Engine.MAIN, Engine.SUB)
                and u.begin >= cmd.end
                and cmd.path in u.deps
                and not any(
                    (dp := by_path.get(d)) is not None and command_engine(dp) == Engine.COLLECTIVE
                    for d in u.deps
                )
            ]
            if blocked or "blocks_dm_main" in hay or "multichip_sync_serial" in hay:
                blk_u = sum(price_rlir_command_us(machine, u) for u in blocked)
                stall = max(
                    cmd_us, blk_u, defect_floor_us(DefectKind.MULTICHIP_SYNC_SERIAL, machine)
                )
                defects.append(
                    RlirDefect(
                        DefectKind.MULTICHIP_SYNC_SERIAL,
                        cmd.path,
                        stall,
                        cmd.name or "MultiChipOnce:sync blocks independent DM-resident work",
                    )
                )
        is_dm_copy = eng == Engine.DMA and any(
            k in hay for k in ("sram -> sram", "sram_to_sram", "dm -> dm", "dm_to_dm", "dma:dma")
        )
        if "loop_phi_copy" in hay or (
            is_dm_copy
            and (in_loop or "back_edge" in hay)
            and any(k in hay for k in ("phi", "back_edge", "ping_pong_copy"))
        ):
            defects.append(
                RlirDefect(
                    DefectKind.LOOP_PHI_COPY,
                    cmd.path,
                    max(cmd_us, defect_floor_us(DefectKind.LOOP_PHI_COPY, machine)),
                    cmd.name or "rolled-loop DM-to-DM back-edge phi copy",
                )
            )
        if (
            ("vector_fp_div" in hay or "vfp_div" in hay)
            and "mode10" not in hay
            and "recip" not in hay
        ):
            defects.append(
                RlirDefect(
                    DefectKind.VECTOR_FP_DIV,
                    cmd.path,
                    max(cmd_us, defect_floor_us(DefectKind.VECTOR_FP_DIV, machine)),
                    cmd.name or "iterative vector_fp_div without Mode10 reciprocal multiply",
                )
            )
        code_b = parse_tag(hay, "code_bytes") or parse_tag(hay, "pert_code_bytes")
        cl_syncs = parse_tag(hay, "cluster_syncs") or 0
        code_over = code_b is not None and code_b > PERT_CODE_LIMIT_BYTES
        if (
            code_over
            or "code_wall" in hay
            or "pert_code_wall" in hay
            or "forced_roll" in hay
            or (in_loop and (cl_syncs > 20 or ("stovrf" in hay and cmd_us > 30.0)))
        ):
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
    defects.extend(detect_sync_defects(graph, machine))
    return defects
