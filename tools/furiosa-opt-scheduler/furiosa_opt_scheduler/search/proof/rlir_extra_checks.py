"""TCB-pure RLIR extra detectors: DM bank NoC-timeout, CF-entry drain, merge-sync, Sub/TDMA."""

from __future__ import annotations

from ...ir.program import Engine
from ...ir.rlir import RlirGraph, command_engine, price_rlir_command_us
from ...machine.spec import Machine
from .rlir_defects import (
    DM_BANK_CYCLE_BYTES,
    DM_NOC_UTIL_CAP_PCT,
    DefectKind,
    RlirDefect,
    check_sub_fill,
    cmd_hay,
    defect_floor_us,
    overlaps,
    parse_tag,
)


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
    pdmas = [c for c in graph.commands if "pciedmadramtodram" in cmd_hay(c) or "pdma" in cmd_hay(c)]
    barriers = [
        c
        for c in graph.commands
        if any(
            k in cmd_hay(c)
            for k in (
                "chiponce",
                "multichiponce",
                "chip_once",
                "multi_chip_once",
                "land_panel",
                "clustersync",
            )
        )
    ]

    for cmd in graph.commands:
        eng, hay = command_engine(cmd), cmd_hay(cmd)
        cmd_us, low_kind = price_rlir_command_us(machine, cmd), cmd.kind.lower()

        m_util, s_util = parse_tag(hay, "main_dmn_util"), parse_tag(hay, "sub_dmn_util")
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

        is_pdma = "pciedmadramtodram" in hay or "pdma" in hay
        is_prefix = "to_hbm_prefix" in hay or parse_tag(hay, "prefix_extent") == 1
        if "pdma_loop_barrier" in hay or (is_pdma and in_loop and not is_prefix):
            us = max(cmd_us, 30.0 * (2.0 / machine.clock_ghz))
            defects.append(
                RlirDefect(
                    DefectKind.PDMA_LOOP_BARRIER,
                    cmd.path,
                    us,
                    cmd.name or "loop-enclosed PcieDmaDramToDram stalls overlapped TU region",
                )
            )

        is_stotab = "stotab" in hay or "fetch_table_lookup" in hay
        if "stotab_in_pdma" in hay or (is_stotab and any(overlaps(cmd, pc) for pc in pdmas)):
            us = max(cmd_us, defect_floor_us(DefectKind.PDMA_STOTAB_SERIAL, machine))
            defects.append(
                RlirDefect(
                    DefectKind.PDMA_STOTAB_SERIAL,
                    cmd.path,
                    us,
                    cmd.name or "StoTab inside pdma overlap window serializes PCIe entry",
                )
            )

        is_h2h = "hbm_to_hbm" in hay or "dram -> dram" in hay or "dram_to_dram" in hay
        bcast_sl = parse_tag(hay, "broadcast_slices") == 1
        tail_b = parse_tag(hay, "sram_tail_bytes")
        inner_b = parse_tag(hay, "inner_run_bytes")
        bad_tail = (
            eng == Engine.DMA
            and not is_h2h
            and not bcast_sl
            and (
                (tail_b is not None and 0 < tail_b < 8) or (inner_b is not None and 0 < inner_b < 8)
            )
        )
        if "sram_tail_8b_align" in hay or bad_tail:
            us = max(cmd_us, defect_floor_us(DefectKind.SRAM_TAIL_8B_ALIGN, machine))
            defects.append(
                RlirDefect(
                    DefectKind.SRAM_TAIL_8B_ALIGN,
                    cmd.path,
                    us,
                    cmd.name or "TDMA HBM<->DM inner contiguous run < 8 B violates alignment",
                )
            )

        is_sub_vrf = eng == Engine.SUB and ("stovrf" in hay or "to_vrf" in hay)
        pinned_sub = is_sub_vrf and any(
            overlaps(cmd, b)
            or (
                cmd.begin <= b.begin
                and any(u.begin >= b.end and cmd.path in u.deps for u in graph.commands)
            )
            for b in barriers
        )
        if "sub_barrier_pin" in hay or pinned_sub:
            us = max(cmd_us, defect_floor_us(DefectKind.SUB_BARRIER_PIN, machine))
            defects.append(
                RlirDefect(
                    DefectKind.SUB_BARRIER_PIN,
                    cmd.path,
                    us,
                    cmd.name or "Sub .to_vrf() pinned across ChipOnce/MultiChipOnce barrier",
                )
            )
        if (sf := check_sub_fill(cmd, graph, machine)) is not None:
            defects.append(sf)

        is_red = any(k in hay for k in ("reduce", "interslice", "inter_slice", "vru"))
        pad1 = (
            "1 # 8" in hay
            or "1#8" in hay
            or parse_tag(hay, "row_slices") == 1
            or (parse_tag(hay, "slice_pad") is not None and parse_tag(hay, "slice_axis_len") == 1)
        )
        if "slice_reduce_pad1" in hay or (is_red and pad1):
            us = max(cmd_us, defect_floor_us(DefectKind.SLICE_REDUCE_PAD1, machine))
            defects.append(
                RlirDefect(
                    DefectKind.SLICE_REDUCE_PAD1,
                    cmd.path,
                    us,
                    cmd.name or "size-1 padded slice axis (1 # 8) breaks inter-slice reduce fusion",
                )
            )
    return defects
