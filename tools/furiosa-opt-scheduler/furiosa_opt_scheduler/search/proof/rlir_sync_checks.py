"""TCB-pure RLIR sync, FIFO HoL, multi-if, prefetch, DM-liveness, and staircase detectors."""

from __future__ import annotations

from ...ir.program import Engine
from ...ir.rlir import RlirCommand, RlirGraph, command_engine, price_rlir_command_us
from ...machine.spec import Machine
from .rlir_defects import (
    DefectKind,
    RlirDefect,
    check_dm_liveness,
    check_hw_constraints,
    cmd_hay,
    cmd_scope,
    defect_floor_us,
    overlaps,
    parse_tag,
)

TINY_TDMA_MAX_BYTES = 4_096
PREFETCH_MIN_NS = 10_000
STAIRCASE_MIN_COPIES = 8
STAIRCASE_MAX_BYTES = 128


def check_war_coresync(
    cmd: RlirCommand,
    by_path: dict[str, RlirCommand],
    machine: Machine,
) -> RlirDefect | None:
    """Flag MultiChipSync missing in-scope WAR CoreSync when producer ClusterSync is outer."""
    hay = cmd_hay(cmd)
    is_mc = "multichipsync" in hay or "multichip_sync" in hay or "multichiponce" in hay
    if not is_mc:
        return None
    mc_scope = cmd_scope(cmd.path)
    dep_cmds = [by_path[d] for d in cmd.deps if d in by_path]
    has_inner_core = any(
        ("coresync" in cmd_hay(d) or "core_sync" in cmd_hay(d)) and cmd_scope(d.path) == mc_scope
        for d in dep_cmds
    )
    outer_cs = any(
        ("clustersync" in cmd_hay(d) or "cluster_sync" in cmd_hay(d))
        and cmd_scope(d.path) != mc_scope
        for d in dep_cmds
    )
    tag_hit = (
        "war_coresync_missing" in hay
        or parse_tag(hay, "reader_view") == 0
        or parse_tag(hay, "cluster_sync_outside_loop") == 1
    )
    if not has_inner_core and (outer_cs or tag_hit):
        us = max(
            price_rlir_command_us(machine, cmd),
            defect_floor_us(DefectKind.WAR_CORESYNC_MISSING, machine),
        )
        msg = cmd.name or "missing in-scope WAR CoreSync before MultiChipSync"
        return RlirDefect(DefectKind.WAR_CORESYNC_MISSING, cmd.path, us, msg)
    return None


def check_staircase_sync(graph: RlirGraph, machine: Machine) -> list[RlirDefect]:
    """Flag per-subblock DmaScatter ClusterSync storms and >=8 small HBM->HBM staircases."""
    out: list[RlirDefect] = []
    h2h_streak = scatter_syncs = 0
    last_h2h: RlirCommand | None = None
    last_sc: RlirCommand | None = None
    sc_fl = defect_floor_us(DefectKind.SCATTER_SYNC_STORM, machine)
    h2h_fl = defect_floor_us(DefectKind.HBM2HBM_STAIRCASE, machine)
    for cmd in graph.commands:
        hay, eng = cmd_hay(cmd), command_engine(cmd)
        sc_tag = parse_tag(hay, "scatter_cluster_syncs")
        if ("dmascatter" in hay or "scatter" in hay) and (
            (sc_tag is not None and sc_tag >= STAIRCASE_MIN_COPIES) or "scatter_sync_storm" in hay
        ):
            cnt = sc_tag or STAIRCASE_MIN_COPIES
            msg = f"scatter emits {cnt} per-subblock ClusterSyncs"
            out.append(
                RlirDefect(DefectKind.SCATTER_SYNC_STORM, cmd.path, max(cnt * 3.5, sc_fl), msg)
            )
        if "clustersync" in hay and "scatter" in hay:
            scatter_syncs += 1
            last_sc = cmd
        h2h_n, cb = parse_tag(hay, "hbm2hbm_copies"), parse_tag(hay, "copy_bytes")
        if (
            (h2h_n is not None and h2h_n >= STAIRCASE_MIN_COPIES)
            and (cb is None or cb <= STAIRCASE_MAX_BYTES)
        ) or "hbm2hbm_staircase" in hay:
            cnt = h2h_n or STAIRCASE_MIN_COPIES
            msg = f"{cnt}x small HBM->HBM + ClusterSync staircase"
            out.append(
                RlirDefect(DefectKind.HBM2HBM_STAIRCASE, cmd.path, max(cnt * 1.06, h2h_fl), msg)
            )
        is_small_h2h = (
            eng == Engine.DMA
            and ("hbm_to_hbm" in hay or "dram -> dram" in hay)
            and (cb is None or cb <= STAIRCASE_MAX_BYTES)
        )
        if is_small_h2h:
            h2h_streak += 1
            last_h2h = cmd
        elif eng != Engine.SYNC:
            h2h_streak = 0
    if scatter_syncs >= STAIRCASE_MIN_COPIES and last_sc is not None:
        d = RlirDefect(
            DefectKind.SCATTER_SYNC_STORM,
            last_sc.path,
            max(scatter_syncs * 3.5, sc_fl),
            f"{scatter_syncs} interleaved scatter ClusterSyncs",
        )
        out.append(d)
    if h2h_streak >= STAIRCASE_MIN_COPIES and last_h2h is not None:
        d = RlirDefect(
            DefectKind.HBM2HBM_STAIRCASE,
            last_h2h.path,
            max(h2h_streak * 1.06, h2h_fl),
            f"{h2h_streak} consecutive small HBM->HBM copies with syncs",
        )
        out.append(d)
    return out


def check_cross_pe(cmd: RlirCommand, machine: Machine) -> RlirDefect | None:
    """Flag DmaCommand slice_tile crossing PE boundaries (start.pe_index != end.pe_index)."""
    hay = cmd_hay(cmd)
    s_pe = parse_tag(hay, "start_pe")
    s_pe = parse_tag(hay, "start_pe_index") if s_pe is None else s_pe
    e_pe = parse_tag(hay, "end_pe")
    e_pe = parse_tag(hay, "end_pe_index") if e_pe is None else e_pe
    cross = (
        (command_engine(cmd) == Engine.DMA or "slice_tile" in hay)
        and s_pe is not None
        and e_pe is not None
        and s_pe != e_pe
    )
    if (
        "cross_pe_slice_tile" not in hay
        and not cross
        and not ("start.pe_index" in hay and "end.pe_index" in hay and "!=" in hay)
    ):
        return None
    us = max(
        price_rlir_command_us(machine, cmd),
        defect_floor_us(DefectKind.CROSS_PE_SLICE_TILE, machine),
    )
    msg = (
        f"slice_tile crosses PE {s_pe} -> {e_pe}" if cross else (cmd.name or "cross-PE slice_tile")
    )
    return RlirDefect(DefectKind.CROSS_PE_SLICE_TILE, cmd.path, us, msg)


def detect_sync_defects(graph: RlirGraph, machine: Machine) -> list[RlirDefect]:
    """Detect WAR CoreSync, scatter storm, tiny TDMA HoL, multi-if, prefetch, DM-if, staircase."""
    out = check_staircase_sync(graph, machine)
    by_path = {cmd.path: cmd for cmd in graph.commands}
    mains = [c for c in graph.commands if command_engine(c) == Engine.MAIN]
    scope_ifs: dict[str, list[RlirCommand]] = {}
    for cmd in graph.commands:
        eng = command_engine(cmd)
        hay = cmd_hay(cmd)
        cmd_us = price_rlir_command_us(machine, cmd)
        if (war := check_war_coresync(cmd, by_path, machine)) is not None:
            out.append(war)
        if (dml := check_dm_liveness(cmd, graph, by_path, machine)) is not None:
            out.append(dml)
        if (xpe := check_cross_pe(cmd, machine)) is not None:
            out.append(xpe)
        out.extend(check_hw_constraints(cmd, machine))
        if cmd.kind.lower() in ("branch", "if"):
            scope_ifs.setdefault(cmd_scope(cmd.path), []).append(cmd)
            if (n_if := parse_tag(hay, "if_blocks")) is not None and n_if >= 2:
                out.append(
                    RlirDefect(
                        DefectKind.MULTI_IF_DRAIN,
                        cmd.path,
                        max(cmd_us, n_if * machine.branch_exit_drain_us),
                        f"{n_if} runtime if blocks drain TDMA queue",
                    )
                )
        if eng == Engine.DMA:
            nbytes = parse_tag(hay, "bytes") or parse_tag(hay, "nbytes")
            is_tiny = (
                (nbytes is not None and 0 < nbytes <= TINY_TDMA_MAX_BYTES)
                or "to_dm_view" in hay
                or "tiny_tdma_hol" in hay
            )
            pre_dmas = [
                by_path[d]
                for d in cmd.deps
                if d in by_path
                and command_engine(by_path[d]) == Engine.DMA
                and (
                    (by_path[d].end - by_path[d].begin) >= PREFETCH_MIN_NS
                    or any(k in cmd_hay(by_path[d]) for k in ("load_gu", "load_down", "prefetch"))
                )
            ]
            tu_waiters = [
                u for u in graph.commands if cmd.path in u.deps and command_engine(u) == Engine.MAIN
            ]
            if (
                is_tiny
                and (pre_dmas or "tiny_tdma_hol" in hay)
                and (tu_waiters or "tiny_tdma_hol" in hay)
            ):
                stall = max(
                    sum(price_rlir_command_us(machine, u) for u in tu_waiters),
                    defect_floor_us(DefectKind.TINY_TDMA_HOL, machine),
                )
                out.append(
                    RlirDefect(
                        DefectKind.TINY_TDMA_HOL,
                        cmd.path,
                        stall,
                        cmd.name or "tiny TDMA op inside weight-prefetch stalls consumer TU",
                    )
                )
            if "shared_prefetch" in hay or "dbuf_prefetch" in hay:
                has_main_dep = any(
                    (dp := by_path.get(d)) is not None and command_engine(dp) == Engine.MAIN
                    for d in cmd.deps
                )
                all_sl = parse_tag(hay, "all_slices_write") == 1 and any(
                    overlaps(cmd, mc) for mc in mains
                )
                if has_main_dep or all_sl or "prefetch_main_serial" in hay:
                    out.append(
                        RlirDefect(
                            DefectKind.PREFETCH_MAIN_SERIAL,
                            cmd.path,
                            max(cmd_us, defect_floor_us(DefectKind.PREFETCH_MAIN_SERIAL, machine)),
                            cmd.name or "shared prefetch serialized by Main op or all-slice write",
                        )
                    )
    flagged_scopes = {d.path for d in out if d.kind == DefectKind.MULTI_IF_DRAIN}
    for scope_cmds in scope_ifs.values():
        if len(scope_cmds) >= 2 and not any(c.path in flagged_scopes for c in scope_cmds):
            last = scope_cmds[-1]
            out.append(
                RlirDefect(
                    DefectKind.MULTI_IF_DRAIN,
                    last.path,
                    len(scope_cmds) * machine.branch_exit_drain_us,
                    f"{len(scope_cmds)} sibling runtime if blocks drain TDMA queue",
                )
            )
    return out
