"""Panel-pipelined ReduceScatter and overlapped AllGather step-DAG builders."""

from __future__ import annotations

from ...ir.program import AxisCut, Engine, ShapeTemplate
from ...machine import laws
from ...machine.spec import Machine
from .cuts import CutCandidate, Step


def _chip_grid(machine: Machine, chips: int) -> tuple[int, int]:
    inner = min(chips, machine.pair_chips)
    return inner, max(1, chips // inner)


def _reattach_tail(
    steps: list[Step], tail: tuple[Step, ...], old_mac_idx: int, new_dep: int
) -> tuple[tuple[Step, ...], int]:
    shift = new_dep - old_mac_idx
    for st in tail:
        deps = tuple(new_dep if d == old_mac_idx else d + shift for d in st.deps)
        steps.append(
            Step(st.name, st.engine, st.us, deps, st.input_ports, st.pcie_bytes, st.hbm_bytes)
        )
    return tuple(steps), len(steps) - 1


def _mac_index(base_steps: tuple[Step, ...]) -> int:
    for i, st in enumerate(base_steps):
        if st.name == "mac" and st.engine == Engine.MAIN:
            return i
    return len(base_steps) - 1


def monolithic_allreduce_steps(
    machine: Machine,
    base_steps: tuple[Step, ...],
    o_bytes: int,
    chips: int,
) -> tuple[tuple[Step, ...], int]:
    mac_i = _mac_index(base_steps)
    inner, outer = _chip_grid(machine, chips)
    ar_u = laws.chip_reduce(machine, o_bytes, inner, outer, scatter=False) if o_bytes > 0 else 0.0
    steps = list(base_steps[: mac_i + 1])
    steps.append(Step("allreduce", Engine.COLLECTIVE, ar_u, (mac_i,), (), pcie_bytes=o_bytes))
    return _reattach_tail(steps, base_steps[mac_i + 1 :], mac_i, len(steps) - 1)


def panel_reduce_scatter_steps(
    machine: Machine,
    base_steps: tuple[Step, ...],
    o_bytes: int,
    chips: int,
    panels: int,
) -> tuple[tuple[Step, ...], int]:
    """Overlap output panels 1..P-1 compute with ReduceScatter of panels 0..P-2."""
    mac_i = _mac_index(base_steps)
    mac_st = base_steps[mac_i]
    inner, outer = _chip_grid(machine, chips)
    rs_u = laws.chip_reduce(machine, o_bytes, inner, outer, scatter=True) if o_bytes > 0 else 0.0
    p = max(2, panels)
    pipe_b = round(o_bytes * (p - 1) / p)
    tail_b = max(0, o_bytes - pipe_b)
    steps = list(base_steps[:mac_i])
    p0_i = len(steps)
    steps.append(Step("mac_p0", Engine.MAIN, mac_st.us / p, mac_st.deps, mac_st.input_ports))
    rest_i = len(steps)
    steps.append(
        Step("mac_rest", Engine.MAIN, mac_st.us * (p - 1) / p, (p0_i,), mac_st.input_ports)
    )
    pipe_i = len(steps)
    steps.append(
        Step("rs_pipe", Engine.COLLECTIVE, rs_u * (p - 1) / p, (p0_i,), (), pcie_bytes=pipe_b)
    )
    tail_i = len(steps)
    steps.append(
        Step("rs_tail", Engine.COLLECTIVE, rs_u / p, (rest_i, pipe_i), (), pcie_bytes=tail_b)
    )
    return _reattach_tail(steps, base_steps[mac_i + 1 :], mac_i, tail_i)


def overlapped_allgather_steps(
    machine: Machine,
    base_steps: tuple[Step, ...],
    a_bytes: int,
    chips: int,
) -> tuple[tuple[Step, ...], int]:
    """Overlap remote-shard AllGather with local-shard GEMM compute."""
    mac_i = _mac_index(base_steps)
    mac_st = base_steps[mac_i]
    inner, outer = _chip_grid(machine, chips)
    ag_u = laws.chip_reduce(machine, a_bytes, inner, outer, scatter=True) if a_bytes > 0 else 0.0
    steps = list(base_steps[:mac_i])
    a_deps = tuple(i for i, s in enumerate(steps) if 0 in s.input_ports)
    ag_i = len(steps)
    steps.append(Step("ag_remote", Engine.COLLECTIVE, ag_u, a_deps, (0,), pcie_bytes=a_bytes))
    loc_i = len(steps)
    steps.append(Step("mac_local", Engine.MAIN, mac_st.us / chips, mac_st.deps, mac_st.input_ports))
    rem_i = len(steps)
    steps.append(
        Step(
            "mac_remote",
            Engine.MAIN,
            mac_st.us * (chips - 1) / chips,
            (loc_i, ag_i),
            mac_st.input_ports,
        )
    )
    return _reattach_tail(steps, base_steps[mac_i + 1 :], mac_i, rem_i)


def build_sp_collective_variants(
    machine: Machine,
    base: CutCandidate,
    base_steps: tuple[Step, ...],
    *,
    ctag: str,
    eff_c: int,
    a_b: int,
    o_b: int,
    n_c: int,
) -> list[CutCandidate]:
    """Emit panel-pipelined ReduceScatter (tp_k) or overlapped AllGather (tp_n) variants."""
    if eff_c < 2 or base.sram_pages + 1 > machine.sram_pages:
        return []
    out: list[CutCandidate] = []
    if ctag == "tp_k" and n_c >= 512:
        panels = min(5, max(2, n_c // 1024))
        p_st, p_oi = panel_reduce_scatter_steps(machine, base_steps, o_b, eff_c, panels)
        ot = base.out_cuts[0]
        ot_sp = ShapeTemplate(
            ot.space,
            ot.dtype,
            ot.dims,
            (AxisCut("Rows", eff_c, "chip"), *ot.cuts),
            ot.active_slices,
            ot.run_bytes,
            ot.persistent_dm,
            ot.nbytes_override,
        )
        out_sp = tuple(ot_sp for _ in base.out_cuts)
        out.append(
            CutCandidate(
                f"{base.policy_key}_pipe_r{base.tile_rows}",
                base.op_name,
                base.in_cuts,
                out_sp,
                p_st,
                tuple(p_oi for _ in out_sp),
                base.sram_pages + 1,
                base.trf_kib,
                base.vrf_kib,
                base.tile_rows,
                base.buffering,
                f"{base.policy_key}_pipe",
                "sp_rs",
            )
        )
    elif ctag == "tp_n" and a_b > 0:
        ag_st, ag_oi = overlapped_allgather_steps(machine, base_steps, a_b, eff_c)
        at = base.in_cuts[0]
        at_sp = ShapeTemplate(
            at.space,
            at.dtype,
            at.dims,
            (AxisCut("Rows", eff_c, "chip"), *at.cuts),
            at.active_slices,
            at.run_bytes,
            at.persistent_dm,
            at.nbytes_override,
        )
        out.append(
            CutCandidate(
                f"{base.policy_key}_spag_r{base.tile_rows}",
                base.op_name,
                (at_sp, *base.in_cuts[1:]),
                base.out_cuts,
                ag_st,
                tuple(ag_oi for _ in base.out_cuts),
                base.sram_pages + 1,
                base.trf_kib,
                base.vrf_kib,
                base.tile_rows,
                base.buffering,
                f"{base.policy_key}_spag",
                "sp_ag",
            )
        )
    return out
