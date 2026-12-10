"""Six-axis generic hardware search variable specification and program extraction."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum

from ...ir.program import Op, OpRole, Program
from ...machine.spec import Machine


class SearchAxis(StrEnum):
    MAPPING_TILING_WAVE = "axis1_mapping_tiling_wave"
    RESIDENCY_FOLD = "axis2_residency_in_dm_fold"
    ENGINE_ORDER_CONTENTION = "axis3_engine_order_trf_contention"
    BROADCAST_TRANSLAYOUT = "axis4_broadcast_translayout"
    PACKING_PRECISION = "axis5_weight_packing_precision"
    LOOP_CODE_BUDGET = "axis6_loop_unroll_code_budget"


@dataclass(frozen=True, slots=True)
class SearchVarSpec:
    """One model-agnostic hardware search variable with explicit domain and physical guard."""

    axis: SearchAxis
    name: str
    domain: Sequence[str]
    constraint: str
    applies_to: Sequence[str]


@dataclass(frozen=True, slots=True)
class OpSearchBinding:
    """Active search variable names attached to a specific program operator."""

    op_name: str
    role: str
    variables: Sequence[str]
    single_wave_eligible: bool
    code_budget_bytes: int


@dataclass(frozen=True, slots=True)
class SixAxisProgramSpace:
    """Complete six-axis hardware search space extracted from a frozen Program."""

    program_name: str
    pe_code_budget_bytes: int
    catalog: Sequence[SearchVarSpec]
    bindings: Sequence[OpSearchBinding]

    def axes_covered(self) -> frozenset[SearchAxis]:
        return frozenset(v.axis for v in self.catalog)


def six_axis_catalog(machine: Machine) -> Sequence[SearchVarSpec]:
    """Return the canonical six-axis model-agnostic RNGD hardware search variable catalog."""
    slices = machine.slices_per_chip
    trf_h = machine.trf_half_kib
    budget = machine.pe_code_budget_bytes
    return (
        SearchVarSpec(
            SearchAxis.MAPPING_TILING_WAVE,
            "slice_factor_pm_pk_pn",
            ("pm in {1,2,4,8,16}", "pk in pow2<=32", "pn in pow2", f"pm*pk*pn<={slices // 2}"),
            f"cluster_split * pm * pk * pn <= {slices}; per-slice M >= {machine.tu_min_m_rows}",
            ("proj",),
        ),
        SearchVarSpec(
            SearchAxis.MAPPING_TILING_WAVE,
            "slice_order",
            ("k_inner", "n_inner"),
            (
                f"n_inner sets slice0=1; VRU keeps reduced K innermost "
                f"(cross-PE at >={machine.pe_slices})"
            ),
            ("proj",),
        ),
        SearchVarSpec(
            SearchAxis.MAPPING_TILING_WAVE,
            "kn_tile_and_tile_rows",
            ("k_tiles in {1,2,4}", "n_tiles in {1,2}", "tile_rows in {16,32,48,64,128,256,512}"),
            f"activation/weight tiles fit TRF ({trf_h} KiB/half) and VRF ({machine.vrf_kib} KiB)",
            ("proj", "attend"),
        ),
        SearchVarSpec(
            SearchAxis.MAPPING_TILING_WAVE,
            "wave_mode",
            ("single_wave_1w", "multi_wave_2w"),
            f"single_wave_1w legal when R <= {slices} and row bytes fit per-slice DM",
            ("proj", "ve", "norm", "add"),
        ),
        SearchVarSpec(
            SearchAxis.RESIDENCY_FOLD,
            "tensor_residency",
            ("DM", "HBM", "separate_weight_scatter_overlap"),
            (
                f"peak live SRAM pages <= {machine.sram_pages}; preserve DM headroom for "
                "output+sums scatter overlap over fused weight buffers"
            ),
            ("proj", "ve", "norm", "act", "add", "quant", "attend", "gather", "pcie"),
        ),
        SearchVarSpec(
            SearchAxis.RESIDENCY_FOLD,
            "fusion_and_in_dm_fold",
            ("standalone", "tile_fused", "rotated_pipe", "in_dm_substep_fold"),
            "in_dm_substep_fold eliminates HBM spill and intermediate broadcasts inside DM",
            ("proj", "ve", "norm", "act", "add", "quant"),
        ),
        SearchVarSpec(
            SearchAxis.ENGINE_ORDER_CONTENTION,
            "engine_placement",
            ("Main", "Sub"),
            "switch-bound ops run at Main/Sub parity; local ToTrf is 3x faster on Main",
            ("ve", "norm", "act", "add", "quant", "other"),
        ),
        SearchVarSpec(
            SearchAxis.ENGINE_ORDER_CONTENTION,
            "op_order_and_buffering",
            ("dag_topological", "buf in {1,2,3}"),
            "effectful ops stay ordered; buf=2/3 requires multi-wave SRAM fit",
            ("proj", "attend", "ve", "norm", "act", "add", "quant"),
        ),
        SearchVarSpec(
            SearchAxis.ENGINE_ORDER_CONTENTION,
            "switch_and_trf_contention_guard",
            (
                "disjoint_switch",
                "disjoint_trf_half",
                "zero_dma_ahead_gather",
                "sotrf_after_main_trf_drop",
                "main_and_dma_before_bcast1",
                "ve_logic_fxp_clip_order",
                "ve_fp_before_fpdiv_order",
                "batch_stores_outside_reduce_burst",
                "main_before_sub_disjoint_trf",
                "urgent_bulk_before_gather",
                "early_gather_small_before_large",
                "early_gather_short_contraction",
                "scalar_to_spm_before_gather",
                "hoist_if_outside_sub_closure",
            ),
            (
                "forbid Main||Sub switch, StoTrf||Main TRF, gather behind DMA, FpDiv->Fp VE "
                "fusion, scalar to_spm behind gather, or delayed gather on short contractions"
            ),
            ("proj", "ve", "norm", "gather", "attend"),
        ),
        SearchVarSpec(
            SearchAxis.BROADCAST_TRANSLAYOUT,
            "translayout_path",
            (
                "switch_main",
                "switch_sub",
                "packed_p2",
                "hbm_repack",
                "sram_tdma",
                "two_step_switch",
                "one_slice_sub_bcast",
                "tdma_broadcast",
            ),
            "1-slice load + Sub CustomBroadcast(256) beats all-slice TDMA bcast; 128B store=6.24us",
            ("proj", "ve", "norm", "act", "add", "quant", "gather"),
        ),
        SearchVarSpec(
            SearchAxis.PACKING_PRECISION,
            "weight_packing",
            ("two_part", "folded"),
            "folded halves weight HBM bytes and removes scale broadcast (requires prepack compat)",
            ("proj",),
        ),
        SearchVarSpec(
            SearchAxis.PACKING_PRECISION,
            "precision_mode",
            ("bf16", "fp8", "grp_fp8", "fp4", "fp8_pv", "bf16_pv"),
            "fp8_pv requires out_packet_max >= 64; grp_fp8 applies block-scaled FP8 contraction",
            ("proj", "attend"),
        ),
        SearchVarSpec(
            SearchAxis.LOOP_CODE_BUDGET,
            "loop_unroll_mode",
            (
                "unrolled_hot",
                "rolled_cold",
                "unified_even_odd_tail",
                "single_var_loop_bound",
                "outer_axis_prefix_pass",
            ),
            (
                f"total PE code-region bytes <= {budget}; prefer single outer-axis prefix pass "
                "over rolled micro-tile loops and unified even/odd pipelined loops"
            ),
            ("proj", "attend", "ve", "norm"),
        ),
    )


def op_active_var_names(op: Op) -> Sequence[str]:
    role = op.role
    if role == OpRole.PROJ:
        return (
            "slice_factor_pm_pk_pn",
            "slice_order",
            "kn_tile_and_tile_rows",
            "wave_mode",
            "tensor_residency",
            "fusion_and_in_dm_fold",
            "op_order_and_buffering",
            "switch_and_trf_contention_guard",
            "translayout_path",
            "weight_packing",
            "precision_mode",
            "loop_unroll_mode",
        )
    if role == OpRole.ATTEND:
        return (
            "kn_tile_and_tile_rows",
            "tensor_residency",
            "op_order_and_buffering",
            "switch_and_trf_contention_guard",
            "precision_mode",
            "loop_unroll_mode",
        )
    if role in (OpRole.VE, OpRole.NORM, OpRole.ACT, OpRole.ADD, OpRole.QUANT):
        return (
            "wave_mode",
            "tensor_residency",
            "fusion_and_in_dm_fold",
            "engine_placement",
            "op_order_and_buffering",
            "switch_and_trf_contention_guard",
            "translayout_path",
            "loop_unroll_mode",
        )
    if role == OpRole.GATHER:
        return ("tensor_residency", "switch_and_trf_contention_guard", "translayout_path")
    return ("tensor_residency",)


def describe_program_search_space(program: Program, machine: Machine) -> SixAxisProgramSpace:
    """Attach the six-axis hardware search variable catalog to every unique op in a Program."""
    catalog = six_axis_catalog(machine)
    seen: set[str] = set()
    bindings: list[OpSearchBinding] = []
    for op in program.all_ops():
        if op.name in seen:
            continue
        seen.add(op.name)
        ot = program.tensors.get(op.outputs[0]) if op.outputs else None
        rows = op.shape.m if op.shape is not None else (ot.axes.get("Rows", 64) if ot else 64)
        row_b = (ot.nbytes // max(1, rows)) if (ot and ot.nbytes > 0) else 0
        one_w = (
            rows <= machine.slices_per_chip
            and row_b <= machine.sram_pages * machine.sram_page_bytes
        )
        bindings.append(
            OpSearchBinding(
                op.name,
                op.role.value,
                op_active_var_names(op),
                one_w,
                machine.pe_code_budget_bytes,
            )
        )
    return SixAxisProgramSpace(program.name, machine.pe_code_budget_bytes, catalog, tuple(bindings))
