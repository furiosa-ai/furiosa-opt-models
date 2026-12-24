"""Compiler snapshot debt separating pure hardware physics from compiler overhead."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from .time import Duration, Overhead

if TYPE_CHECKING:
    from . import Machine

__all__ = [
    "CODE_PREFERRED_BYTES",
    "CODE_REGION_BYTES",
    "DEFAULT_BRANCH_DISPATCH",
    "DEFAULT_DM_PPN_SUBUNITS",
    "DEFAULT_MAIN_TRANSPOSED_BCAST_SCALE",
    "DEFAULT_MAX_CODE_OPS",
    "DEFAULT_SUB_SWITCH_SCALE",
    "DEFAULT_SUB_VE_SCALE",
    "Compiler",
]

CODE_REGION_BYTES = 2_621_440
CODE_PREFERRED_BYTES = 1_048_576
DEFAULT_DM_PPN_SUBUNITS = 2
DEFAULT_BRANCH_DISPATCH = Overhead(Duration(1.75), Duration(0.25))
DEFAULT_MAIN_TRANSPOSED_BCAST_SCALE = 4.5
DEFAULT_MAX_CODE_OPS = 340
DEFAULT_SUB_SWITCH_SCALE = 3.62
DEFAULT_SUB_VE_SCALE = 2.5


@dataclass(frozen=True, slots=True)
class Compiler:
    """Compiler snapshot debt (`sram_reserve`, `extra_sync`, `branch_dispatch`, PPN policy)."""

    rev: str = "ideal"
    sram_reserve: float = 0.0
    extra_sync: Overhead = field(default_factory=lambda: Overhead(Duration.ZERO, Duration.ZERO))
    dm_ppn_subunits: int = DEFAULT_DM_PPN_SUBUNITS
    enforce_ppn: bool = False
    branch_dispatch: Overhead = field(default_factory=lambda: DEFAULT_BRANCH_DISPATCH)
    main_transposed_bcast_scale: float = DEFAULT_MAIN_TRANSPOSED_BCAST_SCALE
    sub_trf_scale: float = 1.0
    sub_switch_scale: float = 1.0
    sub_ve_scale: float = 1.0
    max_code_ops: int = 0
    code_region_bytes: int = CODE_REGION_BYTES
    code_preferred_bytes: int = CODE_PREFERRED_BYTES
    code_op_bytes: int = 4_096
    code_branch_bytes: int = 16_384
    pdma_forward_barrier: bool = False

    def __post_init__(self) -> None:
        if not (0.0 <= self.sram_reserve < 1.0):
            raise ValueError(f"sram_reserve must be in [0, 1): {self.sram_reserve!r}")
        if self.dm_ppn_subunits < 1:
            raise ValueError(f"dm_ppn_subunits must be positive: {self.dm_ppn_subunits!r}")
        if self.main_transposed_bcast_scale < 1.0:
            raise ValueError(
                f"main_transposed_bcast_scale must be >= 1.0: {self.main_transposed_bcast_scale!r}"
            )
        if self.sub_trf_scale < 1.0:
            raise ValueError(f"sub_trf_scale must be >= 1.0: {self.sub_trf_scale!r}")
        if self.sub_switch_scale < 1.0:
            raise ValueError(f"sub_switch_scale must be >= 1.0: {self.sub_switch_scale!r}")
        if self.sub_ve_scale < 1.0:
            raise ValueError(f"sub_ve_scale must be >= 1.0: {self.sub_ve_scale!r}")
        if self.max_code_ops < 0:
            raise ValueError(f"max_code_ops must be non-negative: {self.max_code_ops!r}")
        if self.code_region_bytes < 0 or self.code_op_bytes < 0 or self.code_branch_bytes < 0:
            raise ValueError("code footprint parameters must be non-negative")

    @classmethod
    def implicit_zero(cls) -> Compiler:
        return cls(
            rev="implicit-zero",
            sram_reserve=0.125,
            enforce_ppn=True,
            main_transposed_bcast_scale=1.0,
            max_code_ops=DEFAULT_MAX_CODE_OPS,
        )

    @classmethod
    def rngd(cls, *, sram_reserve: float = 0.125) -> Compiler:
        """Returns the real RNGD compiler profile enforcing 16-PPN SRAM page packing."""
        return cls(
            rev="rngd",
            sram_reserve=sram_reserve,
            enforce_ppn=True,
            sub_switch_scale=DEFAULT_SUB_SWITCH_SCALE,
            sub_ve_scale=DEFAULT_SUB_VE_SCALE,
            max_code_ops=DEFAULT_MAX_CODE_OPS,
            pdma_forward_barrier=True,
        )

    @classmethod
    def ideal(cls) -> Compiler:
        return cls(
            rev="ideal",
            sram_reserve=0.0,
            extra_sync=Overhead(Duration.ZERO, Duration.ZERO),
            enforce_ppn=False,
            branch_dispatch=Overhead(Duration.ZERO, Duration.ZERO),
            main_transposed_bcast_scale=1.0,
            sub_trf_scale=1.0,
            sub_switch_scale=1.0,
            sub_ve_scale=1.0,
            max_code_ops=0,
            pdma_forward_barrier=False,
        )

    def dm_limit(self, machine: Machine) -> int:
        return max(0, int(machine.chip.dm * (1.0 - self.sram_reserve)))

    def slice_dm_limit(self, machine: Machine) -> int:
        return max(0, int(machine.chip.cluster.pe.sram.dm * (1.0 - self.sram_reserve)))

    def ppn_bytes(self, machine: Machine) -> int:
        """Chip-wide DM page size in bytes (`slices * page`), validated positive."""
        slices = machine.chip.slices
        page = machine.chip.cluster.pe.sram.page
        if slices < 1 or page < 1:
            raise ValueError(f"DM page geometry must be positive: slices={slices}, page={page}")
        return slices * page

    def ppn_limit(self, machine: Machine) -> int:
        """DM page-granularity capacity in PPN subunits (`(dm_limit // ppn_bytes) * subunits`)."""
        return (self.dm_limit(machine) // self.ppn_bytes(machine)) * self.dm_ppn_subunits

    def estimate_code_bytes(self, op_count: int, branch_count: int = 0) -> int:
        """Conservative per-region code footprint estimate in bytes for single-task admission."""
        return max(0, op_count) * self.code_op_bytes + max(0, branch_count) * self.code_branch_bytes
