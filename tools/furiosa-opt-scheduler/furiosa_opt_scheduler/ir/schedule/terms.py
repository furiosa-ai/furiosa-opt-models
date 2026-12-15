"""Leaf value models for `ScheduleIr` positions, operands, and regime branch reasons."""

from __future__ import annotations

from enum import StrEnum
from typing import Literal

from pydantic import Field

from ..schema import StrictModel
from ..work import MemorySpace

__all__ = [
    "Access",
    "At",
    "BranchReason",
    "CapacityReason",
    "CrossoverReason",
    "Index",
    "Operand",
    "Position",
]


class Access(StrEnum):
    AFFINE, INDIRECT = "Affine", "Indirect"


class Index(StrictModel):
    kind: Literal["Index"] = "Index"
    var: str
    shift: int = 0

    def format_rust(self) -> str:
        if self.shift == 0:
            return self.var
        return f"{self.var} {'+' if self.shift > 0 else '-'} Shift::<{abs(self.shift)}>"


class At(StrictModel):
    kind: Literal["At"] = "At"
    step: int

    def format_rust(self) -> str:
        return "First" if self.step == 0 else "Last" if self.step == -1 else f"At::<{self.step}>"


Position = Index | At


class Operand(StrictModel):
    name: str
    access: Access = Field(default_factory=lambda: Access.AFFINE)


class CapacityReason(StrictModel):
    kind: Literal["Capacity"] = "Capacity"
    resource: MemorySpace
    limit: int = Field(ge=0)

    def format_rust(self) -> str:
        return f'BranchReason::Capacity {{ resource: "{self.resource}", limit: {self.limit} }}'


class CrossoverReason(StrictModel):
    kind: Literal["Crossover"] = "Crossover"
    low_label: str
    high_label: str

    def format_rust(self) -> str:
        lo, hi = self.low_label, self.high_label
        return f'BranchReason::Crossover {{ low_label: "{lo}", high_label: "{hi}" }}'


BranchReason = CapacityReason | CrossoverReason

Operand.model_rebuild()
