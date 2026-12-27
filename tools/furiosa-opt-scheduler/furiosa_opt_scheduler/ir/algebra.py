from __future__ import annotations

from enum import STRICT, IntFlag
from typing import Literal, Self

from pydantic import model_validator

from .schema import StrictModel

__all__ = ["Monoid", "Stage"]


class Stage(IntFlag, boundary=STRICT):
    ALU = 1
    SFU = 2
    REDUCE = 4
    CLIP = 8

    def precedes(self, other: int) -> bool:
        return 0 < self.value < (other & -other)


class MonoidError(ValueError):
    pass


class Monoid(StrictModel):
    op: Literal["+", "max", "OnlineSoftmax"]
    identity: Literal[0, "-inf"] | tuple[Literal["-inf"], Literal[0], Literal[0]]

    @model_validator(mode="after")
    def neutral(self) -> Self:
        match self.op, self.identity:
            case ("+", 0) | ("max", "-inf") | ("OnlineSoftmax", ("-inf", 0, 0)):
                return self
            case _:
                raise MonoidError(f"{self.identity} is not neutral for {self.op}")
