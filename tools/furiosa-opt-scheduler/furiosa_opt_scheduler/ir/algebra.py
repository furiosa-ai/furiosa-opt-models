from __future__ import annotations

from enum import STRICT, IntFlag
from typing import Annotated, Literal, Self

from pydantic import Field, PositiveInt, model_validator

from .schema import StrictModel

__all__ = ["Monoid", "Stage", "Mask", "Pricing"]


class Stage(IntFlag, boundary=STRICT):
    ALU = 1
    SFU = 2
    REDUCE = 4
    CLIP = 8

    def then(self, other: int) -> Stage | None:
        if 0 < self.value < (other & -other):
            return self | Stage(other)
        return None


Mask = Annotated[int, Field(gt=0, le=sum(Stage))]


class Pricing(StrictModel):
    linear: PositiveInt = 1
    sfu: int = Field(default=0, ge=0)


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
