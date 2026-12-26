from __future__ import annotations

from typing import Literal, Self

from pydantic import model_validator

from .schema import StrictModel

__all__ = ["Monoid"]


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
