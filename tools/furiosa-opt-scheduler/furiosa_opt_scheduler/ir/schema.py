"""Shared Pydantic base models and parse errors for IR boundaries."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar

from pydantic import BaseModel, ConfigDict

__all__ = ["STRICT", "InputModel", "ParseError", "StrictModel", "WireModel"]

STRICT: ConfigDict = ConfigDict(frozen=True, extra="forbid", strict=True)


class StrictModel(BaseModel):
    """Frozen, strict schema refusing unknown fields."""

    model_config: ClassVar[ConfigDict] = STRICT


class WireModel(BaseModel):
    """Frozen wire schema refusing unknown fields while allowing JSON string enums."""

    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="forbid")


class InputModel(BaseModel):
    """Frozen compiler-dump schema ignoring unconsumed extra fields."""

    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="allow")


@dataclass(frozen=True, slots=True)
class ParseError:
    """Boundary parse failure naming the input path and reason."""

    path: Path
    reason: str
