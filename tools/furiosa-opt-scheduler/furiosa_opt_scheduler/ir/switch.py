from __future__ import annotations

from typing import Literal

from pydantic import Field

from .schema import StrictModel

__all__ = [
    "Forwarding",
    "Broadcast01",
    "Broadcast1",
    "Transpose",
    "InterTranspose",
    "CustomBroadcast",
    "TransposedBroadcast1",
    "SwitchConfig",
]


class Forwarding(StrictModel):
    kind: Literal["Forwarding"] = "Forwarding"


class SliceSwitch(StrictModel):
    slice1: int = Field(ge=1)
    slice0: int = Field(ge=1)


class Broadcast01(SliceSwitch):
    kind: Literal["Broadcast01"] = "Broadcast01"
    time0: int = Field(ge=1)


class Broadcast1(SliceSwitch):
    kind: Literal["Broadcast1"] = "Broadcast1"


class Transpose(SliceSwitch):
    kind: Literal["Transpose"] = "Transpose"


class InterTranspose(SliceSwitch):
    kind: Literal["InterTranspose"] = "InterTranspose"
    time0: int = Field(ge=1)


class CustomBroadcast(StrictModel):
    kind: Literal["CustomBroadcast"] = "CustomBroadcast"
    ring_size: int = Field(ge=2)


class TransposedBroadcast1(SliceSwitch):
    kind: Literal["TransposedBroadcast1"] = "TransposedBroadcast1"


SwitchConfig = (
    Forwarding | Broadcast01 | Broadcast1 | Transpose
    | InterTranspose | CustomBroadcast | TransposedBroadcast1
)  # fmt: skip
