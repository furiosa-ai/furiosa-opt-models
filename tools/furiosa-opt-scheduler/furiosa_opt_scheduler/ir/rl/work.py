"""Typed `RawWork` Pydantic discriminated union for structured RLIR command work."""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import Field

from ...result import Err, Ok, Result
from .. import work
from ..mapping import Scalar
from ..schema import InputModel
from ..work import ComputeUnit, Engine, HbmDirection, Item, LinkKind
from .loops import NonNegInt, StrictBoolField

__all__ = [
    "RawDpeWork", "RawHbmWork", "RawLinkWork", "RawSramTuWork", "RawSramWork",
    "RawSwitchWork", "RawTeWork", "RawVeWork", "RawWork",
]  # fmt: skip

LINK_KIND_ALIASES: dict[str, LinkKind] = {
    "pcie": LinkKind.PCIE,
    "switch": LinkKind.SWITCH,
    "chipsync": LinkKind.CHIP_SYNC,
    "chip_sync": LinkKind.CHIP_SYNC,
}


class RawWorkBase(InputModel):
    """Shared fail-closed enum parsers for structured RLIR work descriptors."""

    @staticmethod
    def parse_unit(raw: str) -> Result[ComputeUnit, str]:
        match raw.strip().lower():
            case "main":
                return Ok(ComputeUnit.MAIN)
            case "sub":
                return Ok(ComputeUnit.SUB)
            case _:
                return Err(f"unknown compute unit {raw!r}")

    @staticmethod
    def parse_scalar(raw: str) -> Result[Scalar, str]:
        try:
            return Ok(Scalar.parse(raw))
        except ValueError as exc:
            return Err(str(exc))


class RawHbmWork(RawWorkBase):
    kind: Literal["hbm"] = "hbm"
    bytes: NonNegInt
    burst: NonNegInt
    direction: str
    channel: str

    def project(self, origin: str, chips: int) -> Result[Item, str]:
        del chips
        if self.burst < 1:
            return Err(f"non-positive HBM burst {self.burst}")
        try:
            direction = HbmDirection.parse(self.direction)
        except ValueError as exc:
            return Err(str(exc))
        match self.channel.strip().lower():
            case "tdma":
                channel = Engine.TDMA
            case "pdma":
                channel = Engine.PDMA
            case _:
                return Err(f"unknown DMA channel {self.channel!r}")
        return Ok(work.Hbm(origin, self.bytes, self.burst, direction, channel))


class RawSramWork(RawWorkBase):
    kind: Literal["sram"] = "sram"
    bytes: NonNegInt
    active_pes: NonNegInt
    cross_cluster: StrictBoolField
    burst: NonNegInt = 256

    def project(self, origin: str, chips: int) -> Result[Item, str]:
        del chips
        if self.active_pes < 1:
            return Err(f"non-positive SRAM active_pes {self.active_pes}")
        if self.burst < 1:
            return Err(f"non-positive SRAM burst {self.burst}")
        return Ok(
            work.Sram(origin, self.bytes, self.active_pes, self.cross_cluster, burst=self.burst)
        )


class RawDpeWork(RawWorkBase):
    kind: Literal["dpe"] = "dpe"
    macs: NonNegInt
    dtype: str
    unit: str

    def project(self, origin: str, chips: int) -> Result[Item, str]:
        del chips
        if isinstance(scalar := self.parse_scalar(self.dtype), Err):
            return scalar
        if isinstance(unit := self.parse_unit(self.unit), Err):
            return unit
        return Ok(work.Dpe(origin, self.macs, scalar.value, unit.value))


class RawVeWork(RawWorkBase):
    kind: Literal["ve"] = "ve"
    ops: NonNegInt
    vrf_slots: NonNegInt
    unit: str

    def project(self, origin: str, chips: int) -> Result[Item, str]:
        del chips
        if isinstance(unit := self.parse_unit(self.unit), Err):
            return unit
        return Ok(work.Ve(origin, self.ops, self.vrf_slots, unit.value))


class RawTeWork(RawWorkBase):
    kind: Literal["te"] = "te"
    bytes: NonNegInt
    in_rows: NonNegInt
    dtype: str

    def project(self, origin: str, chips: int) -> Result[Item, str]:
        del chips
        if isinstance(scalar := self.parse_scalar(self.dtype), Err):
            return scalar
        return Ok(work.Te(origin, self.bytes, max(1, self.in_rows), scalar.value))


class RawSramTuWork(RawWorkBase):
    kind: Literal["sram_tu"] = "sram_tu"
    bytes: NonNegInt
    unit: str

    def project(self, origin: str, chips: int) -> Result[Item, str]:
        del chips
        if isinstance(unit := self.parse_unit(self.unit), Err):
            return unit
        return Ok(work.Sram(origin, self.bytes, 8, False))


class RawSwitchWork(RawWorkBase):
    kind: Literal["switch"] = "switch"
    bytes: NonNegInt
    ring_size: NonNegInt
    config: str

    def project(self, origin: str, chips: int) -> Result[Item, str]:
        del chips
        return Ok(work.Switch(origin, self.bytes, self.ring_size, self.config))


class RawLinkWork(RawWorkBase):
    kind: Literal["link"] = "link"
    bytes: NonNegInt
    kind_name: str

    def project(self, origin: str, chips: int) -> Result[Item, str]:
        if (link_kind := LINK_KIND_ALIASES.get(self.kind_name.strip().lower())) is None:
            return Err(f"unknown link kind {self.kind_name!r}")
        return Ok(work.Link(origin, self.bytes, chips, link_kind))


RawWork = Annotated[
    RawHbmWork
    | RawSramWork
    | RawDpeWork
    | RawVeWork
    | RawTeWork
    | RawSramTuWork
    | RawSwitchWork
    | RawLinkWork,
    Field(discriminator="kind"),
]
