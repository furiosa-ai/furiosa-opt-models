"""Direct `StepId`-keyed leaf hardware work profile projected from scoped `--dump-visa` JSON."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

from ...result import Err, Ok, Result
from .. import work
from ..schedule.ssa import StepId
from ..schema import ParseError
from .liveness import DmLive

if TYPE_CHECKING:
    from . import VisaIr

__all__ = ["LeafWork", "Profile"]


@dataclass(frozen=True, slots=True)
class LeafWork:
    """Lowered hardware work items, internal scratch budgets, and dumped axis sizes for one op."""

    items: tuple[work.Item, ...] = ()
    scratch_dm: int = 0
    scratch_vrf: int = 0
    scratch_trf: int = 0
    scratch_slice_dm: int = 0
    axis_sizes: dict[str, int] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if (
            self.scratch_dm < 0
            or self.scratch_vrf < 0
            or self.scratch_trf < 0
            or self.scratch_slice_dm < 0
        ):
            raise ValueError("LeafWork scratch sizes must be non-negative")


@dataclass(frozen=True, slots=True)
class Profile:
    """Scoped `--dump-visa` hardware profile keyed directly by monotonic `StepId`."""

    function: str
    chips: int
    steps: Mapping[StepId, LeafWork]
    pinned_outer_ppns: int = 0

    def __post_init__(self) -> None:
        if self.chips < 1:
            raise ValueError("Profile chips must be >= 1")
        if self.pinned_outer_ppns < 0:
            raise ValueError("Profile pinned_outer_ppns must be non-negative")

    @classmethod
    def from_visa(cls, visa: VisaIr) -> Profile:
        """Projects `"op:{id}"` origins from `visa` directly into `StepId -> LeafWork`."""
        items_by_orig: dict[str, list[work.Item]] = {}
        for item in visa.graph.items:
            if item.origin.startswith("op:") and item.origin[3:].isdigit():
                items_by_orig.setdefault(item.origin, []).append(item)

        sl_peak, sl_out = DmLive.origin_dm(
            tuple(lv.as_slice() for lv in visa.dm_lives), visa.function
        )
        all_origs = {
            orig
            for orig in (
                *items_by_orig,
                *visa.origin_peak_dm,
                *visa.origin_output_dm,
                *visa.origin_peak_trf,
                *visa.origin_peak_vrf,
                *visa.origin_axes,
                *sl_peak,
                *sl_out,
            )
            if orig.startswith("op:") and orig[3:].isdigit()
        }

        steps: dict[StepId, LeafWork] = {}
        for orig in sorted(all_origs, key=lambda s: int(s[3:])):
            sid = StepId(int(orig[3:]))
            peak_dm = visa.origin_peak_dm.get(orig, 0)
            out_dm = visa.origin_output_dm.get(orig, 0)
            slice_peak = sl_peak.get(orig, 0)
            slice_out = sl_out.get(orig, 0)
            steps[sid] = LeafWork(
                items=tuple(items_by_orig.get(orig, ())),
                scratch_dm=max(0, peak_dm - out_dm),
                scratch_vrf=visa.origin_peak_vrf.get(orig, 0),
                scratch_trf=visa.origin_peak_trf.get(orig, 0),
                scratch_slice_dm=max(0, slice_peak - slice_out),
                axis_sizes=dict(visa.origin_axes.get(orig, {})),
            )
        return cls(
            function=visa.function,
            chips=visa.chips,
            steps=steps,
            pinned_outer_ppns=visa.pinned_outer_ppns,
        )

    @classmethod
    def load(cls, path: Path) -> Result[Profile, ParseError]:
        """Loads scoped `--dump-visa` JSON directly into `Profile` without `.rs` scraping."""
        from . import load as load_visa

        match load_visa(path):
            case Ok(vir):
                return Ok(cls.from_visa(vir))
            case Err() as err:
                return err
