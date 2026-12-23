"""The device a draft model runs on beside its target."""

from __future__ import annotations

from typing import Final

import furiosa_opt_engine as engine

PE_COUNT: Final = 8

__all__ = ["PE_COUNT", "draft_device"]


def draft_device(
    target: engine.Device, requested: engine.Placement | None, parallelism: int
) -> engine.Device:
    """Reuse the target by default; explicit matches reuse it and disjoint chips open another.

    Explicit placements must match `parallelism`; partial chip overlap is refused.
    """
    if requested is None:
        return target
    if len(requested.chips) != parallelism:
        raise ValueError(
            f"draft placement must provide {parallelism} chips; got {len(requested.chips)}"
        )
    if requested == target.placement:
        return target
    if set(requested.chips) & set(target.placement.chips):
        raise ValueError(
            f"draft placement {requested!r} overlaps target placement {target.placement!r}"
        )
    return engine.Device(requested)
