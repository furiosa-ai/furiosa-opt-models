"""Where a draft model runs beside its target, decided without opening a device."""

from __future__ import annotations

from types import SimpleNamespace
from typing import NoReturn, cast

import pytest

import furiosa_opt_engine as engine
from furiosa_opt_engine import placement
from furiosa_opt_engine.placement import draft_device


def target(chips: list[int]) -> engine.Device:
    """A target device placed on `chips`, with every PE."""
    return cast(engine.Device, SimpleNamespace(placement=engine.Placement(chips, range(8))))


def test_reuses_target_device_for_the_same_placement() -> None:
    """An explicit match reuses the target's open device and shares its HBM budget."""
    loaded = target([1, 2])
    assert draft_device(loaded, engine.Placement([1, 2], range(8)), 2) is loaded


@pytest.mark.parametrize(
    "requested",
    [engine.Placement([2, 3], range(8)), engine.Placement([1, 2], range(4))],
    ids=["partial-chips", "different-pes"],
)
def test_refuses_partial_chip_overlap(
    monkeypatch: pytest.MonkeyPatch, requested: engine.Placement
) -> None:
    """An overlapping placement that differs by chip or PE cannot open a second device."""

    def fail(_placement: engine.Placement) -> NoReturn:
        pytest.fail("opened a device")

    monkeypatch.setattr(placement.engine, "Device", fail)
    loaded = target([1, 2])
    with pytest.raises(ValueError, match="overlaps") as error:
        _ = draft_device(loaded, requested, 2)
    assert repr(loaded.placement) in str(error.value)
    assert repr(requested) in str(error.value)


def test_opens_a_device_for_disjoint_chips(monkeypatch: pytest.MonkeyPatch) -> None:
    """A disjoint placement opens its own device rather than reusing the target's."""
    opened: list[engine.Placement] = []

    def device(requested: engine.Placement) -> engine.Device:
        opened.append(requested)
        return cast(engine.Device, SimpleNamespace(placement=requested))

    monkeypatch.setattr(placement.engine, "Device", device)
    requested = engine.Placement([3], range(8))
    assert draft_device(target([1, 2]), requested, 1).placement == requested
    assert opened == [requested]


def test_refuses_draft_placement_with_wrong_chip_count() -> None:
    """A disjoint placement needs one chip per draft tensor-parallel rank."""
    with pytest.raises(ValueError, match="must provide 2 chips; got 1"):
        _ = draft_device(target([1, 2]), engine.Placement([3], range(8)), 2)
