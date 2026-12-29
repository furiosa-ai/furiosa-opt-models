"""Draft placement, cache budgets and reallocation, without opening an NPU device."""

from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING, NoReturn, cast

import pytest

import furiosa_opt_models as engine
from furiosa_opt_vllm import Refused
from furiosa_opt_vllm.decoder import draft as drafting
from furiosa_opt_vllm.decoder.cache import budget
from furiosa_opt_vllm.decoder.contracts import Placement, Section
from furiosa_opt_vllm.decoder.draft import draft_device
from furiosa_opt_vllm.decoder.drafter import Drafter
from furiosa_opt_vllm.decoder.model import Decoder
from furiosa_opt_vllm.decoder.sampling import RejectionSampler, Speculation
from furiosa_opt_vllm.decoder.speculative import Draft, speculative

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.v1.worker.gpu_input_batch import CachedRequestState


@pytest.mark.parametrize("method", [None, "ngram", "suffix"])
def test_refuses_draft_placement_without_draft_model(method: str | None) -> None:
    """A draft-only placement cannot silently do nothing for another method."""
    settings = None if method is None else SimpleNamespace(method=method)
    config = cast(
        "VllmConfig",
        cast(object, SimpleNamespace(speculative_config=settings, model_config=None)),
    )
    section = Section(draft_placement=Placement(chips=(3,), pes=(0, 8)))

    with pytest.raises(Refused) as error:
        _ = speculative(config, section)

    assert error.value.option == "additional_config.furiosa.draft_placement"
    assert error.value.requirement == "requires speculative_config.method=draft_model"


def target(chips: list[int]) -> engine.Device:
    """A target device placed on `chips`, with every PE."""
    placement = engine.Placement(chips, range(8))
    return cast(engine.Device, cast(object, SimpleNamespace(placement=placement)))


def test_reuses_target_device_for_the_same_placement() -> None:
    """An explicit match reuses the target's open device and shares its memory budget."""
    loaded = target([1, 2])
    assert draft_device(loaded, engine.Placement([1, 2], range(8)), 2) is loaded
    assert draft_device(loaded, None, 2) is loaded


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

    monkeypatch.setattr(engine, "Device", fail)
    with pytest.raises(ValueError, match="overlaps"):
        _ = draft_device(target([1, 2]), requested, 2)


def test_opens_a_device_for_disjoint_chips(monkeypatch: pytest.MonkeyPatch) -> None:
    """A disjoint placement opens its own device, once it has a chip for each draft rank."""
    opened: list[engine.Placement] = []
    device = object()

    def opens(placement: engine.Placement) -> object:
        opened.append(placement)
        return device

    loaded, requested = target([1, 2]), engine.Placement([3], range(8))
    monkeypatch.setattr(engine, "Device", opens)
    with pytest.raises(ValueError, match="must provide 2 chips; got 1"):
        _ = draft_device(loaded, requested, 2)
    assert opened == []
    assert draft_device(loaded, requested, 1) is device
    assert opened == [requested]


def drafter(
    *, shared_device: bool, available: int, capacity: int = 1000, utilization: float = 0.8
) -> Drafter:
    """A drafter whose cache spans 32 bytes a block."""
    cache = [engine.decoder.cache.Spec.Paged([0, 1], 16, 16)]
    target_placement = engine.Placement([0], range(8))
    target_device = SimpleNamespace(
        available=available, capacity=capacity, placement=target_placement
    )
    placement = target_placement if shared_device else engine.Placement([1], range(8))
    device = (
        target_device
        if shared_device
        else SimpleNamespace(available=available, capacity=capacity, placement=placement)
    )
    model = SimpleNamespace(spec=SimpleNamespace(cache=cache))
    decoder = SimpleNamespace(model=model, device=device)
    return Drafter(
        cast(Decoder, cast(object, decoder)),
        cast(engine.Device, cast(object, target_device)),
        cast(Draft, cast(object, SimpleNamespace(memory_utilization=utilization))),
    )


def test_sizes_shared_cache_budgets_together() -> None:
    """Colocated caches split resolved target capacity, including an explicit cache-size limit."""
    assert drafter(shared_device=True, available=100).capacity(100, 16) == 33


def test_caps_separate_cache_by_its_free_memory() -> None:
    """A separate placement leaves the configured 20% outside its cache budget."""
    assert drafter(shared_device=False, available=900).capacity(100, 16) == 21


def test_separate_cache_respects_headroom_larger_than_available_memory() -> None:
    """The draft cache gets no blocks when utilization reserve exceeds free memory."""
    assert drafter(shared_device=False, available=100).capacity(100, 16) == 0


def test_budget_keeps_the_headroom_free() -> None:
    """Memory past the utilization stays free, whatever else already holds device memory."""

    def device(available: int) -> engine.Device:
        return cast(
            engine.Device, cast(object, SimpleNamespace(available=available, capacity=1000))
        )

    assert budget(device(900), 0.8) == 700
    assert budget(device(100), 0.8) == 0
    with pytest.raises(ValueError, match="memory utilization must be in 0..1"):
        _ = budget(device(900), 1.5)


def test_reallocates_draft_cache_for_live_request_mapping(monkeypatch: pytest.MonkeyPatch) -> None:
    """A resized target pool gets a fresh draft cache that reads the new request table."""
    fake = SimpleNamespace(
        decoder=SimpleNamespace(
            Cache=lambda _spec, _device, blocks: SimpleNamespace(count=blocks),
            cache=engine.decoder.cache,
        )
    )
    monkeypatch.setattr(drafting, "engine", fake)
    cache = [engine.decoder.cache.Spec.Paged([0], 16, 16)]
    model = SimpleNamespace(spec=SimpleNamespace(cache=cache))
    decoder = SimpleNamespace(model=model, device=None, vocabulary=32)
    drafter = Drafter(
        cast(Decoder, cast(object, decoder)),
        cast(engine.Device, cast(object, None)),
        cast(Draft, cast(object, SimpleNamespace(mask=None))),
    )
    drafter.allocate(64, {})
    prior = drafter.session
    requests: dict[str, CachedRequestState] = {}
    speculation = Speculation(cast(RejectionSampler, cast(object, None)), drafter)

    speculation.allocate(128, requests)

    assert drafter.session is not None
    assert drafter.session is not prior
    assert [cache.count for cache in drafter.session._caches] == [128]
    assert drafter.requests is requests
