"""Draft placement admission, cache budgets and reallocation, without opening an NPU device.

The engine's tests cover where a draft model runs."""

from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING, cast

import pytest

import furiosa_opt_models as engine
import furiosa_opt_models.speculative as engine_speculative
from furiosa_opt_vllm.additional import Placement, Section
from furiosa_opt_vllm.admission import Draft, Refused, speculative
from furiosa_opt_vllm.decoder import Decoder
from furiosa_opt_vllm.drafting import Drafter, Drafting
from furiosa_opt_vllm.selection import RejectionSampler, Speculation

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


def drafter(
    *, shared_device: bool, available: int, capacity: int = 1000, utilization: float = 0.8
) -> Drafter:
    """A drafter with two cache groups whose total per-block size is 32 bytes."""
    cache = cache_spec()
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
    model = SimpleNamespace(cache=cache)
    decoder = SimpleNamespace(model=model, device=device)
    return Drafter(
        cast(Decoder, cast(object, decoder)),
        cast(engine.Device, cast(object, target_device)),
        cast(Draft, cast(object, SimpleNamespace(memory_utilization=utilization))),
    )


def cache_spec() -> SimpleNamespace:
    """Two pools whose five layer pages span 32 bytes per block."""
    return SimpleNamespace(
        pools=[SimpleNamespace(bytes=8), SimpleNamespace(bytes=4)],
        groups=[
            SimpleNamespace(pool=0, layers=range(3)),
            SimpleNamespace(pool=1, layers=range(2)),
        ],
        capacity=2**31 // 8,
        blocks=lambda memory: memory // 32,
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


def test_reallocates_draft_cache_for_live_request_mapping(monkeypatch: pytest.MonkeyPatch) -> None:
    """A resized target pool gets a fresh draft cache that reads the new request table."""
    fake = SimpleNamespace(
        decoder=SimpleNamespace(
            Cache=lambda _spec, _device, blocks: SimpleNamespace(blocks=blocks),
            Kind=engine.decoder.Kind,
        )
    )
    monkeypatch.setattr(engine_speculative, "engine", fake)
    cache = SimpleNamespace(
        pools=[SimpleNamespace(block=16, bytes=8)],
        groups=[
            SimpleNamespace(pool=0, kind=engine.decoder.Kind.Paged(), layers=range(1), window=None)
        ],
    )
    decoder = SimpleNamespace(model=SimpleNamespace(cache=cache), device=None, vocabulary=32)
    prior = Drafting(
        Drafter(
            cast(Decoder, cast(object, decoder)),
            cast(engine.Device, cast(object, None)),
            cast(Draft, cast(object, SimpleNamespace(mask=None))),
        ),
        64,
        {},
    )
    requests: dict[str, CachedRequestState] = {}
    speculation = Speculation(cast(RejectionSampler, cast(object, None)), prior)

    speculation.allocate(128, requests)

    assert isinstance(speculation.proposer, Drafting)
    assert speculation.proposer.session is not prior.session
    assert speculation.proposer.session is not None
    assert speculation.proposer.session._cache.blocks == 128
    assert speculation.proposer._requests is requests
