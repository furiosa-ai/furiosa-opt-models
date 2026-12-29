"""SGLang draft placement selection and cache sizing, without opening an NPU device."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import pytest

import furiosa_opt_models as engine
from furiosa_opt_sglang import Refused, checkpoint
from furiosa_opt_sglang.checkpoint import Location
from furiosa_opt_sglang.decoder import speculative
from furiosa_opt_sglang.decoder.admit import (
    DRAFT_PLACEMENT_ENV,
    DraftPlacement,
    Options,
    Standalone,
)
from furiosa_opt_sglang.decoder.cache import budget
from furiosa_opt_sglang.decoder.model import Decoder
from furiosa_opt_sglang.decoder.speculative import Draft


def decoder(
    device: object,
    blocks: int,
    calls: list[tuple[int, tuple[Decoder, ...]]],
) -> Decoder:
    """A decoder budget with a recorded block-count request."""

    def count(memory: int, *others: Decoder) -> int:
        calls.append((memory, others))
        return blocks

    return cast(
        Decoder,
        cast(object, SimpleNamespace(device=device, blocks=count)),
    )


def draft_for(decoder: Decoder) -> Draft:
    """A draft wrapper around a decoder without loading an NPU model."""
    draft = object.__new__(Draft)
    draft._decoder = decoder
    return draft


def causal_model() -> SimpleNamespace:
    """Model metadata the compatibility check reads before the draft loads."""
    cache = [engine.decoder.cache.Spec.paged([0], 16, 64)]
    return SimpleNamespace(spec=SimpleNamespace(chips=2, window=2048, cache=cache))


def test_backup_stages_the_model_and_keeps_its_options() -> None:
    """A load with a backup reaches the device by way of host memory, which a resume loads from
    again; without one, a resume opens the model's class on its files with the same options."""
    opened: list[tuple[object, dict[str, object]]] = []

    class Root:
        spec = causal_model().spec

        def __init__(self, checkpoint: object, **options: object) -> None:
            opened.append((checkpoint, options))

            self.source = checkpoint

        def to_host(self) -> Root:
            return self.staged_in("host")

        def to_device(self, _: object) -> Root:
            return self.staged_in("device")

        def staged_in(self, memory: str) -> Root:
            staged = object.__new__(Root)
            staged.source = f"{self.source} {memory}"
            return staged

    options: Options = {"architecture": "Qwen3Model", "batch_invariant": True}
    location = SimpleNamespace(mapped=lambda: "files again")

    def load(*, backup: bool) -> Decoder:
        return Decoder.load(
            cast("engine.CausalLM[engine.host.Storage]", cast(object, Root("files", **options))),
            cast(Location, cast(object, location)),
            cast(engine.Device, object()),
            16,
            options=options,
            backup=backup,
        )

    def source(root: object) -> str:
        return cast(Root, root).source

    kept = load(backup=True)
    assert source(kept.loaded) == "files host device"
    assert source(kept.staged) == "files host"
    resumed = replace(kept, loaded=None).resumed()
    assert source(resumed.loaded) == "files host device"
    assert resumed.staged is kept.staged
    assert opened == [("files", options)]

    opened.clear()
    dropped = load(backup=False)
    assert (source(dropped.loaded), dropped.staged) == ("files device", None)
    resumed = replace(dropped, loaded=None).resumed()
    assert source(resumed.loaded) == "files again device"
    assert opened == [("files", options), ("files again", options)]
    assert resumed.options == options


def test_sizes_shared_draft_against_target_device() -> None:
    """A colocated draft retains the existing combined target-and-draft budget."""
    placement = engine.Placement([0], range(8))
    device = SimpleNamespace(placement=placement)
    calls: list[tuple[int, tuple[Decoder, ...]]] = []
    target = decoder(device, 7, calls)
    draft_decoder = decoder(device, 5, [])
    draft = draft_for(draft_decoder)

    count = draft.capacity(target, 600, 0.8)

    assert count == 7
    assert calls == [(600, (draft_decoder,))]


@pytest.mark.parametrize(
    ("target_blocks", "expected"), [(12, 7), (4, 4)], ids=["draft-limit", "target-limit"]
)
def test_caps_disjoint_draft_by_each_device(target_blocks: int, expected: int) -> None:
    """A disjoint draft uses its own reserved-memory budget, then the tighter device limit."""
    calls: list[tuple[int, tuple[Decoder, ...]]] = []
    target = decoder(
        SimpleNamespace(placement=engine.Placement([0], range(8))), target_blocks, calls
    )
    draft_device = SimpleNamespace(
        capacity=1000,
        available=900,
        placement=engine.Placement([1], range(8)),
    )
    draft_calls: list[tuple[int, tuple[Decoder, ...]]] = []
    draft_decoder = decoder(draft_device, 7, draft_calls)
    draft = draft_for(draft_decoder)

    count = draft.capacity(target, 800, 0.8)

    assert count == expected
    assert calls == [(800, ())]
    assert draft_calls == [(700, ())]


def released(block_bytes: int) -> Decoder:
    """A decoder whose weights the memory saver released, with the spec of its two-layer cache."""
    cache = engine.decoder.cache.Spec.paged([0, 1], 16, block_bytes)
    return cast(Decoder, cast(object, SimpleNamespace(cache=cache, loaded=None)))


def test_sizes_caches_that_share_block_ids() -> None:
    """Caches numbering their blocks alike split the memory, and the least capacity bounds them."""
    assert Decoder.blocks(released(8), 64) == 4
    assert Decoder.blocks(released(8), 64, released(4)) == 2
    assert Decoder.blocks(released(8), 2**40) == 2**28
    assert Decoder.blocks(released(8), 2**40, released(2**20)) == 2**11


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


@pytest.mark.parametrize(
    ("chips", "opened", "overlap", "tokenizer_mismatch", "draft_vocabulary"),
    [
        ((0, 1), False, False, False, 3),
        ((2, 3), True, False, False, 3),
        ((1, 2), False, True, False, 3),
        ((0, 1), False, False, True, 3),
        ((2, 3), False, False, False, 4),
    ],
    ids=[
        "explicit-target-placement",
        "disjoint-placement",
        "partial-overlap",
        "mismatched-tokenizer",
        "mismatched-config-vocabulary",
    ],
)
def test_validates_tokenizer_and_selected_placement_before_draft_load(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    chips: tuple[int, int],
    opened: bool,
    overlap: bool,
    tokenizer_mismatch: bool,
    draft_vocabulary: int,
) -> None:
    """Reject incompatible tokenizer or vocabulary before opening/loading the draft."""
    target_placement = engine.Placement([0, 1], range(8))
    target_device = SimpleNamespace(placement=target_placement)
    target = cast(
        Decoder,
        cast(
            object,
            SimpleNamespace(
                model=causal_model(),
                device=target_device,
                vocabulary=3,
                pool=SimpleNamespace(block=16),
            ),
        ),
    )
    _ = (tmp_path / "config.json").write_text(f'{{"vocab_size":{draft_vocabulary}}}')

    def checkout(_directory: str, _revision: str | None) -> str:
        return str(tmp_path)

    vocabularies = {
        "draft": {"a": 0, "b": 1, "c": 2},
        "target": {"a": 0, "b": 1, "c": 2},
    }

    def get_tokenizer(path: str, **_kwargs: object) -> SimpleNamespace:
        return SimpleNamespace(get_vocab=lambda: vocabularies[path])

    mapped_calls: list[Location] = []

    def mapped(location: Location) -> object:
        mapped_calls.append(location)
        return object()

    monkeypatch.setattr(checkpoint, "checkout", checkout)
    monkeypatch.setattr(
        speculative,
        "get_serving",
        lambda: SimpleNamespace(
            tokenizer_mode="auto", tokenizer_backend="auto", tokenizer_path="target"
        ),
    )
    monkeypatch.setattr(
        speculative,
        "get_model",
        lambda: SimpleNamespace(trust_remote_code=False, revision=None, kv_cache_dtype="auto"),
    )
    monkeypatch.setattr(
        speculative,
        "get_tokenizer",
        get_tokenizer,
    )
    monkeypatch.setattr(
        speculative,
        "get_exec",
        lambda: SimpleNamespace(
            deterministic=SimpleNamespace(enable_deterministic_inference=False)
        ),
    )
    monkeypatch.setattr(Location, "mapped", mapped)

    selected: list[dict[str, object]] = []

    def select(_checkpoint: object, **loads: object) -> SimpleNamespace:
        assert loads["chips"] == 2
        selected.append(loads)
        return causal_model()

    monkeypatch.setattr(engine, "CausalLM", select)
    opened_devices: list[engine.Device] = []
    opened_placements: list[engine.Placement] = []

    def open_device(placement: engine.Placement) -> engine.Device:
        opened_placements.append(placement)
        device = cast(engine.Device, cast(object, SimpleNamespace(placement=placement)))
        opened_devices.append(device)
        return device

    monkeypatch.setattr(engine, "Device", open_device)
    requested_placement = engine.Placement(list(chips), range(8))
    options = cast(
        Standalone,
        cast(
            object,
            SimpleNamespace(
                speculative_draft_model_path="draft",
                speculative_draft_model_revision=None,
                speculative_draft_kv_cache_dtype=None,
                draft_placement=DraftPlacement(chips=chips, pes=(0, 8)),
            ),
        ),
    )
    if tokenizer_mismatch:
        vocabularies["draft"] = {"a": 0, "c": 1, "b": 2}
        with pytest.raises(Refused, match="target's token-to-id mapping"):
            _ = Draft(options, target, context=1024)
        assert not opened_placements
        assert not mapped_calls
        return
    if draft_vocabulary != target.vocabulary:
        with pytest.raises(Refused, match="does not match target vocabulary size"):
            _ = Draft(options, target, context=1024)
        assert not opened_placements
        assert not mapped_calls
        return
    loaded = cast(
        Decoder,
        cast(
            object,
            SimpleNamespace(
                model=causal_model(),
                vocabulary=3,
                pool=SimpleNamespace(block=16),
            ),
        ),
    )
    loads: list[engine.Device] = []

    def load(
        _cls: type[Decoder],
        _model: object,
        _checkpoint: object,
        device: engine.Device,
        _vocabulary: int,
        *,
        options: object = None,
    ) -> Decoder:
        _ = options
        loads.append(device)
        return loaded

    monkeypatch.setattr(Decoder, "load", classmethod(load))

    if overlap:
        with pytest.raises(Refused) as error:
            _ = Draft(options, target, context=1024)
        assert error.value.option == DRAFT_PLACEMENT_ENV
        assert not opened_placements
        assert not loads
        return

    _ = Draft(options, target, context=1024)

    assert len(selected) == 1
    assert len(loads) == 1
    assert loads[0].placement == requested_placement
    if opened:
        assert loads[0] is opened_devices[0]
        assert opened_placements == [requested_placement]
    else:
        assert loads[0] is target_device
        assert not opened_placements
