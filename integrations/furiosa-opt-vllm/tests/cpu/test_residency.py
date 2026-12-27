"""`reload` of a target and its draft model: a failed draft load leaves no new weights on the device
and every decoder its previous copy, and a reload forgets the prefixes the draft cache held."""

from __future__ import annotations

import gc
import weakref
from types import SimpleNamespace
from typing import cast

import pytest

import furiosa_opt_models as engine
from furiosa_opt_vllm.admission import Draft
from furiosa_opt_vllm.checkpoint import Location
from furiosa_opt_vllm.decoder import Decoder
from furiosa_opt_vllm.draft_session import DraftSession
from furiosa_opt_vllm.drafting import Drafter, Drafting
from furiosa_opt_vllm.residency import reload
from furiosa_opt_vllm.runner import Runner
from furiosa_opt_vllm.selection import RejectionSampler, Speculation


class Loaded:
    """A root on the device that a fake stored one loaded; weakly referenced to see it free."""


class Model:
    """A fake stored root; opening one on a source gives the model its files carry."""

    def __new__(cls, source: SimpleNamespace | None = None, **_options: object) -> Model:
        return super().__new__(cls) if source is None else source.model

    def __init__(
        self, source: SimpleNamespace | None = None, *, fails: bool = False, **_options: object
    ) -> None:
        if source is None:
            self.fails = fails
            self.loads: list[Loaded] = []

    def to_device(self, _device: object) -> Loaded:
        if self.fails:
            raise ValueError("draft weights cannot load")
        loaded = Loaded()
        self.loads.append(loaded)
        return loaded


class Files:
    """Checkpoint files whose every read is a new copy carrying its fake model."""

    def __init__(self, model: Model) -> None:
        self.model = model

    def mapped(self) -> SimpleNamespace:
        return SimpleNamespace(read=lambda: SimpleNamespace(model=self.model))


class Session:
    def __init__(self) -> None:
        self.resets = 0

    def reset(self) -> None:
        self.resets += 1


def decoder(model: Model, loaded: object, copy: object) -> Decoder:
    device = SimpleNamespace(synchronize=lambda: None)
    return Decoder(
        cast("engine.CausalLM[engine.host.Storage]", cast(object, model)),
        cast("engine.CausalLM[engine.device.Dram]", loaded),
        {},
        cast(engine.Checkpoint, copy),
        cast(Location, cast(object, Files(model))),
        cast(engine.Device, cast(object, device)),
        32,
    )


def runner(*, draft_fails: bool) -> tuple[Runner, Drafter, Session, object, object]:
    target_copy, draft_copy = object(), object()
    target = decoder(Model(), object(), target_copy)
    drafter = Drafter(
        decoder(Model(fails=draft_fails), object(), draft_copy),
        target.device,
        cast(Draft, cast(object, None)),
    )
    session = Session()
    drafting = cast(Drafting, Drafting.__new__(Drafting))
    drafting.drafter = drafter
    drafting.session = cast(DraftSession, cast(object, session))
    run = SimpleNamespace(
        model=target,
        selection=Speculation(cast(RejectionSampler, cast(object, None)), drafting),
        asleep={},
        vllm_config=SimpleNamespace(model_config=SimpleNamespace(enable_sleep_mode=True)),
    )
    return cast(Runner, cast(object, run)), drafter, session, target_copy, draft_copy


def test_releases_the_target_when_the_draft_fails_to_load() -> None:
    """A failed draft load drops the target's new weights too, and both keep their copies."""
    run, drafter, session, target_copy, draft_copy = runner(draft_fails=True)
    target_model = cast(Model, cast(object, run.model.model))

    with pytest.raises(ValueError, match="draft weights cannot load"):
        reload(run)

    assert run.model.loaded is None
    assert run.model.copy is target_copy
    assert drafter.decoder.loaded is None
    assert drafter.decoder.copy is draft_copy
    assert session.resets == 1
    [loaded] = target_model.loads
    freed = weakref.ref(loaded)
    del loaded
    target_model.loads.clear()
    _ = gc.collect()
    assert freed() is None, "the target's new weights stay referenced after the failure"


def test_forgets_held_prefixes_on_reload() -> None:
    """The draft cache's prefixes were computed by the replaced weights, so a reload clears them."""
    run, drafter, session, target_copy, draft_copy = runner(draft_fails=False)

    reload(run)

    assert run.model.loaded is not None
    assert run.model.copy is not target_copy
    assert drafter.decoder.loaded is not None
    assert drafter.decoder.copy is not draft_copy
    assert session.resets == 1
