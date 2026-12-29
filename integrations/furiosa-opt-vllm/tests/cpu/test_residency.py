"""The memory of a target and its draft model: both sleep and wake by tag, a failed draft reload
leaves no new weights on the device and every decoder the ones it staged, and a reload forgets the
prefixes the draft cache held."""

from __future__ import annotations

import gc
import weakref
from types import SimpleNamespace
from typing import TYPE_CHECKING, cast

import pytest

import furiosa_opt_models as engine
from furiosa_opt_vllm.checkpoint import Location
from furiosa_opt_vllm.decoder.draft import DraftSession
from furiosa_opt_vllm.decoder.drafter import Drafter
from furiosa_opt_vllm.decoder.model import Decoder
from furiosa_opt_vllm.decoder.runner import Causal
from furiosa_opt_vllm.decoder.sampling import RejectionSampler, Speculation
from furiosa_opt_vllm.decoder.speculative import Draft

if TYPE_CHECKING:
    from vllm.config import VllmConfig


class Loaded:
    """A root on the device that a fake one loaded; weakly referenced to see it free."""


class Staged:
    """A root in host memory of the fake `model`, whose every staging is new."""

    def __init__(self, model: Model) -> None:
        self.model = model

    def to_device(self, _device: object) -> Loaded:
        if self.model.fails:
            raise ValueError("draft weights cannot load")
        loaded = Loaded()
        self.model.loads.append(loaded)
        return loaded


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

    def to_host(self) -> Staged:
        return Staged(self)


class Files:
    """Checkpoint files, each map of which carries their fake model."""

    def __init__(self, model: Model) -> None:
        self.model = model

    def mapped(self) -> SimpleNamespace:
        return SimpleNamespace(model=self.model)


class Session:
    def __init__(self) -> None:
        self.resets = 0

    def reset(self) -> None:
        self.resets += 1


def decoder(model: Model, staged: object) -> Decoder:
    device = SimpleNamespace(synchronize=lambda: None)
    return Decoder(
        cast("engine.CausalLM[engine.host.Storage]", cast(object, model)),
        cast("engine.CausalLM[engine.device.Dram]", object()),
        cast("engine.CausalLM[engine.host.Dram]", staged),
        {},
        cast(Location, cast(object, Files(model))),
        cast(engine.Device, cast(object, device)),
        32,
    )


def runner(*, draft_fails: bool) -> tuple[Causal, Drafter, Session, object, object]:
    target_staged, draft_staged = object(), object()
    target = decoder(Model(), target_staged)
    session = Session()
    drafter = Drafter(
        decoder(Model(fails=draft_fails), draft_staged),
        target.device,
        cast(Draft, cast(object, None)),
        cast(DraftSession, cast(object, session)),
    )
    run = Causal.__new__(Causal)
    run.model = target
    run.selection = Speculation(cast(RejectionSampler, cast(object, None)), drafter)
    run.asleep = set()
    settings = SimpleNamespace(model_config=SimpleNamespace(enable_sleep_mode=True))
    run.vllm_config = cast("VllmConfig", cast(object, settings))
    return run, drafter, session, target_staged, draft_staged


def test_releases_the_target_when_the_draft_fails_to_load() -> None:
    """A failed draft load drops the target's new weights too, and both keep their staged ones."""
    run, drafter, session, target_staged, draft_staged = runner(draft_fails=True)
    target_model = cast(Model, cast(object, run.decoder.model))

    with pytest.raises(ValueError, match="draft weights cannot load"):
        run.reload()

    assert run.decoder.loaded is None
    assert run.decoder.staged is target_staged
    assert drafter.decoder.loaded is None
    assert drafter.decoder.staged is draft_staged
    assert session.resets == 1
    [loaded] = target_model.loads
    freed = weakref.ref(loaded)
    del loaded
    target_model.loads.clear()
    _ = gc.collect()
    assert freed() is None, "the target's new weights stay referenced after the failure"


def test_forgets_held_prefixes_on_reload() -> None:
    """The draft cache's prefixes were computed by the replaced weights, so a reload clears them."""
    run, drafter, session, target_staged, draft_staged = runner(draft_fails=False)

    run.reload()

    assert run.decoder.loaded is not None
    assert run.decoder.staged is not target_staged
    assert drafter.decoder.loaded is not None
    assert drafter.decoder.staged is not draft_staged
    assert session.resets == 1


@pytest.mark.parametrize("keep", [True, False], ids=["host-copy", "files"])
def test_sleeps_and_wakes_the_draft_with_the_target(keep: bool) -> None:
    """A tag moves both models' memory: the draft's weights wake from their staged copy or, without
    one, its files, and its cache goes with the target's."""
    run, drafter, *_ = runner(draft_fails=False)
    for held in (run.decoder, drafter.decoder):
        model = cast(Model, cast(object, held.model))
        object.__setattr__(held, "staged", Staged(model))
    copy = drafter.decoder.staged
    run.caches = [cast("engine.decoder.Cache", object())]

    run.release(["weights", "kv_cache"], keep=keep)

    assert run.decoder.loaded is None and drafter.decoder.loaded is None
    assert drafter.decoder.staged is (copy if keep else None)
    assert drafter.session is None

    run.wake_up(["weights"])

    assert run.decoder.loaded is not None and drafter.decoder.loaded is not None
    assert drafter.decoder.staged is not None
    assert drafter.session is None and run.asleep == {"kv_cache"}
