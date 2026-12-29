"""`reload` of a target and its draft model: a reload forgets the prefixes the draft cache held, and
a failed draft load leaves no new weights on the device and every decoder the ones it staged."""

from __future__ import annotations

import gc
import weakref
from types import SimpleNamespace
from typing import cast

import pytest

# Plugin entry points load after SGLang startup; mirror that order for standalone test runs.
import sglang  # noqa: F401

import furiosa_opt_models as engine
from furiosa_opt_sglang.checkpoint import Location
from furiosa_opt_sglang.decoder.draft import DraftSession
from furiosa_opt_sglang.decoder.drafter import Drafter
from furiosa_opt_sglang.decoder.model import Decoder
from furiosa_opt_sglang.decoder.runner import Module


class Loaded:
    """A root on the device that a fake one loaded; weakly referenced to see it free."""


class Model:
    """A fake root, stored and staged at once; opening one on a source gives the source."""

    def __new__(cls, source: Model | None = None, **_options: object) -> Model:
        return super().__new__(cls) if source is None else source

    def __init__(self, source: Model | None = None, *, fails: bool = False) -> None:
        if source is None:
            self.fails = fails
            self.loads: list[Loaded] = []

    def to_host(self) -> SimpleNamespace:
        return SimpleNamespace(to_device=self.to_device)

    def to_device(self, _device: object) -> Loaded:
        if self.fails:
            raise ValueError("draft weights cannot load")
        loaded = Loaded()
        self.loads.append(loaded)
        return loaded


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
        cast("engine.CausalLM[engine.host.Dram] | None", staged),
        {},
        cast(Location, cast(object, SimpleNamespace(mapped=lambda: model))),
        cast(engine.Device, cast(object, device)),
        32,
        cast(engine.decoder.cache.Spec.Paged, object()),
    )


def module(*, draft_fails: bool, staged: object) -> tuple[Module, Drafter, Session]:
    session = Session()
    drafter = Drafter(
        decoder(Model(fails=draft_fails), staged),
        None,
        cast(DraftSession, cast(object, session)),
    )
    return Module(decoder(Model(), staged), drafter=drafter), drafter, session


@pytest.mark.parametrize("staged", [None, object()], ids=["files", "host-copy"])
def test_reloads_the_draft_with_the_target(staged: object) -> None:
    """Both models load anew, staged again only when they were, and the draft cache's prefixes,
    which the replaced weights computed, are forgotten."""
    model, drafter, session = module(draft_fails=False, staged=staged)

    model.reload()

    for reloaded in (model.decoder, drafter.decoder):
        assert isinstance(reloaded.loaded, Loaded)
        assert (reloaded.staged is None) == (staged is None)
        assert staged is None or reloaded.staged is not staged
    assert session.resets == 1


def test_releases_the_target_when_the_draft_fails_to_load() -> None:
    """A failed draft load drops the target's new weights too, and both keep their staged ones."""
    staged = object()
    model, drafter, session = module(draft_fails=True, staged=staged)

    with pytest.raises(ValueError, match="draft weights cannot load"):
        model.reload()

    for failed in (model.decoder, drafter.decoder):
        assert failed.loaded is None
        assert failed.staged is staged
    assert session.resets == 1
    loads = cast(Model, cast(object, model.decoder.model)).loads
    freed = weakref.ref(loads.pop())
    _ = gc.collect()
    assert freed() is None, "the target's new weights stay referenced after the failure"


def test_refuses_a_reload_of_released_weights() -> None:
    """Released weights are resumed first, so a reload never wakes them behind SGLang's back."""
    model, _, session = module(draft_fails=False, staged=object())
    model.release("weights", lambda: True)

    with pytest.raises(RuntimeError, match="resume the weights first"):
        model.reload()

    assert model.decoder.loaded is None
    assert session.resets == 0
