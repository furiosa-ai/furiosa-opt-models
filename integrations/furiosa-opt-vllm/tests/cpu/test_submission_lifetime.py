from types import SimpleNamespace

import pytest

import furiosa_opt_vllm.drafting as drafting_module
import furiosa_opt_vllm.runner as runner_module
from furiosa_opt_vllm.drafting import Drafting
from furiosa_opt_vllm.runner import Runner

pytestmark = pytest.mark.cpu


@pytest.mark.parametrize(
    ("module", "owner_type"),
    [(runner_module, Runner), (drafting_module, Drafting)],
)
def test_retain_many_keeps_new_submission_when_older_completion_fails(
    monkeypatch, module, owner_type
) -> None:
    old, new = object(), object()

    def fail(_submissions):
        raise RuntimeError("older completion failed")

    monkeypatch.setattr(
        module,
        "engine",
        SimpleNamespace(decoder=SimpleNamespace(prune_submissions=fail)),
    )
    owner = owner_type.__new__(owner_type)
    owner.init_submissions(module.engine.decoder)
    owner.inflight = [old]

    with pytest.raises(RuntimeError, match="older completion failed"):
        owner.retain_many([new])

    assert owner.inflight == [old, new]
