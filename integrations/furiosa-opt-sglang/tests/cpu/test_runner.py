import inspect
from types import SimpleNamespace

import pytest

import furiosa_opt_sglang.runner as runner_module
from furiosa_opt_sglang.generation.model import Model
from furiosa_opt_sglang.runner import Module


def test_model_forward_is_inspectable() -> None:
    """SGLang derives pipeline proxy support from the runner model's forward parameters."""
    model = Module(Model.__new__(Model))

    assert "pp_proxy_tensors" not in inspect.signature(model.forward).parameters


def test_module_retains_new_submission_when_older_completion_fails(monkeypatch) -> None:
    old, new = object(), object()

    def fail(_submissions):
        raise RuntimeError("older completion failed")

    monkeypatch.setattr(
        runner_module,
        "engine",
        SimpleNamespace(decoder=SimpleNamespace(prune_submissions=fail)),
    )
    model = Module(Model.__new__(Model))
    model.inflight = [old]

    with pytest.raises(RuntimeError, match="older completion failed"):
        model.retain_many([new])

    assert model.inflight == [old, new]
