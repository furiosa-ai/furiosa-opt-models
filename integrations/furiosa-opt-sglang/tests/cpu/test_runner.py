import inspect

from furiosa_opt_sglang.decoder.weights import Module


def test_model_forward_is_inspectable() -> None:
    """SGLang derives pipeline proxy support from the runner model's forward parameters."""
    assert "pp_proxy_tensors" not in inspect.signature(Module.forward).parameters
