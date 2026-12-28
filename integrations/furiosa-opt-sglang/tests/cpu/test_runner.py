import inspect

from furiosa_opt_sglang.decoder.runner import Module
from furiosa_opt_sglang.decoder.step import Decoder


def test_model_forward_is_inspectable() -> None:
    """SGLang derives pipeline proxy support from the runner model's forward parameters."""
    model = Module(Decoder.__new__(Decoder))

    assert "pp_proxy_tensors" not in inspect.signature(model.forward).parameters
