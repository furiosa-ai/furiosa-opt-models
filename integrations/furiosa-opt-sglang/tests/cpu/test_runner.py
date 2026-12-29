import inspect

from furiosa_opt_sglang.decoder.model import Decoder
from furiosa_opt_sglang.decoder.runner import Module


def test_model_forward_is_inspectable() -> None:
    """SGLang derives pipeline proxy support from the runner model's forward parameters."""
    model = Module(Decoder.__new__(Decoder))

    assert "pp_proxy_tensors" not in inspect.signature(model.forward).parameters
