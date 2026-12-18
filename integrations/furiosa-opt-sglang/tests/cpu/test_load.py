from types import SimpleNamespace

import pytest
import sglang.srt.server_args  # noqa: F401

from furiosa_opt_sglang.load import options

pytestmark = pytest.mark.cpu


@pytest.mark.parametrize(
    ("deterministic", "speculative", "expected"),
    [(False, False, False), (True, False, True), (False, True, True)],
)
def test_batch_invariant_load_for_deterministic_or_speculative_inference(
    deterministic: bool, speculative: bool, expected: bool
) -> None:
    model_config = SimpleNamespace(
        hf_config=SimpleNamespace(model_type="qwen3", architectures=["Qwen3ForCausalLM"]),
        is_generation=True,
    )

    loads = options(
        model_config,
        1,
        "bf16",
        deterministic=deterministic,
        speculative=speculative,
    )

    assert loads.get("batch_invariant", False) is expected
