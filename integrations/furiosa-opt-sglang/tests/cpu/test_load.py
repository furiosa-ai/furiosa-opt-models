from types import SimpleNamespace

import pytest
import sglang.srt.server_args  # noqa: F401

import furiosa_opt_engine as engine
from furiosa_opt_sglang.load import options

pytestmark = pytest.mark.cpu


@pytest.mark.parametrize(
    ("deterministic", "speculative", "expected"),
    [(False, False, False), (True, False, True), (False, True, True)],
)
def test_batch_invariant_load_for_deterministic_or_speculative_inference(
    monkeypatch: pytest.MonkeyPatch, deterministic: bool, speculative: bool, expected: bool
) -> None:
    calls: list[str] = []

    class LoadOptions:
        def chips(self, _tensor: int) -> "LoadOptions":
            return self

        def kv_cache(self, _dtype: str) -> "LoadOptions":
            return self

        def batch_invariant(self) -> "LoadOptions":
            calls.append("batch_invariant")
            return self

    monkeypatch.setattr(engine, "LoadOptions", LoadOptions)
    model_config = SimpleNamespace(
        hf_config=SimpleNamespace(model_type="qwen3", architectures=["Qwen3ForCausalLM"]),
        is_generation=True,
    )

    options(
        model_config,
        1,
        "bf16",
        deterministic=deterministic,
        speculative=speculative,
    )

    assert ("batch_invariant" in calls) is expected
