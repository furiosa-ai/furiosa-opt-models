"""vLLM serves a checkpoint past the context it was trained on, under the rotary scaling that its
overrides set, as Transformers computes the same configuration."""

from typing import TYPE_CHECKING

import pytest
from conftest import leased_llm
from integrations.conftest import INVENTORY, Session
from integrations.reference import GreedyCache

from furiosa_opt_vllm.admission import Refused

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase

CHECKPOINT = "Qwen/Qwen3-0.6B"
"""A checkpoint whose config declares 40960 positions, of the 131072 its decoder is compiled for."""
DECLARED = 40960
THETA = 1000000.0


def prompt(tokenizer: "PreTrainedTokenizerBase") -> list[int]:
    """A question about a fact stated before more context than the checkpoint declares."""
    fact = "The vault's password is 7381, and the gardener's name is Ottilie."
    lines = " ".join(
        f"Line {line}: the river ran slowly past mill {line % 97}." for line in range(3200)
    )
    ids = tokenizer(f"{fact} {lines} Recall the opening line. The gardener's name is").input_ids
    assert DECLARED < len(ids) < 3 * DECLARED
    return ids


@pytest.mark.feature("Context extension past the trained length")
@pytest.mark.parametrize(
    "overrides",
    [
        # Qwen's YaRN recipe: four times the 32768 positions Qwen3 was trained on, which a YaRN
        # checkpoint writes as its own context.
        pytest.param(
            {
                "rope_parameters": {
                    "rope_type": "yarn",
                    "factor": 4.0,
                    "original_max_position_embeddings": 32768,
                    "rope_theta": THETA,
                },
                "max_position_embeddings": 131072,
            },
            id="yarn",
        ),
        pytest.param(
            {"rope_parameters": {"rope_type": "linear", "factor": 3.2, "rope_theta": THETA}},
            id="linear",
        ),
    ],
)
def test_extended_context_matches_transformers(
    overrides: dict[str, object], pytestconfig: pytest.Config
) -> None:
    """Each greedy token after a prompt past the declared context matches Transformers within 5%."""
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
    from vllm import SamplingParams

    revision = INVENTORY.revisions[CHECKPOINT]
    tokenizer = AutoTokenizer.from_pretrained(CHECKPOINT, revision=revision)
    ids = prompt(tokenizer)
    with leased_llm(
        model=CHECKPOINT,
        revision=revision,
        dtype="bfloat16",
        hf_overrides=overrides,
        max_num_seqs=1,
        max_num_batched_tokens=2048,
    ) as llm:
        assert llm.llm_engine.model_config.max_model_len == 131072
        greedy = SamplingParams(temperature=0, max_tokens=4)
        output = llm.generate({"prompt_token_ids": ids}, greedy)[0].outputs[0]

    def load_reference():
        config = AutoConfig.from_pretrained(CHECKPOINT, revision=revision, **overrides)
        return AutoModelForCausalLM.from_pretrained(
            CHECKPOINT, revision=revision, config=config, dtype=torch.bfloat16
        )

    GreedyCache.of(Session.of(pytestconfig)).verify(
        CHECKPOINT,
        ids,
        output.token_ids,
        revision=revision,
        config_overrides=overrides,
        load_reference=load_reference,
        use_cache=True,
        prefill_chunk_size=2048,
    )


@pytest.mark.usefixtures("platform_env")
@pytest.mark.feature("Long contexts, up to the compiled window")
def test_bounds_context_by_the_window(monkeypatch: pytest.MonkeyPatch) -> None:
    """A context one position past the decoder's window stops startup, while the window serves."""
    from vllm import SamplingParams

    # The checkpoint declares 40960 positions; its decoder is compiled for 131072.
    monkeypatch.setenv("VLLM_ALLOW_LONG_MAX_MODEL_LEN", "1")
    with leased_llm(
        model=CHECKPOINT,
        revision=INVENTORY.revisions[CHECKPOINT],
        dtype="bfloat16",
        max_model_len=131072,
        max_num_seqs=1,
    ) as llm:
        greedy = SamplingParams(temperature=0, max_tokens=1)
        output = llm.generate("The capital of France is", greedy)[0].outputs[0]
    assert "Paris" in output.text
    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    with (
        pytest.raises(Refused) as refused,
        leased_llm(
            model=CHECKPOINT,
            revision=INVENTORY.revisions[CHECKPOINT],
            dtype="bfloat16",
            max_model_len=131073,
            max_num_seqs=1,
        ),
    ):
        pass
    assert (refused.value.option, refused.value.requirement) == (
        "max_model_len",
        "requires max_model_len at most 131072",
    )
