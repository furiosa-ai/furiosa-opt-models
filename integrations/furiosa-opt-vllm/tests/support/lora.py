"""LoRA adapters of one base model, and the tokens each must generate."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, cast

import pytest
from tests.integrations.inventory import INVENTORY

if TYPE_CHECKING:
    from vllm import LLM
    from vllm.lora.request import LoRARequest


MODEL = "Qwen/Qwen3-0.6B"
PROMPT = "Explain briefly why the sky is blue."
TOKENS = 8


def generate(llm: LLM, requests: list[LoRARequest | None]) -> list[list[int]]:
    """The greedy tokens of `PROMPT` under each adapter, generated in one call."""
    from vllm import SamplingParams

    outputs = llm.generate(
        [PROMPT] * len(requests),
        SamplingParams(temperature=0, max_tokens=TOKENS, ignore_eos=True),
        # vLLM serves a `None` entry with the base model, which its annotation omits.
        lora_request=cast("list[LoRARequest]", requests),
    )
    return [list(output.outputs[0].token_ids) for output in outputs]


def assert_peft_greedy(tokens: list[int], adapter: Path | None) -> None:
    """Each of `tokens` is a greedy token of `PROMPT` and the tokens before it under Transformers
    with `adapter` merged by PEFT, in FP32: its probability is at least 95% of the highest one's."""
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    reference = AutoModelForCausalLM.from_pretrained(
        MODEL, revision=INVENTORY.revisions[MODEL], dtype=torch.float32
    )
    if adapter is not None:
        reference = PeftModel.from_pretrained(reference, str(adapter)).merge_and_unload()
    context = AutoTokenizer.from_pretrained(MODEL, revision=INVENTORY.revisions[MODEL])(
        PROMPT, return_tensors="pt"
    ).input_ids
    with torch.inference_mode():
        for token in tokens:
            scores = reference(context).logits[0, -1]
            # BF16 rounding can tie the two highest scores; compare the chosen probability.
            assert (scores[token] - scores.max()).exp() >= 0.95, (adapter, tokens)
            context = torch.cat([context, torch.tensor([[token]])], dim=-1)


@pytest.fixture(scope="module")
def adapters(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    """PEFT checkpoints of Qwen3-0.6B saved by PEFT: of rank 32, the adapter terms' rank, on every
    attention and MLP projection, of rank 8 under rsLoRA on the attention projections, and of rank
    4 on the query and output projections, whose larger scale keeps its update as large as the
    others' on fewer modules.

    Each factor is `0.02 * N(0, 1)`: its update changes the greedy tokens, while a much larger one
    flattens the scores until BF16 rounding picks the token.
    """
    import torch
    from huggingface_hub import snapshot_download
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM

    base = snapshot_download(MODEL, revision=INVENTORY.revisions[MODEL])
    attention = ["q_proj", "k_proj", "v_proj", "o_proj"]
    mlp = ["gate_proj", "up_proj", "down_proj"]
    directory = tmp_path_factory.mktemp("adapters")
    forms = {
        # An update grows as alpha / r times sqrt(r): alpha 45 at rank 32 keeps rank 16's size.
        "full": LoraConfig(r=32, lora_alpha=45, target_modules=attention + mlp),
        "rslora": LoraConfig(r=8, lora_alpha=16, use_rslora=True, target_modules=attention),
        "partial": LoraConfig(r=4, lora_alpha=32, target_modules=["q_proj", "o_proj"]),
    }
    for seed, (name, config) in enumerate(forms.items()):
        model = get_peft_model(AutoModelForCausalLM.from_pretrained(base), config)
        generator = torch.Generator().manual_seed(seed)
        with torch.no_grad():
            for parameter, value in model.named_parameters():
                if ".lora_" in parameter:
                    _ = value.copy_(0.02 * torch.randn(value.shape, generator=generator))
        model.save_pretrained(str(directory / name))
    return {name: directory / name for name in forms}
