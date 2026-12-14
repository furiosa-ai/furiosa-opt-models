"""vLLM applies each embedding request's LoRA adapter before pooling its hidden rows."""

from collections.abc import Generator
from pathlib import Path
from typing import TYPE_CHECKING, cast

import pytest
from conftest import leased_llm
from integrations.conftest import INVENTORY

if TYPE_CHECKING:
    import torch
    from vllm import LLM
    from vllm.lora.request import LoRARequest

MODEL = "Qwen/Qwen3-Embedding-0.6B"
REVISION = INVENTORY.revisions[MODEL]
PROMPT = "The clouds are white because they scatter sunlight."
ATTENTION = ["q_proj", "k_proj", "v_proj", "o_proj"]
MLP = ["gate_proj", "up_proj", "down_proj"]


@pytest.fixture(scope="module")
def adapter(tmp_path_factory: pytest.TempPathFactory) -> Path:
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM

    directory = tmp_path_factory.mktemp("embedding-adapter") / "sky"
    model = get_peft_model(
        AutoModelForCausalLM.from_pretrained(MODEL, revision=REVISION),
        LoraConfig(r=32, lora_alpha=45, target_modules=ATTENTION + MLP),
    )
    generator = torch.Generator().manual_seed(0)
    with torch.no_grad():
        for name, value in model.named_parameters():
            if ".lora_" in name:
                _ = value.copy_(0.02 * torch.randn(value.shape, generator=generator))
    model.save_pretrained(str(directory), save_embedding_layers=False)
    return directory


@pytest.fixture(scope="module")
def llm() -> Generator["LLM"]:
    with leased_llm(
        model=MODEL,
        revision=REVISION,
        runner="pooling",
        dtype="bfloat16",
        max_model_len=2048,
        enable_lora=True,
        max_loras=2,
        max_cpu_loras=2,
        max_lora_rank=32,
    ) as llm:
        yield llm


def reference(adapter: Path | None) -> "torch.Tensor":
    import torch
    import torch.nn.functional as functional
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model = AutoModelForCausalLM.from_pretrained(
        MODEL, revision=REVISION, dtype=torch.bfloat16
    ).eval()
    if adapter is not None:
        model = PeftModel.from_pretrained(model, str(adapter)).merge_and_unload()
    inputs = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)(PROMPT, return_tensors="pt")
    with torch.inference_mode():
        hidden = model.model(**inputs).last_hidden_state[0, -1].float()
    return functional.normalize(hidden, dim=0)


@pytest.mark.feature("LoRA")
def test_embedding_requests_match_merged_peft(llm: "LLM", adapter: Path) -> None:
    import torch
    import torch.nn.functional as functional
    from vllm.lora.request import LoRARequest

    request = LoRARequest("sky", 1, str(adapter))
    outputs = llm.embed(
        [PROMPT, PROMPT],
        lora_request=cast("list[LoRARequest]", [None, request]),
        use_tqdm=False,
    )
    base, adapted = (torch.tensor(output.outputs.embedding) for output in outputs)
    expected_base, expected_adapted = reference(None), reference(adapter)

    assert functional.cosine_similarity(expected_base, expected_adapted, dim=0) < 0.99
    assert functional.cosine_similarity(base, expected_base, dim=0) > 0.999
    assert functional.cosine_similarity(adapted, expected_adapted, dim=0) > 0.999
