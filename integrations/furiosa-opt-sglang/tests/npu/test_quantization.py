"""SGLang's `--quantization fp8` uses the per-tensor weight fallback on this backend."""

from collections.abc import Callable
from http.client import HTTPResponse
from typing import Final

import pytest
import torch
from integrations.conftest import INVENTORY
from pydantic import TypeAdapter
from test_server import STANDALONE, Chips
from test_server import chips as chips
from test_server import plugin as plugin
from transformers import AutoModelForCausalLM, AutoTokenizer
from typing_extensions import TypedDict

FP8: Final = ("--quantization", "fp8")
DRAFT: Final = (
    *STANDALONE,
    "Qwen/Qwen3-0.6B",
    "--speculative-draft-model-revision",
    INVENTORY.revisions["Qwen/Qwen3-0.6B"],
)
QUESTIONS: Final = (
    "What is the capital of France? Answer with only the city name.",
    "Name three primary colors.",
)
TOKENS: Final = 16


class Tokenized(TypedDict):
    tokens: list[list[int]]


class Generated(TypedDict):
    output_ids: list[int]


TOKENIZED: Final = TypeAdapter(Tokenized)
ANSWERS: Final = TypeAdapter(list[Generated])


def quantized(weight: torch.Tensor, maximum: torch.Tensor | None = None) -> torch.Tensor:
    """`weight` restored to BF16 from E4M3 using one FP32 scale, its maximum over 448."""
    largest = torch.finfo(torch.float8_e4m3fn).max
    maximum = weight.float().abs().amax() if maximum is None else maximum
    scale = maximum / largest
    inverse = torch.where(scale == 0, 0.0, 1.0 / scale)
    codes = (weight.float() * inverse).clamp(-largest, largest).to(torch.float8_e4m3fn)
    return (codes.float() * scale).to(torch.bfloat16)


def generate(
    send: Callable[..., HTTPResponse], checkpoint: str
) -> tuple[list[list[int]], list[list[int]]]:
    """The vLLM contract's chat prompts and their greedy answers of `TOKENS` tokens."""
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, revision=INVENTORY.revisions[checkpoint])
    prompts = [
        tokenizer.apply_chat_template(
            [{"role": "user", "content": question}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        for question in QUESTIONS
    ]
    greedy = {"temperature": 0, "max_new_tokens": TOKENS, "ignore_eos": True}
    with send("/v1/tokenize", {"prompt": prompts}) as response:
        tokens = TOKENIZED.validate_json(response.read())["tokens"]
    with send("/generate", {"input_ids": tokens, "sampling_params": greedy}) as response:
        answers = [answer["output_ids"] for answer in ANSWERS.validate_json(response.read())]
    return tokens, answers


def assert_quantized(checkpoint: str, prompts: list[list[int]], answers: list[list[int]]) -> None:
    """Each greedy token is within 5% of Transformers with tensor-wise FP8 weights and BF16 acts."""
    reference = AutoModelForCausalLM.from_pretrained(
        checkpoint, revision=INVENTORY.revisions[checkpoint], dtype=torch.bfloat16
    )
    head = reference.get_output_embeddings()
    with torch.inference_mode():
        linears = {
            name: module
            for name, module in reference.named_modules()
            if isinstance(module, torch.nn.Linear) and module is not head
        }
        fused = (("q_proj", "k_proj", "v_proj"), ("gate_proj", "up_proj"))
        maxima: dict[str, torch.Tensor] = {}
        for name, module in linears.items():
            parent, projection = name.rsplit(".", 1)
            group = next((group for group in fused if projection in group), None)
            if group is None:
                maxima[name] = module.weight.float().abs().amax()
                continue
            key = f"{parent}:{','.join(group)}"
            if key not in maxima:
                siblings = [linears[f"{parent}.{part}"] for part in group]
                maxima[key] = torch.stack(
                    [sibling.weight.float().abs().amax() for sibling in siblings]
                ).amax()
            maxima[name] = maxima[key]
        # SGLang fuses Q/K/V and gate/up into projection tensors before applying its fallback.
        for name, module in linears.items():
            _ = module.weight.copy_(quantized(module.weight, maxima[name]))
        for prompt, answer in zip(prompts, answers, strict=True):
            assert len(answer) == TOKENS
            logits: torch.Tensor = reference(torch.tensor([prompt + answer])).logits
            expected = logits[0, len(prompt) - 1 : -1].log_softmax(-1)
            chosen = expected[torch.arange(TOKENS), torch.tensor(answer)]
            # BF16 rounding can tie the two highest scores.
            assert ((chosen - expected.max(-1).values).exp() >= 0.95).all(), (prompt, answer)


@pytest.mark.feature("Online quantization")
@pytest.mark.parametrize(
    "checkpoint",
    ["Qwen/Qwen3-0.6B", "Qwen/Qwen3-1.7B", "Qwen/Qwen3-4B"],
    ids=["qwen306b", "qwen317b", "qwen34b"],
)
def test_generates_with_sglang_fp8_weights(
    tmp_path_factory: pytest.TempPathFactory, chips: Chips, checkpoint: str
) -> None:
    """Greedy output matches a quantization-matched reference for each Qwen3 size."""
    row = INVENTORY.row(checkpoint) | {"flags": list(FP8)}
    with chips.serve(tmp_path_factory, row) as send:
        prompts, answers = generate(send, checkpoint)
    assert_quantized(checkpoint, prompts, answers)


@pytest.mark.feature("Online quantization")
@pytest.mark.feature("Speculative decoding (ngram, suffix, draft model)")
def test_draft_owned_fp8_keeps_bf16_target_answers(
    tmp_path_factory: pytest.TempPathFactory, chips: Chips
) -> None:
    """A draft's online FP8 leaves its BF16 target's greedy answers unchanged."""
    checkpoint = "Qwen/Qwen3-0.6B"
    with chips.serve(tmp_path_factory, INVENTORY.row(checkpoint)) as send:
        expected = generate(send, checkpoint)
    flags = (*DRAFT, "--speculative-draft-model-quantization", "fp8")
    row = INVENTORY.row(checkpoint) | {"flags": list(flags)}
    with chips.serve(tmp_path_factory, row) as send:
        actual = generate(send, checkpoint)
    assert actual == expected


@pytest.mark.feature("Online quantization")
@pytest.mark.feature("Sleep mode")
@pytest.mark.parametrize("backup", [False, True], ids=["files", "host-copy"])
def test_wakes_to_the_quantized_answers(
    tmp_path_factory: pytest.TempPathFactory, chips: Chips, backup: bool
) -> None:
    """Weights released by the memory saver resume quantized and preserve the answers."""
    checkpoint = "Qwen/Qwen3-0.6B"
    saver = ("--enable-memory-saver", *(("--enable-weights-cpu-backup",) if backup else ()))
    row = INVENTORY.row(checkpoint) | {"flags": [*FP8, *saver]}
    with chips.serve(tmp_path_factory, row) as send:
        prompts, before = generate(send, checkpoint)
        for path in ("/release_memory_occupation", "/resume_memory_occupation"):
            with send(path, {"tags": None}) as response:
                assert response.status == 200
        _, after = generate(send, checkpoint)
    assert after == before
    assert_quantized(checkpoint, prompts, before)
