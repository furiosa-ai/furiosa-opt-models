"""Data parallelism serves independent replicas on leased chips, and TP preserves greedy tokens."""

from typing import TYPE_CHECKING

import pytest
from conftest import leased_llm
from integrations.conftest import INVENTORY, Device

if TYPE_CHECKING:
    from conftest import Options


@pytest.mark.feature("Data parallelism")
@pytest.mark.parametrize(
    "row",
    [INVENTORY.row("Qwen/Qwen3-0.6B")],
    ids=["Qwen/Qwen3-0.6B"],
    scope="module",
)
def test_replicas_preserve_tokens(options: "Options") -> None:
    """Two data-parallel replicas answer each prompt with the greedy tokens of one replica."""
    import asyncio

    from vllm import SamplingParams
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.v1.engine.async_llm import AsyncLLM

    prompts = ["The capital of France is", "One plus one equals", "Water boils at", "The sky is"]
    params = SamplingParams(temperature=0, max_tokens=8, ignore_eos=True)
    single = {"max_model_len": 1024, "max_num_seqs": 1, "max_num_batched_tokens": 32}
    with leased_llm(**options | single) as llm:
        expected = [output.outputs[0].token_ids for output in llm.generate(prompts, params)]

    async def generate() -> list[list[int]]:
        with Device.open(2) as device, device.bind():
            engine = AsyncLLM.from_engine_args(
                AsyncEngineArgs(**options | single, data_parallel_size=2)
            )

            async def answer(index: int, prompt: str) -> list[int]:
                tokens: list[int] = []
                async for output in engine.generate(prompt, params, request_id=str(index)):
                    tokens = list(output.outputs[0].token_ids)
                return tokens

            try:
                return await asyncio.gather(*(answer(i, p) for i, p in enumerate(prompts)))
            finally:
                engine.shutdown()

    assert asyncio.run(generate()) == [list(tokens) for tokens in expected]


@pytest.mark.feature("Tensor parallelism over a compiled chip count")
@pytest.mark.feature("Sampling, logprobs and logit controls")
@pytest.mark.parametrize(
    "row",
    [INVENTORY.row("Qwen/Qwen3-0.6B")],
    ids=["Qwen/Qwen3-0.6B"],
    scope="module",
)
def test_preserves_tokens(options: "Options") -> None:
    """The one-chip decoder returns tokens and refuses TP2 before reading weights."""
    from vllm import SamplingParams

    prompt = "The capital of France is"
    with leased_llm(
        **options | {"max_model_len": 1024, "tensor_parallel_size": 1},
        max_num_seqs=1,
        max_num_batched_tokens=32,
    ) as llm:
        output = llm.generate(
            prompt, SamplingParams(temperature=0, max_tokens=8, ignore_eos=True, logprobs=5)
        )[0].outputs[0]
    assert len(output.token_ids) == 8
    assert output.logprobs is not None and len(output.logprobs) == 8
    for token, scores in zip(output.token_ids, output.logprobs, strict=True):
        assert token in scores and scores[token].rank == 1
    # registry::Implementation fixes each dense model placement to one chip; TP2 is not a
    # compiled placement of Qwen3. Keep the refusal visible instead of skipping the case.
    with pytest.raises(
        ValueError,
        match="furiosa-opt-vllm chips: unsupported, every implementation runs on one chip",
    ):
        with leased_llm(
            **options | {"max_model_len": 1024, "tensor_parallel_size": 2},
            max_num_seqs=1,
            max_num_batched_tokens=32,
        ):
            pytest.fail("the Qwen3 decoder admitted an uncompiled two-chip placement")
