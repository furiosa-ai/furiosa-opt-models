"""Data parallelism serves independent replicas on leased chips, and TP preserves greedy tokens."""

from typing import TYPE_CHECKING

import pytest
from support.launch import leased_llm
from tests.integrations.device import Device
from tests.integrations.inventory import INVENTORY

if TYPE_CHECKING:
    from support import Options


@pytest.mark.feature(name="Data parallelism")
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


@pytest.mark.feature(name="Tensor parallelism over a compiled chip count")
@pytest.mark.feature(name="Sampling, logprobs and logit controls")
@pytest.mark.parametrize(
    "row",
    [INVENTORY.row("Qwen/Qwen3-0.6B")],
    ids=["Qwen/Qwen3-0.6B"],
    scope="module",
)
def test_preserves_tokens(options: "Options") -> None:
    """TP2 and TP1 greedy answers are mutually top-five-close from their first differing token."""
    from vllm import SamplingParams

    prompt = "The capital of France is"
    outputs = []
    for tensor in (1, 2):
        with leased_llm(
            **options | {"max_model_len": 1024, "tensor_parallel_size": tensor},
            max_num_seqs=1,
            max_num_batched_tokens=32,
        ) as llm:
            outputs.append(
                llm.generate(
                    prompt, SamplingParams(temperature=0, max_tokens=8, ignore_eos=True, logprobs=5)
                )[0].outputs[0]
            )
    first, second = outputs
    assert len(first.token_ids) == len(second.token_ids) == 8
    assert first.logprobs is not None and second.logprobs is not None
    differing = False
    for a, b, left, right in zip(
        first.token_ids, second.token_ids, first.logprobs, second.logprobs, strict=True
    ):
        differing |= a != b
        if differing:
            assert a in right and right[a].rank is not None and right[a].rank <= 5
            assert b in left and left[b].rank is not None and left[b].rank <= 5
