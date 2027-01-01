"""A scheduled step's tokens and positions as one engine call reads them, and its results."""

import inspect
from array import array
from types import SimpleNamespace
from typing import Any

import pytest
import torch
from host import BLOCK, Model
from sglang.srt.managers.schedule_batch import Req, ScheduleBatch
from sglang.srt.model_executor.forward_batch_info import ForwardMode
from sglang.srt.sampling.sampling_params import SamplingParams

from furiosa_opt_sglang.decoder.inputs import Inputs, Sampled, Token
from furiosa_opt_sglang.decoder.weights import Module


@pytest.mark.parametrize(
    ("mode", "lengths", "cached"),
    [(ForwardMode.EXTEND, [2], 1), (ForwardMode.DECODE, None, 2)],
    ids=["prompt", "decode"],
)
def test_reads_the_appended_tokens(
    mode: ForwardMode, lengths: list[int] | None, cached: int
) -> None:
    """A prompt step appends each request's scheduled tokens, a decode step one, after the cached
    ones."""
    batch = ScheduleBatch(
        reqs=[Req("request", "", array("q", [3, 4, 5]), SamplingParams())],
        forward_mode=mode,
        input_ids=torch.tensor([4, 5][-(lengths or [1])[0] :]),
        seq_lens=torch.tensor([3]),
        extend_lens=lengths,
    )

    assert Inputs.scheduled(batch) == Inputs(((4, 5)[-(lengths or [1])[0] :],), (cached,))


@pytest.mark.parametrize(
    ("lengths", "totals"),
    [([1], [1]), ([2, 0], [2, 1]), ([2], [1]), ([1, 1], [2])],
    ids=["tokens-left", "empty", "past-the-sequence", "unpaired"],
)
def test_refuses_counts_that_do_not_partition_the_tokens(
    lengths: list[int], totals: list[int]
) -> None:
    """Scheduled lengths split the flat token buffer exactly, each within its sequence."""
    with pytest.raises(ValueError, match="partition 2 tokens"):
        _ = Inputs.parse([4, 5], lengths, totals)


def serving(host: Any) -> tuple[Any, Any, Model]:
    """A runner of two requests whose rows of the request table name blocks 1 and 3, their batch,
    and the runner's model."""
    model = Model()
    decoder = SimpleNamespace(
        active=model,
        device=host,
        vocabulary=90,
        cache=SimpleNamespace(block_size=BLOCK),
        recurrent=(),
    )
    slots = torch.stack([torch.arange(block * BLOCK, (block + 1) * BLOCK) for block in (3, 0, 1)])
    runner = SimpleNamespace(
        model=SimpleNamespace(decoder=decoder, pool=SimpleNamespace(held=[{}])),
        req_to_token_pool=SimpleNamespace(req_to_token=slots),
    )
    requests = [SimpleNamespace(kv=SimpleNamespace(req_pool_idx=row)) for row in (2, 0)]
    return runner, SimpleNamespace(reqs=requests), model


def test_runs_a_step_in_one_call(host: Any) -> None:
    """A prompt step longer than a launch runs in one call. Its tokens stay on the device until
    SGLang processes it, and the next step's rows take them there."""
    runner, batch, model = serving(host)
    prompts = ((1, 2, 3, 4, 5, 6), (7, 8))
    output = Inputs(prompts, (0, 0)).forward(runner, batch, every=False, feed={})
    assert output is not None and len(model.calls) == 1
    step = Sampled(output, 2, host)
    assert step.next_token_ids.tolist() == [0, 0]
    step.collect()
    first = [Model.select(prompt) for prompt in prompts]
    assert step.next_token_ids.tolist() == first
    assert step.next_token_ids.dtype == torch.int64
    # SGLang may process a result twice; the second time it keeps what the first read.
    step.collect()
    assert step.next_token_ids.tolist() == first

    # The placeholder of a fed row is never read, whether every row is fed or one.
    second = [Model.select((*prompt, token)) for prompt, token in zip(prompts, first, strict=True)]
    both = {0: Token(output, 0), 1: Token(output, 1)}
    placed = Inputs(((89,), (89,)), (6, 2))
    fed = placed.forward(runner, batch, every=False, feed=both)
    assert fed is not None and fed.numpy().tolist() == second
    mixed = Inputs(((89,), (first[1],)), (6, 2))
    fed = mixed.forward(runner, batch, every=False, feed={0: both[0]})
    assert fed is not None and fed.numpy().tolist() == second
    assert model.calls[1:] == [first, first]


def test_returns_every_row_of_a_verified_step(host: Any) -> None:
    """A step that keeps every row returns them request after request."""
    runner, batch, _ = serving(host)
    chains = ((1, 2, 3), (4, 5))
    output = Inputs(chains, (0, 0)).forward(runner, batch, every=True, feed={})
    assert output is not None
    assert output.numpy().tolist() == [
        Model.select(chain[: end + 1]) for chain in chains for end in range(len(chain))
    ]


def test_runs_no_call_for_an_empty_step(host: Any) -> None:
    runner, _, model = serving(host)
    empty: Any = SimpleNamespace(reqs=[])
    output = Inputs((), ()).forward(runner, empty, every=False, feed={})
    step = Sampled(output, 0, host)
    step.collect()
    assert output is None and model.calls == [] and step.next_token_ids.tolist() == []


def test_sampling_state_is_classified_for_device_selection() -> None:
    """Every field of SGLang's sampling state either leaves a greedy step's argmax unchanged or is
    one the device selection checks, so a new field forces a decision."""
    from dataclasses import fields

    from sglang.srt.sampling.sampling_batch_info import SamplingBatchInfo

    checked = {
        "is_all_greedy",
        "grammars",
        "logit_bias",
        "acc_additive_penalties",
        "acc_scaling_penalties",
        "sampling_mask_batch_indices",
        "has_custom_logit_processor",
        "has_watermark_candidates",
    }
    neutral = {
        # Sampling parameters that a greedy step does not read.
        "temperatures",
        "top_ps",
        "top_ks",
        "min_ps",
        "is_any_greedy",
        "need_top_p_sampling",
        "need_top_k_sampling",
        "need_min_p_sampling",
        "sampling_seed",
        "rids_int",
        "bootstrap_room_ids_int",
        "npu_top_k_top_p_eligible",
        "max_top_k",
        # State derived from a checked field.
        "grammar_mask",
        "penalizer_orchestrator",
        "custom_params",
        "custom_logit_processor",
        "return_sampling_masks",
        "return_sampling_support_logprobs",
        "sampling_support_logprobs_capture_indices",
        "sampling_mask_top_ks",
        "watermark_keys",
        "watermark_context_windows",
        "watermark_enabled",
        "watermark_candidates_host",
        # Shape and placement.
        "vocab_size",
        "device",
    }
    assert {field.name for field in fields(SamplingBatchInfo)} == checked | neutral


def test_model_forward_is_inspectable() -> None:
    """SGLang derives pipeline proxy support from the runner model's forward parameters."""
    assert "pp_proxy_tensors" not in inspect.signature(Module.forward).parameters
