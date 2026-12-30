from collections.abc import Mapping
from dataclasses import replace

import numpy as np
import pytest
import torch
from vllm import PoolingParams, SamplingParams
from vllm.v1.core.sched.output import CachedRequestData, NewRequestData, SchedulerOutput

from furiosa_opt_vllm.decoder.inputs import InputBatch, State
from furiosa_opt_vllm.decoder.sampling import Sampling


@pytest.fixture
def state() -> State:
    """No requests yet, in a batch of two rows."""
    return State(InputBatch(max_num_reqs=2, max_model_len=16, vocab_size=32))


def schedule(
    state: State,
    new: Mapping[str, list[int]],
    cached: Mapping[str, int],
    drafts: Mapping[str, list[int]],
) -> SchedulerOutput:
    """A step that prefills each `new` prompt and decodes each `cached` request, given its output
    token count, one token and its `drafts`."""
    return SchedulerOutput(
        scheduled_new_reqs=[
            NewRequestData(
                req_id=req_id,
                prompt_token_ids=prompt,
                mm_features=[],
                sampling_params=SamplingParams(temperature=0),
                pooling_params=None,
                block_ids=([0],),
                num_computed_tokens=0,
                lora_request=None,
                prefill_token_ids=prompt,
            )
            for req_id, prompt in new.items()
        ],
        scheduled_cached_reqs=CachedRequestData(
            req_ids=list(cached),
            new_token_ids=[],
            new_block_ids=[None for _ in cached],
            num_computed_tokens=[
                state.requests[req_id].num_prompt_tokens + outputs - 1
                for req_id, outputs in cached.items()
            ],
            num_output_tokens=list(cached.values()),
        ),
        num_scheduled_tokens={
            **{req_id: len(prompt) for req_id, prompt in new.items()},
            **{req_id: 1 + len(drafts.get(req_id, [])) for req_id in cached},
        },
        total_num_scheduled_tokens=sum(map(len, new.values()))
        + sum(1 + len(drafts.get(req_id, [])) for req_id in cached),
        scheduled_spec_decode_tokens=dict(drafts),
        scheduled_encoder_inputs={},
        finished_req_ids=set(),
        free_encoder_mm_hashes=[],
    )


def test_refills_emptied_batch(state: State) -> None:
    """Finished requests leave an empty batch ready to admit a new request."""
    _ = state.update(schedule(state, {"old": [1, 2]}, {}, {}))
    _ = state.update(replace(schedule(state, {}, {}, {}), finished_req_ids={"old"}))

    _ = state.update(schedule(state, {"new": [1, 2]}, {}, {}))

    assert state.batch.req_ids == ["new"]
    assert set(state.requests) == {"new"}


def test_keeps_tokens(state: State) -> None:
    """Known request tokens survive rejection, row movement, rollback and batch reentry."""
    _ = state.update(schedule(state, {"b": [4, 5], "a": [1, 2, 3]}, {}, {}))
    state.extend(state.requests["b"], [7])
    state.extend(state.requests["a"], [6])
    # Request a's first draft is accepted, its second rejected.
    _ = state.update(schedule(state, {}, {"b": 1, "a": 1}, {"a": [8, 9]}))
    state.extend(state.requests["b"], [11])
    state.extend(state.requests["a"], [8, 10])
    # Request b leaves the batch, whose next row moves into its row.
    _ = state.update(schedule(state, {}, {"a": 3}, {}))
    state.extend(state.requests["a"], [12])

    # Request b returns, and the scheduler rolls request a back to three output tokens.
    _ = state.update(schedule(state, {}, {"a": 3, "b": 2}, {}))

    batch = state.batch
    rows = {
        req_id: list(map(int, batch.token_ids_cpu[index, : batch.num_tokens_no_spec[index]]))
        for req_id, index in batch.req_id_to_index.items()
    }
    assert rows == {"a": [1, 2, 3, 6, 8, 10], "b": [4, 5, 7, 11]}


def resent(
    requests: Mapping[str, tuple[list[int], list[int]]], params: SamplingParams
) -> SchedulerOutput:
    """A step in which vLLM's scheduler sends each request in full: its prompt, then the tokens
    it generated before vLLM preempted it, none of them cached."""
    return SchedulerOutput(
        scheduled_new_reqs=[
            NewRequestData(
                req_id=req_id,
                prompt_token_ids=prompt,
                mm_features=[],
                sampling_params=params,
                pooling_params=None,
                block_ids=([1],),
                num_computed_tokens=0,
                lora_request=None,
                prefill_token_ids=prompt + generated,
            )
            for req_id, (prompt, generated) in requests.items()
        ],
        scheduled_cached_reqs=CachedRequestData.make_empty(),
        num_scheduled_tokens={
            req_id: len(prompt) + len(generated) for req_id, (prompt, generated) in requests.items()
        },
        total_num_scheduled_tokens=sum(
            len(prompt) + len(generated) for prompt, generated in requests.values()
        ),
        scheduled_spec_decode_tokens={},
        scheduled_encoder_inputs={},
        finished_req_ids=set(),
        free_encoder_mm_hashes=[],
    )


@pytest.mark.parametrize("later", [True, False], ids=["later", "next-step"])
def test_keeps_resent(state: State, later: bool) -> None:
    """Resent requests retain scheduler-confirmed tokens and discard dropped outputs."""
    _ = state.update(schedule(state, {"a": [1, 2]}, {}, {}))
    state.extend(state.requests["a"], [7, 9])
    if later:
        _ = state.update(replace(schedule(state, {}, {}, {}), preempted_req_ids={"a"}))

    _ = state.update(resent({"a": ([1, 2], [7])}, SamplingParams(temperature=0)))

    request = state.requests["a"]
    batch = state.batch
    index = batch.req_id_to_index["a"]
    assert [request.get_token_id(position) for position in range(4)] == [1, 2, 7, -1]
    known = batch.token_ids_cpu[index, : batch.num_tokens_no_spec[index]]
    assert list(map(int, known)) == [1, 2, 7]
    assert batch.req_output_token_ids[index] == [7]


def test_retires_requests_whose_blocks_are_replaced(state: State) -> None:
    """A decode appends blocks to a request's table; a resend replaces the table, which caches keyed
    by request ID must forget."""
    _ = state.update(schedule(state, {"a": [1, 2]}, {}, {}))
    state.extend(state.requests["a"], [7])
    decode = schedule(state, {}, {"a": 1}, {})
    decode.scheduled_cached_reqs.new_block_ids = [([7, 8],)]

    assert state.update(decode) == set()
    assert state.requests["a"].block_ids == ([0, 7, 8],)

    assert state.update(resent({"a": ([1, 2], [7])}, SamplingParams(temperature=0))) == {"a"}
    assert state.requests["a"].block_ids == ([1],)


def test_keeps_unscheduled_until_preempted(state: State) -> None:
    """A request a step skips keeps its slot and its pooling state; preemption frees both."""
    step = resent({"a": ([1, 2], []), "b": ([1, 2], [])}, SamplingParams(temperature=0))
    for new in step.scheduled_new_reqs:
        new.sampling_params, new.pooling_params = None, PoolingParams(task="embed")
    _ = state.update(step)
    batch, slot = state.batch, state.batch.req_id_to_index["a"]
    chunk = torch.ones(2, 4)
    batch.pooling_states[slot].hidden_states_cache.append(chunk)

    assert state.update(schedule(state, {}, {"b": 0}, {})) == set()
    assert batch.req_ids == ["b"] and batch.req_id_to_index["a"] == slot
    assert batch.pooling_states[slot].hidden_states_cache == [chunk]

    preempting = replace(schedule(state, {}, {"b": 0}, {}), preempted_req_ids={"a"})
    assert state.update(preempting) == {"a"}
    assert "a" not in state.requests and "a" not in batch.req_id_to_index
    assert slot not in batch.pooling_states


def test_continues_stream(state: State) -> None:
    """A seeded request draws the same token after preemption as an equal request that ran on."""
    params = SamplingParams(temperature=1, seed=7)

    def sampled(step: SchedulerOutput) -> dict[str, int]:
        """Each scheduled request's token, drawn from even scores, so that it is the random
        stream's alone."""
        _ = state.update(step)
        even = {req_id: torch.zeros(32) for req_id in step.num_scheduled_tokens}
        drawn, _, _ = Sampling().draw(even, state.batch)
        return {req_id: tokens[0] for req_id, tokens in drawn.items()}

    first = sampled(resent({"a": ([1, 2], []), "b": ([1, 2], [])}, params))
    for req_id, token in first.items():
        state.extend(state.requests[req_id], [token])
    ran_on = sampled(replace(schedule(state, {}, {"b": 1}, {}), preempted_req_ids={"a"}))["b"]

    resumed = sampled(resent({"a": ([1, 2], [first["a"]])}, params))["a"]

    assert first["a"] != ran_on
    assert resumed == ran_on


def test_scores_prompt(state: State) -> None:
    """The first output reports each row's requested token scores from the named prompt row onward,
    none where -1 pads the request."""
    asked = np.array([[3, 5], [2, -1]], dtype=np.int32)
    params = SamplingParams(temperature=0, prompt_logprob_token_ids=asked, prompt_logprob_start=1)
    _ = state.update(resent({"a": ([1, 2, 3, 4], [])}, params))
    # Each prompt row but the last scores the vocabulary differently.
    rows = torch.arange(32, dtype=torch.float32) * torch.arange(1, 4, dtype=torch.float32)[:, None]
    for position, scores in enumerate(rows):
        state.record(state.requests["a"], position, scores[None], "raw_logprobs")

    output = state.report({"a": [7]})

    first, second = rows[1:].log_softmax(-1)
    expected = torch.stack([first[[3, 5]], torch.stack([second[2], torch.tensor(-torch.inf)])])
    assert torch.equal(output.prompt_token_id_logprobs_dict["a"], expected)


def test_omits_cached(state: State) -> None:
    """A prefix hit past the requested start omits prompt scores, as vLLM does."""
    params = SamplingParams(
        temperature=0,
        prompt_logprob_token_ids=np.array([[3, 5], [3, 5]], dtype=np.int32),
        prompt_logprob_start=1,
        skip_reading_prefix_cache=False,
    )
    step = resent({"a": ([1, 2, 3, 4], [])}, params)
    step.scheduled_new_reqs[0].num_computed_tokens = 2
    _ = state.update(step)

    output = state.report({"a": [7]})

    assert output.prompt_token_id_logprobs_dict == {}


@pytest.mark.parametrize("resend", [True, False], ids=["new", "cached"])
def test_restores_draw(state: State, resend: bool) -> None:
    """A scheduler rollback repeats the random draw at the dropped logical position."""
    params = SamplingParams(temperature=1, seed=7)
    step = resent({"a": ([1, 2], [])}, params)
    _ = state.update(step)
    first, _, _ = Sampling().draw({"a": torch.zeros(32)}, state.batch)
    _ = state.report(first)
    step = resent({"a": ([1, 2], [])}, params) if resend else schedule(state, {}, {"a": 0}, {})

    _ = state.update(step)
    resumed, _, _ = Sampling().draw({"a": torch.zeros(32)}, state.batch)

    assert resumed == first


def test_restores_pending(state: State) -> None:
    """Rollback repeats the draws past the outputs the scheduler confirms."""
    params = SamplingParams(temperature=1, seed=7)
    step = resent({"a": ([1, 2], [])}, params)
    _ = state.update(step)
    expected = []
    for _ in range(3):
        drawn, _, _ = Sampling().draw({"a": torch.zeros(32)}, state.batch)
        state.report(drawn)
        expected.extend(drawn["a"])

    _ = state.update(resent({"a": ([1, 2], expected[:1])}, params))
    resumed = []
    for _ in range(2):
        drawn, _, _ = Sampling().draw({"a": torch.zeros(32)}, state.batch)
        state.report(drawn)
        resumed.extend(drawn["a"])
    assert resumed == expected[1:]
