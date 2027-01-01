import json
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from vllm import SamplingParams
from vllm.v1.core.sched.output import CachedRequestData, NewRequestData, SchedulerOutput
from vllm.v1.sample.sampler import Sampler
from vllm.v1.worker.gpu_input_batch import InputBatch

import furiosa_opt_models as engine
from furiosa_opt_vllm.decoder import inputs
from furiosa_opt_vllm.decoder.inputs import Rows, State, Step, partition_calls
from furiosa_opt_vllm.decoder.runner import draw
from furiosa_opt_vllm.decoder.sampling import Sampling


@pytest.fixture
def state() -> State:
    """No requests yet, in a batch of two rows."""
    return State(
        InputBatch(
            max_num_reqs=2,
            max_model_len=16,
            max_num_batched_tokens=8,
            device=torch.device("cpu"),
            vocab_size=32,
            block_sizes=[4],
            kernel_block_sizes=[4],
            max_num_blocks_per_req=[4],
        )
    )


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
            )
            for req_id, prompt in new.items()
        ],
        scheduled_cached_reqs=CachedRequestData(
            req_ids=list(cached),
            resumed_req_ids=set(),
            new_token_ids=[],
            all_token_ids={},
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
        num_common_prefix_blocks=[0],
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
    """A step in which vLLM's V2 scheduler sends each request in full: its prompt, then the tokens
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
        num_common_prefix_blocks=[0],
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


@pytest.mark.parametrize("resumed", [False, True], ids=["decode-appends", "resume-replaces"])
def test_retires_requests_whose_blocks_are_replaced(state: State, resumed: bool) -> None:
    """A decode appends blocks to a request's table; a resume replaces the table, which caches keyed
    by request ID must forget."""
    _ = state.update(schedule(state, {"a": [1, 2]}, {}, {}))
    step = schedule(state, {}, {"a": 0}, {})
    step.scheduled_cached_reqs.new_block_ids = [([7, 8],)]
    if resumed:
        step.scheduled_cached_reqs.resumed_req_ids = {"a"}

    retired = state.update(step)

    assert state.requests["a"].block_ids == (([7, 8] if resumed else [0, 7, 8]),)
    assert retired == ({"a"} if resumed else set())


def test_continues_stream(state: State) -> None:
    """A seeded request draws the same token after preemption as an equal request that ran on."""
    params = SamplingParams(temperature=1, seed=7)

    def sampled(step: SchedulerOutput) -> dict[str, int]:
        """Each scheduled request's token, drawn from even scores, so that it is the random
        stream's alone."""
        _ = state.update(step)
        even = {req_id: [torch.zeros(32)] for req_id in step.num_scheduled_tokens}
        drawn, _, _ = draw(Sampling(Sampler()), state, even, step, None)
        return {req_id: tokens[0] for req_id, tokens in drawn.items()}

    first = sampled(resent({"a": ([1, 2], []), "b": ([1, 2], [])}, params))
    for req_id, token in first.items():
        state.extend(state.requests[req_id], [token])
    ran_on = sampled(replace(schedule(state, {}, {"b": 1}, {}), preempted_req_ids={"a"}))["b"]

    resumed = sampled(resent({"a": ([1, 2], [first["a"]])}, params))["a"]

    assert first["a"] != ran_on
    assert resumed == ran_on


def test_scores_prompt(state: State) -> None:
    """The first output reports requested token scores from the named prompt row onward."""
    params = SamplingParams(temperature=0, prompt_logprob_token_ids=[3, 5], prompt_logprob_start=1)
    _ = state.update(resent({"a": ([1, 2, 3, 4], [])}, params))
    # Each prompt row but the last scores the vocabulary differently.
    rows = torch.arange(32, dtype=torch.float32) * torch.arange(1, 4, dtype=torch.float32)[:, None]
    for position, scores in enumerate(rows):
        state.record(state.requests["a"], position, scores[None], "raw_logprobs")

    output = state.report({"a": [7]})

    expected = rows[1:].log_softmax(-1)[:, [3, 5]]
    assert torch.equal(output.prompt_token_id_logprobs_dict["a"], expected)


def test_omits_cached(state: State) -> None:
    """A prefix hit past the requested start omits prompt scores, as vLLM does."""
    params = SamplingParams(
        temperature=0,
        prompt_logprob_token_ids=[3, 5],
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
    first, _, _ = draw(Sampling(Sampler()), state, {"a": [torch.zeros(32)]}, step, None)
    _ = state.report(first)
    step = resent({"a": ([1, 2], [])}, params) if resend else schedule(state, {}, {"a": 0}, {})

    _ = state.update(step)
    resumed, _, _ = draw(Sampling(Sampler()), state, {"a": [torch.zeros(32)]}, step, None)

    assert resumed == first


def test_restores_pending(state: State) -> None:
    """Rollback repeats outstanding draws; scheduler confirmation and completion release them."""
    params = SamplingParams(temperature=1, seed=7)
    step = resent({"a": ([1, 2], [])}, params)
    _ = state.update(step)
    expected = []
    for _ in range(3):
        drawn, _, _ = draw(Sampling(Sampler()), state, {"a": [torch.zeros(32)]}, step, None)
        state.report(drawn)
        expected.extend(drawn["a"])

    _ = state.update(resent({"a": ([1, 2], expected[:1])}, params))
    resumed = []
    for _ in range(2):
        drawn, _, _ = draw(Sampling(Sampler()), state, {"a": [torch.zeros(32)]}, step, None)
        state.report(drawn)
        resumed.extend(drawn["a"])
    assert resumed == expected[1:]
    _ = state.update(schedule(state, {}, {"a": 3}, {}))
    assert state.draws == {}
    _ = state.update(replace(SchedulerOutput.make_empty(), finished_req_ids={"a"}))
    assert state.requests == {} and state.draws == {}


@pytest.fixture
def spec(served: Path) -> engine.decoder.Spec:
    """The decoder's limits from its checkpoint config, without loading weights or a device."""
    config = json.loads((served / "config.json").read_text())
    return engine.CausalLM(engine.Checkpoint({"config.json": config}, {})).spec


def test_partitions_a_step_into_calls(spec: engine.decoder.Spec) -> None:
    """Calls run every supplied position once and in order, within a call's rows and prompts."""
    assert list(partition_calls({}, spec, {})) == []
    (cache,) = spec.cache
    count = spec.rows
    blocks = {"a": [list(range(-(-(count + 1) // cache.block_size)))], "b": [[count + 1]]}
    assert list(partition_calls({"a": range(count + 1), "b": range(1)}, spec, blocks)) == [
        Rows(["a"] * count, list(range(count))),
        Rows(["a", "b"], [count, 0]),
    ]
    assert spec.prompt_slots is not None
    prompts = {str(i): range(2) for i in range(spec.prompt_slots + 1)}
    blocks = {req_id: [[i]] for i, req_id in enumerate(prompts)}
    assert list(partition_calls(prompts, spec, blocks)) == [
        Rows(
            [str(i) for i in range(spec.prompt_slots) for _ in range(2)],
            [0, 1] * spec.prompt_slots,
        ),
        Rows([str(spec.prompt_slots)] * 2, [0, 1]),
    ]


def test_serializes_conflicting_page_accesses_in_framework_order(
    spec: engine.decoder.Spec,
) -> None:
    """Conflicting page accesses use separate calls without reordering scheduled rows."""
    (cache,) = spec.cache
    count = cache.block_size
    assert list(
        partition_calls(
            {"first": range(count), "second": range(count, count + 1)},
            spec,
            {"first": [[0]], "second": [[0, 1]]},
        )
    ) == [Rows(["first"] * count, list(range(count))), Rows(["second"], [count])]


def test_passes_a_step_to_one_primitive_batch_bridge(monkeypatch: pytest.MonkeyPatch) -> None:
    """Partitioning uses only cache pages through each request's scheduled end."""
    spec = SimpleNamespace(
        cache=[SimpleNamespace(block_size=4), SimpleNamespace(block_size=2)]
    )
    calls = []

    def partition(given, sequences):
        assert given is spec
        calls.append(sequences)
        return [range(2), range(2, 3)]

    def unexpected(*args, **kwargs):
        raise AssertionError("partitioning constructed a native sequence or table")

    monkeypatch.setattr(inputs, "partition_paged", partition)
    monkeypatch.setattr(engine.decoder, "Sequence", unexpected)
    monkeypatch.setattr(engine.decoder.cache, "Table", None)
    assert list(
        partition_calls(
            {"empty": range(0), "a": range(4, 6), "b": range(2, 3)},
            spec,
            {"a": [[7, 9, 10], [3, 4, 5, 6]], "b": [[1, 2], [6, 8, 10]]},
        )
    ) == [Rows(["a", "a"], [4, 5]), Rows(["b"], [2])]
    assert calls == [[(2, 4, [[7, 9], [3, 4, 5]]), (1, 2, [[1], [6, 8]])]]


def test_prepares_one_call_from_primitive_sequences(monkeypatch: pytest.MonkeyPatch) -> None:
    """One preparation bridge preserves rows, cache groups, Keep ranges and adapters."""
    device, adapter, metadata, operand, output = (object() for _ in range(5))
    requests = {
        "a": SimpleNamespace(block_ids=[[7, 9, 10], [3, 4, 5, 6]], num_computed_tokens=4),
        "b": SimpleNamespace(block_ids=[[1, 2], [6, 8, 10]], num_computed_tokens=2),
    }
    calls = []

    def prepare(given, placed, sequences, caches):
        assert given is model and placed is device and caches == [cache]
        calls.append(sequences)
        return metadata

    def forward(given, tokens, packed, caches):
        assert given is device and tokens is operand and packed is metadata and caches == [cache]
        return output

    model, cache = SimpleNamespace(forward=forward), object()
    step = Step(
        SimpleNamespace(
            active=model,
            device=device,
            model=SimpleNamespace(
                spec=SimpleNamespace(
                    cache=[SimpleNamespace(block_size=4), SimpleNamespace(block_size=2)]
                )
            ),
        ),
        [cache],
        {"a": adapter},
        SimpleNamespace(requests=requests),
        None,
    )
    monkeypatch.setattr(inputs, "prepare_paged", prepare)
    monkeypatch.setattr(Step, "operand", lambda self, rows: operand)
    monkeypatch.setattr(engine.decoder, "Input", SimpleNamespace(ids=lambda tokens: tokens))
    monkeypatch.setattr(engine.decoder, "Sequence", None)
    monkeypatch.setattr(engine.decoder.cache, "Table", None)
    assert step.run(Rows(["a", "a", "b"], [4, 5, 2]), [False, True, True]) is output
    assert calls == [
        [
            (2, 4, [[7, 9], [3, 4, 5]], engine.decoder.Keep.Range(1, 2), adapter),
            (1, 2, [[1], [6, 8]], engine.decoder.Keep.Range(0, 1), None),
        ]
    ]
    assert [request.num_computed_tokens for request in requests.values()] == [6, 3]


def test_uploads_ids_through_one_bridge(monkeypatch: pytest.MonkeyPatch) -> None:
    """The adapter delegates validation and upload together without intermediate native tensors."""
    device, output = object(), object()
    calls = []

    def upload(ids, vocabulary, given):
        calls.append((ids, vocabulary, given))
        return output

    monkeypatch.setattr(inputs, "upload_token_ids", upload)
    monkeypatch.setattr(engine, "Tensor", None)
    assert inputs.upload([1, 3], 4, device) is output
    assert calls == [([1, 3], 4, device)]
