import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Literal, assert_never

import numpy as np
import pytest
import torch
from vllm import SamplingParams
from vllm.config.model import LogprobsMode
from vllm.engine.arg_utils import EngineArgs
from vllm.v1.core.sched.output import GrammarOutput, SchedulerOutput
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.sample.logits_processor import BUILTIN_LOGITS_PROCESSORS, LogitsProcessors
from vllm.v1.sample.ops.topk_topp_sampler import random_sample
from vllm.v1.sample.rejection_sampler import RejectionSampler
from vllm.v1.sample.sampler import Sampler
from vllm.v1.spec_decode.metadata import SpecDecodeMetadata
from vllm.v1.spec_decode.ngram_proposer import NgramProposer
from vllm.v1.watermarking import create_watermarker
from vllm.v1.watermarking.watermarker import RandomSampler
from vllm.v1.worker.gpu_input_batch import CachedRequestState, InputBatch

import furiosa_opt_engine as engine
from furiosa_opt_vllm.additional import Section
from furiosa_opt_vllm.admission import speculative
from furiosa_opt_vllm.generation import draw, greedy, report, request_sampler, sample
from furiosa_opt_vllm.runner import DeviceLogit, Logits, Runner
from furiosa_opt_vllm.selection import Sampling, Speculation, accepted, choose


@pytest.mark.parametrize(
    ("params", "expected"),
    [
        (SamplingParams(temperature=0), True),
        (SamplingParams(temperature=1), False),
        (SamplingParams(temperature=0, logprobs=1), False),
        (SamplingParams(temperature=0, prompt_logprobs=1), False),
        (SamplingParams(temperature=0, repetition_penalty=1.1), False),
        (SamplingParams(temperature=0, allowed_token_ids=[1, 2]), False),
        (SamplingParams(temperature=0, logit_bias={1: 1}), False),
        (SamplingParams(temperature=0, trace_decode_token_ids=[1]), False),
        (SamplingParams(temperature=0, prompt_logprob_token_ids=[1]), False),
    ],
)
def test_requires_unmodified(params: SamplingParams, expected: bool) -> None:
    """Only unmodified greedy requests may bypass the host sampler."""
    assert greedy(params) is expected


def admitted(
    req_id: str, prompt: list[int], params: SamplingParams, *, generated: Sequence[int] = ()
) -> CachedRequestState:
    """The runner's state of a request vLLM just scheduled."""
    return CachedRequestState(
        req_id=req_id,
        prompt_token_ids=prompt,
        mm_features=[],
        sampling_params=params,
        generator=None if params.seed is None else torch.Generator().manual_seed(params.seed),
        block_ids=([0],),
        num_computed_tokens=len(prompt) + len(generated) if generated else 0,
        output_token_ids=list(generated),
    )


def batch(
    requests: Sequence[CachedRequestState],
    drafts: Mapping[str, list[int]] | None = None,
    *,
    vocabulary: int = 8,
    processors: LogitsProcessors | None = None,
) -> InputBatch:
    """vLLM's batch of `requests` in order, each with the `drafts` vLLM schedules for it."""
    batch = InputBatch(
        max_num_reqs=max(len(requests), 2),
        max_model_len=16,
        max_num_batched_tokens=8,
        device=torch.device("cpu"),
        vocab_size=vocabulary,
        block_sizes=[4],
        kernel_block_sizes=[4],
        max_num_blocks_per_req=[4],
        num_spec_tokens=2,
        logitsprocs_need_output_token_ids=True,
        logitsprocs=processors,
    )
    for request in requests:
        _ = batch.add_request(request)
        batch.update_req_spec_token_ids(request, dict(drafts or {}))
    batch.refresh_metadata()
    return batch


def certain(tokens: Sequence[int]) -> torch.Tensor:
    """Logits rows of an 8-token vocabulary, each giving all its probability to its token."""
    logits = torch.full((len(tokens), 8), float("-inf"))
    logits[torch.arange(len(tokens)), torch.tensor(tokens)] = 0
    return logits


@pytest.fixture
def speculation(served: Path) -> Speculation:
    """vLLM's rejection sampler, beside an ngram proposer that these tests leave idle."""
    config = EngineArgs(
        model=str(served),
        dtype="bfloat16",
        skip_tokenizer_init=True,
        max_model_len=16,
        speculative_config={"method": "ngram", "num_speculative_tokens": 2},
    ).create_engine_config()
    return Speculation(RejectionSampler(Sampler()), NgramProposer(config))


@pytest.mark.usefixtures("platform_env")
def test_keeps_drafts(speculation: Speculation) -> None:
    """Rejection keeps matching drafts and replaces the first mismatch with its sampled token."""
    params = SamplingParams(temperature=0.7)
    drafted = batch([admitted("a", [1, 2], params), admitted("b", [3], params)], {"a": [1, 7]})
    # Request a's rows for its two drafts and the token after them, then request b's row.
    drawn, _ = speculation.sample(certain([1, 2, 3, 4]), [3, 1], drafted)
    assert drawn == [[1, 2], [4]]


@pytest.mark.usefixtures("platform_env")
def test_scores_tokens(speculation: Speculation) -> None:
    """Each kept token's logprob is its own, from the row that sampled it."""
    params = SamplingParams(temperature=0.7, logprobs=0)
    drafted = batch([admitted("a", [1, 2], params), admitted("b", [3], params)], {"a": [1, 7]})
    _, logprobs = speculation.sample(certain([1, 2, 3, 4]), [3, 1], drafted)
    assert logprobs is not None
    assert np.array_equal(logprobs.logprob_token_ids, [[1], [2], [4]])
    assert np.array_equal(logprobs.logprobs, [[0.0], [0.0], [0.0]])
    assert logprobs.cu_num_generated_tokens == [0, 2, 3]


@pytest.mark.usefixtures("platform_env")
def test_reports_order(served: Path) -> None:
    """Step output preserves request order and extends only live requests."""
    runner = Runner(
        EngineArgs(
            model=str(served), dtype="bfloat16", skip_tokenizer_init=True
        ).create_engine_config()
    )
    live = admitted("live", [1, 2], SamplingParams(temperature=0))
    live.output_token_ids.append(3)
    runner.input_batch = batch([live], {})
    runner.requests["live"] = live
    output = report(runner, {"live": [7], "gone": [9], "idle": []}, None, None)
    assert output.sampled_token_ids == [[7], [9], []]
    assert live.output_token_ids == [3, 7]


@pytest.mark.usefixtures("platform_env")
@pytest.mark.parametrize("variant", ["plain", "rejection", "dual-key"])
def test_matches_fp64(variant: Literal["plain", "rejection", "dual-key"], served: Path) -> None:
    """Seeded draws match vLLM's float64 exponential-race reference."""
    config = EngineArgs(
        model=str(served),
        dtype="bfloat16",
        skip_tokenizer_init=True,
        use_fp64_gumbel=True,
        speculative_config={"method": "ngram", "num_speculative_tokens": 2}
        if variant == "rejection"
        else None,
        watermark_config={"key": 7, "algorithm": "dual_key_gumbel", "alpha": 0.4419158997424826}
        if variant == "dual-key"
        else None,
    ).create_engine_config()
    from furiosa_opt_vllm.replay import Replay

    params = SamplingParams(temperature=1, seed=0 if variant == "plain" else 1)
    requests = [admitted("a", [1], params, generated=[0])]
    drafted = batch(requests, {})
    selection = choose(config, speculative(config, Section.parse(config)), None, {"a": requests[0]})
    logits = (
        torch.empty(8, dtype=torch.float64)
        .exponential_(generator=torch.Generator().manual_seed(0))
        .log()
        .float()[None]
    )
    if variant == "dual-key":
        logits = torch.arange(8, dtype=torch.float32)[None] / 8
    generator = torch.Generator().manual_seed(params.seed)
    reference = random_sample(logits.softmax(-1), {0: generator}, True)
    if config.watermark_config is not None:

        class Reference(RandomSampler):
            def __call__(self, logits: torch.Tensor) -> torch.Tensor:
                return random_sample(logits.softmax(-1), {0: generator}, True)

        reference = (
            create_watermarker(config.watermark_config)
            .sample(
                logits,
                torch.tensor([[-1, -1, -1, 0]]),
                Reference(torch.tensor([0]), torch.ones(1), torch.zeros(1), torch.zeros(1), True),
            )
            .token_ids
        )
    match selection:
        case Speculation():
            # A zero-probability draft must recover a token, never emit the bonus token.
            logits = torch.tensor(
                [
                    -0.37614334,
                    -0.33671010,
                    -0.91682160,
                    0.23631993,
                    -0.72290897,
                    -2.36353111,
                    -2.07986927,
                    -math.inf,
                ]
            ).repeat(2, 1)
            drafted = batch(requests, {"a": [7]})
            reference = (
                RejectionSampler(Sampler(use_fp64_gumbel=True))
                .forward(
                    SpecDecodeMetadata.make_dummy([[7]], torch.device("cpu")),
                    None,
                    logits.clone(),
                    batch([admitted("a", [1], params)], {"a": [7]}).sampling_metadata,
                )
                .sampled_token_ids
            )
            assert reference[0, 0] != 7 and reference[0, 1] == -1
            reference = reference[:, 0]
            tokens, _ = selection.sample(logits.clone(), [2], drafted)
        case Sampling():
            tokens, _, _ = selection.sample(logits.clone(), drafted, Replay({}, None))
        case unreachable:
            assert_never(unreachable)
    assert tokens == reference[:, None].tolist(), (tokens, reference.tolist())


def test_tokens_match_logits() -> None:
    """Greedy rejection keeps each draft's token while it matches, then the first that differs."""
    # No draft, all drafts accepted, a mismatch, and a placeholder that rejection refuses.
    targets = [[5], [1, 2, 3, 4], [1, 2, 3, 4], [6, 7, 8]]
    drafts = [[], [1, 2, 3], [1, 9, 3], [-1, 7]]
    assert [accepted(t, d) for t, d in zip(targets, drafts, strict=True)] == [
        [5],
        [1, 2, 3, 4],
        [1, 2],
        [6],
    ]


def step(
    checkpoint: Path, requests: Sequence[CachedRequestState], mode: LogprobsMode, masks: bool
) -> Runner:
    """A pending step scores only its first request, with optional V2 sampling masks."""
    runner = Runner(
        EngineArgs(
            model=str(checkpoint),
            dtype="bfloat16",
            skip_tokenizer_init=True,
            logprobs_mode=mode,
            return_sampling_mask=masks,
        ).create_engine_config()
    )
    runner.selection = Sampling(Sampler(logprobs_mode=mode))
    runner.input_batch = batch(requests, {})
    runner.requests = {request.req_id: request for request in requests}
    scores = torch.full((runner.vllm_config.model_config.get_vocab_size(),), -math.inf)
    scores[:8] = torch.arange(8)
    runner.pending = (SchedulerOutput.make_empty(), Logits({requests[0].req_id: [scores]}))
    return runner


@pytest.mark.usefixtures("platform_env")
def test_scores_trace(served: Path) -> None:
    """Trace replay reports the forced token's logprob and rank at its generated position."""
    traced = admitted(
        "traced", [1], SamplingParams(temperature=0, logprobs=1, trace_decode_token_ids=[5, 6])
    )
    traced.output_token_ids.append(5)
    runner = step(served, [traced], "raw_logprobs", masks=False)

    output = sample(runner, None)

    assert isinstance(output, ModelRunnerOutput) and output.logprobs is not None
    distribution = torch.arange(8, dtype=torch.float32).log_softmax(0)
    assert output.sampled_token_ids == [[6]]
    assert output.logprobs.logprob_token_ids[0].tolist() == [6, 7]
    assert output.logprobs.logprobs[0][0] == pytest.approx(float(distribution[6]))
    assert output.logprobs.sampled_token_ranks[0] == int((distribution >= distribution[6]).sum())


@pytest.mark.usefixtures("platform_env")
def test_reports_support(served: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Sampling masks report top-k support for sampled requests and nothing for idle requests."""
    monkeypatch.setenv("VLLM_USE_V2_MODEL_RUNNER", "1")
    params = SamplingParams(temperature=1, top_k=3, seed=1)
    drawing, waiting = admitted("drawing", [1], params), admitted("waiting", [1], params)
    runner = step(served, [drawing, waiting], "processed_logprobs", masks=True)

    output = sample(runner, None)

    assert isinstance(output, ModelRunnerOutput) and output.sampling_masks is not None
    assert output.sampling_masks.to_nested_list() == [[5, 6, 7], []]


def _routing_runner(requests):
    return SimpleNamespace(
        selection=Sampling(Sampler()),
        pooler=None,
        vllm_config=SimpleNamespace(
            model_config=SimpleNamespace(
                get_vocab_size=lambda: 8, return_sampling_mask=False, logits_processors=None
            )
        ),
        requests={request.req_id: request for request in requests},
        draws={},
        rust_samplers={},
        rust_draws={},
        input_batch=batch(requests),
    )


def _device_readback(monkeypatch, sources):
    monkeypatch.setattr(
        engine.decoder,
        "read_outputs",
        lambda submissions: [sources[submission] for submission in submissions],
    )

    def sample_hbm(samplers, submissions, *, rows=None, snapshots=False, **_options):
        selected = (
            rows
            if rows is not None
            else [
                (index, row)
                for index, submission in enumerate(submissions)
                for row in range(len(sources[submission]))
            ]
        )
        logits = [sources[submissions[index]][row] for index, row in selected]
        return engine.sampling.sample_batch(samplers, logits, snapshots=snapshots)

    monkeypatch.setattr(engine.sampling, "sample_hbm_batch", sample_hbm)


@pytest.mark.parametrize("mixed", [False, True], ids=["host", "mixed"])
def test_grammar_forbids_unique_max_on_host_and_mixed_routes(monkeypatch, mixed):
    first = admitted("first", [7], SamplingParams(temperature=0))
    second = admitted("second", [7], SamplingParams(temperature=0))
    ordinary = admitted("ordinary", [7], SamplingParams(temperature=0))
    runner = _routing_runner([second, ordinary, first] if mixed else [second, first])
    for request in [first, second]:
        runner.rust_samplers[request.req_id] = engine.sampling.LogitsSampler(request.req_id, 0, [7])
    # The real upstream adapter must align masks in a different order from framework rows.
    logits = np.full(8, -np.inf, dtype=np.float32)
    logits[1], logits[3], logits[5] = 100.0, 2.0, 1.0
    source = object()
    other = np.full(8, -np.inf, dtype=np.float32)
    other[6] = 10.0
    _device_readback(monkeypatch, {source: other[None]})
    values = {
        "first": [torch.from_numpy(logits.copy())],
        "second": [torch.from_numpy(logits.copy())],
    }
    if mixed:
        values["ordinary"] = [DeviceLogit(source, 0)]
    grammar = GrammarOutput(
        structured_output_request_ids=["first", "second"],
        grammar_bitmask=np.array([[1 << 3], [1 << 5]], dtype=np.int32),
    )
    emitted, _, _ = draw(runner, values, SchedulerOutput.make_empty(), grammar)
    assert emitted["first"] == [3] and emitted["second"] == [5]
    if mixed:
        assert emitted["ordinary"] == [6]


def _inactive_processors(count):
    config = SimpleNamespace(scheduler_config=SimpleNamespace(max_num_seqs=count))
    return LogitsProcessors(
        processor(config, torch.device("cpu"), False) for processor in BUILTIN_LOGITS_PROCESSORS
    )


def test_mixed_routing_maps_distinct_host_device_rows_and_histories(monkeypatch):
    requests = [
        admitted(name, [7], SamplingParams(temperature=0, frequency_penalty=1))
        for name in ["a", "c"]
    ]
    a, c = requests
    scored = admitted("scored", [7], SamplingParams(temperature=0, logprobs=1))
    runner = _routing_runner([c, scored, a])
    runner.input_batch = batch([c, scored, a], processors=_inactive_processors(3))
    runner.rust_samplers["c"] = engine.sampling.LogitsSampler("c", 0, [7], frequency_penalty=1)
    source = object()
    a_values = np.full(8, -np.inf, dtype=np.float32)
    a_values[6] = 10
    c_values = np.full(8, -np.inf, dtype=np.float32)
    c_values[4] = 10
    scored_values = np.full(8, -np.inf, dtype=np.float32)
    scored_values[2] = 10
    sources = {source: np.stack([scored_values, a_values])}
    _device_readback(monkeypatch, sources)
    forward = runner.selection.sampler.forward
    framework_rows = []

    def fallback(values, metadata):
        framework_rows.append((values.shape[0], int(values.argmax(1)[0])))
        return forward(values, metadata)

    monkeypatch.setattr(runner.selection.sampler, "forward", fallback)
    values = {
        "a": [DeviceLogit(source, 1)],
        "c": [torch.from_numpy(c_values)],
        "scored": [DeviceLogit(source, 0)],
    }
    emitted, logprobs, _ = draw(runner, values, SchedulerOutput.make_empty(), None)
    assert list(emitted) == ["c", "scored", "a"]
    assert emitted == {"c": [4], "scored": [2], "a": [6]}
    assert logprobs is not None and int(logprobs.logprob_token_ids[1, 0]) == 2
    for request in [a, c, scored]:
        request.output_token_ids.extend(emitted[request.req_id])
    a_values[6], a_values[5] = 2, 1.5
    c_values[4], c_values[3] = 2, 1.5
    sources[source] = np.stack([scored_values, a_values])
    runner.input_batch = batch([a, c, scored], processors=_inactive_processors(3))
    emitted, logprobs, _ = draw(runner, values, SchedulerOutput.make_empty(), None)
    assert emitted == {"a": [5], "c": [3], "scored": [2]}
    assert logprobs is not None and int(logprobs.logprob_token_ids[2, 0]) == 2
    assert framework_rows == [(1, 2), (1, 2)]


ACTIVE_POLICIES = pytest.mark.parametrize(
    ("settings", "expected"),
    [
        ({"temperature": 0, "logit_bias": {3: 10}}, 3),
        ({"temperature": 1, "seed": 37, "min_p": 1}, 2),
        ({"temperature": 0, "min_tokens": 2, "stop_token_ids": [2]}, 3),
    ],
    ids=["logit-bias", "min-p", "min-tokens"],
)


@ACTIVE_POLICIES
def test_native_active_policies_match_framework(monkeypatch, settings, expected):
    """Native and independent framework sampling honor policies that constrain the winner."""
    logits = torch.full((8,), -math.inf)
    logits[2], logits[3] = 2.0, 1.0
    outputs = []
    framework_rows = []
    for name, options in [("native", settings), ("framework", settings | {"logprobs": 1})]:
        request = admitted(name, [7], SamplingParams(**options))
        runner = _routing_runner([request])
        runner.input_batch = batch([request], processors=_inactive_processors(1))
        if name == "native":
            _ = request_sampler(runner, name)
        forward = runner.selection.sampler.forward

        def fallback(values, metadata, forward=forward):
            framework_rows.append(values.shape[0])
            return forward(values, metadata)

        monkeypatch.setattr(runner.selection.sampler, "forward", fallback)
        emitted, _, _ = draw(runner, {name: [logits.clone()]}, SchedulerOutput.make_empty(), None)
        outputs.append(emitted[name])
    assert outputs == [[expected], [expected]]
    assert framework_rows == [1]


@ACTIVE_POLICIES
def test_mixed_active_policies_keep_framework_rows_at_original_indexes(
    monkeypatch, settings, expected
):
    native = admitted("native", [7], SamplingParams(temperature=0))
    scored = admitted("scored", [7], SamplingParams(**settings, logprobs=1))
    runner = _routing_runner([native, scored])
    runner.input_batch = batch([native, scored], processors=_inactive_processors(2))
    source = object()
    _device_readback(monkeypatch, {source: certain([6]).numpy()})
    logits = torch.full((8,), -math.inf)
    logits[2], logits[3] = 2.0, 1.0
    forward = runner.selection.sampler.forward
    framework_rows = []

    def fallback(values, metadata):
        framework_rows.append(values.shape[0])
        # Active policy state belongs to scored's original row 1, not compacted row 0.
        assert metadata is runner.input_batch.sampling_metadata
        return forward(values, metadata)

    monkeypatch.setattr(runner.selection.sampler, "forward", fallback)
    emitted, logprobs, _ = draw(
        runner,
        {"native": [DeviceLogit(source, 0)], "scored": [logits]},
        SchedulerOutput.make_empty(),
        None,
    )
    assert emitted == {"native": [6], "scored": [expected]}
    assert logprobs is not None and int(logprobs.logprob_token_ids[1, 0]) == expected
    assert framework_rows == [2]


def test_mixed_fallback_projects_random_greedy_metadata_and_logprobs(monkeypatch):
    native = admitted("native", [7], SamplingParams(temperature=0))
    random = admitted(
        "random",
        [6, 7],
        SamplingParams(temperature=0.7, seed=37, frequency_penalty=0.2, logprobs=1),
    )
    greedy = admitted(
        "greedy", [5], SamplingParams(temperature=0, repetition_penalty=1.1, logprobs=1)
    )
    runner = _routing_runner([greedy, native, random])
    source = object()
    sources = {source: certain([6]).numpy()}
    _device_readback(monkeypatch, sources)
    random_logits = torch.full((8,), -math.inf)
    random_logits[1], random_logits[3] = 0.3, 0.0
    values = {
        "native": [DeviceLogit(source, 0)],
        "random": [random_logits],
        "greedy": [certain([4])[0]],
    }
    expected_rows = []
    forward = runner.selection.sampler.forward

    def fallback(logits, metadata):
        rows = expected_rows[-1]
        random_row, greedy_row = rows.index("random"), rows.index("greedy")
        assert not metadata.all_greedy and not metadata.all_random
        assert metadata.temperature.tolist() == [
            pytest.approx(0.7) if req_id == "random" else 0.0 for req_id in rows
        ]
        assert set(metadata.generators) == {random_row}
        assert metadata.generators[random_row].initial_seed() == 37
        assert metadata.frequency_penalties[random_row] == pytest.approx(0.2)
        assert metadata.repetition_penalties[greedy_row] == pytest.approx(1.1)
        assert metadata.output_token_ids == [
            runner.requests[req_id].output_token_ids for req_id in rows
        ]
        assert int(logits[greedy_row].argmax()) == 4
        return forward(logits, metadata)

    monkeypatch.setattr(runner.selection.sampler, "forward", fallback)
    for requests in [[greedy, native, random], [random, greedy, native]]:
        runner.input_batch = batch(requests, processors=_inactive_processors(3))
        expected_rows.append([request.req_id for request in requests if request is not native])
        # Clone the exact seeded generator so the independent one-row framework draw is comparable.
        random_index = runner.input_batch.req_id_to_index["random"]
        reference = batch([random]).sampling_metadata
        reference.generators[0] = torch.Generator().set_state(
            runner.input_batch.generators[random_index].get_state()
        )
        expected = Sampler()(random_logits[None].clone(), reference).sampled_token_ids[0, 0].item()
        emitted, logprobs, _ = draw(runner, values, SchedulerOutput.make_empty(), None)
        assert list(emitted) == [request.req_id for request in requests]
        assert emitted == {"native": [6], "greedy": [4], "random": [expected]}
        assert logprobs is not None
        for req_id in ["random", "greedy"]:
            row = runner.input_batch.req_id_to_index[req_id]
            assert int(logprobs.logprob_token_ids[row, 0]) == emitted[req_id][0]
        for request in requests:
            request.output_token_ids.extend(emitted[request.req_id])


@pytest.mark.parametrize("temperature", [0.0, 1.0], ids=["penalty", "rng-with-penalty"])
def test_external_token_and_later_rollback_preserve_actual_prefix_and_rng(monkeypatch, temperature):
    params = SamplingParams(temperature=temperature, seed=37, frequency_penalty=1)
    request = admitted("native", [7], params)
    runner = _routing_runner([request])
    source = object()
    certain_one = np.full(8, -np.inf, dtype=np.float32)
    certain_one[1] = 100
    sources = {source: certain_one[None]}
    _device_readback(monkeypatch, sources)
    values = {"native": [DeviceLogit(source, 0)]}
    reference = engine.sampling.LogitsSampler(
        "native", 0, [7], seed=37, temperature=temperature, frequency_penalty=1
    )

    def token(sampler, logits):
        return engine.sampling.sample_batch([sampler], [logits])[0][0]

    assert token(reference, certain_one) == 1
    emitted, _, _ = draw(runner, values, SchedulerOutput.make_empty(), None)
    assert emitted["native"] == [1]
    assert "native" in runner.rust_draws and 0 in runner.rust_draws["native"]
    request.output_token_ids.extend(emitted["native"])
    params.trace_decode_token_ids = [1, 0]
    runner.input_batch = batch([request])
    assert token(reference, certain_one) == 1
    emitted, _, _ = draw(runner, values, SchedulerOutput.make_empty(), None)
    assert emitted["native"] == [0]
    request.output_token_ids.extend(emitted["native"])
    actual_prefix = list(request.output_token_ids)
    expected = reference.snapshot().restore(actual_prefix)
    params.trace_decode_token_ids = None
    runner.input_batch = batch([request])
    first = np.full(8, -np.inf, dtype=np.float32)
    first[:2] = [0.0, 0.5]
    sources[source] = first[None]
    emitted, _, _ = draw(runner, values, SchedulerOutput.make_empty(), None)
    restored = runner.rust_draws["native"][2].restore(actual_prefix)
    continuation = [emitted["native"][0]]
    expected_tokens = [token(expected, first)]
    assert token(restored, first) == continuation[0]
    for logits in [
        np.array([0.3, 0.0, 0.8, -np.inf, -np.inf, -np.inf, -np.inf, -np.inf], dtype=np.float32),
        np.zeros(8, dtype=np.float32),
    ]:
        actual = token(runner.rust_samplers["native"], logits)
        assert token(restored, logits) == actual
        continuation.append(actual)
        expected_tokens.append(token(expected, logits))
    assert continuation == expected_tokens
    if temperature == 0:
        assert continuation[0] == 1


def test_unseeded_native_requests_follow_server_seed_across_request_ids():
    """The server seed repeats native sampling order, independently of generated request IDs."""

    def sample(seed, suffix):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            requests = [
                admitted(f"request-{index}-{suffix}", [7], SamplingParams(temperature=1))
                for index in range(3)
            ]
            runner = _routing_runner(requests)
            samplers = [request_sampler(runner, request.req_id) for request in requests]
            logits = [np.zeros(8, dtype=np.float32) for _ in requests]
            return [engine.sampling.sample_batch(samplers, logits)[0] for _ in range(16)]

    first = sample(1, "first-server")
    assert sample(1, "restarted-server") == first
    assert sample(2, "another-seed") != first
