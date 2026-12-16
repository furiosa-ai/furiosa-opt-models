import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Literal, assert_never, cast, final

import numpy as np
import pytest
import torch
from typing_extensions import override
from vllm import SamplingParams
from vllm.config import VllmConfig
from vllm.config.model import LogprobsMode
from vllm.engine.arg_utils import EngineArgs
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.watermarking import create_watermarker
from vllm.v1.worker.cpu.gumbel import gumbel_sample
from vllm.v1.worker.cpu.sampler import CPURandomSampler
from vllm.v1.worker.gpu.sample.logits_processor import (
    LogitsContext,
    LogitsProcessor,
    LogitsProcRequestState,
)

from furiosa_opt_vllm.additional import Section
from furiosa_opt_vllm.admission import speculative
from furiosa_opt_vllm.generation import greedy, report, sample
from furiosa_opt_vllm.runner import Logits, Runner
from furiosa_opt_vllm.selection import (
    NgramProposer,
    Sampling,
    Speculation,
    SuffixDecodingProposer,
    accepted,
    choose,
)
from furiosa_opt_vllm.states import CachedRequestState, InputBatch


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
        (
            SamplingParams(temperature=0, prompt_logprob_token_ids=np.array([[1]], dtype=np.int32)),
            False,
        ),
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
        block_ids=([0],),
        num_computed_tokens=len(prompt) + len(generated) if generated else 0,
        output_token_ids=list(generated),
    )


def batch(
    requests: Sequence[CachedRequestState],
    drafts: Mapping[str, list[int]] | None = None,
    *,
    vocabulary: int = 8,
    config: VllmConfig | None = None,
    logprobs_mode: LogprobsMode | None = None,
) -> InputBatch:
    """Host batch of `requests` in order, each with the `drafts` vLLM schedules for it."""
    batch = InputBatch(
        max_num_reqs=max(len(requests), 2),
        max_model_len=16,
        vocab_size=vocabulary,
        vllm_config=config,
        logprobs_mode=logprobs_mode,
    )
    for request in requests:
        _ = batch.add_request(request)
        batch.update_req_spec_token_ids(request, dict(drafts or {}))
    return batch


def certain(tokens: Sequence[int]) -> torch.Tensor:
    """Logits rows of an 8-token vocabulary, each giving all its probability to its token."""
    logits = torch.full((len(tokens), 8), float("-inf"))
    logits[torch.arange(len(tokens)), torch.tensor(tokens)] = 0
    return logits


@pytest.fixture
def speculation(served: Path) -> Speculation:
    """Host rejection sampler, beside an ngram proposer that these tests leave idle."""
    config = EngineArgs(
        model=str(served),
        dtype="bfloat16",
        skip_tokenizer_init=True,
        max_model_len=16,
        speculative_config={"method": "ngram", "num_speculative_tokens": 2},
    ).create_engine_config()
    return Speculation(NgramProposer(config))


@pytest.mark.usefixtures("platform_env")
def test_keeps_drafts(speculation: Speculation) -> None:
    """Rejection keeps matching drafts and replaces the first mismatch with its sampled token."""
    params = SamplingParams(temperature=0.7)
    requests = [admitted("a", [1, 2], params), admitted("b", [3], params)]
    drafted = batch(requests, {"a": [1, 7]})
    # Request a's rows for its two drafts and the token after them, then request b's row.
    drawn, _ = speculation.sample(certain([1, 2, 3, 4]), [3, 1], drafted)
    assert drawn == [[1, 2], [4]]


@pytest.mark.usefixtures("platform_env")
def test_scores_tokens(speculation: Speculation) -> None:
    """Each kept token's logprob is its own, from the row that sampled it."""
    params = SamplingParams(temperature=0.7, logprobs=0)
    requests = [admitted("a", [1, 2], params), admitted("b", [3], params)]
    drafted = batch(requests, {"a": [1, 7]})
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
    seed = 0 if variant == "plain" else 1
    params = SamplingParams(temperature=1, seed=seed)
    requests = [admitted("a", [1], params, generated=[0])]
    drafted = batch(requests, {}, config=config)
    selection = choose(config, speculative(config, Section.parse(config)), None)
    logits = (
        torch.empty(8, dtype=torch.float64)
        .exponential_(generator=torch.Generator().manual_seed(0))
        .log()
        .float()[None]
    )
    if variant == "dual-key":
        logits = torch.arange(8, dtype=torch.float32)[None] / 8
    idx = torch.tensor([0], dtype=torch.int64)
    temp = torch.ones(1, dtype=torch.float32)
    seeds = torch.tensor([seed], dtype=torch.int64)
    pos = torch.tensor([1], dtype=torch.int64)
    reference = gumbel_sample(logits, idx, temp, seeds, pos, False, False, use_fp64=True)
    if config.watermark_config is not None:
        reference = (
            create_watermarker(config.watermark_config)
            .sample(
                logits,
                torch.tensor([[-1, -1, -1, 0]]),
                CPURandomSampler(idx, temp, seeds, pos, use_fp64=True),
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
            drafted = batch(requests, {"a": [7]}, config=config)
            reference = gumbel_sample(
                logits[:1], idx, temp, seeds, pos, False, False, use_fp64=True
            )
            assert int(reference[0]) != 7
            tokens, _ = selection.sample(logits.clone(), [2], drafted)
        case Sampling():
            tokens, _, _ = selection.sample(logits.clone(), drafted)
        case _:
            assert_never(selection)
    assert tokens == cast("list[list[int]]", reference[:, None].tolist()), (
        tokens,
        reference.tolist(),
    )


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
    checkpoint: Path,
    requests: Sequence[CachedRequestState],
    mode: LogprobsMode,
    masks: bool,
    *,
    trace: bool = False,
) -> Runner:
    """A pending step scores only its first request, with optional V2 sampling masks."""
    runner = Runner(
        EngineArgs(
            model=str(checkpoint),
            dtype="bfloat16",
            skip_tokenizer_init=True,
            logprobs_mode=mode,
            return_sampling_mask=masks,
            enable_trace_replay=trace,
        ).create_engine_config()
    )
    runner.requests = {request.req_id: request for request in requests}
    runner.selection = Sampling()
    vocab = runner.vllm_config.model_config.get_vocab_size()
    runner.input_batch = batch(requests, {}, vocabulary=vocab, config=runner.vllm_config)
    scores = torch.full((vocab,), -math.inf)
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
    runner = step(served, [traced], "raw_logprobs", masks=False, trace=True)

    output = sample(runner, None)

    assert isinstance(output, ModelRunnerOutput) and output.logprobs is not None
    distribution = torch.arange(8, dtype=torch.float32).log_softmax(0)
    assert output.sampled_token_ids == [[6]]
    assert output.logprobs.logprob_token_ids[0].tolist() == [6, 7]
    assert output.logprobs.logprobs[0][0] == pytest.approx(float(distribution[6]))
    assert output.logprobs.sampled_token_ranks[0] == int((distribution >= distribution[6]).sum())


@pytest.mark.usefixtures("platform_env")
def test_reports_support(served: Path) -> None:
    """Sampling masks report top-k support for sampled requests and nothing for idle requests."""
    params = SamplingParams(temperature=1, top_k=3, seed=1)
    drawing, waiting = admitted("drawing", [1], params), admitted("waiting", [1], params)
    runner = step(served, [drawing, waiting], "processed_logprobs", masks=True)

    output = sample(runner, None)

    assert isinstance(output, ModelRunnerOutput) and output.sampling_masks is not None
    assert output.sampling_masks.to_nested_list() == [[5, 6, 7], []]


@final
class _ForceToken(LogitsProcessor):
    @override
    def __init__(self, vllm_config: VllmConfig, req_states: LogitsProcRequestState) -> None:
        super().__init__(vllm_config, req_states)
        self.req_states = req_states
        self.targets: dict[int, int] = {}

    @override
    def add_request(self, req_idx: int, sampling_params: SamplingParams) -> bool:
        match sampling_params.extra_args:
            case {"target_token": int() as token}:
                self.targets[req_idx] = token
                return True
            case {"echo_first_prompt_token": True}:
                # Exercise V2 LogitsProcRequestState buffer views (.gpu/.np/.cpu).
                self.targets[req_idx] = -1
                return True
            case _:
                _ = self.targets.pop(req_idx, None)
                return False

    @override
    def apply(self, logits: torch.Tensor, ctx: LogitsContext) -> torch.Tensor:
        for row, req_idx in enumerate(cast("list[int]", ctx.expanded_idx_mapping.tolist())):
            if (token := self.targets.get(req_idx)) is None:
                continue
            if token == -1:
                assert not hasattr(self.req_states.prompt_len, "uva")
                assert int(self.req_states.prompt_len.np[req_idx]) >= 1
                assert int(self.req_states.total_len.gpu[req_idx]) >= 1
                token = int(self.req_states.all_token_ids.gpu[req_idx, 0])
            kept = logits[row, token].clone()
            _ = logits[row].fill_(-math.inf)
            logits[row, token] = kept
        return logits


@pytest.mark.usefixtures("platform_env")
def test_applies_custom_logits_processor(served: Path) -> None:
    """Custom V2 logits processors read `req_states` views and steer targeted requests."""
    config = EngineArgs(
        model=str(served),
        dtype="bfloat16",
        skip_tokenizer_init=True,
        logits_processors=[_ForceToken],
    ).create_engine_config()
    targeted = admitted("t", [1], SamplingParams(temperature=0, extra_args={"target_token": 2}))
    echo = admitted(
        "e", [4, 5], SamplingParams(temperature=0, extra_args={"echo_first_prompt_token": True})
    )
    plain = admitted("p", [1], SamplingParams(temperature=0))
    runner = Runner(config)
    runner.requests = {"t": targeted, "e": echo, "p": plain}
    runner.selection = Sampling()
    runner.input_batch = InputBatch(
        max_num_reqs=3, max_model_len=16, vocab_size=8, vllm_config=config
    )
    for req in (targeted, echo, plain):
        _ = runner.input_batch.add_request(req)
    scores = torch.arange(8, dtype=torch.float32)
    runner.pending = (
        SchedulerOutput.make_empty(),
        Logits({"t": [scores], "e": [scores], "p": [scores]}),
    )

    output = sample(runner, None)

    assert isinstance(output, ModelRunnerOutput)
    assert output.sampled_token_ids == [[2], [4], [7]]


@pytest.mark.usefixtures("platform_env")
def test_loads_logits_processor_entrypoint_plugins(
    served: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Installed `vllm.logits_processors` entry points load even without `--logits-processors`."""
    from vllm.v1.worker.gpu.sample.logits_processor import loader

    @final
    class _EntryPoint:
        name = "test_plugin"
        value = "test_sampling:_ForceToken"

        def load(self) -> type[LogitsProcessor]:
            return _ForceToken

    def _entry_points(*, group: str) -> list[_EntryPoint]:
        del group
        return [_EntryPoint()]

    monkeypatch.setattr(loader, "entry_points", _entry_points)
    config = EngineArgs(
        model=str(served), dtype="bfloat16", skip_tokenizer_init=True
    ).create_engine_config()
    loaded = InputBatch(max_num_reqs=2, max_model_len=16, vocab_size=8, vllm_config=config)
    assert any(isinstance(proc, _ForceToken) for proc in loaded.custom_logitsprocs)

    pool_cfg = EngineArgs(
        model=str(served),
        dtype="bfloat16",
        skip_tokenizer_init=True,
        logits_processors=[_ForceToken],
    ).create_engine_config()
    with pytest.raises(ValueError, match="Pooling models do not support custom logits processors"):
        _ = InputBatch(
            max_num_reqs=2,
            max_model_len=16,
            vocab_size=8,
            vllm_config=pool_cfg,
            is_pooling_model=True,
        )


@pytest.mark.usefixtures("platform_env")
def test_greedy_ignores_top_k_masking(served: Path) -> None:
    """Greedy rows keep full processed support even with top-k parameters or stochastic rows."""
    config = EngineArgs(
        model=str(served),
        dtype="bfloat16",
        skip_tokenizer_init=True,
        logprobs_mode="processed_logprobs",
        return_sampling_mask=True,
    ).create_engine_config()
    greedy_req = admitted("g", [1], SamplingParams(temperature=0, top_k=2, logprobs=0))
    stochastic_req = admitted("s", [1], SamplingParams(temperature=1, top_k=2, seed=1))
    scores = torch.arange(8, dtype=torch.float32)

    for reqs, expected_masks in (
        ([greedy_req], [list(range(8))]),
        ([greedy_req, stochastic_req], [list(range(8)), [6, 7]]),
    ):
        runner = Runner(config)
        runner.requests = {req.req_id: req for req in reqs}
        runner.selection = Sampling()
        runner.input_batch = batch(reqs, {}, vocabulary=8, config=config)
        runner.pending = (
            SchedulerOutput.make_empty(),
            Logits({req.req_id: [scores] for req in reqs}),
        )
        output = sample(runner, None)
        assert isinstance(output, ModelRunnerOutput) and output.sampling_masks is not None
        assert output.sampling_masks.to_nested_list() == expected_masks
        assert output.logprobs is not None
        assert output.logprobs.logprobs[0][0] == pytest.approx(float(scores.log_softmax(0)[7]))


@pytest.mark.usefixtures("platform_env")
def test_applies_grammar_bitmask(served: Path) -> None:
    """Grammar bitmask restricts allowed tokens on targeted requests."""
    from vllm.v1.core.sched.output import GrammarOutput

    config = EngineArgs(
        model=str(served), dtype="bfloat16", skip_tokenizer_init=True
    ).create_engine_config()
    req = admitted("a", [1], SamplingParams(temperature=0))
    runner = Runner(config)
    runner.requests = {"a": req}
    runner.selection = Sampling()
    runner.input_batch = batch([req], {}, vocabulary=8, config=config)
    runner.pending = (
        SchedulerOutput.make_empty(),
        Logits({"a": [torch.arange(8, dtype=torch.float32)]}),
    )
    # Allow only token 3 (bit 3).
    grammar = GrammarOutput(["a"], np.array([[1 << 3]], dtype=np.int32))

    output = sample(runner, grammar)

    assert isinstance(output, ModelRunnerOutput)
    assert output.sampled_token_ids == [[3]]

    # Multi-row grammar bitmask masks active rows and rejects non-divisible bitmask shapes.
    second = admitted("b", [1], SamplingParams(temperature=0))
    multi = batch([req, second], {}, vocabulary=8, config=config)
    logits = torch.arange(8, dtype=torch.float32).repeat(3, 1)
    multi.apply_grammar(
        logits,
        [2, 1],
        GrammarOutput(["a", "b"], np.array([[1 << 1], [1 << 2], [1 << 4], [1 << 5]], np.int32)),
    )
    assert logits.argmax(dim=-1).tolist() == [1, 2, 4]
    with pytest.raises(AssertionError):
        multi.apply_grammar(
            logits, [2, 1], GrammarOutput(["a", "b"], np.array([[1], [1], [1]], dtype=np.int32))
        )


@pytest.mark.usefixtures("platform_env")
def test_trace_replay_allocation(served: Path) -> None:
    """`InputBatch` allocates `trace_replay_state` only when `enable_trace_replay=True`."""
    default_cfg = EngineArgs(
        model=str(served), dtype="bfloat16", skip_tokenizer_init=True
    ).create_engine_config()
    traced_cfg = EngineArgs(
        model=str(served), dtype="bfloat16", skip_tokenizer_init=True, enable_trace_replay=True
    ).create_engine_config()
    assert InputBatch(2, 16, 8, vllm_config=default_cfg).sampler.trace_replay_state is None
    assert InputBatch(2, 16, 8, vllm_config=traced_cfg).sampler.trace_replay_state is not None


@pytest.mark.usefixtures("platform_env")
def test_proposes_ngram_and_suffix(served: Path) -> None:
    """Ngram matches longest suffix; suffix keeps unscheduled requests active until retired."""
    params = SamplingParams(temperature=0)
    ngram_cfg = EngineArgs(
        model=str(served),
        dtype="bfloat16",
        skip_tokenizer_init=True,
        speculative_config={
            "method": "ngram",
            "num_speculative_tokens": 3,
            "prompt_lookup_min": 2,
            "prompt_lookup_max": 4,
        },
    ).create_engine_config()
    req = admitted("a", [1, 2, 3, 4, 5, 1, 2], params, generated=[3])
    assert NgramProposer(ngram_cfg).propose(3, batch([req]), [[3]]) == [[4, 5, 1]]

    suffix_cfg = EngineArgs(
        model=str(served),
        dtype="bfloat16",
        skip_tokenizer_init=True,
        speculative_config={"method": "suffix", "num_speculative_tokens": 3},
    ).create_engine_config()
    proposer = SuffixDecodingProposer(suffix_cfg)
    first = admitted("r1", [10, 20, 30, 40, 50, 10, 20], params, generated=[30])
    assert proposer.propose(2, batch([first]), [[30]]) == [[40, 50]]
    first.output_token_ids.extend([40, 50, 60, 70])
    _ = proposer.propose(3, batch([first]), [[40, 50, 60, 70]])
    second = admitted("r2", [99, 30], params, generated=[40])
    # Interleaved step without r1 does not prematurely stop r1.
    _ = proposer.propose(3, batch([second]), [[40]])
    assert "r1" in proposer.cache.active_requests
    proposer.retire("r1")
    assert "r1" not in proposer.cache.active_requests
    assert proposer.propose(3, batch([second]), [[40]]) == [[50, 60]]


@pytest.mark.usefixtures("platform_env")
def test_rejection_preserves_global_rng_for_greedy_and_seeded(speculation: Speculation) -> None:
    """Greedy and seeded rejection batches do not advance the global PyTorch RNG."""
    for params in (SamplingParams(temperature=0), SamplingParams(temperature=0.7, seed=42)):
        requests = [admitted("a", [1, 2], params)]
        drafted = batch(requests, {"a": [1, 7]})
        before = torch.get_rng_state()
        _ = speculation.sample(certain([1, 2, 3]), [3], drafted)
        assert torch.equal(torch.get_rng_state(), before)
    live = batch([admitted("a", [1, 2, 1], SamplingParams(temperature=0), generated=[2])])
    speculation.propose(live, [[2]], 1)
    assert speculation.drafts is not None
    assert speculation.drafts.req_ids == ["a"]
    assert speculation.drafts.req_ids is not live.req_ids
    _ = live.remove_request("a")
    assert speculation.drafts.req_ids == ["a"]
