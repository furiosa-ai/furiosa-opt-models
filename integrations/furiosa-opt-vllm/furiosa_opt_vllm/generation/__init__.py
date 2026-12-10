"""Select device argmax or vLLM sampling without advancing unscheduled random streams.

A greedy step's tokens stay on the device until vLLM asks for its output, which it does after it
issues the next step: that step takes each token from the device as its input, so the device runs
the two calls back to back. A speculative step reads its greedy tokens at once, since accepting
its drafts and proposing the next ones take them on the host.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from itertools import accumulate
from types import SimpleNamespace
from typing import TYPE_CHECKING, assert_never, cast, final

import torch
from typing_extensions import override
from vllm.sampling_params import SamplingType
from vllm.v1.outputs import AsyncModelRunnerOutput, LogprobsTensors, ModelRunnerOutput
from vllm.v1.worker.cpu.logprob import compute_token_logprobs, compute_topk_scores
from vllm.v1.worker.cpu.structured_outputs import CPUStructuredOutputsWorker

from furiosa_opt_vllm.device import read
from furiosa_opt_vllm.replay import Replay
from furiosa_opt_vllm.runner import Argmax, Logits, Runner, Tokens
from furiosa_opt_vllm.selection import Sampling, Speculation

if TYPE_CHECKING:
    from vllm.sampling_params import SamplingParams
    from vllm.v1.core.sched.output import GrammarOutput, SchedulerOutput
    from vllm.v1.outputs import KVConnectorOutput, LogprobsLists, SamplingMaskLists
    from vllm.v1.worker.cpu.input_batch import InputBatch as CPUInputBatch

    import furiosa_opt_engine as engine
    from furiosa_opt_vllm.states import CachedRequestState


@dataclass(frozen=True, slots=True)
class Scored:
    """Rows' vocabulary scores, or their hidden states when a pooler reads them."""

    scores: torch.Tensor


@dataclass(frozen=True, slots=True)
class Sampled:
    """Rows' greedy tokens from the device argmax, before the model call that writes them ends."""

    tokens: engine.HbmTensor


@final
class Collected(AsyncModelRunnerOutput):
    """A greedy step's output: its tokens read from the device once vLLM asks for them, or once
    a later step needs them on the host."""

    def __init__(
        self,
        runner: Runner,
        ids: list[str],
        tokens: Tokens,
        transferred: KVConnectorOutput | None,
    ) -> None:
        self.runner = runner
        self.ids = ids
        self.tokens = tokens
        # The KV connector's report of the step's transfers.
        self.transferred = transferred
        self.output: ModelRunnerOutput | None = None

    @override
    def get_kv_connector_output(self) -> KVConnectorOutput | None:
        return self.transferred

    @override
    def get_output(self) -> ModelRunnerOutput:
        if self.output is None:
            self.output = collect(self.runner, self.ids, self.tokens)
            self.output.kv_connector_output = self.transferred
            self.runner.issued.remove(self)
        return self.output


def collect(runner: Runner, ids: list[str], tokens: Tokens) -> ModelRunnerOutput:
    """The step's device `tokens` on the host, reported for the step's requests `ids`; a request's
    selection by a later step stays."""
    host = read({req_id: [selected] for req_id, selected in tokens.values.items()})
    for req_id, selected in tokens.values.items():
        if runner.selecting.get(req_id) == selected:
            del runner.selecting[req_id]
    return report(runner, {req_id: host.get(req_id, []) for req_id in ids}, None, None)


def report(
    runner: Runner,
    sampled: Mapping[str, list[int]],
    logprobs: LogprobsLists | None,
    masks: SamplingMaskLists | None,
) -> ModelRunnerOutput:
    """Report step output in request order; the first token releases completed prompt scores."""
    prompt_logprobs: dict[str, LogprobsTensors | None] = {}
    token_scores: dict[str, torch.Tensor] = {}
    for req_id, tokens in sampled.items():
        # A finished request's state is gone; a live one's output grows in step order.
        if (request := runner.requests.get(req_id)) is None:
            continue
        runner.extend(request, tokens)
        if tokens and request.in_progress_prompt_logprobs_cpu is not None:
            prompt_logprobs[req_id] = request.in_progress_prompt_logprobs_cpu
            request.in_progress_prompt_logprobs_cpu = None
        if tokens and (asked := runner.prompt_scores.pop(req_id, None)) is not None:
            token_scores[req_id] = asked.values
    return ModelRunnerOutput(
        req_ids=list(sampled),
        sampled_token_ids=list(sampled.values()),
        logprobs=logprobs,
        prompt_logprobs_dict=prompt_logprobs,
        prompt_token_id_logprobs_dict=token_scores,
        sampling_masks=masks,
    )


def flush(runner: Runner) -> None:
    """Read every issued step's tokens to the host, for a step that needs them there."""
    for issued in list(runner.issued):
        _ = issued.get_output()


def greedy(params: SamplingParams) -> bool:
    return (
        params.sampling_type == SamplingType.GREEDY
        and params.logprobs is None
        and params.prompt_logprobs is None
        and params.prompt_logprob_token_ids is None
        and params.logprob_token_ids is None
        and params.thinking_token_budget is None
        and params.repetition_penalty == 1
        and params.frequency_penalty == 0
        and params.presence_penalty == 0
        and params.min_tokens == 0
        and not params.logit_bias
        and not params.allowed_token_ids
        and not params.bad_words
        and params.structured_outputs is None
        and params.trace_decode_token_ids is None
        and not params.extra_args
    )


def sample(
    runner: Runner, grammar_output: GrammarOutput | None
) -> ModelRunnerOutput | AsyncModelRunnerOutput:
    if runner.pending is None:
        raise RuntimeError("execute_model must precede sampling")
    scheduler, outputs = runner.pending
    runner.pending = None
    # As vLLM's runners do, the connector finishes the step's transfers once it is sampled.
    transferred = runner.kv_connector.post_forward(scheduler.finished_req_ids)
    ids = list(runner.input_batch.req_ids)
    logprobs = masks = None
    match outputs:
        case Argmax(values=values):
            match runner.selection:
                case Sampling():
                    # A request's one sampled row selects its next token, which the next call
                    # may take on the device.
                    tokens = Tokens({req_id: row for req_id, (row,) in values.items()})
                    runner.selecting.update(tokens.values)
                    collected = Collected(runner, ids, tokens, transferred)
                    runner.issued.append(collected)
                    return collected
                case Speculation() as speculation:
                    drawn = speculation.accept(values, runner.input_batch)
                case _:
                    assert_never(runner.selection)
        case Logits(values=values):
            drawn, logprobs, masks = draw(runner, values, scheduler, grammar_output)
        case _:
            assert_never(outputs)
    sampled = {req_id: drawn.get(req_id, []) for req_id in ids}
    output = report(runner, sampled, logprobs, masks)
    output.kv_connector_output = transferred
    runner.selection.propose(
        runner.input_batch, list(sampled.values()), scheduler.num_spec_tokens_to_schedule
    )
    return output


def draw(
    runner: Runner,
    values: Mapping[str, list[torch.Tensor]],
    scheduler: SchedulerOutput,
    grammar_output: GrammarOutput | None,
) -> tuple[dict[str, list[int]], LogprobsLists | None, SamplingMaskLists | None]:
    """The tokens vLLM's sampler, or its rejection, draws from the scores `values` of each
    request's sampled rows under the step's grammar, the logprobs of every batch row, and its
    supports when vLLM asks for sampling masks."""
    del scheduler
    if not values:
        return {}, None, None
    ids = runner.input_batch.req_ids
    vocab = runner.vllm_config.model_config.get_vocab_size()
    # The sampler draws for every batch row: a request without sampled rows takes a zero row,
    # made only for it.
    scores = [values.get(req_id) or [torch.zeros(vocab)] for req_id in ids]
    row_counts = [len(rows) for rows in scores]
    logits = torch.stack([row for rows in scores for row in rows])
    if grammar_output is not None and grammar_output.structured_output_request_ids:
        grammar_req_ids = grammar_output.structured_output_request_ids
        cu_num_logits = torch.tensor([0, *accumulate(row_counts)], dtype=torch.int32)
        mask_stride = int(grammar_output.grammar_bitmask.shape[0]) // len(grammar_req_ids)
        worker = CPUStructuredOutputsWorker(
            logits.shape[0], logits.shape[1], logits.device, mask_stride
        )
        view = cast(
            "CPUInputBatch",
            cast("object", SimpleNamespace(req_ids=ids, cu_num_logits=cu_num_logits)),
        )
        worker.apply_grammar_bitmask(logits, view, grammar_req_ids, grammar_output.grammar_bitmask)
    match runner.selection:
        case Sampling() as sampling:
            replay = Replay.of(
                [runner.requests[req_id] for req_id in ids],
                {row for row, req_id in enumerate(ids) if req_id in values},
                runner.vllm_config.model_config.return_sampling_mask,
            )
            drawn, logprobs, masks = sampling.sample(logits, runner.input_batch, replay)
        case Speculation() as speculation:
            # vLLM serves neither trace replay nor sampling masks with speculative decoding.
            drawn, logprobs = speculation.sample(logits, row_counts, runner.input_batch)
            masks = None
        case _:
            assert_never(runner.selection)
    return (
        {req_id: tokens for req_id, tokens in zip(ids, drawn, strict=True) if req_id in values},
        logprobs,
        masks,
    )


def scores_prompt(runner: Runner, request: CachedRequestState) -> bool:
    """Whether `request` asks for scores of its prompt rows: prompt logprobs, or the logprobs of
    fixed token IDs."""
    return (
        request.in_progress_prompt_logprobs_cpu is not None
        or request.req_id in runner.prompt_scores
    )


def record(
    runner: Runner, request: CachedRequestState, position: int, scores: torch.Tensor
) -> None:
    """Store the scores `request` asks for of prompt row `position` from that row's vocabulary
    `scores`, `[1, vocab]`, in logits or logprobs as vLLM's logprobs mode reports them."""
    mode = runner.vllm_config.model_config.logprobs_mode
    # Prompt rows skip the sampler's processing, so a processed mode reports a raw one's scores.
    match mode:
        case "raw_logits" | "processed_logits":
            logits_mode = True
        case "raw_logprobs" | "processed_logprobs":
            logits_mode = False
        case _:
            assert_never(mode)
    if (prompt := request.in_progress_prompt_logprobs_cpu) is not None:
        target = torch.tensor([request.get_token_id(position + 1)], dtype=torch.long)
        part = compute_topk_scores(
            scores, prompt.logprobs.shape[1] - 1, target, logits_mode=logits_mode
        )
        _ = prompt.logprob_token_ids[position : position + 1].copy_(part.logprob_token_ids)
        _ = prompt.logprobs[position : position + 1].copy_(part.logprobs)
        _ = prompt.selected_token_ranks[position : position + 1].copy_(part.selected_token_ranks)
    if (asked := runner.prompt_scores.get(request.req_id)) is not None:
        if position >= asked.start:
            vals = (
                scores.float()[0, asked.token_ids]
                if logits_mode
                else compute_token_logprobs(scores, asked.token_ids[None])[0]
            )
            _ = asked.values[position - asked.start].copy_(vals)


def device_argmax(
    runner: Runner, model: engine.Decoder | None, scheduled: Iterable[str]
) -> engine.Decoder | None:
    """`model` when its tokens may replace vLLM's sampler and greedy rejection: no pooling and an
    unmodified distribution."""
    unmodified = not runner.input_batch.custom_logitsprocs and all(
        params is not None and greedy(params)
        for params in (runner.requests[req_id].sampling_params for req_id in scheduled)
    )
    return model if runner.pooler is None and unmodified else None
