"""Keep device token outputs deferred until vLLM collects them.

vLLM owns sampling and output policy. A speculative step reads target outputs at once because
draft acceptance runs on the host. This adapter selects framework-policy paths; the common
binding performs native sampling and output reads in batched Rust calls.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from types import SimpleNamespace
from typing import TYPE_CHECKING, assert_never, final

import numpy as np
import torch
from typing_extensions import override
from vllm.sampling_params import SamplingType
from vllm.v1.outputs import (
    AsyncModelRunnerOutput,
    LogprobsLists,
    LogprobsTensors,
    ModelRunnerOutput,
)
from vllm.v1.sample.logits_processor import BUILTIN_LOGITS_PROCESSORS
from vllm.v1.sample.logits_processor.builtin import (
    LogitBiasLogitsProcessor,
    MinPLogitsProcessor,
    MinTokensLogitsProcessor,
)
from vllm.v1.sample.sampler import Sampler
from vllm.v1.structured_output.utils import apply_grammar_bitmask

from furiosa_opt_vllm.device import read
from furiosa_opt_vllm.replay import Replay
from furiosa_opt_vllm.runner import Argmax, DeviceLogit, Logits, Runner, Tokens
from furiosa_opt_vllm.selection import Sampling, Speculation

if TYPE_CHECKING:
    from vllm.sampling_params import SamplingParams
    from vllm.v1.core.sched.output import GrammarOutput, SchedulerOutput
    from vllm.v1.outputs import KVConnectorOutput, SamplingMaskLists
    from vllm.v1.sample.metadata import SamplingMetadata
    from vllm.v1.worker.gpu_input_batch import CachedRequestState

    import furiosa_opt_engine as engine


@dataclass(frozen=True, slots=True)
class Scored:
    """Rows' vocabulary scores, or their hidden states when a pooler reads them."""

    scores: torch.Tensor


@dataclass(frozen=True, slots=True)
class Sampled:
    """Rows' greedy tokens and the accepted call that writes them."""

    tokens: engine.decoder.Submission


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
        req_id_to_index={req_id: index for index, req_id in enumerate(sampled)},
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


def vllm_sampler_compatible(params: SamplingParams) -> bool:
    return (
        params.logprobs is None
        and params.prompt_logprobs is None
        and params.prompt_logprob_token_ids is None
        and params.logprob_token_ids is None
        and params.thinking_token_budget is None
        and not params.bad_words
        and params.structured_outputs is None
        and params.trace_decode_token_ids is None
        and not params.extra_args
    )


def greedy(params: SamplingParams) -> bool:
    return (
        params.sampling_type == SamplingType.GREEDY
        and vllm_sampler_compatible(params)
        and params.repetition_penalty == 1
        and params.frequency_penalty == 0
        and params.presence_penalty == 0
        and params.min_tokens == 0
        and not params.logit_bias
        and not params.allowed_token_ids
    )


def engine_sampler_compatible(params: SamplingParams | None) -> bool:
    """Whether this vLLM request can use the common engine sampler without frontend-only policy."""
    return (
        params is not None
        and params.sampling_type
        in (SamplingType.GREEDY, SamplingType.RANDOM, SamplingType.RANDOM_SEED)
        and params.n == 1
        and vllm_sampler_compatible(params)
    )


def request_sampler(runner: Runner, req_id: str) -> engine.sampling.LogitsSampler:
    """Map vLLM fields to one retained engine sampler for the request."""
    import furiosa_opt_engine as engine

    request = runner.requests[req_id]
    params = request.sampling_params
    assert engine_sampler_compatible(params)
    sampler = runner.rust_samplers.get(req_id)
    if sampler is None:
        top_k = params.top_k if params.top_k is not None and params.top_k > 0 else None
        min_p = params.min_p if params.min_p is not None and params.min_p > 0 else None
        stop_ids = sorted(getattr(params, "all_stop_token_ids", params.stop_token_ids) or ())
        allowed = sorted(params.allowed_token_ids) if params.allowed_token_ids else None
        seed = params.seed
        if seed is None and params.sampling_type == SamplingType.RANDOM:
            # vLLM seeds its global torch stream at startup. Give each unseeded native
            # request one stream from it, rather than the Rust runtime's independent entropy.
            seed = int(torch.empty((), dtype=torch.int64).random_().item())
        sampler = engine.sampling.LogitsSampler(
            req_id,
            0,
            list(request.prompt_token_ids or ()),
            list(request.output_token_ids),
            seed=seed,
            min_tokens=params.min_tokens,
            temperature=params.temperature,
            top_p=params.top_p,
            top_k=top_k,
            min_p=min_p,
            stop_token_ids=stop_ids,
            repetition_penalty=params.repetition_penalty,
            presence_penalty=params.presence_penalty,
            frequency_penalty=params.frequency_penalty,
            logit_bias={int(token): bias for token, bias in (params.logit_bias or {}).items()},
            allowed_token_ids=allowed,
        )
        runner.rust_samplers[req_id] = sampler
    return sampler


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


def _native_eligible(
    runner: Runner,
    req_id: str,
    rows: list[torch.Tensor | DeviceLogit] | None,
    constrained: set[str],
) -> bool:
    if req_id in constrained or not rows or len(rows) != 1:
        return False
    request = runner.requests[req_id]
    return (
        (isinstance(rows[0], DeviceLogit) or req_id in runner.rust_samplers)
        and engine_sampler_compatible(request.sampling_params)
        and request.prompt_token_ids is not None
        and request.prompt_embeds is None
        and not request.mm_features
    )


def _fallback_metadata(
    metadata: SamplingMetadata, rows: list[int], requests: list[CachedRequestState]
) -> SamplingMetadata:
    """Project row-local metadata; active indexed processors/budgets require the full batch."""
    assert _projectable_metadata(metadata), "active processor state cannot be projected"
    positions = {old: new for new, old in enumerate(rows)}

    def tensor(value):
        return value[rows] if value is not None else None

    def mapping(value):
        return (
            {positions[row]: item for row, item in value.items() if row in positions}
            if value is not None
            else None
        )

    greedy = [
        request.sampling_params is not None
        and request.sampling_params.sampling_type == SamplingType.GREEDY
        for request in requests
    ]
    random = [
        request.sampling_params is not None
        and request.sampling_params.sampling_type != SamplingType.GREEDY
        for request in requests
    ]
    frequency = tensor(metadata.frequency_penalties)
    presence = tensor(metadata.presence_penalties)
    repetition = tensor(metadata.repetition_penalties)
    no_penalties = metadata.no_penalties or bool(
        torch.all(frequency == 0) & torch.all(presence == 0) & torch.all(repetition == 1)
    )
    return replace(
        metadata,
        all_greedy=all(greedy),
        all_random=all(random),
        no_penalties=no_penalties,
        temperature=tensor(metadata.temperature),
        top_p=tensor(metadata.top_p),
        top_k=tensor(metadata.top_k),
        generators=mapping(metadata.generators),
        prompt_token_ids=tensor(metadata.prompt_token_ids),
        frequency_penalties=frequency,
        presence_penalties=presence,
        repetition_penalties=repetition,
        output_token_ids=[metadata.output_token_ids[row] for row in rows],
        allowed_token_ids_mask=tensor(metadata.allowed_token_ids_mask),
        bad_words_token_ids=mapping(metadata.bad_words_token_ids),
        logprob_token_ids=mapping(metadata.logprob_token_ids),
        spec_token_ids=[metadata.spec_token_ids[row] for row in rows]
        if metadata.spec_token_ids is not None
        else None,
    )


def _scatter_logprobs(logprobs: LogprobsLists, rows: list[int], count: int) -> LogprobsLists:
    """Restore one-row fallback logprobs to the framework's full request order."""

    def scatter(values):
        if not values.size:
            return values
        output = np.zeros((count, *values.shape[1:]), dtype=values.dtype)
        output[rows] = values
        return output

    return LogprobsLists(
        scatter(logprobs.logprob_token_ids),
        scatter(logprobs.logprobs),
        scatter(logprobs.sampled_token_ranks),
    )


def draw(
    runner: Runner,
    values: Mapping[str, list[torch.Tensor | DeviceLogit]],
    scheduler: SchedulerOutput,
    grammar_output: GrammarOutput | None,
) -> tuple[dict[str, list[int]], LogprobsLists | None, SamplingMaskLists | None]:
    """The tokens vLLM's sampler, or its rejection, draws from the scores `values` of each
    request's sampled rows under the step's grammar, the logprobs of every batch row, and its
    supports when vLLM asks for sampling masks."""
    if not values:
        return {}, None, None
    ids = runner.input_batch.req_ids
    vocab = runner.vllm_config.model_config.get_vocab_size()
    saved = {i: generator.get_state() for i, generator in runner.input_batch.generators.items()}
    for i, state in saved.items():
        if ids[i] in values:
            position = len(runner.requests[ids[i]].output_token_ids)
            runner.draws.setdefault(ids[i], {})[position] = state

    constrained = set(grammar_output.structured_output_request_ids) if grammar_output else set()
    metadata = runner.input_batch.sampling_metadata
    holder = metadata.thinking_budget_state_holder
    shared_sampling = (
        isinstance(runner.selection, Sampling)
        and runner.pooler is None
        and runner.selection.watermark is None
        and not runner.vllm_config.model_config.return_sampling_mask
        and not getattr(runner.vllm_config.model_config, "logits_processors", None)
        and all(
            type(processor) in BUILTIN_LOGITS_PROCESSORS for processor in metadata.logitsprocs.all
        )
        and (holder is None or not holder.has_tracked_requests())
    )
    native_ids = [
        req_id
        for req_id in ids
        if shared_sampling and _native_eligible(runner, req_id, values.get(req_id), constrained)
    ]
    # Rust implements the built-in policies for all-native batches. In mixed batches,
    # active framework processors retain original row indexes and must run on the full batch.
    if native_ids and len(native_ids) != len(values) and not _projectable_metadata(metadata):
        native_ids = []
    native_set = set(native_ids)
    device_rows = len(native_ids) == len(values) and all(
        isinstance(values[req_id][0], DeviceLogit) for req_id in native_ids
    )
    native_drawn: dict[str, list[int]] = {}
    if device_rows:
        import furiosa_opt_engine as engine

        samplers = [request_sampler(runner, req_id) for req_id in native_ids]
        submissions: list[engine.decoder.Submission] = []
        submission_indexes: dict[int, int] = {}
        selected_rows: list[tuple[int, int]] = []
        for req_id in native_ids:
            value = values[req_id][0]
            assert isinstance(value, DeviceLogit)
            key = id(value.submission)
            if key not in submission_indexes:
                submission_indexes[key] = len(submissions)
                submissions.append(value.submission)
            selected_rows.append((submission_indexes[key], value.row))
        native, snapshots = engine.sampling.sample_hbm_batch(
            samplers,
            submissions,
            rows=selected_rows,
            vocabulary=vocab,
            snapshots=True,
        )
        sampled = remember_native(runner, native_ids, native, snapshots)
        for req_id in native_ids:
            index = runner.input_batch.req_id_to_index[req_id]
            if (state := saved.get(index)) is not None:
                _ = runner.input_batch.generators[index].set_state(state)
        return sampled, None, None

    import furiosa_opt_engine as engine

    submissions: list[engine.decoder.Submission] = []
    submission_indexes: dict[int, int] = {}
    for rows in values.values():
        for row in rows:
            if isinstance(row, DeviceLogit):
                key = id(row.submission)
                if key not in submission_indexes:
                    submission_indexes[key] = len(submissions)
                    submissions.append(row.submission)
    outputs = engine.decoder.read_outputs(submissions) if submissions else []
    host_outputs = {
        id(submission): torch.as_tensor(output)
        for submission, output in zip(submissions, outputs, strict=True)
    }
    host_values: dict[str, list[torch.Tensor]] = {}
    for req_id, rows in values.items():
        materialized = []
        for row in rows:
            if isinstance(row, DeviceLogit):
                materialized.append(host_outputs[id(row.submission)][row.row, :vocab])
            else:
                materialized.append(row)
        host_values[req_id] = materialized
    values = host_values
    fallback_rows = [
        row
        for row, req_id in enumerate(ids)
        if req_id not in native_set and (not native_ids or req_id in values)
    ]
    fallback_ids = [ids[row] for row in fallback_rows]
    sampled: dict[str, list[int]] = {}
    logprobs = masks = None
    if fallback_ids:
        scores = [values.get(req_id) or [torch.zeros(vocab)] for req_id in fallback_ids]
        logits = torch.stack([row for rows in scores for row in rows])
        if grammar_output is not None:
            # This upstream adapter consumes only req_ids to align its request-scoped mask.
            grammar_batch = (
                runner.input_batch if not native_ids else SimpleNamespace(req_ids=fallback_ids)
            )
            apply_grammar_bitmask(scheduler, grammar_output, grammar_batch, logits)
        match runner.selection:
            case Sampling() as sampling:
                replay = Replay.of(
                    [runner.requests[req_id] for req_id in fallback_ids],
                    {row for row, req_id in enumerate(fallback_ids) if req_id in values},
                    runner.vllm_config.model_config.return_sampling_mask,
                )
                selected_metadata = (
                    _fallback_metadata(
                        metadata,
                        fallback_rows,
                        [runner.requests[req_id] for req_id in fallback_ids],
                    )
                    if native_ids
                    else metadata
                )
                drawn, logprobs, masks = sampling.sample(
                    logits, runner.input_batch, replay, metadata=selected_metadata
                )
                if native_ids and logprobs is not None:
                    logprobs = _scatter_logprobs(logprobs, fallback_rows, len(ids))
            case Speculation() as speculation:
                drawn, logprobs = speculation.sample(
                    logits, [len(rows) for rows in scores], runner.input_batch
                )
            case _:
                assert_never(runner.selection)
        sampled = {
            req_id: tokens
            for req_id, tokens in zip(fallback_ids, drawn, strict=True)
            if req_id in values
        }
    if native_ids:
        native, snapshots = engine.sampling.sample_batch(
            [request_sampler(runner, req_id) for req_id in native_ids],
            [values[req_id][0].detach().float().contiguous().numpy() for req_id in native_ids],
            snapshots=True,
        )
        native_drawn = remember_native(runner, native_ids, native, snapshots)

    for i, state in saved.items():
        if ids[i] not in values or ids[i] in native_drawn:
            _ = runner.input_batch.generators[i].set_state(state)
    sampled.update(native_drawn)
    sampled = {req_id: sampled[req_id] for req_id in ids if req_id in sampled}
    observed = [
        (req_id, token, len(runner.requests[req_id].output_token_ids) + offset)
        for req_id, tokens in sampled.items()
        if req_id not in native_drawn and req_id in runner.rust_samplers
        for offset, token in enumerate(tokens)
    ]
    if observed:
        snapshots = engine.sampling.observe_batch(
            [runner.rust_samplers[req_id] for req_id, _, _ in observed],
            [token for _, token, _ in observed],
            snapshots=True,
        )
        for (req_id, _, position), snapshot in zip(observed, snapshots, strict=True):
            runner.rust_draws.setdefault(req_id, {})[position] = snapshot
    return sampled, logprobs, masks


def remember_native(
    runner: Runner,
    ids: list[str],
    tokens: list[int],
    snapshots: list[engine.sampling.LogitsSamplerSnapshot],
) -> dict[str, list[int]]:
    sampled = {}
    for req_id, token, snapshot in zip(ids, tokens, snapshots, strict=True):
        sampled[req_id] = [token]
        position = len(runner.requests[req_id].output_token_ids)
        runner.rust_draws.setdefault(req_id, {})[position] = snapshot
    return sampled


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
            values = scores.float()
        case "raw_logprobs" | "processed_logprobs":
            values = Sampler.compute_logprobs(scores)
        case _:
            assert_never(mode)
    if (prompt := request.in_progress_prompt_logprobs_cpu) is not None:
        target = torch.tensor([request.get_token_id(position + 1)], dtype=torch.long)
        part = Sampler.gather_logprobs(values, prompt.logprobs.shape[1] - 1, target)
        _ = prompt.logprob_token_ids[position : position + 1].copy_(part.logprob_token_ids)
        _ = prompt.logprobs[position : position + 1].copy_(part.logprobs)
        _ = prompt.selected_token_ranks[position : position + 1].copy_(part.selected_token_ranks)
    if (asked := runner.prompt_scores.get(request.req_id)) is not None:
        asked.record(position, values[0])


def device_argmax(
    runner: Runner, model: engine.Decoder | None, scheduled: Iterable[str]
) -> engine.Decoder | None:
    """`model` when its tokens may replace vLLM's sampler and greedy rejection: no pooling and an
    unmodified distribution."""
    unmodified = all(
        type(proc) in BUILTIN_LOGITS_PROCESSORS for proc in runner.input_batch.logitsprocs.all
    ) and all(
        params is not None and greedy(params)
        for params in (runner.requests[req_id].sampling_params for req_id in scheduled)
    )
    return model if runner.pooler is None and unmodified else None


def _projectable_metadata(metadata: SamplingMetadata) -> bool:
    """Only inactive built-ins retain their meaning when framework rows are compacted."""
    holder = metadata.thinking_budget_state_holder
    if holder is not None and holder.has_tracked_requests():
        return False
    for processor in metadata.logitsprocs.all:
        if type(processor) is MinPLogitsProcessor:
            if processor.min_p_count:
                return False
        elif type(processor) is LogitBiasLogitsProcessor:
            if processor.biases:
                return False
        elif type(processor) is MinTokensLogitsProcessor:
            if processor.min_toks:
                return False
        else:
            return False
    return True
