"""Sample common logits through shared Rust and keep framework-only policies in vLLM.

Device token outputs stay deferred until vLLM asks for them. Logits outputs go to Rust for common
sampling, or to vLLM for grammar, logprobs, watermark, speculation, or custom processors. A
speculative step reads target outputs at once because draft acceptance runs on the host.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, assert_never, final

import torch
from typing_extensions import override
from vllm.sampling_params import SamplingType
from vllm.v1.outputs import AsyncModelRunnerOutput, LogprobsTensors, ModelRunnerOutput
from vllm.v1.sample.logits_processor import BUILTIN_LOGITS_PROCESSORS
from vllm.v1.sample.sampler import Sampler
from vllm.v1.structured_output.utils import apply_grammar_bitmask

from furiosa_opt_vllm.device import read
from furiosa_opt_vllm.replay import Replay
from furiosa_opt_vllm.runner import Argmax, Logits, Runner, Tokens
from furiosa_opt_vllm.selection import Sampling, Speculation

if TYPE_CHECKING:
    from vllm.sampling_params import SamplingParams
    from vllm.v1.core.sched.output import GrammarOutput, SchedulerOutput
    from vllm.v1.outputs import KVConnectorOutput, LogprobsLists, SamplingMaskLists
    from vllm.v1.worker.gpu_input_batch import CachedRequestState

    import furiosa_opt_engine as engine


@dataclass(frozen=True, slots=True)
class Scored:
    """Rows' vocabulary scores, or their hidden states when a pooler reads them."""

    scores: torch.Tensor


@dataclass(frozen=True, slots=True)
class DeviceLogit:
    """One vocabulary row retained in a decoder submission for Rust-side sampling."""

    submission: engine.decoder.Submission
    row: int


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


def rust_sampleable(params: SamplingParams | None) -> bool:
    """Whether the Rust logits sampler covers this request without framework-only processors."""
    return (
        params is not None
        and params.sampling_type in (SamplingType.GREEDY, SamplingType.RANDOM)
        and params.n == 1
        and vllm_sampler_compatible(params)
    )


def rust_sampler(runner: Runner, req_id: str) -> engine.serving.LogitsSampler:
    """Return the shared Rust sampler for one request, creating it from retained history once."""
    import furiosa_opt_engine as engine

    request = runner.requests[req_id]
    params = request.sampling_params
    assert rust_sampleable(params)
    sampler = runner.rust_samplers.get(req_id)
    if sampler is None:
        top_k = params.top_k if params.top_k is not None and params.top_k > 0 else None
        min_p = params.min_p if params.min_p is not None and params.min_p > 0 else None
        stop_ids = sorted(getattr(params, "all_stop_token_ids", params.stop_token_ids) or ())
        allowed = sorted(params.allowed_token_ids) if params.allowed_token_ids else None
        sampler = engine.serving.LogitsSampler(
            req_id,
            0,
            list(request.prompt_token_ids or ()),
            list(request.output_token_ids),
            seed=params.seed,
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


def draw(
    runner: Runner,
    values: Mapping[str, list[torch.Tensor]],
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

    device_rows = (
        isinstance(runner.selection, Sampling)
        and runner.pooler is None
        and runner.selection.watermark is None
        and grammar_output is None
        and not runner.vllm_config.model_config.return_sampling_mask
        and not runner.input_batch.logitsprocs.all
        and runner.input_batch.sampling_metadata.max_num_logprobs is None
        and not runner.input_batch.sampling_metadata.logprob_token_ids
        and all(
            len(rows) == 1
            and isinstance(rows[0], DeviceLogit)
            and rust_sampleable(request.sampling_params)
            and request.prompt_token_ids is not None
            and request.prompt_embeds is None
            and not request.mm_features
            for req_id, rows in values.items()
            if (request := runner.requests[req_id]) is not None
        )
    )
    if device_rows:
        import furiosa_opt_engine as engine

        native_ids = [req_id for req_id in ids if req_id in values]
        samplers = [rust_sampler(runner, req_id) for req_id in native_ids]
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
        native, snapshots = engine.serving.sample_hbm_batch(
            samplers,
            submissions,
            rows=selected_rows,
            snapshots=True,
        )
        assert snapshots is not None
        sampled = {}
        for req_id, token, snapshot in zip(native_ids, native, snapshots, strict=True):
            sampled[req_id] = [token]
            position = len(runner.requests[req_id].output_token_ids)
            runner.rust_draws.setdefault(req_id, {})[position] = snapshot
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
                materialized.append(host_outputs[id(row.submission)][row.row])
            else:
                materialized.append(row)
        host_values[req_id] = materialized
    values = host_values
    # The sampler draws for every batch row: a request without sampled rows takes a zero row,
    # made only for it.
    scores = [values.get(req_id) or [torch.zeros(vocab)] for req_id in ids]
    logits = torch.stack([row for rows in scores for row in rows])
    if grammar_output is not None:
        apply_grammar_bitmask(scheduler, grammar_output, runner.input_batch, logits)
    # Preserve each seeded request's random stream when the sampler draws for idle rows.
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
            drawn, logprobs = speculation.sample(
                logits, [len(rows) for rows in scores], runner.input_batch
            )
            masks = None
        case _:
            assert_never(runner.selection)
    for i, state in saved.items():
        if ids[i] not in values:
            _ = runner.input_batch.generators[i].set_state(state)
    sampled = {
        req_id: tokens for req_id, tokens in zip(ids, drawn, strict=True) if req_id in values
    }
    native_ids: list[str] = []
    native_samplers = []
    native_logits = []
    if (
        isinstance(runner.selection, Sampling)
        and runner.selection.watermark is None
        and grammar_output is None
        and not runner.vllm_config.model_config.return_sampling_mask
        and not runner.input_batch.logitsprocs.all
    ):
        for req_id in ids:
            rows = values.get(req_id)
            if rows is None:
                continue
            request = runner.requests[req_id]
            if (
                len(rows) == 1
                and rust_sampleable(request.sampling_params)
                and request.prompt_token_ids is not None
                and request.prompt_embeds is None
                and not request.mm_features
            ):
                native_ids.append(req_id)
                native_samplers.append(rust_sampler(runner, req_id))
                native_logits.append(
                    rows[0].detach().to(device="cpu", dtype=torch.float32).contiguous().numpy()
                )
    if native_ids:
        import furiosa_opt_engine as engine

        native, snapshots = engine.serving.sample_batch(
            native_samplers,
            native_logits,
            snapshots=True,
        )
        assert snapshots is not None
        for req_id, token, snapshot in zip(native_ids, native, snapshots, strict=True):
            sampled[req_id] = [token]
            position = len(runner.requests[req_id].output_token_ids)
            runner.rust_draws.setdefault(req_id, {})[position] = snapshot
    for req_id in native_ids:
        index = runner.input_batch.req_id_to_index[req_id]
        if (state := saved.get(index)) is not None:
            _ = runner.input_batch.generators[index].set_state(state)
    return sampled, logprobs, masks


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
