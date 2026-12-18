"""Select each scheduled request's next token with SGLang's generation contract.

- Token-output steps return after submission and keep greedy tokens on the device.
- Logits steps copy outputs to host Rust sampling, then retain their uploaded token feed before
  a dependent overlap submission.
- The plugin's result hook publishes each token to SGLang and keeps its HBM value for the next
  decode row, so that row need not upload a token already resident on the device.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, assert_never, cast, final

import numpy as np
import torch
from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.managers.utils import GenerationBatchResult

import furiosa_opt_engine as engine
from furiosa_opt_sglang.batch import ScheduledBatch
from furiosa_opt_sglang.decoder import RELEASED, Decoder
from furiosa_opt_sglang.generation import sequence
from furiosa_opt_sglang.generation.model import Model

if TYPE_CHECKING:
    from sglang.srt.managers.schedule_batch import Req, ScheduleBatch
    from sglang.srt.sampling.sampling_batch_info import SamplingBatchInfo

    from furiosa_opt_sglang.runner import Runner

    # One engine call's output rows, with the (request, row) pair each holds.
    Output = tuple[list[tuple[int, int]], engine.decoder.Submission]

# PyTorch erases element types from tensor list conversion.
integers = cast("Callable[[torch.Tensor], list[int]]", torch.Tensor.tolist)


@dataclass(frozen=True, slots=True)
class Schedule:
    """Copy scheduler framing and score selection before device execution."""

    inputs: ScheduledBatch
    extend: bool
    logprob: bool
    starts: tuple[int, ...]
    top: tuple[int, ...]
    ids: tuple[tuple[int, ...], ...]
    targets: tuple[tuple[int, ...], ...]

    @property
    def lengths(self) -> tuple[int, ...]:
        return self.inputs.lengths

    @classmethod
    def parse(cls, batch: ScheduleBatch) -> Schedule:
        extend = batch.forward_mode.is_extend()
        if not (extend or batch.forward_mode.is_decode()):
            raise ValueError(f"unsupported forward mode {batch.forward_mode}")
        lengths = batch.extend_lens if extend else [1] * len(batch.reqs)
        inputs = ScheduledBatch.parse(batch.input_ids, lengths, integers(batch.seq_lens))
        sources = batch.encoder_lens_cpu or [0] * len(lengths)
        return cls(
            inputs,
            extend,
            batch.return_logprob,
            tuple(batch.extend_logprob_start_lens) if extend else (),
            tuple(batch.top_logprobs_nums or [0] * len(lengths)),
            tuple(tuple(ids or ()) for ids in (batch.token_ids_logprobs or [()] * len(lengths))),
            tuple(
                tuple(
                    request.full_untruncated_fill_ids[position]
                    if position < len(request.full_untruncated_fill_ids)
                    else 0
                    for position in range(cached + source + 1, cached + source + length + 1)
                )
                for request, cached, source, length in zip(
                    batch.reqs, inputs.cached, sources, lengths, strict=True
                )
            ),
        )


@dataclass(frozen=True, slots=True)
class Token:
    """A request slot's next token, kept as a row of its device submission."""

    request_id: str
    submission: engine.HbmTensor | engine.decoder.Submission
    row: int

    def operand(self) -> tuple[engine.HbmTensor | engine.decoder.Submission, int]:
        return self.submission, self.row


@dataclass(frozen=True, slots=True)
class Choice:
    """One scheduled request's sampling state and positions in SGLang's result and token pool."""

    result_row: int
    slot: int
    request_id: str
    sampler: engine.sampling.LogitsSampler | None = None
    allowed_mask: np.ndarray | None = None


@final
class Sampled(GenerationBatchResult):
    """One sampled step; its output waits until SGLang processes the result."""

    def __init__(
        self,
        calls: tuple[Output, ...],
        size: int,
        choices: dict[int, Choice],
        *,
        logits: bool = False,
        vocabulary: int | None = None,
        runner: Runner | None = None,
    ) -> None:
        if logits and (runner is None or vocabulary is None):
            raise ValueError("logits output requires its runner and vocabulary")
        # SGLang copies and relays these zeros before it processes the step; the decode rows that
        # follow take the selected token on the device.
        super().__init__(
            logits_output=LogitsProcessorOutput(next_token_logits=None),
            next_token_ids=torch.zeros(size, dtype=torch.int64),
            can_run_cuda_graph=False,
        )
        self.size = size
        self.calls = calls
        self.choices = choices
        self.logits = logits
        self.vocabulary = vocabulary
        self.runner = runner

    def collect(self) -> None:
        """Replace the step's tokens in the result SGLang is about to process, once."""
        if not self.calls:
            return
        ids = torch.zeros(self.size, dtype=torch.int64)
        if self.logits:
            choices = [self.choices[request] for kept, _ in self.calls for request, _ in kept]
            samplers = []
            for choice in choices:
                if choice.sampler is None:
                    raise RuntimeError("logits output has no Rust sampler")
                samplers.append(choice.sampler)
            allowed = [choice.allowed_mask for choice in choices]
            masks = None
            if any(mask is not None for mask in allowed):
                mask_width = next(mask.size for mask in allowed if mask is not None)
                masks = np.full((len(allowed), mask_width), 0xFF, dtype=np.uint8)
                for row, mask in enumerate(allowed):
                    if mask is not None:
                        masks[row] = mask
            submissions = [submission for _, submission in self.calls]
            sampled, _ = engine.sampling.sample_hbm_batch(
                samplers,
                submissions,
                allowed_token_masks=masks,
                vocabulary=self.vocabulary,
            )
            if self.runner is None:
                raise RuntimeError("logits output requires its scheduled runner")
            token_values = engine.HostTensor(sampled, dtype="int32").to_hbm(
                self.runner.model.loaded.core.device
            )
            row = 0
            for kept, _ in self.calls:
                for request, _ in kept:
                    choice = self.choices[request]
                    ids[choice.result_row] = sampled[row]
                    self.runner.selected[choice.slot] = Token(choice.request_id, token_values, row)
                    row += 1
        else:
            submissions: list[engine.decoder.Submission] = []
            source_indexes: dict[int, int] = {}
            rows = []
            choices = []
            for kept, submission in self.calls:
                key = id(submission)
                if key not in source_indexes:
                    source_indexes[key] = len(submissions)
                    submissions.append(submission)
                for row, (request, _) in enumerate(kept):
                    choices.append(self.choices[request])
                    rows.append((source_indexes[key], row))
            tokens = engine.decoder.read_tokens(submissions, rows)
            for choice, token in zip(choices, tokens, strict=True):
                ids[choice.result_row] = token
        self.next_token_ids = ids
        self.calls = ()


def issue(runner: Runner, model: Model, batch: ScheduleBatch, *, overlap: bool) -> Sampled:
    """Submit scheduled rows; logits sampling resolves before dependent overlap rows may run."""
    issued = runner.issued
    # SGLang processes a step before it issues the second one after it, or the next one without
    # overlap, and the plugin's hook publishes its selected tokens as SGLang processes it.
    while len(issued) > (1 if overlap else 0):
        match issued.popleft():
            case Sampled(calls=calls) if calls:
                raise RuntimeError("SGLang processed a step without collecting its tokens")
            case Sampled():
                pass
    schedule = Schedule.parse(batch)
    sampling = batch.sampling_info
    # SGLang fills the step's grammars as it builds a ForwardBatch, which the engine call skips.
    sampling.grammars = [request.grammar for request in batch.reqs] if batch.has_grammar else None
    # SGLang's overlap loop hands the step a copy that holds its penalties; its other loop hands its
    # own, which keeps changing.
    if sampling.penalizer_orchestrator is not None:
        sampling = sampling.copy_for_forward()
    delayed_grammar = overlap and batch.has_grammar
    if not delayed_grammar:
        sampling.update_regex_vocab_mask()
    loaded = model.core.model
    if loaded is None:
        raise RuntimeError(RELEASED)
    if loaded.output == engine.decoder.Output.TOKENS:
        if device_argmax(model, sampling, logprob=schedule.logprob) is None:
            raise NotImplementedError("this model returns tokens only; sampling requires logits")
        logits = False
    elif loaded.output == engine.decoder.Output.LOGITS:
        if (
            schedule.logprob
            or sampling.has_custom_logit_processor
            or sampling.has_watermark_candidates
        ):
            raise NotImplementedError(
                "SGLang logprobs, custom processors and watermarking are not served"
            )
        logits = True
    else:
        raise NotImplementedError(f"generation cannot sample {loaded.output}")
    selected = runner.selected
    slots = integers(batch.req_pool_indices)
    grammar_masks = (
        grammar_token_masks(sampling, len(batch.reqs), model.core.vocabulary)
        if logits and not delayed_grammar
        else [None] * len(batch.reqs)
    )
    choices = {
        i: Choice(
            i,
            slot,
            str(request.rid),
            request_sampler(runner, request, slot) if logits else None,
            grammar_masks[i],
        )
        for i, (request, slot) in enumerate(zip(batch.reqs, slots, strict=True))
    }
    # A decoding request's one row is the token its last step selected.
    decode, running = batch.forward_mode.is_decode(), set(batch.decoding_reqs or ())
    feed = {
        i: token.operand()
        for i, request in enumerate(batch.reqs)
        if (decode or request in running)
        and (token := selected.get(slots[i])) is not None
        and token.request_id == str(request.rid)
    }
    outputs = sequence.forward(
        runner, batch, schedule.inputs, keep_all_rows=schedule.logprob, feed=feed
    )
    calls = tuple((kept, tokens) for kept, tokens in outputs if kept)
    if not logits:
        # Keep device-selected tokens available before SGLang processes the result.
        for kept, tokens in calls:
            for row, (i, _) in enumerate(kept):
                choice = choices[i]
                selected[choice.slot] = Token(choice.request_id, tokens, row)
    result = Sampled(
        calls, len(slots), choices, logits=logits, vocabulary=model.core.vocabulary, runner=runner
    )
    if logits:
        if delayed_grammar:
            # SGLang processes the previous result/FSM before invoking delayed sampling,
            # then publishes this token before the next scheduler iteration consumes it.
            def collect_grammar() -> Sampled:
                sampling.update_regex_vocab_mask()
                masks = grammar_token_masks(sampling, len(choices), model.core.vocabulary)
                result.choices = {
                    row: replace(choice, allowed_mask=masks[row]) for row, choice in choices.items()
                }
                result.collect()
                return result

            result.delay_sample_func = collect_grammar
        else:
            # Resolve host sampling before an overlap step can read its dependent token.
            result.collect()
    issued.append(result)
    return result


def request_sampler(runner: Runner, request: Req, slot: int) -> engine.sampling.LogitsSampler:
    """Reuse the engine's per-request sampler, mapping SGLang's sampling fields once per request."""
    import furiosa_opt_engine as engine

    request_id = request.rid
    previous = runner.samplers.get(slot)
    if previous is not None and previous[0] == request_id:
        return previous[1]
    params = request.sampling_params
    top_k = int(params.top_k)
    min_p = float(params.min_p)
    seed = params.sampling_seed
    temperature = float(params.temperature)
    if top_k == 1:
        # SGLang normalizes temperature zero to temperature one and top_k one.
        temperature = 0.0
    stop_ids = set(params.stop_token_ids or ()) | set(request.eos_token_ids or ())
    stop_ids.update(request.tokenizer.additional_stop_token_ids or ())
    if request.tokenizer.eos_token_id is not None:
        stop_ids.add(request.tokenizer.eos_token_id)
    sampler = engine.sampling.LogitsSampler(
        request_id,
        0,
        [int(token) for token in request.origin_input_ids],
        [int(token) for token in request.output_ids],
        seed=None if seed is None else int(seed) % (1 << 64),
        min_tokens=int(params.min_new_tokens),
        temperature=temperature,
        top_p=float(params.top_p),
        top_k=top_k if top_k > 0 else None,
        min_p=min_p if min_p > 0.0 else None,
        stop_token_ids=sorted(int(token) for token in stop_ids),
        repetition_penalty=float(params.repetition_penalty),
        presence_penalty=float(params.presence_penalty),
        frequency_penalty=float(params.frequency_penalty),
        logit_bias={int(token): bias for token, bias in (params.logit_bias or {}).items()},
    )
    runner.samplers[slot] = (request_id, sampler)
    return sampler


def grammar_token_masks(
    sampling: SamplingBatchInfo, rows: int, vocabulary: int
) -> list[np.ndarray | None]:
    """Copy constrained SGLang grammar rows to host memory in one device transfer."""
    grammars = sampling.grammars
    mask = sampling.grammar_mask
    if grammars is not None and len(grammars) != rows:
        raise RuntimeError("SGLang grammar rows do not match the scheduled batch")
    if not grammars or not any(grammar is not None for grammar in grammars):
        return [None] * rows
    if mask is None:
        raise RuntimeError("SGLang did not prepare the grammar mask for a scheduled request")
    constrained_rows = [row for row, grammar in enumerate(grammars) if grammar is not None]
    words = mask.vocab_mask[constrained_rows].detach().cpu().numpy()
    byte_count = (vocabulary + 7) // 8
    result: list[np.ndarray | None] = [None] * rows
    for offset, row in enumerate(constrained_rows):
        packed = words[offset].reshape(-1).view(np.uint8)[:byte_count]
        result[row] = np.ascontiguousarray(packed)
    return result


def device_argmax(
    model: Model, sampling: SamplingBatchInfo, *, logprob: bool
) -> engine.Decoder | None:
    """The causal model whose device argmax selects the tokens SGLang's sampler would, if any: a
    greedy step without logprobs, penalties, grammar, logit bias or sampling masks."""
    match model:
        case Model(core=Decoder(weights=None)):
            raise RuntimeError(RELEASED)
        case Model(
            core=Decoder(model=engine.Decoder(output=engine.decoder.Output.TOKENS) as causal)
        ):
            pass
        case Model():
            return None
        case _:
            assert_never(model)
    greedy = (
        sampling.is_all_greedy
        and not logprob
        and not sampling.grammars
        and sampling.logit_bias is None
        and sampling.acc_additive_penalties is None
        and sampling.acc_scaling_penalties is None
        and sampling.sampling_mask_batch_indices is None
        and not sampling.has_custom_logit_processor
        and not sampling.has_watermark_candidates
    )
    return causal if greedy else None
