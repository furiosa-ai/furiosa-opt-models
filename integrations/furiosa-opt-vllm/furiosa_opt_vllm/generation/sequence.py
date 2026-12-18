"""Run scheduled text rows through the decoder's calls and the shared sequence planner."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import groupby
from typing import TYPE_CHECKING, Final, assert_never

import numpy as np
import torch

import furiosa_opt_engine as engine
from furiosa_opt_vllm import embedding, generation
from furiosa_opt_vllm.batch import Row
from furiosa_opt_vllm.decoder import RELEASED, Decoder
from furiosa_opt_vllm.generation import Sampled, paged
from furiosa_opt_vllm.runner import Argmax, DeviceLogit, Logits, Runner

if TYPE_CHECKING:
    from numpy.typing import NDArray
    from vllm.v1.core.sched.output import SchedulerOutput
    from vllm.v1.outputs import ModelRunnerOutput
    from vllm.v1.worker.gpu_input_batch import CachedRequestState

# vLLM's draft at a scheduled position it has no draft for, which rejection refuses.
PLACEHOLDER: Final = -1


@dataclass(frozen=True, slots=True)
class PendingOutput:
    """One output read deferred until all scheduled decoder chunks have been submitted."""

    submission: engine.decoder.Submission


@dataclass(frozen=True, slots=True)
class PendingRow:
    """One framework row that consumes a host-bound output after the chunked batch is submitted."""

    submission: engine.decoder.Submission
    req_id: str
    request: CachedRequestState
    position: int
    row: int
    selected: int | None
    prompt: bool
    feature: bool


def token_ids(input: list[int] | NDArray[np.float32]) -> list[int]:
    match input:
        case list():
            return input
        case np.ndarray():
            raise ValueError("this entry requires token IDs, not embedding rows")
        case _:
            assert_never(input)


def forward(
    runner: Runner,
    model: Decoder,
    scheduler: SchedulerOutput,
) -> ModelRunnerOutput | None:
    loaded = model.model
    weights = model.weights
    if weights is None:
        raise RuntimeError(RELEASED)
    output = loaded.output
    language = loaded if output == engine.decoder.Output.TOKENS else None
    scheduled = dict(scheduler.num_scheduled_tokens)
    greedy = generation.device_argmax(runner, language, scheduled)
    adapters = runner.adapters
    slots = (
        adapters.activate(runner.requests[req_id] for req_id in scheduled)
        if adapters is not None
        else {}
    )
    pending = dict(scheduled)
    sampled: dict[str, list[tuple[engine.decoder.Submission, int]]] = {}
    logits: dict[str, list[torch.Tensor | DeviceLogit]] = {}
    pending_rows: list[PendingRow] = []
    features: dict[str, list[torch.Tensor]] = {req_id: [] for req_id in scheduled}
    hidden_width: int | None = None
    # The step's draft tokens by request and position, which follow the request's known tokens.
    drafts = {
        (req_id, runner.requests[req_id].num_tokens + offset): draft
        for req_id, proposed in scheduler.scheduled_spec_decode_tokens.items()
        for offset, draft in enumerate(proposed)
    }
    while pending:
        queries = (
            (
                req_id,
                position,
                request.prompt_embeds[position]
                if request.prompt_embeds is not None
                and position < request.num_prompt_tokens
                and (
                    request.prompt_token_ids is None
                    or (
                        request.prompt_is_token_ids is not None
                        and not request.prompt_is_token_ids[position]
                    )
                )
                else None,
            )
            for req_id, remaining in pending.items()
            for request in [runner.requests[req_id]]
            for position in range(
                request.num_computed_tokens, request.num_computed_tokens + remaining
            )
        )
        embedded, group = next(groupby(queries, key=lambda row: row[2] is not None))
        rows = list(group)
        ids = [row[0] for row in rows]
        positions = [row[1] for row in rows]
        requests = [runner.requests[req_id] for req_id in ids]
        held = (
            []
            if embedded
            else [
                request.get_token_id(position)
                if position < request.num_tokens
                else drafts.get((req_id, position))
                for req_id, request, position in zip(ids, requests, positions, strict=True)
            ]
        )
        # A row past its request's known tokens and drafts takes the token an uncollected call
        # selects.
        fed = {row: runner.selecting[ids[row]] for row, id in enumerate(held) if id is None}
        input = (
            torch.stack([row[2] for row in rows if row[2] is not None])
            .detach()
            .float()
            .cpu()
            .numpy()
            if embedded
            # No sampled token depends on a fed row's ID or a draft placeholder's, which
            # rejection refuses, so either embeds as token 0.
            else [0 if id is None or id == PLACEHOLDER else id for id in held]
        )
        scoring = runner.pooler is None and any(
            generation.scores_prompt(runner, request) for request in requests
        )
        keep_all_rows = scoring or runner.pooler is not None or bool(drafts)
        planned = [
            Row(
                req_id,
                position,
                position + 1 >= request.num_tokens
                and (row + 1 == len(ids) or ids[row + 1] != req_id),
            )
            for row, (req_id, request, position) in enumerate(
                zip(ids, requests, positions, strict=True)
            )
        ]
        batch_final = any(row.last_in_sequence_chunk for row in planned)
        match model:
            case Decoder():
                input_tokens = token_ids(input)
                host_token_ids = input_tokens if len(fed) < len(input_tokens) else None
                feed = paged.Feed(host_token_ids, fed, keep_all_rows, slots, model.vocabulary)
                if output == engine.decoder.Output.SCORES:
                    raise NotImplementedError("a sequence classifier's calls are not served")
                if output == engine.decoder.Output.TOKENS and (
                    scoring or (batch_final and greedy is None)
                ):
                    raise NotImplementedError(
                        "sampling and scoring read scores the engine's calls do not return"
                    )
                submissions = paged.forward(
                    runner,
                    lambda **kwargs: loaded.forward_scheduled_batch(weights, **kwargs),
                    planned,
                    feed,
                )
            case _:
                assert_never(model)
        pooling = runner.vllm_config.model_config.pooler_config
        for result in submissions:
            submission = result.submission
            chunk_start, chunk_end = result.input_rows.start, result.input_rows.stop
            kept = result.kept_rows
            selected = {row: index for index, row in enumerate(kept)}
            chunk_requests = requests[chunk_start:chunk_end]
            chunk_final = any(row.last_in_sequence_chunk for row in planned[chunk_start:chunk_end])
            read: PendingOutput | Sampled | None = None
            hidden: engine.decoder.Submission | None = None
            match output:
                case engine.decoder.Output.LOGITS:
                    read = PendingOutput(submission)
                case engine.decoder.Output.HIDDEN:
                    hidden = submission
                    if hidden_width is None:
                        hidden_width = submission.shape[1]
                case engine.decoder.Output.TOKENS:
                    read = Sampled(submission)
                case engine.decoder.Output.SCORES:
                    assert_never(output)
            # --8<-- [start:argmax]
            last_row_classifier = (
                runner.classifier is not None
                and not chunk_final
                and pooling is not None
                and pooling.get_seq_pooling_type() == "LAST"
                and all(
                    request.pooling_params is not None and request.pooling_params.task == "classify"
                    for request in chunk_requests
                )
            )
            if hidden is not None and runner.pooler is not None and not last_row_classifier:
                read = PendingOutput(hidden)
            # --8<-- [end:argmax]
            for row in range(chunk_start, chunk_end):
                req_id, request, position = ids[row], requests[row], positions[row]
                prompt = (
                    generation.scores_prompt(runner, request)
                    and position + 1 < request.num_prompt_tokens
                )
                if prompt:
                    # Prompt scores make the step score every row.
                    match read:
                        case PendingOutput():
                            pass
                        case Sampled() | None:
                            raise RuntimeError("a prompt row was read without its scores")
                        case _:
                            assert_never(read)
                if runner.pooler is not None:
                    match read:
                        case PendingOutput():
                            pass
                        case Sampled() | None if hidden is not None:
                            assert hidden_width is not None
                            features[req_id].append(torch.zeros(hidden_width))
                        case Sampled() | None:
                            raise RuntimeError("a pooled row was read without its hidden rows")
                        case _:
                            assert_never(read)
                request.num_computed_tokens += 1
                pending[req_id] -= 1
                if pending[req_id] == 0:
                    del pending[req_id]
                if request.num_computed_tokens >= request.num_tokens:
                    # Greedy steps leave each completed row's token on its own device call.
                    match read:
                        case Sampled(tokens=tokens):
                            sampled.setdefault(req_id, []).append((tokens, selected[row]))
                        case PendingOutput():
                            pass
                        case None:
                            raise RuntimeError("a completed row was read without its scores")
                        case _:
                            assert_never(read)
                complete = request.num_computed_tokens >= request.num_tokens
                native_logit = (
                    isinstance(read, PendingOutput)
                    and output == engine.decoder.Output.LOGITS
                    and complete
                    and not prompt
                )
                if native_logit:
                    logits.setdefault(req_id, []).append(DeviceLogit(submission, selected[row]))
                if isinstance(read, PendingOutput) and (
                    prompt or runner.pooler is not None or (complete and not native_logit)
                ):
                    pending_rows.append(
                        PendingRow(
                            read.submission,
                            req_id,
                            request,
                            position,
                            selected[row],
                            selected[row] if complete else None,
                            prompt,
                            runner.pooler is not None,
                        )
                    )
    if pending_rows:
        submissions: list[engine.decoder.Submission] = []
        submission_indexes: dict[int, int] = {}
        for pending_row in pending_rows:
            key = id(pending_row.submission)
            if key not in submission_indexes:
                submission_indexes[key] = len(submissions)
                submissions.append(pending_row.submission)
        outputs = engine.decoder.read_outputs(submissions)
        scores = {
            id(submission): torch.as_tensor(output)
            for submission, output in zip(submissions, outputs, strict=True)
        }
        for pending_row in pending_rows:
            rows = scores[id(pending_row.submission)]
            if pending_row.prompt:
                generation.record(
                    runner,
                    pending_row.request,
                    pending_row.position,
                    rows[pending_row.row : pending_row.row + 1],
                )
            if pending_row.feature:
                features[pending_row.req_id].append(rows[pending_row.row])
            if pending_row.selected is not None:
                logits.setdefault(pending_row.req_id, []).append(rows[pending_row.selected])
    if runner.pooler is not None:
        return embedding.pool(runner, runner.pooler, scheduled, features)
    runner.pending = (scheduler, Argmax(sampled) if greedy is not None else Logits(logits))
    return None
