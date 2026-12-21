"""Draft each request on a draft model, whose cache follows the target's block tables."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, final

from pydantic import BaseModel
from sglang.srt.runtime_context import get_model, get_serving
from sglang.srt.utils.hf_transformers.tokenizer import get_tokenizer

import furiosa_opt_engine as engine
from furiosa_opt_engine.frontend import SubmissionTracker
from furiosa_opt_sglang.batch import ScheduledInputRow, ScheduledSequence
from furiosa_opt_sglang.checkpoint import checkout
from furiosa_opt_sglang.decoder import Decoder, Location
from furiosa_opt_sglang.platform import Refused

if TYPE_CHECKING:
    from collections.abc import Set

    from furiosa_opt_sglang.platform import Standalone
    from furiosa_opt_sglang.speculative import Decoding


class Config(BaseModel):
    """The config field of a draft checkpoint the draft check reads: its token embedding's rows."""

    vocab_size: int


@final
class Draft(SubmissionTracker[engine.decoder.Submission]):
    """A draft model on the target's device, with a cache of as many blocks as the target's, which
    `allocate` makes once the target's token pool is sized."""

    def __init__(self, options: Standalone, target: Decoder, context: int) -> None:
        serving, model = get_serving(), get_model()
        path, revision = (
            options.speculative_draft_model_path,
            options.speculative_draft_model_revision,
        )
        vocabularies = [
            get_tokenizer(
                name,
                tokenizer_mode=serving.tokenizer_mode,
                trust_remote_code=model.trust_remote_code,
                tokenizer_revision=version,
                tokenizer_backend=serving.tokenizer_backend,
            ).get_vocab()
            for name, version in ((path, revision), (serving.tokenizer_path, model.revision))
        ]
        if vocabularies[0] != vocabularies[1]:
            raise Refused(
                "speculative_draft_model_path",
                "speculative_draft_model_path requires the target's token-to-id mapping",
            )
        directory = checkout(path, revision)
        config = Config.model_validate_json((Path(directory) / "config.json").read_bytes())
        checkpoint = Location(directory, None)
        mapped = checkpoint.mapped()
        try:
            draft_model = engine.Decoder(mapped, chips=target.model.chips)
        except (NotImplementedError, ValueError) as error:
            raise Refused("speculative_draft_model_path", str(error)) from None
        match draft_model.cache.groups:
            case [engine.decoder.Group(kind=engine.decoder.Kind.Paged(), window=None) as group]:
                pool = draft_model.cache.pools[group.pool]
            case _:
                raise NotImplementedError("the plugin pages only one full-history attention group")
        if not (
            draft_model.output == engine.decoder.Output.TOKENS
            and config.vocab_size == target.vocabulary
            and pool.block == target.pool.block
            and draft_model.window >= context
        ):
            raise Refused(
                "speculative_draft_model_path",
                "speculative_draft_model_path requires a causal model of the target vocabulary"
                + " and blocks, whose window holds the context",
            )
        try:
            # The draft shares the target's chips, whose memory the target's token pool then sizes.
            draft_weights = draft_model.load(mapped, target.device)
        except (NotImplementedError, ValueError) as error:
            raise Refused("speculative_draft_model_path", str(error)) from None
        self.decoder: Decoder = Decoder(
            draft_model,
            draft_weights,
            None,
            checkpoint,
            target.device,
            config.vocab_size,
            pool,
            group.layers,
        )
        self.model: engine.Decoder = draft_model
        self.weights: engine.Weights = draft_weights
        self.cache: engine.decoder.Cache | None = None
        self.init_submissions(engine.decoder)
        # How many leading tokens of each request the draft cache holds.
        self.held: dict[str, int] = {}

    def allocate(self, blocks: int) -> None:
        """The draft cache, of the target cache's `blocks` blocks."""
        self.cache = engine.decoder.Cache(self.model.cache, self.decoder.device, blocks)

    def propose(self, requests: tuple[Decoding, ...]) -> tuple[tuple[int, ...], ...]:
        """Each request's greedy drafts after its last token, caching the tokens the draft model has
        not seen first."""
        decoder, model, weights, cache = self.decoder, self.model, self.weights, self.cache
        if cache is None:
            raise RuntimeError("the target's token pool must be sized before drafting")
        self.held = {request.rid: self.held.get(request.rid, 0) for request in requests}
        active = [(index, request) for index, request in enumerate(requests) if request.drafts]
        proposed: list[list[int]] = [[] for _ in requests]
        if not active:
            return tuple(map(tuple, proposed))

        # Prefill every active request in one call; Rust splits it only at the decoder's limits.
        token_sources: list[engine.HbmTensor | engine.decoder.Submission] = []
        sequences: list[ScheduledSequence] = []
        scheduled_rows = []
        host_token_ids: list[int] = []
        final_row_requests: dict[int, int] = {}
        for request_index, request in active:
            sequence = len(sequences)
            sequences.append(ScheduledSequence([request.blocks], None))
            start = min(self.held[request.rid], request.cached)
            tokens = request.tokens[start:]
            for offset, token in enumerate(tokens):
                row = len(scheduled_rows)
                host_token_ids.append(token)
                scheduled_rows.append(
                    ScheduledInputRow(
                        sequence,
                        start + offset,
                        start + offset + 1 == len(request.tokens),
                        0,
                        row,
                    )
                )
                if start + offset + 1 == len(request.tokens):
                    final_row_requests[row] = request_index
        calls = model.forward_scheduled_batch(
            weights,
            token_sources=token_sources,
            scheduled_rows=scheduled_rows,
            sequence_inputs=sequences,
            keep_all_rows=False,
            cache=cache,
            host_token_ids=host_token_ids,
            vocabulary_size=decoder.vocabulary,
        )
        self.retain_many([result.submission for result in calls])
        draft_rows: dict[int, list[tuple[engine.decoder.Submission, int]]] = {
            index: [] for index, _ in active
        }
        for output in calls:
            for output_row, input_row in enumerate(output.kept_rows):
                request_index = final_row_requests.get(input_row)
                if request_index is not None:
                    draft_rows[request_index].append((output.submission, output_row))
        if any(not draft_rows[index] for index, _ in active):
            raise RuntimeError("the draft prefill did not return every request's final token row")

        # One scheduler batch per dependent draft position; each row reads that request's prior row.
        for offset in range(1, max(request.drafts for _, request in active)):
            live = [(index, request) for index, request in active if request.drafts > offset]
            token_sources = []
            source_indexes: dict[int, int] = {}
            sequences: list[ScheduledSequence] = []
            scheduled_rows = []
            for request_index, request in live:
                submission, row = draft_rows[request_index][-1]
                key = id(submission)
                if key not in source_indexes:
                    source_indexes[key] = len(token_sources)
                    token_sources.append(submission)
                sequences.append(ScheduledSequence([request.blocks], None))
                scheduled_rows.append(
                    ScheduledInputRow(
                        len(sequences) - 1,
                        request.cached + offset,
                        True,
                        source_indexes[key],
                        row,
                    )
                )
            calls = model.forward_scheduled_batch(
                weights,
                token_sources=token_sources,
                scheduled_rows=scheduled_rows,
                sequence_inputs=sequences,
                keep_all_rows=False,
                cache=cache,
            )
            self.retain_many([result.submission for result in calls])
            step_outputs = {}
            for output in calls:
                for output_row, input_row in enumerate(output.kept_rows):
                    request_index, _ = live[input_row]
                    step_outputs[request_index] = (output.submission, output_row)
            if len(step_outputs) != len(live):
                raise RuntimeError("the draft step did not return every active request's token row")
            for request_index, output in step_outputs.items():
                draft_rows[request_index].append(output)

        # Read all requests' draft rows in one Rust call and restore their original order.
        submissions: list[engine.decoder.Submission] = []
        source_indexes = {}
        selected_rows = []
        selected_for_request: dict[int, list[int]] = {index: [] for index, _ in active}
        for request_index, _request in active:
            for submission, row in draft_rows[request_index]:
                key = id(submission)
                if key not in source_indexes:
                    source_indexes[key] = len(submissions)
                    submissions.append(submission)
                selected_for_request[request_index].append(len(selected_rows))
                selected_rows.append((source_indexes[key], row))
        tokens = engine.decoder.read_tokens(submissions, selected_rows)
        for request_index, request in active:
            proposed[request_index] = [tokens[row] for row in selected_for_request[request_index]]
            self.held[request.rid] = request.cached + request.drafts
        return tuple(map(tuple, proposed))

    def forget(self, rids: Set[str]) -> None:
        """Drop the cached tokens of `rids`."""
        self.held = {rid: count for rid, count in self.held.items() if rid not in rids}

    def reset(self) -> None:
        self.held.clear()
