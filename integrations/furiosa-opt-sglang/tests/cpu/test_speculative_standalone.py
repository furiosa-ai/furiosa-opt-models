from dataclasses import dataclass
from types import SimpleNamespace

import pytest

from furiosa_opt_sglang.speculative import standalone


class Submission:
    def __init__(self, tokens: list[int]) -> None:
        self.tokens = tokens


@dataclass(frozen=True)
class ScheduledBatchResult:
    submission: Submission
    input_rows: range
    kept_rows: list[int]


class Request:
    def __init__(self, rid: str, tokens: tuple[int, ...], drafts: int, blocks: tuple[int, ...]):
        self.rid = rid
        self.tokens = tokens
        self.drafts = drafts
        self.blocks = blocks

    @property
    def cached(self) -> int:
        return len(self.tokens) - 1


class Model:
    def __init__(self) -> None:
        self.calls: list[tuple[list, list, list, dict]] = []
        self.results: list[list[ScheduledBatchResult]] = []

    def forward_scheduled_batch(
        self,
        weights,
        *,
        token_sources,
        scheduled_rows,
        sequence_inputs,
        keep_all_rows,
        cache,
        **kwargs,
    ) -> list[ScheduledBatchResult]:
        self.calls.append(
            (
                list(token_sources),
                list(scheduled_rows),
                list(sequence_inputs),
                {"keep_all_rows": keep_all_rows, **kwargs},
            )
        )
        kept = [
            index
            for index, row in enumerate(scheduled_rows)
            if keep_all_rows or row.last_in_sequence_chunk
        ]
        outputs = []
        for start in range(0, len(scheduled_rows), 2):
            end = min(start + 2, len(scheduled_rows))
            chunk_kept = [index for index in kept if start <= index < end]
            if "host_token_ids" in kwargs:
                tokens = [10 + scheduled_rows[index].sequence_index * 10 for index in chunk_kept]
            else:
                tokens = [
                    token_sources[scheduled_rows[index].source_index].tokens[
                        scheduled_rows[index].source_row
                    ]
                    + 1
                    for index in chunk_kept
                ]
            outputs.append(ScheduledBatchResult(Submission(tokens), range(start, end), chunk_kept))
        self.results.append(outputs)
        return outputs


def test_model_drafts_batch_requests_and_dependent_steps(monkeypatch) -> None:
    """Independent request rows share calls; later tokens follow each request's prior output."""
    engine = SimpleNamespace(
        decoder=SimpleNamespace(
            prune_submissions=lambda submissions: list(submissions),
            read_tokens=lambda submissions, rows: [
                submissions[source].tokens[row] for source, row in rows
            ],
        )
    )
    monkeypatch.setattr(standalone, "engine", engine)
    draft = object.__new__(standalone.Draft)
    draft.decoder = SimpleNamespace(vocabulary=100)
    draft.model = Model()
    draft.weights = object()
    draft.cache = object()
    draft.held = {}
    draft.init_submissions(engine.decoder)

    result = draft.propose(
        (
            Request("a", (1, 2, 3), 2, (0, 1)),
            Request("b", (4, 5), 3, (2,)),
        )
    )

    assert result == ((10, 11), (20, 21, 22))
    assert len(draft.model.calls) == 3
    prefill, first_step, second_step = draft.model.calls
    assert prefill[3]["host_token_ids"] == [1, 2, 3, 4, 5]
    assert [row.position for row in first_step[1]] == [3, 2]
    assert [(row.source_index, row.source_row) for row in first_step[1]] == [(0, 0), (1, 0)]
    assert second_step[1][0].position == 3
    assert second_step[1][0].source_row == 1
    assert draft.held == {"a": 4, "b": 4}
    assert [(output.input_rows, output.kept_rows) for output in draft.model.results[0]] == [
        (range(0, 2), []),
        (range(2, 4), [2]),
        (range(4, 5), [4]),
    ]


def test_retain_many_keeps_new_work_when_old_completion_fails(monkeypatch) -> None:
    old, new = object(), object()

    def fail(_submissions):
        raise RuntimeError("old completion failed")

    monkeypatch.setattr(
        standalone,
        "engine",
        SimpleNamespace(decoder=SimpleNamespace(prune_submissions=fail)),
    )
    draft = object.__new__(standalone.Draft)
    draft.init_submissions(standalone.engine.decoder)
    draft.inflight = [old]

    with pytest.raises(RuntimeError, match="old completion failed"):
        draft.retain_many([new])

    assert draft.inflight == [old, new]
