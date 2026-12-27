"""Batch planning and terminal-token rules for Qwen3-TTS SGLang generation."""

from __future__ import annotations

from types import SimpleNamespace
from typing import cast

import pytest
import torch

from furiosa_opt_sglang.generation.speech import (
    _block_tables,
    _first_codes,
    _next_token,
    _Pending,
    _publish_frames,
    _select_round,
)
from furiosa_opt_sglang.tts import RequestState


def test_speech_round_batches_distinct_slots_within_row_capacity() -> None:
    pending = [
        _Pending(index, index, cast("RequestState", object()), 0, 32, False) for index in range(3)
    ]

    selected, _ = _select_round(pending, 8, None)

    assert [work.slot for work, _ in selected] == [0, 1, 2]
    assert sum(count for _, count in selected) == 8
    assert all(0 < count <= 32 for _, count in selected)


def test_speech_round_rejects_duplicate_active_slots() -> None:
    state = cast("RequestState", object())
    pending = [
        _Pending(0, 7, state, 0, 40, False),
        _Pending(1, 7, state, 0, 40, False),
        _Pending(2, 8, state, 0, 40, False),
    ]

    with pytest.raises(ValueError, match="slot more than once"):
        _select_round(pending, 4, None)


def test_speech_round_robin_advances_later_slots_when_batch_exceeds_capacity() -> None:
    state = cast("RequestState", object())
    pending = [_Pending(index, index, state, 0, 100, False) for index in range(5)]

    first, cursor = _select_round(pending, 2, None)
    assert [work.slot for work, _ in first] == [0, 1]
    for work, count in first:
        work.position += count

    second, _ = _select_round(pending, 2, cursor)
    assert [work.slot for work, _ in second] == [2, 3]


def test_block_tables_batch_select_slots_and_trim_each_context() -> None:
    works = [
        _Pending(2, 2, cast("RequestState", object()), 5, 7, True),
        _Pending(0, 0, cast("RequestState", object()), 0, 3, False),
    ]
    req_to_token = torch.arange(3 * 8).reshape(3, 8)

    tables = _block_tables(req_to_token, [(works[0], 2), (works[1], 3)], block=4)

    assert tables == [[4, 5], [0]]


def test_max_frames_returns_terminal_token() -> None:
    speech = SimpleNamespace(tokenizer=SimpleNamespace(eos_token_id=9))
    state = SimpleNamespace(finished=True)

    assert _next_token(speech, cast("RequestState", state)) == 9


def test_completion_rows_publish_to_original_request_indices() -> None:
    class FakeSpeech:
        eos = 99
        rate = 24_000
        tokenizer = SimpleNamespace(eos_token_id=eos)

        @staticmethod
        def first_row(row: list[int], state: SimpleNamespace) -> int:
            return row[0]

        @staticmethod
        def accept_frame(state: SimpleNamespace, first: int, frame: list[int]) -> None:
            state.frames.append((first, frame[0]))
            state.finished = len(state.frames) >= state.max_frames

        @staticmethod
        def audio(frames: list[tuple[int, int]]) -> list[tuple[int, int]]:
            return list(frames)

    speech = FakeSpeech()
    terminal = SimpleNamespace(
        frames=[(1, 11), (2, 22)], reference=[], max_frames=4, finished=False, exhausted=False
    )
    continuing = SimpleNamespace(
        frames=[], reference=[], max_frames=4, finished=False, exhausted=False
    )
    # Completion order differs from request-batch order, as it can after chunked scheduling.
    works = [
        _Pending(2, 12, cast("RequestState", terminal), 4, 5, True),
        _Pending(0, 10, cast("RequestState", continuing), 4, 5, True),
    ]

    firsts = _first_codes(speech, works, [[99], [10]])
    token_ids = [0, 0, 0]
    audio: list[dict[str, object] | None] = [None, None, None]
    _publish_frames(speech, works, firsts, [[220], [100]], token_ids, audio)

    assert firsts == [99, 10]
    assert terminal.frames == [(1, 11), (2, 22)]
    assert continuing.frames == [(10, 100)]
    assert token_ids == [0, 0, speech.eos]
    assert audio == [None, None, {"samples": [(1, 11), (2, 22)], "rate": 24_000}]
