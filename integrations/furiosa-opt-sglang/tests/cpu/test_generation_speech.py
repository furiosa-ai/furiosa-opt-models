"""Batch planning and terminal-token rules for Qwen3-TTS SGLang generation."""

from __future__ import annotations

from types import SimpleNamespace
from typing import cast

import pytest

from furiosa_opt_sglang.generation.speech import _next_token, _Pending, _select_round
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


def test_max_frames_returns_terminal_token() -> None:
    speech = SimpleNamespace(tokenizer=SimpleNamespace(eos_token_id=9))
    state = SimpleNamespace(finished=True)

    assert _next_token(speech, cast("RequestState", state)) == 9
