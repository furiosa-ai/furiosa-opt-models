"""vLLM sequence metadata local to the adapter."""

from dataclasses import dataclass
from types import SimpleNamespace

import pytest

import furiosa_opt_engine as engine
from furiosa_opt_vllm import generation
from furiosa_opt_vllm.batch import Row
from furiosa_opt_vllm.decoder import Decoder
from furiosa_opt_vllm.generation import paged, sequence

pytestmark = pytest.mark.cpu


def test_row_marks_the_last_input_in_a_sequence_chunk() -> None:
    row = Row("request-1", 17, True)
    assert row.sequence == "request-1"
    assert row.position == 17
    assert row.last_in_sequence_chunk


@dataclass(frozen=True)
class ScheduledResult:
    submission: object
    input_rows: range
    kept_rows: list[int]


@pytest.mark.parametrize("drafts", [[], [5, 6]], ids=["prefill", "speculative"])
def test_forward_consumes_structured_chunk_results(
    monkeypatch: pytest.MonkeyPatch, drafts: list[int]
) -> None:
    """Non-iterable native results preserve request progress and each kept output's local row."""
    tokens = [1, 2, 3, 4]
    request = SimpleNamespace(
        num_computed_tokens=0,
        num_tokens=4,
        num_prompt_tokens=4,
        prompt_embeds=None,
        prompt_token_ids=tokens,
        prompt_is_token_ids=None,
        get_token_id=lambda position: tokens[position],
    )
    scheduler = SimpleNamespace(
        num_scheduled_tokens={"a": 4 + len(drafts)},
        scheduled_spec_decode_tokens={"a": drafts},
    )
    runner = SimpleNamespace(
        requests={"a": request},
        adapters=None,
        selecting={},
        pooler=None,
        classifier=None,
        vllm_config=SimpleNamespace(model_config=SimpleNamespace(pooler_config=None)),
        pending=None,
    )
    final = object()
    results = [
        ScheduledResult(object(), range(0, 3), list(range(3)) if drafts else []),
        ScheduledResult(final, range(3, 4 + len(drafts)), list(range(3, 4 + len(drafts)))),
    ]
    loaded = SimpleNamespace(
        output=engine.decoder.Output.TOKENS,
        forward_scheduled_batch=lambda: None,
    )
    model = Decoder(loaded, object(), None, None, None, 32)
    monkeypatch.setattr(generation, "device_argmax", lambda *args: object())
    monkeypatch.setattr(generation, "scores_prompt", lambda *args: False)

    def forward(*args):
        rows, feed = args[-2:]
        assert [row.last_in_sequence_chunk for row in rows] == [False] * (len(rows) - 1) + [True]
        assert feed.keep_all_rows == bool(drafts)
        return results

    monkeypatch.setattr(paged, "forward", forward)

    assert sequence.forward(runner, model, scheduler) is None
    assert request.num_computed_tokens == 4 + len(drafts)
    assert runner.pending[1].values == {"a": [(final, row) for row in range(1 + len(drafts))]}
