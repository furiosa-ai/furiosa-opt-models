"""SGLang framing adaptation around shared decoder-boundary records."""

import pickle
from contextlib import contextmanager
from typing import cast

import pytest
import torch

import furiosa_opt_engine as engine
from furiosa_opt_engine.framework import TokenFraming
from furiosa_opt_sglang import batch

pytestmark = pytest.mark.cpu


def test_scheduled_batch_keeps_tensor_and_extracts_only_host_rows() -> None:
    tokens = torch.tensor([1, 2, 3])
    parsed = batch.ScheduledBatch.parse(tokens, [2, 1], [7, 1])
    assert torch.equal(parsed.input_ids, tokens)
    assert parsed.lengths == (2, 1)
    assert parsed.cached == (5, 0)
    assert parsed.token_framing == TokenFraming(3, (2, 1), (7, 1))
    assert parsed.host_token_ids([0, 2]) == [1, 0, 3]


def test_framing_refusal_survives_framework_error_handling() -> None:
    """Context managers rewrite refusal tracebacks, and process pools pickle them."""

    @contextmanager
    def scope():
        yield

    error = ValueError("framework batch framing is invalid")
    error.tokens = 1
    error.scheduled = 2
    error.lengths = [2]
    error.totals = [2]
    with pytest.raises(batch.Framing) as refused, scope():
        batch.raise_framing(error)
    restored = cast("batch.Framing", pickle.loads(pickle.dumps(refused.value)))
    assert (restored.tokens, restored.scheduled) == (1, 2)


@pytest.mark.parametrize(("ids", "vocabulary"), [([-1], 32), ([32], 32), ([0], None)])
def test_admission_refuses_ids_outside_the_vocabulary(
    ids: list[int], vocabulary: int | None
) -> None:
    with pytest.raises(ValueError, match="vocabulary"):
        engine.decoder.admit_token_ids(ids, vocabulary)
