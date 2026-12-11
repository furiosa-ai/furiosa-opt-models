"""Embedding outputs keep either all hidden rows or selected score-head rows."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from sglang.srt.layers.pooler import EmbeddingPoolerOutput, Pooler, PoolingType

import furiosa_opt_engine as engine
from furiosa_opt_sglang import embedding


class Block:
    """A host-readable engine result block for the pooling unit tests."""

    def __init__(self, rows: torch.Tensor) -> None:
        self.rows = rows

    def to_host(self) -> Block:
        return self

    def numpy(self) -> object:
        return self.rows.numpy()


def scheduled_batch() -> SimpleNamespace:
    """Two sequences with input lengths two and one."""
    return SimpleNamespace(
        input_ids=torch.tensor([1, 2, 3]),
        extend_lens=[2, 1],
        seq_lens=torch.tensor([2, 1]),
    )


def forward_batch() -> SimpleNamespace:
    return SimpleNamespace(
        dimensions=None,
        extend_seq_lens=torch.tensor([2, 1]),
        return_pooled_hidden_states=False,
    )


def test_score_rows_are_not_pooled_again(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep one-label scores and ignore the unspecified padded columns."""
    scores = torch.full((2, 256), 1_000.0)
    scores[:, 0] = torch.tensor([1.0, 3.0])
    calls: list[bool] = []

    def run(*args: object, every: bool, **kwargs: object) -> object:
        calls.append(every)
        return iter([(None, Block(scores))])

    class UnusedPooler:
        def forward(self, *_: object) -> EmbeddingPoolerOutput:
            raise AssertionError("score rows already contain one result per sequence")

    monkeypatch.setattr(embedding.sequence, "forward", run)
    model = SimpleNamespace(
        core=SimpleNamespace(
            model=SimpleNamespace(output=engine.decoder.Output.SCORES, num_labels=1)
        ),
        pooler=UnusedPooler(),
    )

    output = embedding.pool(object(), model, scheduled_batch(), forward_batch())

    assert calls == [False]
    assert output.embeddings.shape == (2, 1)
    assert torch.equal(output.embeddings[:, 0], torch.tensor([1.0, 3.0]))


def test_score_rows_join_calls_and_keep_their_labels(monkeypatch: pytest.MonkeyPatch) -> None:
    """Score rows of several calls join in order, each cut to the head's three label columns."""
    scores = torch.arange(2 * 256, dtype=torch.float32).reshape(2, 256)

    def run(*args: object, every: bool, **kwargs: object) -> object:
        return iter([(None, Block(scores[:1])), (None, Block(scores[1:]))])

    monkeypatch.setattr(embedding.sequence, "forward", run)
    model = SimpleNamespace(
        core=SimpleNamespace(
            model=SimpleNamespace(output=engine.decoder.Output.SCORES, num_labels=3)
        ),
        pooler=None,
    )

    output = embedding.pool(object(), model, scheduled_batch(), forward_batch())

    assert torch.equal(output.embeddings, scores[:, :3])


def test_hidden_rows_keep_last_pooling(monkeypatch: pytest.MonkeyPatch) -> None:
    """Hidden-row embeddings still select each sequence's final row with the LAST pooler."""
    rows = torch.tensor([[0.0, 1.0], [2.0, 3.0], [4.0, 5.0]])
    calls: list[bool] = []

    def run(*args: object, every: bool, **kwargs: object) -> object:
        calls.append(every)
        return iter([(None, Block(rows))])

    monkeypatch.setattr(embedding.sequence, "forward", run)
    model = SimpleNamespace(
        core=SimpleNamespace(model=SimpleNamespace(output=engine.decoder.Output.HIDDEN)),
        pooler=Pooler(PoolingType.LAST, normalize=False),
    )

    output = embedding.pool(object(), model, scheduled_batch(), forward_batch())

    assert calls == [True]
    assert torch.equal(output.embeddings, rows[[1, 2]])
