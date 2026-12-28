"""Embedding outputs keep either all hidden rows or selected score-head rows."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from sglang.srt.layers.pooler import EmbeddingPoolerOutput, Pooler, PoolingType

from furiosa_opt_sglang.decoder import runner as plugin
from furiosa_opt_sglang.decoder.runner import Pooling

DEVICE = object()


class Block:
    """An engine result block on `DEVICE` for the pooling unit tests."""

    def __init__(self, rows: torch.Tensor) -> None:
        self.rows = rows

    def to_host(self, device: object) -> Block:
        assert device is DEVICE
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


def pooling(num_labels: int | None, pooler: object) -> Pooling:
    """The pooling runner over a decoder on `DEVICE`, without SGLang's initialization."""
    runner = object.__new__(Pooling)
    runner.model = SimpleNamespace(decoder=SimpleNamespace(device=DEVICE, num_labels=num_labels))
    runner.pooler = pooler
    return runner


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

    monkeypatch.setattr(plugin, "forward", run)
    runner = pooling(1, UnusedPooler())

    output = runner.pool(scheduled_batch(), forward_batch())

    assert calls == [False]
    assert output.embeddings.shape == (2, 1)
    assert torch.equal(output.embeddings[:, 0], torch.tensor([1.0, 3.0]))


def test_score_rows_join_calls_and_keep_their_labels(monkeypatch: pytest.MonkeyPatch) -> None:
    """Score rows of several calls join in order, each cut to the head's three label columns."""
    scores = torch.arange(2 * 256, dtype=torch.float32).reshape(2, 256)

    def run(*args: object, every: bool, **kwargs: object) -> object:
        return iter([(None, Block(scores[:1])), (None, Block(scores[1:]))])

    monkeypatch.setattr(plugin, "forward", run)
    runner = pooling(3, None)

    output = runner.pool(scheduled_batch(), forward_batch())

    assert torch.equal(output.embeddings, scores[:, :3])


def test_hidden_rows_keep_last_pooling(monkeypatch: pytest.MonkeyPatch) -> None:
    """Hidden-row embeddings still select each sequence's final row with the LAST pooler."""
    rows = torch.tensor([[0.0, 1.0], [2.0, 3.0], [4.0, 5.0]])
    calls: list[bool] = []

    def run(*args: object, every: bool, **kwargs: object) -> object:
        calls.append(every)
        return iter([(None, Block(rows))])

    monkeypatch.setattr(plugin, "forward", run)
    runner = pooling(None, Pooler(PoolingType.LAST, normalize=False))

    output = runner.pool(scheduled_batch(), forward_batch())

    assert calls == [True]
    assert torch.equal(output.embeddings, rows[[1, 2]])
