"""Data parallelism serves independent replicas on leased chips, and TP preserves greedy tokens."""

from __future__ import annotations

import json
from collections.abc import Callable
from http.client import HTTPResponse
from typing import Any

import pytest
from serving import DEFAULT, TOP, Chips


@pytest.mark.parametrize(
    "server",
    [DEFAULT | {"flags": ["--dp-size", "2", "--load-balance-method", "round_robin"]}],
    indirect=True,
    ids=["dp2"],
)
@pytest.mark.feature(name="Data parallelism")
def test_replicas_answer_alike(server: Callable[..., HTTPResponse]) -> None:
    """Two data-parallel replicas, each on its own chip and taking requests in turn, answer one
    prompt with the same greedy tokens."""
    params = {"temperature": 0, "max_new_tokens": 8, "ignore_eos": True}
    answers = []
    for _ in range(2):
        body = {"text": "The capital of France is", "sampling_params": params}
        with server("/generate", body) as response:
            answers.append(json.load(response)["output_ids"])
    assert answers[0] == answers[1]


@pytest.mark.feature(name="Tensor parallelism over a compiled chip count")
@pytest.mark.feature(name="Sampling, logprobs and logit controls")
@pytest.mark.parametrize("row", [DEFAULT], ids=[DEFAULT["id"]])
def test_preserves_tokens(
    tmp_path_factory: pytest.TempPathFactory, chips: Chips, row: dict[str, Any]
) -> None:
    """TP2 and TP1 greedy tokens are mutually top-five-close from their first differing token."""
    results = []
    for tensor in (1, 2):
        configured = row | {"flags": ["--tp-size", str(tensor), "--context-length", "1024"]}
        with chips.serve(tmp_path_factory, configured) as send:
            body = {
                "text": "The capital of France is",
                "return_logprob": True,
                "top_logprobs_num": TOP,
                "sampling_params": {"temperature": 0, "max_new_tokens": 8, "ignore_eos": True},
            }
            with send("/generate", body) as response:
                results.append(json.load(response))
    first, second = results
    assert len(first["output_ids"]) == len(second["output_ids"]) == 8
    differing = False
    for a, b, left, right in zip(
        first["output_ids"],
        second["output_ids"],
        first["meta_info"]["output_top_logprobs"],
        second["meta_info"]["output_top_logprobs"],
        strict=True,
    ):
        differing |= a != b
        if differing:
            assert a in {token for _, token, _ in right}
            assert b in {token for _, token, _ in left}
