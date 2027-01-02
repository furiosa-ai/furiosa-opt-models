"""Speculative decoding keeps the tokens of the target decoding alone."""

from __future__ import annotations

import json
from typing import Any, Final

import pytest
from serving import DEFAULT, EMBEDDING_WITNESS, Chips
from tests.integrations.inventory import INVENTORY

NGRAM = ("--speculative-algorithm", "NGRAM", "--speculative-ngram-max-bfs-breadth", "1")
STANDALONE = ("--speculative-algorithm", "STANDALONE", "--speculative-draft-model-path")
PARALLEL: Final = "amd/PARD-Qwen3-0.6B"
SPEC_REPEATED: Final = "Repeat: red blue red blue red blue"
SPEC_LONG: Final = "Explain briefly. " * 24 + "The capital of France is"


@pytest.fixture(scope="module")
def speculative_baseline(
    tmp_path_factory: pytest.TempPathFactory, chips: Chips
) -> tuple[list[tuple[list[str], int]], list[list[list[int]]]]:
    """Ordinary greedy answers for the speculative parity requests, computed once per module from
    the batch-invariant load speculation verifies on."""
    with chips.serve(
        tmp_path_factory, DEFAULT | {"flags": ["--enable-deterministic-inference"]}
    ) as send:
        with send("/v1/tokenize", {"prompt": SPEC_LONG}) as response:
            length = len(json.load(response)["tokens"])
        # The context holds 128 tokens; the last request's final chains run out of room.
        requests = [
            ([SPEC_REPEATED, "The capital of France is"], 16),
            ([SPEC_LONG], 128 - length),
        ]
        expected: list[list[list[int]]] = []
        for texts, tokens in requests:
            body = {"text": texts, "sampling_params": {"temperature": 0, "max_new_tokens": tokens}}
            with send("/generate", body) as response:
                expected.append([item["output_ids"] for item in json.load(response)])
    return requests, expected


@pytest.mark.parametrize("algorithm", ["ngram", "standalone"])
@pytest.mark.feature(name="Speculative decoding (ngram, suffix, draft model)")
def test_speculative_parity(
    tmp_path_factory: pytest.TempPathFactory,
    chips: Chips,
    speculative_baseline: tuple[list[tuple[list[str], int]], list[list[list[int]]]],
    algorithm: str,
) -> None:
    """Speculation accepts drafts and returns the greedy tokens of ordinary generation, for a batch
    of requests of different lengths and up to the context's last token."""
    requests, expected = speculative_baseline
    # TODO(upstream): SGLang's speculative_hook reads draft config without revision; pass snapshot.
    flags = (
        [*NGRAM, "--speculative-num-draft-tokens", "4"]
        if algorithm == "ngram"
        else [*STANDALONE, INVENTORY.snapshot("Qwen/Qwen3-0.6B")]
    )
    with chips.serve(tmp_path_factory, DEFAULT | {"flags": flags}) as send:
        answers = []
        for texts, tokens in requests:
            body = {"text": texts, "sampling_params": {"temperature": 0, "max_new_tokens": tokens}}
            with send("/generate", body) as response:
                answers.append(json.load(response))
    assert [[item["output_ids"] for item in answer] for answer in answers] == expected
    assert max(item["meta_info"]["spec_accept_length"] for answer in answers for item in answer) > 1


@pytest.mark.feature(name="Speculative decoding (ngram, suffix, draft model)")
def test_parallel_draft_parity(
    tmp_path_factory: pytest.TempPathFactory,
    chips: Chips,
    speculative_baseline: tuple[list[tuple[list[str], int]], list[list[list[int]]]],
) -> None:
    """A parallel draft named by its remote ID and pinned revision is accepted and returns the
    greedy tokens of ordinary generation."""
    requests, expected = speculative_baseline
    revision = ("--speculative-draft-model-revision", INVENTORY.revisions[PARALLEL])
    flags = [*STANDALONE, PARALLEL, *revision]
    with chips.serve(tmp_path_factory, DEFAULT | {"flags": flags}) as send:
        answers = []
        for texts, tokens in requests:
            body = {"text": texts, "sampling_params": {"temperature": 0, "max_new_tokens": tokens}}
            with send("/generate", body) as response:
                answers.append(json.load(response))
    assert [[item["output_ids"] for item in answer] for answer in answers] == expected
    assert max(item["meta_info"]["spec_accept_length"] for answer in answers for item in answer) > 1


@pytest.mark.parametrize(
    ("row", "draft", "requirement"),
    [
        pytest.param(
            DEFAULT,
            "mistralai/Mistral-7B-v0.3",
            "speculative_draft_model_path requires the target's token-to-id mapping",
            id="draft-tokenizer",
        ),
        pytest.param(
            EMBEDDING_WITNESS | {"flags": list(NGRAM)},
            None,
            "speculative_algorithm requires a causal attention language model",
            id="embedding-target",
        ),
    ],
)
@pytest.mark.feature(name="Speculative decoding (ngram, suffix, draft model)")
def test_refuses_checkpoints(
    tmp_path_factory: pytest.TempPathFactory,
    chips: Chips,
    row: dict[str, Any],
    draft: str | None,
    requirement: str,
) -> None:
    """A draft or target checkpoint speculation cannot serve stops the server with the reason."""
    if draft is not None:
        row = row | {"flags": [*STANDALONE, INVENTORY.snapshot(draft)]}
    assert f"furiosa-opt-sglang {requirement}" in chips.refusal(tmp_path_factory, row)
