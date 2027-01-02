"""Embeddings, scores and rankings match the checkpoint's own through SGLang's endpoints."""

from __future__ import annotations

import json
from collections.abc import Callable
from http.client import HTTPResponse
from typing import TYPE_CHECKING

import pytest
from serving import EMBEDDING_WITNESS, serve_each
from tests.integrations.inventory import INVENTORY
from tests.integrations.scores import ScoreReference

if TYPE_CHECKING:
    import torch


PROMPTS = ["The capital of France is Paris. " * 5, "What is a compiler?"]
EMBEDDING_ALL = INVENTORY.task("embedding")
RERANKING = INVENTORY.task("reranking")
CLASSIFICATION = INVENTORY.task("classification")


def pytest_generate_tests(metafunc: pytest.Metafunc) -> None:
    serve_each(
        metafunc,
        {
            "test_embeddings_match_transformers": EMBEDDING_ALL,
            "test_classifies": CLASSIFICATION,
            "test_refuses_embedding_options_for_score_head": CLASSIFICATION,
            "test_reranks_with_score_head": CLASSIFICATION,
        },
    )


@pytest.mark.feature(name="Classification and rewards from a score head")
def test_classifies(server: Callable[..., HTTPResponse]) -> None:
    """Compare label scores to the BF16 backbone and FP32 checkpoint projection."""
    import torch

    with server("/model_info") as response:
        checkpoint = json.load(response)["model_path"]
    with server("/v1/tokenize", {"prompt": PROMPTS}) as response:
        prompts: list[list[int]] = json.load(response)["tokens"]
    with server("/encode", {"input_ids": prompts}) as response:
        actual = torch.tensor([item["embedding"] for item in json.load(response)])
    reference = ScoreReference.load(checkpoint, INVENTORY.revisions.get(checkpoint))
    with torch.inference_mode():
        rows = torch.stack([tokens[-1] for tokens in reference.rows(prompts)])
    assert actual.shape == (len(prompts), reference.weight.shape[0])
    reference.check(actual, rows)


@pytest.mark.parametrize(
    ("path", "body", "reason"),
    [
        (
            "/v1/embeddings",
            {"model": "checkpoint", "input": PROMPTS, "dimensions": 128},
            "a score head does not support embedding dimensions",
        ),
        (
            "/encode",
            {"text": PROMPTS, "return_pooled_hidden_states": True},
            "a score head does not return pooled hidden states",
        ),
    ],
    ids=["dimensions", "pooled-hidden"],
)
@pytest.mark.feature(name="Classification and rewards from a score head")
def test_refuses_embedding_options_for_score_head(
    server: Callable[..., HTTPResponse], path: str, body: dict[str, object], reason: str
) -> None:
    """Score heads refuse embedding-only request options with HTTP 400 and their specific reason,
    and the server goes on scoring."""
    from urllib.error import HTTPError

    if path == "/v1/embeddings":
        with server("/model_info") as response:
            body = body | {"model": json.load(response)["model_path"]}
    with pytest.raises(HTTPError) as error:
        server(path, body)
    assert error.value.code == 400
    refusal = json.load(error.value)
    # SGLang's OpenAI routes answer with a flat error object; its native routes nest it.
    message = refusal["message"] if path.startswith("/v1/") else refusal["error"]["message"]
    assert reason in message
    with server("/encode", {"text": PROMPTS}) as response:
        assert response.status == 200
        assert len(json.load(response)) == len(PROMPTS)


@pytest.mark.feature(name="Reranking")
def test_reranks_with_score_head(server: Callable[..., HTTPResponse]) -> None:
    """SGLang's cross-encoder route orders documents by the checkpoint's raw score head."""
    import torch
    from transformers import AutoTokenizer

    request = {
        "query": "What is the capital of France?",
        "documents": ["Tokyo is the capital of Japan.", "Paris is the capital of France."],
    }
    with server("/model_info") as response:
        checkpoint = json.load(response)["model_path"]
    revision = INVENTORY.revisions.get(checkpoint)
    with server("/v1/rerank", request) as response:
        actual = json.load(response)
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, revision=revision)
    reference = ScoreReference.load(checkpoint, revision)
    encoded = tokenizer(
        [request["query"]] * len(request["documents"]),
        request["documents"],
        padding=True,
        return_tensors="pt",
    )
    sequences = [
        ids[mask.bool()].tolist()
        for ids, mask in zip(encoded["input_ids"], encoded["attention_mask"], strict=True)
    ]
    with torch.inference_mode():
        rows = torch.stack([tokens[-1] for tokens in reference.rows(sequences)])
        expected = reference.scores(rows)[:, 0]
    scores = torch.empty_like(expected)
    indices = [result["index"] for result in actual]
    assert sorted(indices) == list(range(len(request["documents"])))
    for result in actual:
        scores[result["index"]] = result["score"]
    reference.check(scores[:, None], rows)
    assert actual[0]["index"] == int(expected.argmax())


@pytest.fixture(scope="module")
def reference(server: Callable[..., HTTPResponse]) -> torch.Tensor:
    """Transformers' last-token hidden state per prompt for the served checkpoint."""
    import torch
    from transformers import AutoModel, AutoTokenizer

    with server("/model_info") as response:
        checkpoint = json.load(response)["model_path"]
    revision = INVENTORY.revisions.get(checkpoint)
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, revision=revision, padding_side="left")
    inputs = tokenizer(PROMPTS, padding=True, return_tensors="pt")
    model = AutoModel.from_pretrained(checkpoint, revision=revision, dtype=torch.bfloat16).eval()
    with torch.inference_mode():
        return model(**inputs).last_hidden_state[:, -1].float()


def embed(server: Callable[..., HTTPResponse], **options: object) -> torch.Tensor:
    """`/v1/embeddings` for `PROMPTS`, one row per prompt."""
    import torch

    with server("/model_info") as response:
        checkpoint = json.load(response)["model_path"]
    body = {"model": checkpoint, "input": PROMPTS} | options
    with server("/v1/embeddings", body) as response:
        return torch.tensor([item["embedding"] for item in json.load(response)["data"]])


@pytest.mark.feature(name="Embeddings")
def test_embeddings_match_transformers(
    server: Callable[..., HTTPResponse], reference: torch.Tensor
) -> None:
    import torch

    actual = embed(server)
    torch.testing.assert_close(actual.norm(dim=-1), torch.ones(len(PROMPTS)))
    similarity = torch.nn.functional.cosine_similarity(actual, reference)
    assert torch.all(similarity > 0.999), similarity


@pytest.mark.parametrize("server", [EMBEDDING_WITNESS], indirect=True, ids=lambda row: row["id"])
def test_embeddings_repeat_exactly(server: Callable[..., HTTPResponse]) -> None:
    import torch

    torch.testing.assert_close(embed(server), embed(server), atol=0, rtol=0)


@pytest.mark.parametrize("server", [EMBEDDING_WITNESS], indirect=True, ids=lambda row: row["id"])
def test_pooled_hidden_states_normalize_to_embeddings(server: Callable[..., HTTPResponse]) -> None:
    import torch

    with server("/encode", {"text": PROMPTS, "return_pooled_hidden_states": True}) as response:
        outputs = json.load(response)
    raw = torch.tensor([item["pooled_hidden_state"] for item in outputs])
    embeddings = torch.tensor([item["embedding"] for item in outputs])
    torch.testing.assert_close(
        torch.nn.functional.normalize(raw, dim=-1), embeddings, atol=0, rtol=0
    )


@pytest.mark.parametrize("server", [EMBEDDING_WITNESS], indirect=True, ids=lambda row: row["id"])
def test_dimensions_truncate_and_normalize(
    server: Callable[..., HTTPResponse], reference: torch.Tensor
) -> None:
    import torch

    reduced = embed(server, dimensions=128)
    assert reduced.shape == (len(PROMPTS), 128)
    torch.testing.assert_close(reduced.norm(dim=-1), torch.ones(len(PROMPTS)))
    similarity = torch.nn.functional.cosine_similarity(reduced, reference[:, :128])
    assert torch.all(similarity > 0.999), similarity


@pytest.mark.parametrize("server", RERANKING, indirect=True, ids=lambda row: row["id"])
@pytest.mark.feature(name="Reranking")
@pytest.mark.feature(name="Sampling, logprobs and logit controls")
def test_reranking_ranks_relevant_document_first(server: Callable[..., HTTPResponse]) -> None:
    """The relevant document ranks first, and a repeated request, whose prompts the cache holds,
    ranks and scores the documents as the first does, up to rounding."""
    import torch

    request = {
        "query": "What is the capital of France?",
        "documents": ["Tokyo is the capital of Japan.", "Paris is the capital of France."],
    }
    with server("/v1/rerank", request) as response:
        first = json.load(response)
    with server("/v1/rerank", request) as response:
        repeated = json.load(response)
    assert [item["index"] for item in first] == [1, 0], first
    assert [item["index"] for item in repeated] == [1, 0], repeated
    # A cached prompt runs in other calls than the first, whose attention rounds differently; the
    # vLLM suite holds a reranking score to this tolerance against transformers.
    torch.testing.assert_close(
        torch.tensor([item["score"] for item in repeated]),
        torch.tensor([item["score"] for item in first]),
        atol=0.01,
        rtol=0.02,
    )
    assert 0 <= first[1]["score"] < first[0]["score"] <= 1
