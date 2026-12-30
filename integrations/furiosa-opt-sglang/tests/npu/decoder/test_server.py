"""SGLang's HTTP server returns the checkpoint's answer with its scheduling and caching intact.

Tests run on the checkpoints in the inventory, so a new row is tested without editing
a test.
"""

from __future__ import annotations

import json
import uuid
from collections.abc import Callable
from http.client import HTTPResponse
from pathlib import Path

import pytest
from serving import CACHE_DTYPE, DEFAULT, Chips, Server, serve_each
from tests.integrations.inventory import INVENTORY, Session

TEXT_ALL = INVENTORY.task("text")


def pytest_generate_tests(metafunc: pytest.Metafunc) -> None:
    serve_each(metafunc, {"test_greedy_matches": TEXT_ALL})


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


GREEDY = "serves only greedy decoding, without logprobs or logit changes"


@pytest.mark.parametrize(
    ("body", "requirement"),
    [
        pytest.param(
            {"sampling_params": {"temperature": 0.8}},
            f"requires temperature 0 or top_k 1: {GREEDY}",
            marks=pytest.mark.feature(
                name="Sampling, logprobs and logit controls", when="unsupported"
            ),
            id="sampling",
        ),
        pytest.param(
            {"sampling_params": {"temperature": 0, "frequency_penalty": 0.2}},
            GREEDY,
            marks=pytest.mark.feature(
                name="Sampling, logprobs and logit controls", when="unsupported"
            ),
            id="penalty",
        ),
        # SGLang biases the scores of a request given any logit bias, even an empty one.
        pytest.param(
            {"sampling_params": {"temperature": 0, "logit_bias": {}}},
            GREEDY,
            marks=pytest.mark.feature(
                name="Sampling, logprobs and logit controls", when="unsupported"
            ),
            id="empty-bias",
        ),
        pytest.param(
            {"sampling_params": {"temperature": 0, "regex": " (Paris|Rome)"}},
            GREEDY,
            marks=pytest.mark.feature(name="Structured outputs", when="unsupported"),
            id="grammar",
        ),
        pytest.param(
            {"sampling_params": {"temperature": 0}, "return_logprob": True},
            GREEDY,
            marks=pytest.mark.feature(
                name="Sampling, logprobs and logit controls", when="unsupported"
            ),
            id="logprobs",
        ),
    ],
)
@pytest.mark.feature(name="Text generation")
def test_refuses_scored_requests(
    server: Callable[..., HTTPResponse], body: dict[str, object], requirement: str
) -> None:
    """A request that reads scores, which the engine's calls do not return, fails alone with the
    reason, and the server goes on answering greedy requests."""
    from urllib.error import HTTPError

    prompt = {"text": "The capital of France is"}
    with pytest.raises(HTTPError) as error:
        server("/generate", prompt | body)
    assert error.value.code == 400
    assert json.load(error.value)["error"]["message"] == f"furiosa-opt-sglang {requirement}"
    greedy = {"sampling_params": {"temperature": 0, "max_new_tokens": 1}}
    with server("/generate", prompt | greedy) as response:
        assert "Paris" in json.load(response)["text"]


@pytest.mark.parametrize(
    ("row", "requirement"),
    [
        pytest.param(
            DEFAULT | {"flags": ["--enable-watermark"]},
            "serves no watermarking, which samples from scores the engine does not return",
            marks=pytest.mark.feature(name="Watermarking", when="unsupported"),
            id="watermark",
        ),
        pytest.param(
            DEFAULT | {"serve": [CACHE_DTYPE, "fp8_e4m3"]},
            "kv_cache: unsupported, the implementation caches keys and values in BF16",
            marks=pytest.mark.feature(name="FP8 KV cache", when="unsupported"),
            id="fp8-cache",
        ),
        pytest.param(
            DEFAULT | {"flags": ["--tp-size", "2"]},
            "chips: unsupported, the Qwen3ForCausalLM 0.6B implementation runs on 1 chips, not 2",
            marks=pytest.mark.feature(
                name="Tensor parallelism over a compiled chip count", when="unsupported"
            ),
            id="tensor-parallel",
        ),
        # A checkpoint of a family the engine lists no model of, refused with the engine's reason.
        pytest.param(
            {
                "id": "hf-internal-testing/tiny-random-MambaForCausalLM",
                "revision": INVENTORY.revisions["hf-internal-testing/tiny-random-MambaForCausalLM"],
                "task": "text",
            },
            "MambaForCausalLM: unsupported, no model of this kind is implemented",
            id="recurrent",
        ),
    ],
)
def test_refuses_at_startup(
    tmp_path_factory: pytest.TempPathFactory,
    chips: Chips,
    row: dict[str, object],
    requirement: str,
) -> None:
    """An option or checkpoint the plugin cannot serve yet stops the server with the reason."""
    assert f"furiosa-opt-sglang {requirement}" in chips.refusal(tmp_path_factory, row)


@pytest.mark.feature(name="Long contexts, up to the compiled window")
def test_bounds_context_by_the_window(
    tmp_path_factory: pytest.TempPathFactory, chips: Chips, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A context one position past the decoder's window stops the server, naming the window, even
    where SGLang allows a context past the checkpoint's own; the window itself serves."""
    monkeypatch.setenv("SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN", "1")
    # Qwen3-0.6B's decoder is compiled for 131072 positions.
    past = DEFAULT | {"flags": ["--context-length", "131073"]}
    log = chips.refusal(tmp_path_factory, past)
    assert "furiosa-opt-sglang requires context_length at most 131072" in log
    body = {
        "text": "The capital of France is",
        "sampling_params": {"temperature": 0, "max_new_tokens": 1},
    }
    whole = DEFAULT | {"flags": ["--context-length", "131072"]}
    with chips.serve(tmp_path_factory, whole) as send, send("/generate", body) as response:
        assert "Paris" in json.load(response)["text"]


@pytest.mark.parametrize(
    "server",
    [
        pytest.param(DEFAULT, id=DEFAULT["id"]),
        # Deterministic inference keeps the radix cache, whose prefixes a batch-invariant load reads
        # as it wrote them.
        pytest.param(
            DEFAULT | {"flags": ["--enable-deterministic-inference"]},
            id="deterministic",
            marks=pytest.mark.feature(name="Batch invariance"),
        ),
    ],
    indirect=True,
)
@pytest.mark.feature(name="Automatic prefix caching")
def test_prefix_cache(server: Callable[..., HTTPResponse]) -> None:
    prompt = "Explain briefly. " * 20 + "The capital of France is"
    body = {"text": prompt, "sampling_params": {"temperature": 0, "max_new_tokens": 4}}
    with server("/generate", body) as response:
        first = json.load(response)
    with server("/generate", body) as response:
        second = json.load(response)
    assert second["output_ids"] == first["output_ids"]
    assert second["meta_info"]["cached_tokens"] > 0


@pytest.mark.feature(name="Text generation")
def test_greedy_matches(server: Server, pytestconfig: pytest.Config) -> None:
    """Greedy token output agrees with the reference within BF16 top-score rounding."""
    from tests.integrations.greedy import GreedyCache
    from tests.integrations.reference import Reference
    from transformers import AutoConfig, AutoTokenizer

    checkpoint = server.row["id"]
    revision = INVENTORY.revisions.get(checkpoint)
    assert isinstance(checkpoint, str)
    assert revision is None or isinstance(revision, str)
    config = AutoConfig.from_pretrained(checkpoint, revision=revision)
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, revision=revision)
    prompt_ids: list[int] = tokenizer(Reference.render(tokenizer, Reference.QUESTION)).input_ids
    body = {
        "input_ids": prompt_ids,
        "sampling_params": {"temperature": 0, "max_new_tokens": 4, "ignore_eos": True},
    }
    with server("/generate", body) as response:
        generated: list[int] = json.load(response)["output_ids"]
    assert len(generated) == 4
    GreedyCache.of(Session.of(pytestconfig)).verify(
        checkpoint,
        prompt_ids,
        generated,
        revision=revision,
        load_reference=lambda: Reference.load(checkpoint, config, revision=revision),
    )


# SGLang accepts input embeddings only with the radix cache off.
@pytest.mark.parametrize(
    "server",
    [DEFAULT | {"disable_radix_cache": True}],
    indirect=True,
    ids=lambda row: row["id"],
)
@pytest.mark.feature(name="Prompt embeddings")
def test_embedding_inputs(server: Callable[..., HTTPResponse]) -> None:
    from huggingface_hub import snapshot_download
    from safetensors import safe_open

    params = {"temperature": 0, "max_new_tokens": 16}
    with server("/model_info") as response:
        checkpoint = json.load(response)["model_path"]
    directory = (
        Path(checkpoint)
        if Path(checkpoint).is_dir()
        else Path(snapshot_download(checkpoint, revision=INVENTORY.revisions.get(checkpoint)))
    )
    index = directory / "model.safetensors.index.json"
    shard = (
        json.loads(index.read_text())["weight_map"]["model.embed_tokens.weight"]
        if index.exists()
        else "model.safetensors"
    )
    tokens = [642, 643, 644] * 12
    with safe_open(directory / shard, framework="pt") as tensors:
        weight = tensors.get_slice("model.embed_tokens.weight")
        embeddings = [weight[token].float().tolist() for token in tokens]
    with server("/generate", {"input_ids": tokens, "sampling_params": params}) as response:
        expected = json.load(response)["output_ids"]
    with server("/generate", {"input_embeds": embeddings, "sampling_params": params}) as response:
        assert json.load(response)["output_ids"] == expected


def test_chat_completion(server: Callable[..., HTTPResponse]) -> None:
    with server(
        "/v1/chat/completions",
        {
            "model": DEFAULT["id"],
            "messages": [{"role": "user", "content": "What is 2+2?"}],
            "temperature": 0,
            "max_tokens": 16,
            "chat_template_kwargs": {"enable_thinking": False},
        },
    ) as response:
        result = json.load(response)
    assert "4" in result["choices"][0]["message"]["content"]
    assert result["choices"][0]["finish_reason"] == "stop"


@pytest.mark.feature(name="Per-request metrics")
def test_reports_latency(server: Callable[..., HTTPResponse]) -> None:
    """Each finished request reports its own end-to-end latency and token count."""
    params = {"temperature": 0, "max_new_tokens": 4, "ignore_eos": True}
    with server(
        "/generate", {"text": "The capital of France is", "sampling_params": params}
    ) as response:
        meta = json.load(response)["meta_info"]
    assert meta["e2e_latency"] > 0
    assert meta["completion_tokens"] == 4


def test_abort_releases(server: Callable[..., HTTPResponse]) -> None:
    rid = uuid.uuid4().hex
    with server(
        "/generate",
        {
            "rid": rid,
            "text": "Count upwards: 1, 2, 3,",
            "stream": True,
            # Stays below the 128-token context, so only the abort ends it.
            "sampling_params": {"temperature": 0, "max_new_tokens": 110, "ignore_eos": True},
        },
    ) as response:
        assert response.readline().startswith(b"data: ")
        with server("/abort_request", {"rid": rid}) as aborted:
            assert aborted.status == 200
        events = [json.loads(line[6:]) for line in response if line.startswith(b"data: {")]
    assert events[-1]["meta_info"]["finish_reason"]["type"] == "abort"
    # SGLang flushes its cache only once no request holds the scheduler.
    with server("/flush_cache?timeout=10") as response:
        assert response.status == 200
    with server(
        "/generate",
        {
            "text": "The capital of France is",
            "sampling_params": {"temperature": 0, "max_new_tokens": 1},
        },
    ) as response:
        assert "Paris" in json.load(response)["text"]


@pytest.mark.feature(name="Sampling, logprobs and logit controls")
def test_sampling_and_logprobs(server: Callable[..., HTTPResponse]) -> None:
    with server(
        "/generate",
        {
            "text": "The capital of France is",
            "return_logprob": True,
            "logprob_start_len": 0,
            "sampling_params": {"temperature": 0.8, "max_new_tokens": 4, "frequency_penalty": 0.2},
        },
    ) as response:
        result = json.load(response)
    meta = result["meta_info"]
    # Each output token carries its logprob, and each prompt token from `logprob_start_len`.
    assert [token for _, token, _ in meta["output_token_logprobs"]] == result["output_ids"]
    assert len(meta["input_token_logprobs"]) == meta["prompt_tokens"]
