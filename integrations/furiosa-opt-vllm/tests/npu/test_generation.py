"""vLLM generation returns the checkpoint's answer under chunked prefill, caching and sampling."""

from collections.abc import Generator
from typing import TYPE_CHECKING, Any

import pytest
from conftest import leased_llm
from integrations.conftest import INVENTORY, Row, Session
from integrations.reference import GreedyCache, Reference

if TYPE_CHECKING:
    from transformers import PretrainedConfig, PreTrainedModel, PreTrainedTokenizerBase
    from vllm import LLM, RequestOutput

TASK = "text"
WITNESS = "Qwen/Qwen3-0.6B"
BUDGET = 32
"""Tokens per scheduler step; a prompt longer than this is prefilled in chunks."""
QWEN3_8B_FP8 = "furiosa-ai/Qwen3-8B-FP8"
QWEN3_8B_FP8_REVISION = INVENTORY.revisions[QWEN3_8B_FP8]


def rows_for(name: str, rows: list[Row], session: Session) -> list[Row]:
    """Run greedy accuracy over unique signatures (`--all-models` runs all); features on witness."""
    if name == "test_greedy_matches":
        return session.select(rows)
    return [INVENTORY.row(WITNESS)]


@pytest.fixture(scope="module")
def config(row: dict[str, Any]) -> "PretrainedConfig":
    from transformers import AutoConfig

    return AutoConfig.from_pretrained(row["id"], revision=row.get("revision"))


@pytest.fixture(scope="module")
def window(config: "PretrainedConfig") -> int:
    """The checkpoint's sliding attention window, or 0 without one."""
    return getattr(config.get_text_config(), "sliding_window", None) or 0


@pytest.fixture(scope="module")
def tokenizer(row: dict[str, Any]) -> "PreTrainedTokenizerBase":
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(row["id"], revision=row.get("revision"))


@pytest.fixture(scope="module")
def llm(options: dict[str, Any], window: int) -> Generator["LLM"]:
    # Twice the window lets a prompt pass the sliding window; a documented context, which is the
    # checkpoint's own when the row names none, is only ever raised to that.
    documented = options.get("max_model_len")
    context = {"max_model_len": 2 * window} if documented and 0 < documented < 2 * window else {}
    with leased_llm(
        **options
        | context
        | {
            "max_num_seqs": 2,
            "max_num_batched_tokens": BUDGET,
            "enable_chunked_prefill": True,
            "enable_prefix_caching": options.get("enable_prefix_caching", True),
            "enable_prompt_embeds": True,
            "max_logprobs": -1,
        }
    ) as llm:
        yield llm


@pytest.fixture(scope="module")
def reference(row: dict[str, Any], config: "PretrainedConfig") -> "PreTrainedModel":
    # Loading a checkpoint, vLLM registers its own configuration class for some architectures;
    # the reference builds from the one Transformers parsed.
    return Reference.load(row["id"], config, revision=row.get("revision"))


def long_prompt(tokenizer: "PreTrainedTokenizerBase", window: int) -> str:
    """A question after a context spanning many prefill chunks and cache blocks, and the window."""
    context = "Explain briefly. " * 180
    while len(tokenizer(context).input_ids) <= window:
        context += context
    return Reference.render(tokenizer, context + Reference.QUESTION)


@pytest.mark.feature("Text generation")
def test_greedy_matches(
    row: dict[str, Any],
    llm: "LLM",
    config: "PretrainedConfig",
    tokenizer: "PreTrainedTokenizerBase",
    pytestconfig: pytest.Config,
) -> None:
    """Greedy token output agrees with the reference within BF16 top-score rounding."""
    from vllm import SamplingParams

    prompt = Reference.render(tokenizer, Reference.QUESTION)
    actual = llm.generate(prompt, SamplingParams(temperature=0, max_tokens=4, ignore_eos=True))[0]
    assert len(actual.outputs[0].token_ids) == 4
    prompt_ids = tokenizer(prompt).input_ids
    checkpoint = row["id"]
    revision = row.get("revision")
    GreedyCache.of(Session.of(pytestconfig)).verify(
        checkpoint,
        prompt_ids,
        actual.outputs[0].token_ids,
        revision=revision,
        load_reference=lambda: Reference.load(checkpoint, config, revision=revision),
    )


@pytest.mark.feature("FP8 KV cache")
@pytest.mark.feature("Sampling, logprobs and logit controls")
def test_next_token_matches_transformers(
    llm: "LLM",
    reference: "PreTrainedModel",
    tokenizer: "PreTrainedTokenizerBase",
    config: "PretrainedConfig",
) -> None:
    import torch
    from vllm import SamplingParams

    prompt = Reference.render(tokenizer, Reference.QUESTION)
    actual = llm.generate(prompt, SamplingParams(temperature=0, max_tokens=4, logprobs=-1))[0]
    tokens = tokenizer(prompt, return_tensors="pt").input_ids
    assert actual.outputs[0].logprobs is not None
    with torch.inference_mode():
        for token, probabilities in zip(
            actual.outputs[0].token_ids, actual.outputs[0].logprobs, strict=True
        ):
            assert probabilities is not None
            expected = reference(tokens).logits[0, -1].float()
            measured = torch.tensor(
                [probabilities[index].logprob for index in range(expected.numel())]
            )
            if getattr(config, "quantization_config", None):
                # Bound the sampler's distribution error after dequantizing stored weights.
                assert (measured.exp() - expected.softmax(0)).abs().sum() / 2 < 0.02
            else:
                # Centering removes log-softmax's shared offset from the framework output.
                assert (
                    torch.nn.functional.cosine_similarity(
                        measured - measured.mean(), expected - expected.mean(), dim=0
                    )
                    > 0.9995
                )
            # BF16 rounding can tie the two highest scores; compare the chosen probability.
            assert (expected[token] - expected.max()).exp() >= 0.95
            tokens = torch.cat([tokens, torch.tensor([[token]])], dim=-1)


def test_block_fp8_logits_match_dequantized_transformers_reference(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """One partial-tile row returns the block-FP8 checkpoint's full numerical logits."""
    import torch
    from huggingface_hub import snapshot_download
    from transformers import AutoConfig, AutoTokenizer
    from vllm import LLM, SamplingParams

    checkpoint = snapshot_download(QWEN3_8B_FP8, revision=QWEN3_8B_FP8_REVISION)
    config = AutoConfig.from_pretrained(checkpoint)
    tokenizer = AutoTokenizer.from_pretrained(checkpoint)
    reference = Reference.load(checkpoint, config)
    # The oracle scores one-token cache steps; fixed loading keeps those rows independent
    # of the prompt's larger prefill call.
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")
    llm = LLM(
        checkpoint,
        dtype="bfloat16",
        generation_config="vllm",
        max_model_len=256,
        max_num_seqs=1,
        max_num_batched_tokens=BUDGET,
        max_logprobs=-1,
    )
    try:
        prompt = tokenizer("The capital of France is", return_tensors="pt").input_ids
        actual = llm.generate(
            [{"prompt_token_ids": prompt[0].tolist()}],
            SamplingParams(temperature=0, max_tokens=2, logprobs=-1),
        )[0].outputs[0]
        assert actual.token_ids
        assert actual.logprobs is not None and len(actual.logprobs) == len(actual.token_ids)
        rows = Reference.cached_logits(
            reference,
            [*prompt[0].tolist(), *actual.token_ids],
            prefill=prompt.shape[1],
            diagnostic_label=QWEN3_8B_FP8,
        )
        expected_rows = rows[:-1].softmax(-1)
        measured_values: list[torch.Tensor] = []
        for scores in actual.logprobs:
            assert scores is not None
            measured_values.append(
                torch.tensor([scores[index].logprob for index in range(expected_rows.shape[1])])
            )
        measured_rows = torch.stack(measured_values)
        row_variation = (measured_rows.exp() - expected_rows).abs().sum(-1) / 2
        Reference.capture_logits(
            QWEN3_8B_FP8,
            measured_rows,
            rows[:-1],
            row_variation,
            prompt[0].tolist(),
            actual.token_ids,
            logprobs=True,
        )
        for measured, expected in zip(measured_rows, expected_rows, strict=True):
            assert (measured.exp() - expected).abs().sum() / 2 < 0.02
    finally:
        llm.llm_engine.engine_core.shutdown()


@pytest.mark.feature("Prompt embeddings")
def test_prompt_embeds_match_token_ids(
    llm: "LLM", reference: "PreTrainedModel", tokenizer: "PreTrainedTokenizerBase"
) -> None:
    import torch
    from vllm import SamplingParams

    prompt = Reference.render(tokenizer, Reference.QUESTION)
    tokens = tokenizer(prompt, return_tensors="pt").input_ids
    # Longer than one step's budget, so both requests are prefilled in chunks.
    tokens = tokens.repeat(1, 1 + BUDGET // tokens.shape[1])
    with torch.inference_mode():
        embeddings = reference.get_input_embeddings()(tokens).squeeze(0)
        embedded, listed = llm.generate(
            [{"prompt_embeds": embeddings}, {"prompt_token_ids": tokens[0].tolist()}],
            SamplingParams(temperature=0, max_tokens=4),
        )
    assert embedded.outputs[0].token_ids == listed.outputs[0].token_ids


@pytest.mark.feature("Long contexts, up to the compiled window")
def test_long_context_matches_transformers(
    llm: "LLM", reference: "PreTrainedModel", tokenizer: "PreTrainedTokenizerBase", window: int
) -> None:
    import torch
    from vllm import SamplingParams

    prompt = long_prompt(tokenizer, window)
    actual = llm.generate(prompt, SamplingParams(temperature=0, max_tokens=1))[0]
    with torch.inference_mode():
        expected = reference(tokenizer(prompt, return_tensors="pt").input_ids).logits[0, -1]
    expected = expected.float()
    assert (expected[actual.outputs[0].token_ids[0]] - expected.max()).exp() >= 0.95


@pytest.mark.feature("Automatic prefix caching")
def test_prefix_cache(llm: "LLM", tokenizer: "PreTrainedTokenizerBase", window: int) -> None:
    from vllm import SamplingParams

    prompt = long_prompt(tokenizer, window)
    greedy = SamplingParams(temperature=0, max_tokens=4)
    # Earlier tests may have cached this prompt; the first request below must miss.
    assert llm.reset_prefix_cache()
    first = llm.generate(prompt, greedy)[0]
    cached = llm.generate(prompt, greedy)[0]
    assert cached.outputs[0].token_ids == first.outputs[0].token_ids
    assert cached.num_cached_tokens is not None and cached.num_cached_tokens > 0


@pytest.mark.feature("Sampling, logprobs and logit controls")
def test_logprobs_keep_greedy_tokens(
    llm: "LLM", tokenizer: "PreTrainedTokenizerBase", window: int
) -> None:
    from vllm import SamplingParams

    # Requesting logprobs moves greedy decoding from the model call to host sampling;
    # both must choose the same tokens.
    prompt = long_prompt(tokenizer, window)
    argmax = llm.generate(prompt, SamplingParams(temperature=0, max_tokens=4))[0]
    scored = llm.generate(prompt, SamplingParams(temperature=0, max_tokens=4, logprobs=3))[0]
    assert scored.outputs[0].token_ids == argmax.outputs[0].token_ids
    assert scored.outputs[0].logprobs


@pytest.mark.feature("Sampling, logprobs and logit controls")
def test_sampling_and_logprobs(llm: "LLM", tokenizer: "PreTrainedTokenizerBase") -> None:
    from vllm import SamplingParams

    prompts = [
        Reference.render(tokenizer, "What is the capital of France?"),
        Reference.render(tokenizer, "What is the capital of Japan?"),
    ]
    params = SamplingParams(
        temperature=0.8, seed=7, frequency_penalty=0.2, max_tokens=4, logprobs=3, prompt_logprobs=2
    )
    sampled = llm.generate(prompts, params)
    # A seeded request draws the same tokens again.
    repeated = llm.generate(prompts, params)
    assert [result.outputs[0].token_ids for result in repeated] == [
        result.outputs[0].token_ids for result in sampled
    ]
    for result in sampled:
        output = result.outputs[0]
        assert output.token_ids
        assert output.logprobs is not None and result.prompt_logprobs is not None
        # Each step lists the requested top logprobs, plus the chosen token when not among them.
        assert len(output.logprobs) == len(output.token_ids)
        for token, step in zip(output.token_ids, output.logprobs, strict=True):
            assert token in step and len(step) in (3, 4)
        assert len(result.prompt_logprobs) == len(result.prompt_token_ids or [])
        first, *rest = result.prompt_logprobs
        assert first is None
        assert all(step is not None and len(step) in (2, 3) for step in rest)


@pytest.mark.feature("Structured outputs")
@pytest.mark.feature("Sampling, logprobs and logit controls")
def test_structured_choice(llm: "LLM", tokenizer: "PreTrainedTokenizerBase") -> None:
    from vllm import SamplingParams
    from vllm.sampling_params import StructuredOutputsParams

    constrained = llm.generate(
        Reference.render(tokenizer, "What is the capital of France?"),
        SamplingParams(
            temperature=0,
            max_tokens=8,
            structured_outputs=StructuredOutputsParams(choice=["Paris", "Tokyo"]),
        ),
    )[0]
    assert constrained.outputs[0].text in {"Paris", "Tokyo"}


@pytest.mark.feature("Sampling, logprobs and logit controls")
def test_min_p_of_one_samples_the_greedy_tokens(
    llm: "LLM", tokenizer: "PreTrainedTokenizerBase"
) -> None:
    from vllm import SamplingParams

    prompt = Reference.render(tokenizer, Reference.QUESTION)
    greedy = llm.generate(prompt, SamplingParams(temperature=0, max_tokens=4))[0]
    sampled = llm.generate(prompt, SamplingParams(temperature=1, seed=7, max_tokens=4, min_p=1))[0]
    assert sampled.outputs[0].token_ids == greedy.outputs[0].token_ids


@pytest.mark.feature("Sampling, logprobs and logit controls")
def test_logit_bias_and_allowed_tokens_bound_the_choice(
    llm: "LLM", tokenizer: "PreTrainedTokenizerBase"
) -> None:
    from vllm import SamplingParams

    prompt = Reference.render(tokenizer, Reference.QUESTION)
    first, second = (
        tokenizer.encode(word, add_special_tokens=False)[0] for word in (" red", " blue")
    )
    biased, allowed = llm.generate(
        [prompt, prompt],
        [
            SamplingParams(temperature=0, max_tokens=4, logit_bias={first: 100}),
            SamplingParams(temperature=0, max_tokens=4, allowed_token_ids=[first, second]),
        ],
    )
    assert set(biased.outputs[0].token_ids) == {first}
    assert set(allowed.outputs[0].token_ids) <= {first, second}


@pytest.mark.feature("Sampling, logprobs and logit controls")
def test_bad_words_never_appear(llm: "LLM", tokenizer: "PreTrainedTokenizerBase") -> None:
    from vllm import SamplingParams

    prompt = Reference.render(tokenizer, Reference.QUESTION)
    free = llm.generate(prompt, SamplingParams(temperature=0, max_tokens=8))[0]
    if "Paris" not in free.outputs[0].text:
        pytest.skip("the checkpoint does not answer with the banned word")
    banned = llm.generate(
        prompt, SamplingParams(temperature=0, max_tokens=8, bad_words=["Paris", " Paris"])
    )[0]
    assert "Paris" not in banned.outputs[0].text


@pytest.mark.feature("Sampling, logprobs and logit controls")
def test_min_tokens_hold_back_the_stop(llm: "LLM", tokenizer: "PreTrainedTokenizerBase") -> None:
    from vllm import SamplingParams

    prompt = Reference.render(tokenizer, Reference.QUESTION)
    free = llm.generate(prompt, SamplingParams(temperature=0, max_tokens=32))[0]
    least = len(free.outputs[0].token_ids) + 4
    if free.outputs[0].finish_reason != "stop" or least > 32:
        pytest.skip("the checkpoint does not stop early on this prompt")
    held = llm.generate(prompt, SamplingParams(temperature=0, max_tokens=32, min_tokens=least))[0]
    assert len(held.outputs[0].token_ids) >= least


@pytest.mark.parametrize("bound", [{"top_k": 1}, {"top_p": 1e-6}], ids=["top_k", "top_p"])
@pytest.mark.feature("Sampling, logprobs and logit controls")
def test_one_kept_token_samples_the_greedy_tokens(
    llm: "LLM", tokenizer: "PreTrainedTokenizerBase", bound: dict[str, float]
) -> None:
    from vllm import SamplingParams

    prompt = Reference.render(tokenizer, Reference.QUESTION)
    greedy = llm.generate(prompt, SamplingParams(temperature=0, max_tokens=4))[0]
    sampled = llm.generate(prompt, SamplingParams(temperature=1, seed=7, max_tokens=4, **bound))[0]
    assert sampled.outputs[0].token_ids == greedy.outputs[0].token_ids


@pytest.mark.feature("Sampling, logprobs and logit controls")
def test_logprob_token_ids_match_the_full_distribution(
    llm: "LLM", tokenizer: "PreTrainedTokenizerBase"
) -> None:
    from vllm import SamplingParams

    prompt = Reference.render(tokenizer, Reference.QUESTION)
    asked = [tokenizer.encode(word, add_special_tokens=False)[0] for word in (" Paris", " Tokyo")]

    def generate(scored: dict[str, Any]) -> "RequestOutput":
        # A cached prefix leaves the prompt's last rows to a smaller call, which rounds them
        # otherwise, so each request computes the whole prompt.
        assert llm.reset_prefix_cache()
        return llm.generate(prompt, SamplingParams(temperature=0, max_tokens=4, **scored))[0]

    # vLLM answers every request of a step with the ids when one asks for them; ask apart.
    full, chosen = map(generate, ({"logprobs": -1}, {"logprob_token_ids": asked}))
    assert chosen.outputs[0].token_ids == full.outputs[0].token_ids
    assert chosen.outputs[0].logprobs is not None and full.outputs[0].logprobs is not None
    for token, step, every in zip(
        chosen.outputs[0].token_ids,
        chosen.outputs[0].logprobs,
        full.outputs[0].logprobs,
        strict=True,
    ):
        assert set(step) == {*asked, token}
        assert all(step[index].logprob == pytest.approx(every[index].logprob) for index in step)


@pytest.mark.feature("Sampling, logprobs and logit controls")
def test_structured_json_and_regex(llm: "LLM", tokenizer: "PreTrainedTokenizerBase") -> None:
    import json
    import re

    from vllm import SamplingParams
    from vllm.sampling_params import StructuredOutputsParams

    schema = {
        "type": "object",
        "properties": {"city": {"type": "string", "enum": ["Rome"]}},
        "required": ["city"],
        "additionalProperties": False,
    }
    pattern = "[A-Z][a-z]{1,15}"
    prompt = Reference.render(tokenizer, "What is the capital of France? Answer in JSON.")
    shaped, matched = llm.generate(
        [prompt, prompt],
        [
            SamplingParams(
                temperature=0,
                max_tokens=32,
                structured_outputs=StructuredOutputsParams(json=schema),
            ),
            SamplingParams(
                temperature=0,
                max_tokens=16,
                structured_outputs=StructuredOutputsParams(regex=pattern),
            ),
        ],
    )
    city = json.loads(shaped.outputs[0].text)
    assert city == {"city": "Rome"}
    assert re.fullmatch(pattern, matched.outputs[0].text)


@pytest.mark.feature("Sampling, logprobs and logit controls")
def test_parallel_samples_are_seeded_children(
    llm: "LLM", tokenizer: "PreTrainedTokenizerBase"
) -> None:
    from vllm import SamplingParams

    prompt = Reference.render(tokenizer, Reference.QUESTION)
    parallel = llm.generate(prompt, SamplingParams(n=3, temperature=1, seed=7, max_tokens=4))[0]
    # vLLM seeds child request i of a seeded request with the seed plus i.
    alone = llm.generate(
        [prompt] * 3, [SamplingParams(temperature=1, seed=7 + i, max_tokens=4) for i in range(3)]
    )
    assert [output.token_ids for output in parallel.outputs] == [
        result.outputs[0].token_ids for result in alone
    ]


@pytest.mark.feature("Sampling, logprobs and logit controls")
def test_presence_and_frequency_penalties_lower_repeated_tokens(
    llm: "LLM", tokenizer: "PreTrainedTokenizerBase"
) -> None:
    from collections import Counter

    import torch
    from vllm import SamplingParams

    prompt = Reference.render(tokenizer, "Write a short poem about the sea.")
    free = llm.generate(prompt, SamplingParams(temperature=0, max_tokens=64))[0]
    # The largest penalties vLLM accepts, so that they change some greedy choice.
    presence, frequency = 2.0, 2.0
    penalized = llm.generate(
        prompt,
        SamplingParams(
            temperature=0,
            max_tokens=64,
            logprobs=-1,
            presence_penalty=presence,
            frequency_penalty=frequency,
        ),
    )[0].outputs[0]
    assert penalized.token_ids != free.outputs[0].token_ids
    assert penalized.logprobs is not None
    for at, (token, step) in enumerate(zip(penalized.token_ids, penalized.logprobs, strict=True)):
        # Raw logprobs differ from the logits by one offset a step, which penalties keep.
        scores = torch.tensor([step[index].logprob for index in range(len(step))])
        for seen, count in Counter(penalized.token_ids[:at]).items():
            scores[seen] -= presence + frequency * count
        # BF16 rounding can tie the two highest scores; compare the chosen probability.
        assert (scores[token] - scores.max()).exp() >= 0.95


@pytest.mark.feature("Sampling, logprobs and logit controls")
def test_repetition_penalty_applies_to_its_request_alone(
    llm: "LLM", tokenizer: "PreTrainedTokenizerBase"
) -> None:
    from vllm import SamplingParams

    prompt = Reference.render(tokenizer, "Repeat the word hello ten times.")
    other = Reference.render(tokenizer, Reference.QUESTION)
    free = SamplingParams(temperature=0, max_tokens=8)
    penalized = SamplingParams(temperature=0, max_tokens=8, repetition_penalty=100.0)
    alone = llm.generate(prompt, penalized)[0]
    together, beside = llm.generate([prompt, other], [penalized, free])
    assert alone.outputs[0].token_ids != llm.generate(prompt, free)[0].outputs[0].token_ids
    assert together.outputs[0].token_ids == alone.outputs[0].token_ids
    assert beside.outputs[0].token_ids == llm.generate(other, free)[0].outputs[0].token_ids
