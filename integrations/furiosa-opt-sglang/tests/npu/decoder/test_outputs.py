"""Grammars, parsers, watermarks and processors shape an answer as SGLang's own models' do."""

from __future__ import annotations

import json
from collections.abc import Callable
from http.client import HTTPResponse

import pytest
from serving import DEFAULT
from tests.integrations.inventory import INVENTORY

WATERMARK_KEY = "0x5eed"

WATERMARKED = DEFAULT | {
    "flags": [
        "--enable-watermark",
        "--watermark-config",
        json.dumps({"key": WATERMARK_KEY}),
        "--context-length",
        "1024",
    ]
}

PROCESSING = DEFAULT | {"flags": ["--enable-custom-logit-processor"]}

# Parsers split a chat answer into tool calls and reasoning; a chat with tools exceeds 128 tokens.
PARSING = INVENTORY.row("Qwen/Qwen3-1.7B") | {
    "flags": [
        "--tool-call-parser",
        "qwen25",
        "--reasoning-parser",
        "qwen3",
        "--context-length",
        "1024",
    ]
}


@pytest.mark.parametrize(
    "server",
    [DEFAULT, DEFAULT | {"flags": ["--disable-overlap-schedule"]}],
    indirect=True,
    ids=["overlap", "serial"],
)
@pytest.mark.feature(name="Structured outputs")
@pytest.mark.feature(name="Sampling, logprobs and logit controls")
def test_follows_grammar(server: Callable[..., HTTPResponse]) -> None:
    """Constrained decoding keeps the answer inside a regex and a JSON schema."""
    params = {"temperature": 0, "max_new_tokens": 16}
    body = {
        "text": "The capital of France is",
        "sampling_params": params | {"regex": " (Paris|Rome)"},
    }
    with server("/generate", body) as response:
        assert json.load(response)["text"] in {" Paris", " Rome"}
    schema = {
        "type": "object",
        "properties": {"city": {"type": "string", "maxLength": 12}},
        "required": ["city"],
        "additionalProperties": False,
    }
    constrained = params | {"max_new_tokens": 32, "json_schema": json.dumps(schema)}
    body = {"text": "The capital of France, in JSON:", "sampling_params": constrained}
    with server("/generate", body) as response:
        assert set(json.loads(json.load(response)["text"])) == {"city"}


@pytest.mark.parametrize("server", [PARSING], indirect=True, ids=lambda row: row["id"])
@pytest.mark.feature(name="Tool calling and reasoning outputs")
def test_calls_tools(server: Callable[..., HTTPResponse]) -> None:
    """A request offering a tool returns the call the model writes, parsed into the tool's name and
    the arguments its schema requires."""
    tool = {
        "type": "function",
        "function": {
            "name": "weather",
            "description": "The current weather of a city",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            },
        },
    }
    body = {
        "model": PARSING["id"],
        "messages": [{"role": "user", "content": "What is the weather in Paris?"}],
        "tools": [tool],
        "tool_choice": "auto",
        "temperature": 0,
        "max_tokens": 64,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    with server("/v1/chat/completions", body) as response:
        (call,) = json.load(response)["choices"][0]["message"]["tool_calls"]
    assert call["function"]["name"] == "weather"
    assert "city" in json.loads(call["function"]["arguments"])


@pytest.mark.parametrize("server", [PARSING], indirect=True, ids=lambda row: row["id"])
@pytest.mark.feature(name="Tool calling and reasoning outputs")
def test_separates_reasoning(server: Callable[..., HTTPResponse]) -> None:
    """The reasoning parser returns the thinking apart from the answer."""
    body = {
        "model": PARSING["id"],
        "messages": [{"role": "user", "content": "What is 2+2? Answer with the number."}],
        "temperature": 0,
        "max_tokens": 768,
        "separate_reasoning": True,
    }
    with server("/v1/chat/completions", body) as response:
        message = json.load(response)["choices"][0]["message"]
    assert message["reasoning_content"]
    assert "<think>" not in (message["content"] or "")


@pytest.mark.parametrize("server", [WATERMARKED], indirect=True, ids=lambda row: row["id"])
@pytest.mark.feature(name="Watermarking")
@pytest.mark.feature(name="Sampling, logprobs and logit controls")
def test_detects_watermark(server: Callable[..., HTTPResponse]) -> None:
    """SGLang's detector finds the server key in a watermarked answer and not in a plain one."""
    from sglang.srt.sampling.watermarking.detector import WatermarkDetector

    with server("/v1/tokenize", {"prompt": "Write a story about a lighthouse keeper."}) as response:
        prompt: list[int] = json.load(response)["tokens"]
    detector = WatermarkDetector(WATERMARK_KEY)
    params = {"temperature": 1.0, "max_new_tokens": 200, "ignore_eos": True, "sampling_seed": 7}
    p_values = {}
    for enabled in (True, False):
        body = {
            "input_ids": prompt,
            "sampling_params": params | {"watermark": {"enabled": enabled}},
        }
        with server("/generate", body) as response:
            answer = json.load(response)["output_ids"]
        detection = detector.detect_tokens(answer, prompt_token_ids=prompt)
        p_values[enabled] = detection.combined.p_value
    # One decision threshold: a plain answer falls below it with probability 1e-3.
    assert p_values[True] < 1e-3 <= p_values[False]


@pytest.mark.parametrize("server", [PROCESSING], indirect=True, ids=lambda row: row["id"])
@pytest.mark.feature(name="Custom logits processors")
@pytest.mark.feature(name="Sampling, logprobs and logit controls")
def test_applies_logit_processor(server: Callable[..., HTTPResponse]) -> None:
    """A request's custom logit processor reaches the step's scores: a disallowed greedy token is
    never chosen, and a request without the processor keeps it."""
    from sglang.srt.sampling.custom_logit_processor import DisallowedTokensLogitsProcessor

    params = {"temperature": 0, "max_new_tokens": 1}
    body = {"text": "The capital of France is", "sampling_params": params}
    with server("/generate", body) as response:
        (greedy,) = json.load(response)["output_ids"]
    processed = body | {
        "sampling_params": params | {"custom_params": {"token_ids": [greedy]}},
        "custom_logit_processor": DisallowedTokensLogitsProcessor.to_str(),
    }
    with server("/generate", processed) as response:
        assert json.load(response)["output_ids"] != [greedy]
    with server("/generate", body) as response:
        assert json.load(response)["output_ids"] == [greedy]
