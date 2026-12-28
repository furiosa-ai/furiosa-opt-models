"""vLLM's OpenAI server answers a tool call and reports each request's timings, as the engine's
generation steps feed its frontend; a test's server ends with every process it started."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Final

import pytest
from integrations.conftest import INVENTORY, Session
from integrations.vllm_test_support import post

if TYPE_CHECKING:
    from integrations.conftest import Row

TASK = "text"
METRICS_WITNESS: Final = "Qwen/Qwen3-0.6B"
TOOLS_WITNESS: Final = "Qwen/Qwen3-1.7B"
METRICS_FLAGS: Final = ["--enable-per-request-metrics", "--max-model-len", "1024"]
HERMES_FLAGS: Final = [
    "--enable-auto-tool-choice",
    "--tool-call-parser",
    "hermes",
    "--max-model-len",
    "1024",
]
TOOL: Final = {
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


def rows_for(name: str, rows: list[Row], session: Session) -> list[Row]:
    """Select one witness checkpoint per OpenAI serving contract."""
    if name == "test_calls_tool":
        return [INVENTORY.row(TOOLS_WITNESS)]
    if name == "test_reports_metrics":
        return [INVENTORY.row(METRICS_WITNESS)]
    return rows


@pytest.fixture(scope="module")
def serving(request: pytest.FixtureRequest) -> list[str]:
    return list(request.param)


@pytest.mark.parametrize("serving", [HERMES_FLAGS], ids=["hermes"], indirect=True, scope="module")
@pytest.mark.parametrize(
    "choice", ["required", {"type": "function", "function": {"name": "weather"}}]
)
@pytest.mark.feature("Tool calling and reasoning outputs")
@pytest.mark.feature("Sampling, logprobs and logit controls")
def test_calls_tool(server: str, row: Row, choice: object) -> None:
    """Required choice calls an offered tool; named choice overrides the prompt's other tool."""
    from vllm.entrypoints.openai.chat_completion.protocol import (
        ChatCompletionRequest,
        ChatCompletionResponse,
    )

    request = ChatCompletionRequest.model_validate(
        {
            "model": row["id"],
            "messages": [
                {
                    "role": "user",
                    "content": (
                        "What is 6 times 7?"
                        if isinstance(choice, dict)
                        else "Tell me a short joke."
                    ),
                }
            ],
            "tools": [
                TOOL,
                {
                    "type": "function",
                    "function": {
                        "name": "calculator",
                        "description": "Evaluate a math expression",
                        "parameters": {
                            "type": "object",
                            "properties": {"expression": {"type": "string"}},
                            "required": ["expression"],
                        },
                    },
                },
            ],
            "tool_choice": choice,
            "temperature": 0,
            "max_tokens": 64,
            "chat_template_kwargs": {"enable_thinking": False},
        }
    )
    response = post(f"{server}/v1/chat/completions", request, ChatCompletionResponse)
    (call,) = response.choices[0].message.tool_calls
    if isinstance(choice, dict):
        assert call.function.name == "weather"
        assert "city" in json.loads(call.function.arguments)
    else:
        assert call.function.name in {"weather", "calculator"}


@pytest.mark.parametrize("serving", [METRICS_FLAGS], ids=["metrics"], indirect=True, scope="module")
@pytest.mark.feature("Per-request metrics")
def test_reports_metrics(server: str, row: Row) -> None:
    """Each response carries its own first-token time and decode rate."""
    from vllm.entrypoints.openai.chat_completion.protocol import (
        ChatCompletionRequest,
        ChatCompletionResponse,
    )

    request = ChatCompletionRequest.model_validate(
        {
            "model": row["id"],
            "messages": [{"role": "user", "content": "Count to five."}],
            "temperature": 0,
            "max_tokens": 8,
            "chat_template_kwargs": {"enable_thinking": False},
        }
    )
    metrics = post(f"{server}/v1/chat/completions", request, ChatCompletionResponse).metrics
    assert metrics is not None
    assert metrics.time_to_first_token_ms is not None and metrics.time_to_first_token_ms > 0
    assert metrics.tokens_per_second is not None and metrics.tokens_per_second > 0
