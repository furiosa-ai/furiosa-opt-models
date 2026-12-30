"""Counters of a running engine that show what its answers alone do not."""

from __future__ import annotations

from typing import TYPE_CHECKING, Final

from vllm.v1.metrics.reader import Counter

if TYPE_CHECKING:
    from vllm import LLM

DRAFTED: Final = "vllm:spec_decode_num_draft_tokens"
ACCEPTED: Final = "vllm:spec_decode_num_accepted_tokens"
PREEMPTED: Final = "vllm:num_preemptions"


def counter(llm: LLM, name: str) -> float:
    """vLLM's counter `name`, summed over its labels."""
    return sum(
        metric.value
        for metric in llm.get_metrics()
        if isinstance(metric, Counter) and metric.name == name
    )
