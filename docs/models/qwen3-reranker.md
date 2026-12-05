---
hide: [toc]
---

# Qwen3 Reranker

{% set score_head = benchmarks.models | selectattr("doc", "equalto", page.file.name) | selectattr("task", "equalto", "classification") | first %}
{% include "benchmarks.md" %}

## Supported sequence score head

The serving adapters' integration tests target the one-label sequence-classification checkpoint [`{{ score_head.id }}`](https://huggingface.co/{{ score_head.id }}) at revision `{{ score_head.revision }}`. This community conversion of the official Qwen3 reranker exposes a score through the sequence-classification head used by this integration. Device-backed serving and numeric parity for this checkpoint are pending RNGD validation.

The original [`Qwen/Qwen3-Reranker-0.6B`](https://huggingface.co/Qwen/Qwen3-Reranker-0.6B) instead scores the `yes` and `no` vocabulary tokens with a Qwen query/document prompt. The engine can convert `classifier_from_token` weights into a score head, but these serving adapters do not expose that vocabulary-token contract or connect its prompt handling to the framework rerank path. Supporting the original checkpoint through serving therefore needs framework adapter work beyond this sequence-score-head integration; it is not an engine limitation.

The serving plugins do not support other sequence-classification architectures unless the engine can load their score heads.

The engine returns the raw checkpoint score. Framework APIs, response transforms and request restrictions are documented in [vLLM options](../serving/vllm.md#sequence-score-head) and [SGLang options](../serving/sglang.md#sequence-score-head).
