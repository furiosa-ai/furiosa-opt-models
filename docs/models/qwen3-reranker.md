---
hide: [toc]
---

# Qwen3 Reranker

{% set score_head = benchmarks.models | selectattr("doc", "equalto", page.file.name) | selectattr("task", "equalto", "classification") | first %}
{% include "benchmarks.md" %}

## Supported sequence score head

The serving plugins support the one-label sequence-classification checkpoint [`{{ score_head.id }}`](https://huggingface.co/{{ score_head.id }}) at revision `{{ score_head.revision }}`. This community conversion of the official Qwen3 reranker exposes its score as a `Qwen3ForSequenceClassification` head. The original [`Qwen/Qwen3-Reranker-0.6B`](https://huggingface.co/Qwen/Qwen3-Reranker-0.6B) instead uses vocabulary-token scores, which the engine does not return. The supported head produces one raw score for the last non-padding row; the engine reuses its Qwen3 decoder and affine projection operations without a custom kernel.

This support does not include vocabulary-token reranking or other sequence-classification architectures unless the engine can load their score heads.

The engine returns the raw checkpoint score. Framework APIs, response transforms and request restrictions are documented in [vLLM options](../serving/vllm.md#sequence-score-head) and [SGLang options](../serving/sglang.md#sequence-score-head).
