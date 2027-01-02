---
hide: [toc]
---

# Qwen3 Reranker

{% set score_head = inventory.models | selectattr("doc", "equalto", page.file.name) | selectattr("task", "equalto", "classification") | first %}
{% include "benchmarks.md" %}

## Supported sequence score head

The serving adapters' integration tests target the one-label sequence-classification checkpoint [`{{ score_head.id }}`](https://huggingface.co/{{ score_head.id }}) at revision `{{ score_head.revision }}`. This community conversion of the official Qwen3 reranker exposes a score through the sequence-classification head used by this integration.

The original [`Qwen/Qwen3-Reranker-0.6B`](https://huggingface.co/Qwen/Qwen3-Reranker-0.6B) instead scores the `yes` and `no` vocabulary tokens with a Qwen query/document prompt. furiosa-opt-models can convert `classifier_from_token` weights into a score head, but the vLLM and SGLang request adapters do not expose that vocabulary-token contract or connect its prompt handling to their native rerank APIs. Supporting the original checkpoint through serving therefore needs request-adapter work beyond this sequence-score-head integration; it is not a furiosa-opt-models limitation.

The serving plugins do not support other sequence-classification architectures unless furiosa-opt-models can load their score heads.

furiosa-opt-models returns the raw checkpoint score. Serving-engine APIs, response transforms and request restrictions are documented in [vLLM options](../serving/vllm.md#sequence-score-head) and [SGLang options](../serving/sglang.md#sequence-score-head).
