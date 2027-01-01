---
hide: [toc]
---

# Qwen4-Exp FP8

Hybrid decoder that alternates gated-delta recurrence and indexed attention, with a mixture of
experts in every layer and an n-gram embedding looked up on the host. `Qwen/Qwen3.8-Flash-Next-FP8`
runs across four RNGD chips with FP8 experts, BF16 mixers, and BF16 caches.

Four RNGD chips support up to 4,096 context tokens and 1,024 new token rows per call. The cache pages
1,024 tokens a block.

Cross-request prefix caching must be disabled, since cached blocks hold no recurrent state. Use
`--no-enable-prefix-caching` with vLLM or `--disable-radix-cache` with SGLang.

Steps overlap as for other decoders, but a step starts on the device only once the one before it
selected its tokens: the host reads their IDs back to look up their n-gram embeddings.

The model does not load [batch invariant](../serving/index.md#keep-outputs-independent-of-the-batch):
the rows of a call choose the kernel that runs them, so a request's bits can change with its batch.

{% include "benchmarks.md" %}
