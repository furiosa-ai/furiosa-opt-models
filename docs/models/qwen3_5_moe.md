---
hide: [toc]
---

# Qwen3.5-MoE 35B-A3B FP8

Hybrid gated-delta and full-attention decoder with a mixture of 256 experts in every layer,
running across two RNGD chips with block-scaled E4M3 weights, dynamic FP8 activations, BF16
paged KV cache, and BF16 per-layer recurrent state.

Cross-request prefix caching must be disabled, since cached blocks hold no recurrent state. Use
`--no-enable-prefix-caching` with vLLM or `--disable-radix-cache` with SGLang. Two RNGD chips
support up to 32,768 context tokens and 1,024 new token rows per call.

The model does not load [batch invariant](../serving/index.md#keep-outputs-independent-of-the-batch):
the rows of a call choose the kernel that runs them, so a request's bits can change with its batch.

{% include "benchmarks.md" %}
