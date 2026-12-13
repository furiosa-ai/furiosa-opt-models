---
hide: [toc]
---

# Qwen3 8B

{% include "benchmarks.md" %}

## FP8 KV cache

FP8 KV cache is admitted for the unquantized `Qwen3ForCausalLM` 8B checkpoint at
[`Qwen/Qwen3-8B`](https://huggingface.co/Qwen/Qwen3-8B/tree/b968826d9c46dd6066d109eabc6255188de91218),
with BF16 model weights. The pinned revision is the test fixture; admission checks the checkpoint
configuration and quantization metadata, not its repository ID. When FP8 KV dtype is selected,
vLLM 0.31 and SGLang 0.5.22 use E4M3 KV
values with unit key and value scales by default. The shared page format records the E4M3 unit-scale
convention; the model writes BF16 projections as E4M3 and decodes cached keys and values while attention
fetches them. Decode GQA casts within its fetch path; paged prefill gathers encoded panels and runs an
additional E4M3-to-BF16 conversion before its existing attention fold. The SGLang option help warns
that its unit-scale default can reduce accuracy without a scale file; this plugin preserves the unit
defaults and refuses an explicit quantization-parameter path. Cache transfer copies each encoded
page byte-for-byte and validates the same page format through `CacheSpec`.

Each cache element occupies one byte instead of two for BF16, so its page bytes are halved. This
reduces KV-cache memory only; weights and other allocations keep their existing size. The resulting
increase in cache capacity depends on the serving memory budget and was not measured here. Host
rounding and opaque-page byte preservation have local oracle coverage. An NPU test compares selected
hidden rows between FP8-KV and BF16-KV runs after a cached-token decode; end-to-end generated outputs,
generation quality, and throughput have not been measured, including the cost of the extra
paged-prefill conversion. This feature admits unquantized Qwen3 8B configurations without an allowlist
of repository IDs or revisions. Other architectures, sizes, quantized checkpoints, and non-unit cache
scales remain unadmitted because they have no FP8 admission coverage.
