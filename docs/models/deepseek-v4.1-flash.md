---
hide: [toc]
---

# DeepSeek-V4.1-Flash

Runs on eight RNGD chips, with 384 routed experts in MXFP4 (`1x32` UE8M0 block scales) and dense
projections in MXFP8 (`32x32` UE8M0 block scales) across a 40-layer Causal Encoder-Decoder with
CSA2 sparse attention and 4-stream Single-Pass Hyper-Connections. A sequence holds up to 131,072
tokens.

## Memory residency

Device HBM holds the 40 transformer layers and language-model head at 39.10 GiB per chip. The two
Engram n-gram tables at layers 1 and 14 (202.8 GB combined) stay memory-mapped in host DRAM, and
the host gathers active rows per step.

## Accuracy

Scheduled kernels keep activations and KV cache in BF16 and dequantize MXFP4/MXFP8 weights on the
fly through the Tensor Unit lookup table without HBM dequantization round-trips. Across 40 layers
on eight RNGD chips, greedy continuations match the official PyTorch reference across short,
medium, and 4K+ contexts with active CSA2 top-512 selection and Engram lookups.

{% include "benchmarks.md" %}
