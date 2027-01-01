---
hide: [toc]
---

# DeepSeek-V4-Flash

Runs on eight RNGD chips, with routed experts in 4-bit floating point and dense projections in FP8,
each with a scale for every block of weights. A sequence holds up to 131,072 tokens.

## Accuracy

Outputs can differ from those of the reference implementation. These parts are approximate
(`APPROX`), as they quantize to FP8 at fixed scales, not at scales taken from the values of each
request:

- **Activations:** the inputs of dense projections share one scale, and values past its range clip.
- **KV cache:** each layer keeps its keys and values at one scale.
- **LM head:** the whole weight matrix has one scale, where the reference keeps BF16.

Sampling is approximate too, as described next.

## Sampling

With vLLM, a request may set `temperature`, `top_k`, `top_p` and `seed`; logprobs, penalties and
other logit changes are refused. A draw is approximate (`APPROX`): it sees only the best two of
every 64 neighboring tokens of the vocabulary. `top_k` and `top_p` are exact among those, except
that tokens of equal score are kept or dropped together. Greedy decoding compares every token.

{% include "benchmarks.md" %}
