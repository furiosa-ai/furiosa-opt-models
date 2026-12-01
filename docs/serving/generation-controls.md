# Generation controls

The plugins read vocabulary scores when a request uses generation controls or logprob reporting; an ordinary greedy step keeps the device argmax path.

## Structured outputs and tools

JSON schemas and regular expressions constrain the tokens that may be selected at each generation step. vLLM accepts `structured_outputs` with `json` or `regex`; SGLang accepts `json_schema` or `regex` in `sampling_params`.

Required and named function choices use the same constrained decoding path. Both OpenAI chat APIs accept `tool_choice` `required` and a function name when the request includes that function's schema.

## Custom logits processors

Custom logits processors edit each step's vocabulary scores before token selection. vLLM uses its V1 `--logits-processors` interface, and SGLang uses `--enable-custom-logit-processor` with a request's `custom_logit_processor` and `custom_params`.

The engine applies token constraints after custom processors, so a processor cannot restore a token excluded by a JSON, regex or tool grammar. Sampling modifiers remain framework-specific: vLLM delegates supported penalties, minimum-token and `logit_bias` options to its native sampler; SGLang refuses penalties, `min_new_tokens`, `logit_bias`, sampling masks and beam search.

## Watermarking

Watermark selection uses shared strategies that preserve each framework's detector contract. vLLM's `gumbel` and `dual_key_gumbel` algorithms use Philox keys, context width and seeded key routing; SGLang's TextSeal keeps its Murmur3 context and token hashes, dual-key mixing, probability truncation, and maximum-probability eligibility. vLLM reads `--watermark-config`; SGLang reads `--enable-watermark` and `--watermark-config`.

SGLang requests may enable or disable the server watermark with `sampling_params.watermark.enabled`. vLLM requests may opt out with `watermarking=False`.

## Cost and coverage

A scheduled step reads vocabulary scores on the host when any request needs controls or logprobs, so every kept row in that step takes the score path and expands into dense host arrays. Classifier `Scores` remain separate. See [framework integration](../engine/frameworks.md#read-vocabulary-scores) for the output dtype, transfer size and compact projection costs. Watermark hashing and TextSeal probability truncation add host CPU work to controlled steps; device and host latency remain unmeasured.

The shared score path covers Qwen3, Llama and Mistral registry implementations, including Llama NVFP4 through its normalized root output.
