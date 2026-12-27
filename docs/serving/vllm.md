# vLLM options

{# Select the pinned Qwen3 reranker classification row for this command. #}
{% set score_head = inventory.models | selectattr("doc", "equalto", "qwen3-reranker") | selectattr("task", "equalto", "classification") | first %}
This page lists the vLLM options the plugin overrides or checks; other options keep vLLM's behavior.
For vLLM-Omni diffusion support, see [Diffusion serving](diffusion.md).
[Serving](index.md) shows each serving task, and [Integrating frameworks](../engine/frameworks.md#return-the-rows-the-framework-needs) explains which steps take their tokens from the device.

## Gemma 4 encoder-only producer

Run the media encoder with vLLM's example encoder cache connector:

```bash
vllm serve unsloth/gemma-4-12b-it-NVFP4 \
  --ec-transfer-config '{"ec_connector": "ECExampleConnector", "ec_role": "ec_producer", "ec_connector_extra_config": {"shared_storage_path": "/tmp/encoder-cache"}}'
```

The connector writes each item's rows, one for each placeholder token, to `<shared_storage_path>/<item hash>/encoder_cache.safetensors`. Pair this producer with a compatible language-only instance; the plugin does not serve the consumer.

## Options

The platform accepts these values:

| Option | Accepted values |
| --- | --- |
| `--dtype` | `auto` (for BF16 checkpoints), `bfloat16` |
| `--block-size` | The model's compiled cache block; a refused size names it |
| `--max-model-len` | At most the decoder's compiled window, which startup names otherwise |
| `--kv-cache-dtype` | `auto`, `bfloat16`; startup refuses a dtype the model does not cache in with the engine's reason ([FP8 KV cache](index.md#features-not-supported-yet) is not supported yet) |
| `--tensor-parallel-size` | 1, or a chip count the model is compiled to split over; a refused count names the accepted ones |
| `--convert classify` | A `Qwen3ForSequenceClassification` checkpoint with a score head of 1 to 256 labels; `classifier_from_token` is refused ([Qwen3 Reranker](../models/qwen3-reranker.md#supported-sequence-score-head)) |
| `head_dtype` in `--hf-overrides` | `float32`, the pooling default, for a score head |
| `rope_parameters` and `max_position_embeddings` in `--hf-overrides` | A `rope_type` the engine computes, with `rope_theta`, within the compiled window ([Extend the context](index.md#extend-the-context-past-the-trained-length)) |
| Data, prefill context and decode context parallel degrees, `--nnodes` | 1 |
| `--logits-processors` | Processors of vLLM's V1 interface, under `VLLM_USE_V2_MODEL_RUNNER=0` |
| `VLLM_BATCH_INVARIANT` | `0`, or `1` to load the model [batch invariant](index.md#keep-outputs-independent-of-the-batch) |
| `--ec-transfer-config` | An encoder-only instance (`ec_role` `ec_producer`) through `ECExampleConnector`, for a checkpoint whose media encoder the engine loads alone |
| `--kv-offloading-size` | Native offloading through `RNGDOffloadingConnector` ([Offload the KV cache to host memory](index.md#offload-the-kv-cache-to-host-memory)), at tensor, pipeline and data parallel degrees 1, without sleep mode, for a model without recurrent state or encoder memory and not on an encoder-only instance; `--kv-transfer-config` beside it adds `kv_connector_extra_config` options of vLLM's CPU offloading |

These features are not supported yet, and the plugin refuses them at startup rather than ignore them:

- Dynamic KV scales and mixed layer KV dtypes (`kv_cache_dtype_skip_layers`).
- LoRA settings past the engine's adapter terms: `--enable-lora` with a model or an online quantization whose load runs no adapter, such as the block-scaled FP8 Qwen3 8B or `--quantization fp8_per_tensor`, `--max-lora-rank` above 32, `--max-loras` above 2, `--lora-target-modules` that leave out an attention or MLP projection, `--lora-dtype` other than `auto` or `bfloat16`, `--fully-sharded-loras`, and LoRA on vision towers, experts or classification heads; an adapter saved as `adapter_model.bin` is refused when it loads.
- Speculative decoding with a method other than `ngram`, `suffix` or `draft_model`, with a `rejection_sample_method` other than `standard`, or with a recurrent model; suffix decoding with a batch-size schedule (`num_speculative_tokens_per_batch_size`); a draft model with `draft_load_config.load_format` other than `auto`, `draft_sample_method` `probabilistic`, `use_heterogeneous_vocab`, or a `kv_cache_dtype` outside the values above; `parallel_drafting` with a missing or out-of-range mask token from `dflash_config.mask_token_id`, `mask_token_id`, `dspark_noise_token_id`, `pard_token` or `ptd_token_id`.
- `additional_config.furiosa.draft_placement` whose chips overlap the target without matching its full chip and PE placement.
- Expert parallelism.
- KV connectors other than `RNGDOffloadingConnector` (`--kv-transfer-config`), among them vLLM's own `OffloadingConnector`, an encoder cache connector other than the encoder-only one above (`--ec-transfer-config`), and weight offloading to the host (`--cpu-offload-gb`, `--offload-group-size`).
- KV offloading through LMCache (`--kv-offloading-backend lmcache`), the simple CPU connector (`VLLM_USE_SIMPLE_KV_OFFLOAD=1`), an offloading spec other than `CPUOffloadingSpec` or `canonical_layout` in `kv_connector_extra_config`, `kv_load_failure_policy` `recompute`, over several chips (`--tensor-parallel-size`, `--pipeline-parallel-size`) or replicas (`--data-parallel-size`), or with sleep mode (`--enable-sleep-mode`).
- Quantizing a BF16 checkpoint at load: only `fp8_per_tensor`, or `online` with `quantization_config.linear` `fp8_per_tensor` and no `ignore`, `targets` or activation override. For native quantized weights, `--quantization` names the checkpoint's own method, such as `compressed-tensors` for the supported [Llama 3.1 8B FP8](../models/llama3.1-8b-fp8.md) or `modelopt_fp4` for the supported [Llama 3.1 8B NVFP4](../models/llama3.1-8b-nvfp4.md) configuration; unsupported native formats or mismatched methods are refused.
- Options of the model, kernels and loader the engine replaces: `--model-impl` other than `auto` or `vllm`, `--attention-backend`, `--linear-backend` and `linear_backend_per_quant`, and `--ignore-patterns`.
- `--prefix-match-unit` for a hybrid model with `--mamba-cache-mode align`, because the plugin copies no cache blocks.

## Requests

vLLM's sampler takes each step's vocabulary scores on the host, so sampling parameters, logprobs, prompt logprobs, structured outputs and logits processors behave as vLLM documents them.
A step whose requests are all plain greedy selects its tokens on the device instead and [runs faster](index.md#sample-and-report-logprobs).

Calls of the FP8 and NVFP4 models, including a BF16 checkpoint quantized at load, return no scores.
For those the plugin answers a request that asks for sampling, logprobs, penalties, `min_tokens`, `logit_bias` or structured outputs (and so a `tool_choice` of `required` or a named function) with HTTP 400 and the reason.
Every model refuses prompt embeddings the same way, because a decoder call takes token IDs.

A request that names no `temperature` takes the default of the checkpoint's `generation_config.json`, or else vLLM's 1.0, so it samples, and a quantized model refuses it.
To serve such requests greedily, set the server's default:

```bash
vllm serve Qwen/Qwen3-1.7B --override-generation-config '{"temperature": 0}'
```

## Speculative decoding

A draft model must use the target's token-to-ID mapping and cache block size, and its context window must cover `--max-model-len`. The plugin checks the complete tokenizer mapping and vocabulary size before opening the draft device or loading its weights. vLLM's draft worker uses a tensor-parallel size of 1 or the target's size and retains the target placement group. The plugin defaults to the target's physical placement and also supports disjoint placement through `additional_config.furiosa.draft_placement`, with `chips` and a half-open `pes` range. The chip count must match the selected draft tensor-parallel size. For example, the plugin-specific value can be `{"furiosa": {"draft_placement": {"chips": [2], "pes": [0, 8]}}}`. An explicit placement may match the target's full chip and PE placement or use disjoint chips; partial chip overlap is refused. Matching placement shares the target's resolved cache budget; disjoint placement is capped by both target cache blocks and the draft device's memory after applying vLLM's configured `gpu_memory_utilization` headroom. This is the framework's configured margin, not a measured bound on peak decoder scratch memory. Draft rows share compiled decoder capacity fairly across active requests. When sleep mode is enabled, draft weights follow vLLM's `weights` tag and the draft cache follows its `kv_cache` tag, including selective wake-up.

Set `parallel_drafting` in `--speculative-config` to draft all positions after the first in parallel. The checkpoint must name a valid mask token in one of `dflash_config.mask_token_id`, `mask_token_id`, `dspark_noise_token_id`, `pard_token` or `ptd_token_id`.

## Sequence score head

Serve the pinned Qwen3 score-head checkpoint with the pooling runner and classification conversion:

```bash
vllm serve {{ score_head.id }} \
  --revision {{ score_head.revision }} \
  --runner pooling --convert classify --dtype bfloat16
```

vLLM uses its native `/classify`, `/score` and `/v1/rerank` APIs. One-label classification and pair scores apply sigmoid by default; pass `PoolingParams(use_activation=False)` to `LLM.encode`, `LLM.classify` or `LLM.score` for the raw checkpoint score.
