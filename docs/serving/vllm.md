# vLLM options

{# Select the pinned Qwen3 reranker classification row for this command. #}
{% set score_head = inventory.models | selectattr("doc", "equalto", "qwen3-reranker") | selectattr("task", "equalto", "classification") | first %}
This page lists the vLLM options the plugin overrides or checks; other options keep vLLM's behavior.
For vLLM-Omni diffusion support, see [Diffusion serving](diffusion.md).
[Serving](index.md) shows each serving task, and [Integrating frameworks](../develop/frameworks.md#return-the-rows-the-framework-needs) explains which steps take their tokens from the device.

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
| `--kv-cache-dtype` | `auto`, `bfloat16`; startup refuses a dtype the model does not cache in with furiosa-opt-models' reason ([FP8 KV cache](index.md#features-not-supported-yet) is not supported yet) |
| `--tensor-parallel-size` | 1, or a chip count the model is compiled to split over; a refused count names the accepted ones |
| `--convert classify` | A `Qwen3ForSequenceClassification` checkpoint with a score head of 1 to 256 labels; `classifier_from_token` is refused ([Qwen3 Reranker](../models/qwen3-reranker.md#supported-sequence-score-head)) |
| `head_dtype` in `--hf-overrides` | `float32`, the pooling default, for a score head |
| `rope_parameters` and `max_position_embeddings` in `--hf-overrides` | A `rope_type` furiosa-opt-models computes, with `rope_theta`, within the compiled window ([Extend the context](index.md#extend-the-context-past-the-trained-length)) |
| `--pipeline-parallel-size`, prefill context and decode context parallel degrees, `--nnodes` | 1 |
| `--data-parallel-size` | A replica count that [Run data-parallel replicas](index.md#run-data-parallel-replicas) supports |
| `VLLM_BATCH_INVARIANT` | `0`, or `1` to load the model [batch invariant](index.md#keep-outputs-independent-of-the-batch) |
| `--ec-transfer-config` | An encoder-only instance (`ec_role` `ec_producer`) through `ECExampleConnector`, for a checkpoint whose media encoder furiosa-opt-models loads alone |
| `--kv-offloading-size` | Native offloading through `RNGDOffloadingConnector` ([Offload the KV cache to host memory](index.md#offload-the-kv-cache-to-host-memory)), at a data parallel degree of 1, without sleep mode, for a model without recurrent state or encoder memory and not on an encoder-only instance; `--kv-transfer-config` beside it adds `kv_connector_extra_config` options of vLLM's CPU offloading, such as `secondary_tiers` of type `fs` for files under the host tier |

These features are not supported yet, and the plugin refuses them at startup rather than ignore them:

- Dynamic KV scales and mixed layer KV dtypes (`kv_cache_dtype_skip_layers`).
- LoRA settings past furiosa-opt-models' adapter terms: `--enable-lora` with a model or an online quantization whose load runs no adapter, such as the block-scaled FP8 Qwen3 8B or `--quantization fp8_per_tensor`, `--max-lora-rank` above 32, `--max-loras` above 2, `--lora-target-modules` that leave out an attention or MLP projection, `--lora-dtype` other than `auto` or `bfloat16`, `--fully-sharded-loras`, and LoRA on vision towers, experts or classification heads; an adapter saved as `adapter_model.bin` is refused when it loads.
- Speculative decoding with a method other than `ngram`, `suffix` or `draft_model`, with a `rejection_sample_method` other than `standard`, with `enable_adaptive_verification`, `return_sampling_mask` or `enable_trace_replay`, or with a recurrent model; suffix decoding with a non-default `suffix_decoding_corpus_tokens`; a draft model with `draft_load_config.load_format` other than `auto`, `draft_sample_method` `probabilistic`, a `kv_cache_dtype` outside the values above, or an out-of-range mask token in `dflash_config.mask_token_id`, `mask_token_id`, `dspark_noise_token_id`, `pard_token` or `ptd_token_id`.
- `additional_config.furiosa.draft_placement` whose chips overlap the target without matching its full chip and PE placement.
- Expert parallelism.
- KV connectors other than `RNGDOffloadingConnector` (`--kv-transfer-config`), among them vLLM's own `OffloadingConnector`, an encoder cache connector other than the encoder-only one above (`--ec-transfer-config`), and weight offloading to the host (`--cpu-offload-gb`, `--offload-group-size`).
- KV offloading through LMCache (`--kv-offloading-backend lmcache`), the simple CPU connector (`VLLM_USE_SIMPLE_KV_OFFLOAD=1`), a `spec_name` other than `CPUOffloadingSpec` (`TieringOffloadingSpec` with `secondary_tiers`) or `canonical_layout` in `kv_connector_extra_config`, `kv_load_failure_policy` `recompute`, over replicas (`--data-parallel-size`), or with sleep mode (`--enable-sleep-mode`).
- Quantizing a BF16 checkpoint at load: only `fp8_per_tensor`, or `online` with `quantization_config.linear` `fp8_per_tensor` and no `ignore`, `targets` or activation override. For native quantized weights, `--quantization` names the checkpoint's own method, such as `compressed-tensors` for the supported [Llama 3.1 8B FP8](../models/llama3.1-8b-fp8.md) or `modelopt_fp4` for the supported [Llama 3.1 8B NVFP4](../models/llama3.1-8b-nvfp4.md) configuration; unsupported native formats or mismatched methods are refused.
- `--prefix-match-unit` for a hybrid model, because the plugin copies no cache blocks.
- Custom logits processors, named by `--logits-processors` or registered by an installed package, and a watermark (`--watermark-config`): a decoder call returns each row's greedy token, not the scores of the vocabulary. A request that needs those scores, such as one with `prompt_logprob_token_ids`, is refused before it is scheduled ([Features not supported yet](index.md#features-not-supported-yet)).

## Speculative decoding

A draft model must use the target's token-to-ID mapping and cache block size, and its context window must cover `--max-model-len`. The plugin checks the complete tokenizer mapping and vocabulary size before opening the draft device or loading its weights. vLLM's draft worker uses a tensor-parallel size of 1 or the target's size and retains the target placement group. The plugin defaults to the target's physical placement and also supports disjoint placement through `additional_config.furiosa.draft_placement`, with `chips` and a half-open `pes` range. The chip count must match the selected draft tensor-parallel size. For example, the plugin-specific value can be `{"furiosa": {"draft_placement": {"chips": [2], "pes": [0, 8]}}}`. An explicit placement may match the target's full chip and PE placement or use disjoint chips; partial chip overlap is refused. Matching placement shares the target's resolved cache budget; disjoint placement is capped by both target cache blocks and the draft device's memory after applying vLLM's configured `gpu_memory_utilization` headroom. This is the framework's configured margin, not a measured bound on peak decoder scratch memory. Draft rows share compiled decoder capacity fairly across active requests. When sleep mode is enabled, draft weights follow vLLM's `weights` tag and the draft cache follows its `kv_cache` tag, including selective wake-up.

A draft model drafts all positions after the first in parallel when its config names a mask token in one of `dflash_config.mask_token_id`, `mask_token_id`, `dspark_noise_token_id`, `pard_token` or `ptd_token_id`. Set `"parallel_drafting": false` in `--speculative-config` to draft them one after another instead.

## Prefill and decode servers

Two servers of one model on a host can split its requests: one computes prompts, the other decodes them from the blocks the first stored. Give each the plugin's connector with its side as `preset`, `prefill` or `decode`:

```bash
--kv-transfer-config '{"kv_connector": "RNGDOffloadingConnector", "kv_connector_module_path": "furiosa_opt_vllm.decoder.cache.offload", "kv_role": "kv_both", "kv_connector_extra_config": {"preset": "prefill"}}'
```

The two meet in a file tier under vLLM's cache directory, or in the directory of the `secondary_tiers` entry both name, such as `{"type": "fs", "root_dir": "/shared/kv", "shared": true}`. A request names its side in `kv_transfer_params`: `remote_decoder` on the prefill server, `remote_prefiller` on the decode server.

A preset also replaces the limits that the command line leaves at vLLM's defaults (`--max-num-batched-tokens`, `--max-num-seqs`, `--gpu-memory-utilization`, the asynchronous load limits and the prefix retention interval), and sets the scheduling options of `additional_config.furiosa` that you leave out.

## Sequence score head

Serve the pinned Qwen3 score-head checkpoint with the pooling runner and classification conversion:

```bash
vllm serve {{ score_head.id }} \
  --revision {{ score_head.revision }} \
  --runner pooling --convert classify --dtype bfloat16
```

vLLM uses its native `/classify`, `/score` and `/v1/rerank` APIs. One-label classification and pair scores apply sigmoid by default; pass `PoolingParams(use_activation=False)` to `LLM.encode`, `LLM.classify` or `LLM.score` for the raw checkpoint score.
