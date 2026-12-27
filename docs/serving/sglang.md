# SGLang options

{# Select the pinned Qwen3 reranker classification row for this command. #}
{% set score_head = inventory.models | selectattr("doc", "equalto", "qwen3-reranker") | selectattr("task", "equalto", "classification") | first %}
This page lists the SGLang options the plugin overrides or checks; other options keep SGLang's behavior.
[Serving](index.md) shows each serving task, and [Integrating frameworks](../engine/frameworks.md#return-the-rows-the-framework-needs) explains which steps take their tokens from the device.
For SGLang Diffusion, see [Diffusion serving](diffusion.md).

## Options

The platform accepts these values:

| Option | Accepted values |
| --- | --- |
| `--kv-cache-dtype` | `auto`, `bf16`, `bfloat16`; startup refuses a dtype the model does not cache in with the engine's reason ([FP8 KV cache](index.md#features-not-supported-yet) is not supported yet) |
| `--speculative-draft-kv-cache-dtype` | `auto`, `bf16`, `bfloat16`, `fp8_e4m3`; unset follows `--kv-cache-dtype` for `STANDALONE` drafts |
| `--quantization` | The checkpoint's own method in its `config.json`, checked at startup; a ModelOpt checkpoint also takes `modelopt` or SGLang's method of its algorithm, such as `modelopt_fp4` for the supported [Llama 3.1 8B NVFP4](../models/llama3.1-8b-nvfp4.md) config. Unset uses checkpoint-config detection |
| `--dtype` | `auto`, `bfloat16` |
| `--load-format` | `auto`, `safetensors` |
| `--device` | Unset or `cpu` (framework tensors stay on the host; the model runs on RNGD) |
| `--attention-backend`, `--prefill-attention-backend`, `--decode-attention-backend` | Unset or `torch_native` (the engine runs attention) |
| `startup_weight_load_mode` | `serial` |
| `disaggregation_mode` | `null` |
| Attention data, expert, context parallelism (`attn_dp_size`, `ep_size`, `dcp_size`, `attn_cp_size`) and `nnodes` | 1 |
| `--tp-size` | A chip count the model is compiled for; one scheduler drives every chip, so `/server_info` reports `tp_size` 1 |
| `--dp-size` | Any, or 1 with speculative decoding; replica `i` runs on the `--tp-size` chips from position `i` × `--tp-size` of `FURIOSA_VISIBLE_CHIPS`, or of every installed chip when it is unset |
| `--gpu-id-step` | Unset; the platform spaces the replicas by the tensor degree |
| `--context-length` | At most the decoder's compiled window, which startup names otherwise |
| `rope_parameters` or `rope_scaling` and `max_position_embeddings` in `--json-model-override-args` | A `rope_type` the engine computes, within the compiled window ([Extend the context](index.md#extend-the-context-past-the-trained-length)) |
| `--mem-fraction-static` | Unset defaults to 0.9, leaving the headroom a model split over chips needs |
| `--enable-deterministic-inference` | Off, or on to load the model [batch invariant](index.md#keep-outputs-independent-of-the-batch) with the radix cache on |
| `--enable-hierarchical-cache` | A model without recurrent state, with the host tier sized by `--hicache-ratio` or `--hicache-size` and kept in memory: `--hicache-host-memory-mode cache`, `--hicache-io-backend kernel`, `--hicache-mem-layout page_first`, no `--hicache-storage-backend` and no memory saver |
| `--encoder-only` | Gemma 4 unified only; serves the media producer for SGLang encoder disaggregation and requires `--tp-size 1` |

These features are not supported yet, and the plugin refuses them at startup rather than ignore them:

- LoRA and speculative algorithms other than NGRAM and STANDALONE.
- Speculative decoding with more than one candidate a position, adaptive speculation or an external n-gram corpus.
- Non-default speculative accept thresholds, rejection sampling, block verification, token maps, speculative attention modes, draft attention/DSA/MoE backend overrides, draft load formats other than `auto` or `safetensors`, draft quantization, draft sliding windows or attention sinks, and draft W4A4 settings. The engine owns draft and verification attention; a draft-only KV dtype remains configurable as described below.
- Watermarking (`--enable-watermark`) and strict thinking (`--enable-strict-thinking`) with a model whose calls return no scores (FP8 and NVFP4 checkpoints) or with speculative decoding.
- Explicit native quantization methods the plugin does not implement, online quantization, a draft model's quantization other than its checkpoint's own (`--speculative-draft-model-quantization`), and external quantization parameter files.
- A checkpoint whose quantization SGLang reads from `text_config`, `compression_config` or a file beside config.json, which the engine does not read: the engine would load it as BF16.
- Hierarchical cache storage backends, HiSparse, unified memory, LMCache, FlexKV and the unified cache external linker.
- The memory saver (`--enable-memory-saver`) with speculative decoding, whose worker and draft model keep device memory a release does not reach yet, and with the hierarchical cache, whose host tier copies the cache storage a release frees.
- Weight offloading: per-layer embeddings (`ple_offload_embedding`), `--cpu-offload-gb`, `--offload-group-size` and KTransformers experts (`--kt-weight-path`).
- Options of the model and kernels the engine replaces: `--model-impl` other than `auto` or `sglang`, `--enable-fp32-lm-head`, `--enable-torch-compile`, `--enable-two-batch-overlap` and `--enable-pdmux`.
- Quantizing at load with ModelOpt (`--modelopt-quant`) and a UNO draft adapter (`--uno-lora-path`).
- A `--page-size` other than the model's in the table below.
- Returning hidden states, routed experts or indexer top-k.
- Diffusion LM algorithms (`dllm_algorithm`) and `prefill_only_disable_kv_cache`.
- The language-only receiver (`--language-only`); this plugin serves the encoder producer only.

The platform disables CUDA graphs and piecewise CUDA graphs, and sets the scheduling options by model kind:

| Model | Page size | Overlap schedule | Mixed chunks |
| --- | --- | --- | --- |
| Non-recurrent generation | 16 | On, unless you disable it | On |
| Recurrent-state generation | 1 | Off | Off |
| Embedding | 16 | Off | Off |
| Speculative decoding | 16 | Off | Off |

A model that keeps recurrent state also requires `mamba_ssm_dtype` unset or `float32` and `mamba_radix_cache_strategy` `auto` or `no_buffer`, and does not support `enable_int8_mamba_checkpoint`, `enable_linear_replayssm` or `enable_linear_replayssm_spec` yet.
[Integrating frameworks](../engine/frameworks.md#sglang-specifics) explains the overlap schedule and mixed chunks.

## Sequence score head

Serve the pinned Qwen3 score-head checkpoint as an embedding model:

```bash
python -m sglang.launch_server \
  --model-path {{ score_head.id }} \
  --revision {{ score_head.revision }} --is-embedding
```

`/encode` returns the checkpoint's raw label scores in `embedding`. The engine selects the final score row for each sequence; the adapter returns those rows directly without SGLang pooling or embedding normalization. With no Qwen3 token-logprob chat template, the native cross-encoder `/v1/rerank` route orders documents by the raw score. Requests for `dimensions` and `return_pooled_hidden_states` are refused for scores.

## Gemma 4 encoder-only server

Run SGLang's EPD encoder server with the plugin:

```bash
python -m sglang.launch_server --model-path unsloth/gemma-4-12b-it-NVFP4 --encoder-only
```

The plugin runs Gemma 4 unified's image, video and audio encoder on the NPU. SGLang keeps media preprocessing, request batching, caching and transfer. Pair this producer with a compatible language-only SGLang instance; the plugin itself refuses `--language-only` because it does not serve that consumer.

## Speculative decoding

The plugin verifies one chain of drafts a request on a causal attention language model, which it loads [batch invariant](index.md#keep-outputs-independent-of-the-batch) with or without `--enable-deterministic-inference`, so that verifying drafts reads each row as an ordinary step does:

```bash
python -m sglang.launch_server --model-path Qwen/Qwen3-1.7B \
  --speculative-algorithm NGRAM --speculative-ngram-max-bfs-breadth 1
python -m sglang.launch_server --model-path Qwen/Qwen3-1.7B \
  --speculative-algorithm STANDALONE --speculative-draft-model-path Qwen/Qwen3-0.6B
python -m sglang.launch_server --model-path Qwen/Qwen3-1.7B \
  --speculative-algorithm STANDALONE --speculative-draft-model-path amd/PARD-Qwen3-0.6B
```

`STANDALONE` is SGLang's upstream `SpeculativeAlgorithm` value for draft-model decoding; the plugin does not introduce this name. Its worker builds the draft worker with the target worker's server arguments and GPU ID. By default, this plugin follows that placement. `--speculative-draft-kv-cache-dtype` selects the draft cache dtype; when unset, it follows SGLang's resolved target `--kv-cache-dtype`. To request a Furiosa physical placement, set `FURIOSA_DRAFT_PLACEMENT` to JSON with `chips` and a half-open `pes` range:

```bash
FURIOSA_DRAFT_PLACEMENT='{"chips":[2],"pes":[0,8]}' \
  python -m sglang.launch_server --model-path Qwen/Qwen3-1.7B \
    --speculative-algorithm STANDALONE --speculative-draft-model-path Qwen/Qwen3-0.6B
```

The chips are ordered physical chip IDs, with one chip per draft tensor-parallel rank. Omit the variable to share the target placement. An explicit placement may match the target's full chip and PE placement or use disjoint chips; partial chip overlap is refused. A colocated target and draft share the `mem_fraction_static` cache budget; disjoint placement applies the same configured fraction to the separate draft cache. That margin is not a measured bound on peak decoder scratch memory. The plugin checks the complete tokenizer mapping and configured vocabulary size before opening the draft device or loading its weights. The draft must share the target's token-to-id mapping, vocabulary and cache block size, and its window must hold the context. If the draft config names a mask token (`dflash_config.mask_token_id`, `mask_token_id`, `dspark_noise_token_id`, `pard_token` or `ptd_token_id`), the plugin uses parallel mask drafting; otherwise it generates each position from the previous draft. It batches active requests' rows in decoder calls up to the engine's compiled row capacity.

## Requests

SGLang's sampler takes each step's vocabulary scores on the host, so sampling parameters, logprobs, grammars, watermarks and custom logit processors behave as SGLang documents them.
A step whose requests are all plain greedy selects its tokens on the device instead and [runs faster](index.md#sample-and-report-logprobs).

The plugin answers a request that asks for any of these with HTTP 400 and the reason, before the scheduler runs it:

- Beam search.
- On a model whose calls return no scores (FP8 and NVFP4 checkpoints) or a server that decodes speculatively: sampling other than greedy decoding (`temperature` 0 or `top_k` 1), penalties, `min_new_tokens`, `logit_bias` (even an empty one), grammars (`regex`, `json_schema`, `ebnf`, `structural_tag`, and so a `tool_choice` of `required` or a named function), watermarks, logprobs, sampling masks and a request's own logit processor.
- Input embeddings and embedding overrides (`input_embeds`, `positional_embed_overrides`, `embed_overrides`) in place of token IDs.
- Images, video and audio.
