# SGLang plugin

The SGLang plugin maps scheduled requests to opt-engine calls. This page lists the options it overrides or checks; other options keep SGLang's behavior.
[Serving](index.md) shows each serving task, and [Integrating serving frontends](../engine/frontends.md) describes the shared engine contract.

## Options

The platform accepts these values:

| Option | Accepted values |
| --- | --- |
| `--kv-cache-dtype` | `auto`, `bf16`, `bfloat16`; startup refuses a dtype the model does not cache in with the engine's reason ([FP8 KV cache](index.md#features-not-supported-yet) is not supported yet) |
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
- Watermarking (`--enable-watermark`) and strict thinking (`--enable-strict-thinking`), which change the scores of each step.
- Explicit native quantization methods the plugin does not implement, online quantization, a draft model's quantization other than its checkpoint's own (`--speculative-draft-model-quantization`), and external quantization parameter files.
- A checkpoint whose quantization SGLang reads from `text_config`, `compression_config` or a file beside config.json, which the engine does not read: the engine would load it as BF16.
- Hierarchical cache storage backends, HiSparse, unified memory, LMCache, FlexKV and the unified cache external linker.
- The memory saver (`--enable-memory-saver`) with speculative decoding, whose worker and draft model keep device memory a release does not reach yet, and with the hierarchical cache, whose host tier copies the cache storage a release frees.
- Per-layer embedding offload (`ple_offload_embedding`).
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

## Gemma 4 encoder-only server

Run SGLang's EPD encoder server with the plugin:

```bash
python -m sglang.launch_server --model-path unsloth/gemma-4-12b-it-NVFP4 --encoder-only
```

The plugin runs Gemma 4 unified's image, video and audio encoder on the NPU. SGLang keeps media preprocessing, request batching, caching and transfer. Pair this producer with a compatible language-only SGLang instance; the plugin itself refuses `--language-only` because it does not serve that consumer.

## Speculative decoding

The plugin verifies one chain of drafts a request on a causal attention language model:

```bash
python -m sglang.launch_server --model-path Qwen/Qwen3-1.7B \
  --speculative-algorithm NGRAM --speculative-ngram-max-bfs-breadth 1
python -m sglang.launch_server --model-path Qwen/Qwen3-1.7B \
  --speculative-algorithm STANDALONE --speculative-draft-model-path Qwen/Qwen3-0.6B
```

A STANDALONE draft model loads on the target's chips and shares their memory; it must share the target's token-to-id mapping, vocabulary and cache block size, and its window must hold the context.

## Requests

A decoder call takes token IDs and returns each row's greedy token, without the scores of the vocabulary.
The plugin answers a request that asks for any of these with HTTP 400 and the reason, before the scheduler runs it:

- Sampling other than greedy decoding (`temperature` 0 or `top_k` 1), penalties, `min_new_tokens`, `logit_bias` (even an empty one), grammars (`regex`, `json_schema`, `ebnf`, `structural_tag`, and so a `tool_choice` of `required` or a named function), beam search, watermarks, logprobs, sampling masks and a request's own logit processor.
- Input embeddings and embedding overrides (`input_embeds`, `positional_embed_overrides`, `embed_overrides`) in place of token IDs.
- Images, video and audio.

## Engine integration

SGLang assigns token locations rather than block IDs. Its page size equals the compiled block size, so the plugin divides a page's start location by the block size:

```python
block = decoder.cache.pools[0].block  # tokens one cache block holds
pages = [32, 80]  # page-start locations from SGLang's request table
blocks = [location // block for location in pages]  # [2, 5] for blocks of 16 tokens
request = engine.decoder.Request([blocks], 20, tokens, engine.decoder.Keep.LAST)
```

The plugin loads the engine from the original checkpoint config with the user's overrides because SGLang rewrites some checkpoint geometry for its own kernels.

SGLang's overlap schedule prepares the next step and processes the last one while the device runs. Recurrent state and embeddings are read back within their step, so the plugin turns overlap off for them. Mixed chunks interleave prompt chunks with the running requests' decode rows in one step.

The [`device_argmax` rule](https://github.com/furiosa-ai/furiosa-opt-models/blob/{{ git.commit }}/integrations/furiosa-opt-sglang/furiosa_opt_sglang/generation/__init__.py) checks when a greedy token may stay on the device. SGLang's offload and relocation copy token rows without moving the cache allocation. The full step logic is in [`generation/sequence.py`](https://github.com/furiosa-ai/furiosa-opt-models/blob/{{ git.commit }}/integrations/furiosa-opt-sglang/furiosa_opt_sglang/generation/sequence.py).
