# Integrating frameworks

A plugin turns each scheduler step into `furiosa_opt_models` requests and returns the rows the framework needs from them.
This page shows that mapping for vLLM and SGLang; [Using furiosa-opt-models from Python](../serving/python.md) introduces batches and the cache.

## Map a scheduled chunk to a batch

Each scheduled sequence becomes one `furiosa_opt_models.decoder.Sequence` inside a flat `furiosa_opt_models.decoder.Batch`: its appended token count, `History` (cached positions and one `Slot` per cache group), and the rows to return.
The framework assigns blocks, and the plugin translates its assignment into block IDs:

=== "vLLM"

    vLLM assigns block IDs directly, so they pass through unchanged:

    ```python
    blocks = [2, 5]  # the request's block IDs from vLLM's block table
    # 20 positions cached, in the cache's one group of layers
    history = furiosa_opt_models.decoder.History(20, [furiosa_opt_models.decoder.Slot.paged(blocks)])
    sequence = furiosa_opt_models.decoder.Sequence(
        tokens.shape[0], history, furiosa_opt_models.decoder.Keep.LAST
    )
    batch = furiosa_opt_models.decoder.Batch(furiosa_opt_models.decoder.Input.ids(tokens), [sequence])
    ```

=== "SGLang"

    SGLang assigns token locations, and its page size equals the compiled block size.
    A page's start location divided by the block size is its block ID:

    ```python
    block = model.spec.limits.cache.pools[0].block  # tokens one cache block holds
    pages = [32, 80]  # page-start locations from SGLang's request table
    blocks = [location // block for location in pages]  # [2, 5] for blocks of 16 tokens
    history = furiosa_opt_models.decoder.History(20, [furiosa_opt_models.decoder.Slot.paged(blocks)])
    sequence = furiosa_opt_models.decoder.Sequence(
        tokens.shape[0], history, furiosa_opt_models.decoder.Keep.LAST
    )
    batch = furiosa_opt_models.decoder.Batch(furiosa_opt_models.decoder.Input.ids(tokens), [sequence])
    ```

A scheduler step can hold more rows than one call takes, so the plugin splits it into bounded calls in order.
The plugin then calls `model.forward(device, cache, batch)`, so it keeps the `Device` beside the model and cache: neither holds it.

Drafting with another model is plugin code too: a draft session batches the draft model's calls over the target's block tables and reuses the prefixes it has cached, and the framework keeps scheduling, verification and acceptance.

## Return the rows the framework needs

| Chunk | `keep` |
| --- | --- |
| Part of a prompt that continues in a later step | `Keep.NONE`: the call only writes keys and values |
| The last chunk of a prompt, or a decode step | `Keep.LAST`: the row the framework samples from |
| Prompt logprobs or pooling | `Keep.ALL`: every appended row |

A step whose requests are all greedy, without logprobs, penalties or other sampling modifiers, takes its tokens from `CausalLM.forward` and keeps them on the device for the next step.
Every other step needs scores for the framework's sampler, which a causal model's calls do not return yet, so the plugins refuse it.
The complete conditions are in each plugin: [`greedy` in vLLM](https://github.com/furiosa-ai/furiosa-opt-models/blob/{{ git.commit }}/integrations/furiosa-opt-vllm/furiosa_opt_vllm/generation/__init__.py) and [`device_argmax` in SGLang](https://github.com/furiosa-ai/furiosa-opt-models/blob/{{ git.commit }}/integrations/furiosa-opt-sglang/furiosa_opt_sglang/generation/__init__.py).

## Keep the cache allocation alive

The framework owns request lifetimes and block assignments; furiosa-opt-models owns the cache's device storage.
Evicting a request releases its block assignments, not the cache allocation, and SGLang's offload and relocation copy token rows without moving the allocation.

## SGLang specifics

- SGLang rewrites some checkpoint geometry for its own kernels, so the plugin loads furiosa-opt-models from the original checkpoint config with the user's overrides.
- With the overlap schedule, SGLang schedules the next step and processes the last one while the device runs. Recurrent state and embeddings are read back within their step, so the plugin turns overlap off for them.
- Mixed chunks interleave prompt chunks with the running requests' decode rows in one step.

The full step logic is in [`generation/sequence.py` of vLLM](https://github.com/furiosa-ai/furiosa-opt-models/blob/{{ git.commit }}/integrations/furiosa-opt-vllm/furiosa_opt_vllm/generation/sequence.py) and [of SGLang](https://github.com/furiosa-ai/furiosa-opt-models/blob/{{ git.commit }}/integrations/furiosa-opt-sglang/furiosa_opt_sglang/generation/sequence.py).

## Encoder-only media

The [encoder contract](https://github.com/furiosa-ai/furiosa-opt-models/blob/{{ git.commit }}/crates/furiosa-opt-models/src/model/encoder/mod.rs) returns one BF16 `[rows, spec.output]` tensor per input item, in input order, with one output row per input row. A model must compute each row independently: furiosa-opt-models leaves unused compiled launch rows uninitialized and discards their outputs. The plugins rely on that contract for item-count, rank, and output-width guarantees.

`Vision.from_checkpoint(checkpoint)` and `Audio.from_checkpoint(checkpoint)` validate media encoders without a device, separately from the language model's root (see the [Python reference](../reference/python.md)); `to_device(device)` loads each encoder's weights, and `forward(device, inputs)` embeds `encoder.Image` and `encoder.Clip` inputs. See [vLLM's admission checks](https://github.com/furiosa-ai/furiosa-opt-models/blob/{{ git.commit }}/integrations/furiosa-opt-vllm/furiosa_opt_vllm/admission.py) and [SGLang's encoder loader](https://github.com/furiosa-ai/furiosa-opt-models/blob/{{ git.commit }}/integrations/furiosa-opt-sglang/furiosa_opt_sglang/encoder.py).

Both encoder-only loaders use one chip. SGLang rejects `tp_size != 1` during platform config resolution; vLLM rejects `tensor_parallel_size != 1` before checkpoint verification. Neither silently drops a requested multi-chip layout.

### Framework boundary checks

The frameworks own scheduling, cache lifetime, and EPD token accounting. vLLM's plugin checks output rows against placeholders because it calls furiosa-opt-models outside vLLM's multimodal model callback. SGLang's EPD path owns request cardinality and returned token counts. Adapters validate only processor-specific tensor axes, padding masks, and video grouping needed to build typed inputs; nearby comments identify those boundaries. Recheck these hook contracts when updating the pinned [vLLM 0.31.0](https://github.com/vllm-project/vllm/blob/v0.31.0/vllm/v1/worker/utils.py) and [SGLang 0.5.22](https://github.com/sgl-project/sglang/blob/v0.5.22/python/sglang/srt/disaggregation/encoder/server.py) versions.
