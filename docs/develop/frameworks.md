# Integrating vLLM and SGLang

The vLLM and SGLang plugins turn each upstream scheduler step into `furiosa_opt_models` requests and return the rows those serving engines need.
This page covers those integrations. The [architecture guide](../design/architecture.md) describes package responsibilities; [Using furiosa-opt-models from Python](../serving/python.md) introduces model calls and the cache.

## Map a scheduled chunk to a sequence

Each sequence in the current serving-engine step becomes one `furiosa_opt_models.decoder.Sequence` of a call: its appended token count, its cached positions, one `Table` per cache, and the rows to return.
The serving engine assigns blocks, and the plugin translates its assignment into block IDs:

=== "vLLM"

    vLLM assigns block IDs directly, so they pass through unchanged:

    ```python
    blocks = [2, 5]  # the request's block IDs from vLLM's block table
    # 20 positions cached, in the model's one cache
    sequence = furiosa_opt_models.decoder.Sequence(
        tokens.shape[0],
        20,
        [furiosa_opt_models.decoder.cache.Table.Paged(blocks)],
        keep=furiosa_opt_models.decoder.Keep.Last(),
    )
    metadata = model.metadata([sequence], caches).to_device(device)
    ```

=== "SGLang"

    SGLang assigns token locations, and its page size equals the compiled block size.
    A page's start location divided by the block size is its block ID:

    ```python
    (spec,) = model.spec.cache
    block = spec.block_size  # tokens one cache block holds
    pages = [32, 80]  # page-start locations from SGLang's request table
    blocks = [location // block for location in pages]  # [2, 5] for blocks of 16 tokens
    sequence = furiosa_opt_models.decoder.Sequence(
        tokens.shape[0],
        20,
        [furiosa_opt_models.decoder.cache.Table.Paged(blocks)],
        keep=furiosa_opt_models.decoder.Keep.Last(),
    )
    metadata = model.metadata([sequence], caches).to_device(device)
    ```

A scheduler step can hold more rows than one call takes. Both plugins pass primitive token counts, cached counts and block IDs for the whole step through the opt-python `furiosa_opt_models.decoder_calls.partition_paged` bridge in one native call. It constructs Rust sequences and delegates to `model.spec.partition(sequences)`, which uses that model's row, prompt-slot and cache geometry limits to return ranges of the flat input rows. The `decoder` module remains a mirror of the Rust decoder; `decoder_calls` exposes Python composition helpers above that interface.
The host partitioner separates calls when one sequence reads or writes a physical cache block another writes, including a partially cached block. Sequences sharing only committed prefix blocks can stay together. It preserves serving-engine order and does not infer request dependencies. Each sequence's cached count is the prefix already committed before the step, so readers depend only on cache data that existed before that step.
For each call the plugins pass primitive sequence fields, their `Keep` choices and optional adapters to `decoder_calls.prepare_paged(model, device, sequences, caches)`. It composes the same host metadata packing and asynchronous device placement as `model.metadata(...).to_device(device)` in one binding call. The plugin then calls `model.forward(device, input, metadata, caches)`, where `input` is `furiosa_opt_models.decoder.Input.ids(tokens)`, the rows of every sequence in turn. It keeps the `Device` beside the model and its caches: neither holds it.
`metadata` runs on the host alone, so the plugin packs a step while the device still runs the one before ([Metadata](../design/architecture.md#metadata)).

Drafting with another model is plugin code too: a draft session batches the draft model's calls over the target's block tables and reuses the prefixes it has cached, while the serving engine keeps scheduling, verification and acceptance.

## Return the rows the serving engine needs

| Chunk | `keep` |
| --- | --- |
| Part of a prompt that continues in a later step | `Keep.Nothing()`: the call only writes keys and values |
| The last chunk of a prompt, or a decode step | `Keep.Last()`: the row the serving engine samples from |
| Prompt logprobs or pooling | `Keep.All()`: every appended row |

A step whose requests are all greedy, without logprobs, penalties or other sampling modifiers, takes its tokens from `CausalLM.forward` and keeps them on the device for the next step.
Every other step needs scores for the serving engine's sampler, which a causal model's calls do not return yet, so the plugins refuse it.
The complete conditions are in each plugin: [`greedy` in vLLM](https://github.com/furiosa-ai/furiosa-opt-models/blob/{{ git.commit }}/integrations/furiosa-opt-vllm/furiosa_opt_vllm/decoder/config.py) and [`greedy` in SGLang](https://github.com/furiosa-ai/furiosa-opt-models/blob/{{ git.commit }}/integrations/furiosa-opt-sglang/furiosa_opt_sglang/decoder/runner.py).

A prompt chunk that continues in a later call or serving-engine step keeps no row: it only writes keys and values for the remaining prompt. Such a call waits for its launch and releases its output backing before returning an empty tensor, so unused output allocations do not accumulate across chunks. Calls with useful rows retain their asynchronous completion contract, and their tokens can feed the next call on the device.

Both plugins call `decoder_calls.upload_token_ids(ids, vocabulary, device)` to validate IDs, form their I32 tensor and submit its upload in one binding call. It refuses negative IDs, IDs outside the configured vocabulary and IDs that cannot fit the operand; device-resident tokens from earlier calls need no host read. SGLang keeps its early request admission check in Python, before a request enters the scheduler.

## Keep the cache allocation alive

The serving engine owns request lifetimes and block assignments; furiosa-opt-models owns the cache's device storage.
Evicting a request releases its block assignments, not the cache allocation, and SGLang's offload and relocation copy token rows without moving the allocation.

## SGLang specifics

- SGLang rewrites some checkpoint geometry for its own kernels, so the plugin loads furiosa-opt-models from the original checkpoint config with the user's overrides.
- With the overlap schedule, SGLang schedules the next step and processes the last one while the device runs. Recurrent state and embeddings are read back within their step, so the plugin turns overlap off for them.
- Mixed chunks interleave prompt chunks with the running requests' decode rows in one step.

The full step logic is in [`decoder/inputs.py` of vLLM](https://github.com/furiosa-ai/furiosa-opt-models/blob/{{ git.commit }}/integrations/furiosa-opt-vllm/furiosa_opt_vllm/decoder/inputs.py) and [of SGLang](https://github.com/furiosa-ai/furiosa-opt-models/blob/{{ git.commit }}/integrations/furiosa-opt-sglang/furiosa_opt_sglang/decoder/inputs.py).

## Encoder-only media

The [encoder contract](https://github.com/furiosa-ai/furiosa-opt-models/blob/{{ git.commit }}/crates/furiosa-opt-models/src/models/encoder/mod.rs) returns one BF16 `[rows, spec.output]` tensor per input item, in input order, with one output row per input row. A model must compute each row independently: furiosa-opt-models leaves unused compiled launch rows uninitialized and discards their outputs. The plugins rely on that contract for item-count, rank, and output-width guarantees.

`Vision(checkpoint)` and `Audio(checkpoint)` validate media encoders without a device, separately from the language model's root (see the [models reference](../reference/models.md)); `to_device(device)` loads each encoder's weights, `Vision.metadata(images)` packs a call of `encoder.Image` inputs that `Vision.forward(device, images, metadata)` embeds, and `Audio.forward(device, clips)` embeds `encoder.Clip` inputs. See [vLLM's admission checks](https://github.com/furiosa-ai/furiosa-opt-models/blob/{{ git.commit }}/integrations/furiosa-opt-vllm/furiosa_opt_vllm/encoder/config.py) and [SGLang's encoder loader](https://github.com/furiosa-ai/furiosa-opt-models/blob/{{ git.commit }}/integrations/furiosa-opt-sglang/furiosa_opt_sglang/encoder/runner.py).

Both encoder-only loaders use one chip. SGLang rejects `tp_size != 1` during platform config resolution; vLLM rejects `tensor_parallel_size != 1` before checkpoint verification. Neither silently drops a requested multi-chip layout.

### Serving-engine boundary checks

The serving engines own scheduling, cache lifetime, and EPD token accounting. vLLM's plugin checks output rows against placeholders because it calls furiosa-opt-models outside vLLM's multimodal model callback. SGLang's EPD path owns request cardinality and returned token counts. Adapters validate only processor-specific tensor axes, padding masks, and video grouping needed to build typed inputs; nearby comments identify those boundaries. Recheck these hook contracts when updating the pinned [vLLM 0.31.0](https://github.com/vllm-project/vllm/blob/v0.31.0/vllm/v1/worker/utils.py) and [SGLang 0.5.22](https://github.com/sgl-project/sglang/blob/v0.5.22/python/sglang/srt/disaggregation/encoder/server.py) versions.
