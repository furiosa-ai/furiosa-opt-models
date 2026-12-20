# Integrating frameworks

A plugin turns each scheduler step into engine requests and returns the rows the framework needs from them.
This page shows that mapping for vLLM and SGLang; [Using the engine](python.md) introduces requests and the cache.

## Map a scheduled chunk to a request

Each scheduled sequence becomes one `engine.decoder.Request`: the blocks that hold it, a list for each cache group, the positions they already hold, its new tokens and the rows to return.
The framework assigns blocks, and the plugin translates its assignment into block IDs:

=== "vLLM"

    vLLM assigns block IDs directly, so they pass through unchanged:

    ```python
    blocks = [2, 5]  # the request's block IDs from vLLM's block table
    # 20 positions cached, in the cache's one group of layers
    request = engine.decoder.Request([blocks], 20, tokens, engine.decoder.Keep.LAST)
    ```

=== "SGLang"

    SGLang assigns token locations, and its page size equals the compiled block size.
    A page's start location divided by the block size is its block ID:

    ```python
    block = decoder.cache.pools[0].block  # tokens one cache block holds
    pages = [32, 80]  # page-start locations from SGLang's request table
    blocks = [location // block for location in pages]  # [2, 5] for blocks of 16 tokens
    request = engine.decoder.Request([blocks], 20, tokens, engine.decoder.Keep.LAST)
    ```

A scheduler step can hold more rows than one call takes, so the plugin splits it into bounded calls in order.

## Return the rows the framework needs

| Chunk | `keep` |
| --- | --- |
| Part of a prompt that continues in a later step | `Keep.NONE`: the call only writes keys and values |
| The last chunk of a prompt, or a decode step | `Keep.LAST`: the row the framework samples from |
| Prompt logprobs or pooling | `Keep.ALL`: every appended row |

A step whose requests are all greedy, without logprobs, penalties or other sampling modifiers, takes its tokens from `Decoder.forward` and keeps them on the device for the next step.
Every other step needs scores for the framework's sampler, which a decoder's calls do not return yet, so the plugins refuse it.
The complete conditions are in each plugin: [`greedy` in vLLM](https://github.com/furiosa-ai/furiosa-opt-models/blob/{{ git.commit }}/integrations/furiosa-opt-vllm/furiosa_opt_vllm/generation/__init__.py) and [`device_argmax` in SGLang](https://github.com/furiosa-ai/furiosa-opt-models/blob/{{ git.commit }}/integrations/furiosa-opt-sglang/furiosa_opt_sglang/generation/__init__.py).

## Keep the cache allocation alive

The framework owns request lifetimes and block assignments; the engine owns the cache's device storage.
Evicting a request releases its block assignments, not the cache allocation, and SGLang's offload and relocation copy token rows without moving the allocation.

## SGLang specifics

- SGLang rewrites some checkpoint geometry for its own kernels, so the plugin loads the engine from the original checkpoint config with the user's overrides.
- With the overlap schedule, SGLang schedules the next step and processes the last one while the device runs. Recurrent state and embeddings are read back within their step, so the plugin turns overlap off for them.
- Mixed chunks interleave prompt chunks with the running requests' decode rows in one step.

The full step logic is in [`generation/sequence.py` of vLLM](https://github.com/furiosa-ai/furiosa-opt-models/blob/{{ git.commit }}/integrations/furiosa-opt-vllm/furiosa_opt_vllm/generation/sequence.py) and [of SGLang](https://github.com/furiosa-ai/furiosa-opt-models/blob/{{ git.commit }}/integrations/furiosa-opt-sglang/furiosa_opt_sglang/generation/sequence.py).

## Encoder-only media

The [engine encoder contract](https://github.com/furiosa-ai/furiosa-opt-models/blob/{{ git.commit }}/crates/furiosa-opt-engine/src/encoder/mod.rs) returns one BF16 `[rows, output_width]` tensor per input item, in input order, with one output row per input row. A model must compute each row independently: the engine leaves unused compiled launch rows uninitialized and discards their outputs. The plugins rely on that contract for engine item-count, rank, and output-width guarantees.

`Encoder(checkpoint)` selects a stateless media encoder directly without a device, separate from `Decoder(checkpoint, ...)` (see the [Python reference](../reference/python.md)); calling `encoder.load(checkpoint, device)` returns caller-owned `Weights` passed to `vision` and `audio`. See [vLLM's admission checks](https://github.com/furiosa-ai/furiosa-opt-models/blob/{{ git.commit }}/integrations/furiosa-opt-vllm/furiosa_opt_vllm/admission.py) and [SGLang's encoder loader](https://github.com/furiosa-ai/furiosa-opt-models/blob/{{ git.commit }}/integrations/furiosa-opt-sglang/furiosa_opt_sglang/encoder.py).

Both encoder-only loaders use one chip. SGLang rejects `tp_size != 1` during platform config resolution; vLLM now rejects `tensor_parallel_size != 1` before checkpoint verification. Neither silently drops a requested multi-chip layout.

### Framework boundary checks

The frameworks own scheduling, cache lifetime, and EPD token accounting. vLLM's plugin checks output rows against placeholders because it calls the engine outside vLLM's multimodal model callback. SGLang's EPD path owns request cardinality and returned token counts. Adapters validate only processor-specific tensor axes, padding masks, and video grouping needed to build typed engine inputs; nearby comments identify those boundaries. Recheck these hook contracts when updating the pinned [vLLM 0.31.0](https://github.com/vllm-project/vllm/blob/v0.31.0/vllm/v1/worker/utils.py) and [SGLang 0.5.22](https://github.com/sgl-project/sglang/blob/v0.5.22/python/sglang/srt/disaggregation/encoder/server.py) versions.

## Diffusion pipeline ownership

H3 and Wan execute complete model requests in Rust. The framework owns admission, native request formatting, seeded noise and media delivery. The engine owns model-specific sampling and execution through the original device placement.

| Module | Responsibility |
| --- | --- |
| Pipeline registry | Select and validate the checkpoint's model family before loading weights |
| Model pipeline | Retain weights and the original placement; prepare one exclusively admitted request |
| Model request | Encode text, build its schedule, update solver state, run the denoiser and decode |
| `diffusion::execution` | Drive `Request::step` and `Request::decode`, with frontend control checkpoints |
| Native adapter | Translate native options and data, report progress/cancellation, and package outputs |

The lifecycle contains no request scheduler or admission queue. H3 retains the existing state lease through generation; Wan borrows its original device exclusively. Both implement the same Rust request lifecycle with distinct model-specific inputs and outputs.

A Rust frontend can prepare an H3 `GenerationInput` or a Wan request and call `diffusion::execution::run(request, control)` directly. Python generation methods only convert data and invoke this Rust execution. The existing H3 component views remain available for direct callers; vLLM and SGLang use complete generation.

### Model policy

H3 accepts typed text conditioning as formatted token IDs or precomputed BF16 hidden rows with matching 0/1 role tags. Token tags are validated with their rows; the fixed layout reduces them to the canonical text prefix before numerical execution. Encoding runs only for token inputs.

H3 owns sigma grids, positive-context Euler and RES multistep updates, request-local history, TeaCache decisions, same-canvas refinement, latent unpacking and decoder normalization. The checkpoint's checked shifts and latent statistics are the source of those values. Video pixel reversal preserves the checkpoint processor's subtract/divide order, distinct from latent denormalization's multiply/add order.

Wan owns UMT5, both classifier-free-guidance branches, UniPC history, expert switching and causal video decoding. The Python adapters read supported frames, output size, noise shape, step limit and sampling defaults from the engine.

### Native choices and control

vLLM uses complete requests and refuses its native step-execution/streaming modes at startup.

vLLM exposes Euler and RES through its native H3 sampler option. SGLang's native H3 path exposes Euler. Both use the same Rust Euler arithmetic. vLLM's TeaCache options map to the Rust scalar policy and retained rows; SGLang retains its existing refusal of framework caches.

The frontends have different sigma-grid admission rules, implemented once in Rust as `SchedulePolicy`. vLLM selects `Strict`; SGLang selects `UniqueConsecutive`. With the default shifts 12/3 and 50 steps, neither grid collapses. With both shifts set to `1e12`, FP32 arithmetic produces repeated ones followed by zero: vLLM rejects the grid, while SGLang removes repetitions and runs one step. The Rust lifecycle reports the effective step count.

A generation entry point checkpoints before text encoding and again after preparation, then at every completed step and after decoding. Repeated completed counts mark distinct cancellation boundaries. Callback failures retain their Python exception identity. Retiring a generation state lease clears retained cache even if an awaited step fails or is cancelled.

SGLang's existing H3 loop has no between-step cancellation hook; its native progress bar is driven through the Rust control callback. vLLM uses its native cancellation hook. Framework media encoders retain MP4 delivery and codec choices. See [Diffusion serving](../serving/diffusion.md) for supported profiles and native CLI meanings.
