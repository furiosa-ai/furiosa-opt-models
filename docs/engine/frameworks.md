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

- SGLang rewrites some checkpoint geometry for its own kernels, so the plugin loads the engine from the pinned checkpoint config with the user's overrides.
- With the overlap schedule, SGLang schedules the next step and processes the last one while the device runs. Recurrent state and embeddings are read back within their step, so the plugin turns overlap off for them.
- Mixed chunks interleave prompt chunks with the running requests' decode rows in one step.

The full step logic is in [`generation/sequence.py` of vLLM](https://github.com/furiosa-ai/furiosa-opt-models/blob/{{ git.commit }}/integrations/furiosa-opt-vllm/furiosa_opt_vllm/generation/sequence.py) and [of SGLang](https://github.com/furiosa-ai/furiosa-opt-models/blob/{{ git.commit }}/integrations/furiosa-opt-sglang/furiosa_opt_sglang/generation/sequence.py).

## Encoder-only media

The [engine encoder contract](https://github.com/furiosa-ai/furiosa-opt-models/blob/{{ git.commit }}/crates/furiosa-opt-engine/src/encoder/mod.rs) returns one BF16 `[rows, output_width]` tensor per input item, in input order, with one output row per input row. A model must compute each row independently: the engine leaves unused compiled launch rows uninitialized and discards their outputs. The plugins rely on that contract for engine item-count, rank, and output-width guarantees.

`Encoder(checkpoint)` selects a stateless media encoder directly without a device, separate from `Decoder(checkpoint, ...)` (see the [Python reference](../reference/python.md)); calling `encoder.load(checkpoint, device)` returns caller-owned `Weights` passed to `vision` and `audio`. See [vLLM's admission checks](https://github.com/furiosa-ai/furiosa-opt-models/blob/{{ git.commit }}/integrations/furiosa-opt-vllm/furiosa_opt_vllm/admission.py) and [SGLang's encoder loader](https://github.com/furiosa-ai/furiosa-opt-models/blob/{{ git.commit }}/integrations/furiosa-opt-sglang/furiosa_opt_sglang/encoder.py).

Both encoder-only loaders use one chip. SGLang rejects `tp_size != 1` during platform config resolution; vLLM now rejects `tensor_parallel_size != 1` before checkpoint verification. Neither silently drops a requested multi-chip layout.

### Framework boundary checks

For decoder and encoder/EPD requests, the frameworks own request scheduling, cache block lifetime, and EPD token accounting. vLLM's plugin checks output rows against placeholders because it calls the engine outside vLLM's multimodal model callback. SGLang's EPD path owns request cardinality and returned token counts. Adapters validate only processor-specific tensor axes, padding masks, and video grouping needed to build typed engine inputs; nearby comments identify those boundaries. Recheck these hook contracts when updating the pinned [vLLM 0.31.0](https://github.com/vllm-project/vllm/blob/v0.31.0/vllm/v1/worker/utils.py) and [SGLang 0.5.22](https://github.com/sgl-project/sglang/blob/v0.5.22/python/sglang/srt/disaggregation/encoder/server.py) versions.

## Diffusion pipeline ownership

For a complete diffusion request, the serving framework owns admission, native request formatting, initial seeded noise, media delivery, and any progress or cancellation hook it exposes. The engine validates the checkpoint and runs the model's text encoding, sampling, denoising, and decoding on the shared device placement.

The public Rust `diffusion::Pipeline` owns the shared lifecycle: the shared `SharedDevice`, request admission, loaded model state and execution control. `diffusion/model.rs` selects the implementation from a checked checkpoint; the shared `pipeline.rs` handles ownership and control without concrete model types. `GenerationRequest` is an explicit H3/Wan input union; the runtime checks the tag before device work, then the model prepares its typed numerical state in a common `Session`, and `execution::run` drives that Session through `step` and `decode`. `Pipeline.generate` uses precisely this drain; it has no separate numerical algorithm. There is no global Engine request scheduler or queue; each accepted session owns its model sampling schedule.

`SharedDevice` serializes mutable device access and its request lease rejects synchronous callback re-entry on the same thread, including another model sharing that context. Other threads wait on the shared request lease, which remains owned during idle between-step periods. Session operations transfer callback admission when the calling thread changes. Each model co-locates resident State, registration, profile and loading in `state.rs`; its generation types own preparation, solver state and compute operations. There are no separate frontend runtimes.

Python centrally registers one Pipeline, tagged GenerationRequest, GenerationOutput and typed profile records. The bindings convert inputs and completed arrays and forward the callback. Native vLLM/SGLang adapters preserve their own request, lifecycle, CLI and media contracts while consuming this common API. The model modules contain only distinct input conversion and computation. Both integrations use the same whole-request facade, with shared worker cancellation or stage progress/output handling; H3 native tokenizer/processor construction stays in the vLLM adapter.

See [Diffusion serving](../serving/diffusion.md) for supported profiles and native framework commands.

H3 supports a typed external scheduler mode under the same Pipeline/Session boundary. The [request-mode table](../reference/python.md#diffusion-sessions) lists the valid managed and external operations. H3 step inputs carry modality rows/times, predictions carry velocities, and final latents are a separate decode input. Managed H3 predict/advance retains audio prediction and solver history in Rust; external H3 leaves the solver between predictions to its caller. Wan uses the common managed step/decode lifecycle with owned expert and device handles. Its UniPC device history is model-specific; no empty external Wan component interface is added.

Wan's private `generation::Execution` selects the default schedule and compiled 9/81-frame request, then exposes one progress/step/decode lifecycle. The common runtime and Session have one Wan branch; they do not select frame-specialized kernels. Wan preparation and decoding remain beside that execution state in `generation/mod.rs`.

### Diffusion responsibility paths

Equivalent concerns use matching paths; module size reflects each model's actual computation.

| Layer | H3 | Wan | Ownership |
| --- | --- | --- | --- |
| Model weights/math | `models/diffusion/minimax_h3/denoiser/` | `models/diffusion/wan/denoiser/` | Transformer weight trees, blocks and numerical leaves |
| Component weights/math | `minimax_h3/text/`, `video/`, `audio/` | `wan/text/`, `video/` | Actual encoder and decoder architectures |
| Engine resident state | `diffusion/minimax_h3/state.rs` | `diffusion/wan/state.rs` | Resident weights, profile, checkpoint registration and loading |
| Engine request execution | `minimax_h3/generation/{mod.rs,types.rs,sampling.rs}` | `wan/generation/{mod.rs,types.rs,sampling.rs}` | Typed inputs/results and per-request numerical state |
| Python conversion | `model/diffusion/minimax_h3.rs` | `model/diffusion/wan.rs` | Thin conversion into typed Rust inputs |
| vLLM adapter | `omni/minimax_h3/{pipeline.py,config.py}` | `omni/wan/{pipeline.py,config.py}` | Native request/output and option contracts |
| SGLang adapter | `minimax_h3/{pipeline.py,config.py}` | `wan/{pipeline.py,config.py}` | Native stages and option contracts |
| CPU model contracts | `test_minimax_h3_execution.py` | `test_wan_execution.py` | Native input/noise/output and shared callback contracts |

Pipeline selection, device/session admission, execution control and the shared output contract remain diffusion-wide. Each model's generation module converts its decoded values into that output contract; Wan's BF16/layout conversion stays with its model. vLLM's shared adapter and SGLang's shared generation stage own their identical lifecycle behavior; model packages own distinct native protocols. vLLM's Hub/registry checks remain in `test_omni.py`, while model execution cases live together in the paired files.

H3's prepared denoiser handles retain weights and numerical transports through every accepted launch. They share the Session request lease, with no separate component admission mutex. The H3 workspace lease retains reusable staging and clears request cache when retired; pending device work finishes before that workspace or the outer request lease is released. H3-only Python value classes and row conversion live with its input conversion, while Python Session owns the common handle and callbacks.

Engine tests own the shared lease, cancellation and one-shot/stepped execution contracts. The paired frontend test files cover native request/noise/profile/output mappings and framework callbacks. H3's vLLM step test covers the runner's request-state protocol, which Wan does not expose; no empty Wan step counterpart is added.

H3 additionally needs joint text/audio/video packing, streamed text budgeting, TeaCache and audio decoding. Its `generation/computation.rs` owns that joint preparation and media policy, and its denoiser owns a separate refiner/transformer subtree. Wan needs resident UMT5, CFG/UniPC, causal video history and optional high/low experts. Those are model-specific state/math, not a common parameter bag. H3's checkpoint tokenizer/processor skeleton stays in `omni/minimax_h3/construction.py`; SGLang's native release and VAE metadata stay in its H3 config. No empty counterpart modules are added.

Public frame/input mismatches return errors. Retained panic sites enforce private checked packing/materialized tensor or compile-time kernel geometry invariants; the generic request driver is internal and validates Session ownership before observing its infallible model progress. Public `Session.progress` remains fallible.

Wan co-locates its feed-forward sublayer with the block, normalization/modulation with the residual implementation, and timetable projection with the stage weights. UMT5 projection, activation and post-RMS gain kernels share `text/layers.rs`. Their private scopes preserve numerical layouts while avoiding separate files for closely coupled operations. Video attention, convolution, geometry and causal history remain distinct modules with substantive interfaces.
