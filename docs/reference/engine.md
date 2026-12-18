# Engine API

furiosa-opt-engine exposes Rust APIs for direct frontend composition and Python bindings for frontend adapters. This page collects both references; [Using the engine](../engine/python.md) provides a walkthrough.

## Rust API

furiosa-opt-engine's Rust API documentation is built from `main`, together with the numerical operations and model definitions in furiosa-opt-models.

- [`furiosa_opt_models`]({{ config.site_url }}api/rust/furiosa_opt_models/index.html): numerical operations, modules, model definitions and how weights load.
- [`furiosa_opt_engine`]({{ config.site_url }}api/rust/furiosa_opt_engine/index.html): the model registry, load options, launches and decoder calls.

`furiosa-opt-serve` calls furiosa-opt-engine's Rust API directly; vLLM and SGLang use [furiosa-opt-engine's Python API](#python-api). The generated Rust API documentation includes internal items for developers adding a model.

## Python API

The `furiosa_opt_engine` package exposes this API, and both frontend plugins install it as a dependency.
This page is generated from its type stubs and grouped by task.
For a walkthrough, see [Using the engine](../engine/python.md).

### Load a checkpoint

`Checkpoint` maps a directory's config and tensors without reading weights. `Decoder` and `Encoder` check their keyword choices against a `Checkpoint` without a device, then load caller-owned `Weights` onto a `Device`.

::: furiosa_opt_engine.Checkpoint

::: furiosa_opt_engine.Weights

### Device memory

A `Device` owns chip access; buffers and tensors retain their allocations and expose host/device transfers.

::: furiosa_opt_engine.Placement

::: furiosa_opt_engine.Device

::: furiosa_opt_engine.HbmBuffer

::: furiosa_opt_engine.HostBuffer

::: furiosa_opt_engine.Transfer

::: furiosa_opt_engine.HostTensor

::: furiosa_opt_engine.HbmTensor

### Loaded models

Constructing `Decoder(checkpoint, ...)` selects a stateless text model executable without opening a device, and `load(checkpoint, device)` returns caller-owned `Weights`.
Each decoder's `forward(weights, cache, requests, adapters=None)` returns its device outputs once the device accepted the call; a copy of pinned `HostBuffer` memory may return before it ends, and only `Transfer.wait`, every other copy, `HbmTensor.wait` and `Device.synchronize` wait for the device ([asynchronous calls](../engine/python.md#run-calls-asynchronously)).

::: furiosa_opt_engine.Decoder

`Encoder(checkpoint, ...)` selects a stateless media encoder directly without a device. Its `load(checkpoint, device)` returns caller-owned `Weights`, and `vision` and `audio` turn media below into rows of the language model's width.

::: furiosa_opt_engine.Encoder

::: furiosa_opt_engine.encoder.Image

::: furiosa_opt_engine.encoder.Audio

### Sample logits

The `sampling` module keeps token-selection state in Rust for registered logits-output decoders. Frontends choose which requests use the shared sampler; [Sampling](../serving/index.md#sampling) lists their policy and request limits.

::: furiosa_opt_engine.sampling.LogitsSampler

::: furiosa_opt_engine.sampling.LogitsSamplerSnapshot

::: furiosa_opt_engine.sampling.sample_hbm_batch

::: furiosa_opt_engine.sampling.sample_batch

::: furiosa_opt_engine.sampling.observe_batch

### Finalize embeddings

The `embedding` module validates, truncates, and normalizes decoder hidden rows for frontend pooling adapters.

::: furiosa_opt_engine.embedding.finalize_embedding_rows

### Diffusion pipelines

`Pipeline.check(checkpoint)` validates a MiniMax H3 checkpoint without reading weights or opening a device, and `Pipeline.load(checkpoint, device)` returns one four-chip `Pipeline` whose component views retain the same pipeline and device.
A component's `prepare` checks and uploads host operands, and its prepared call's `forward` submits device work and returns an owned result.
`Transformer.prepare` takes explicit prompt and media tensors, row indices, positions, timesteps and update masks.
Use `wait` to wait without converting, or `to_host` to consume the result into NumPy arrays; the framework adapter converts those arrays into framework tensors.
The video result is an ongoing two-buffer decode: `wait` waits for the current group, while `to_host` advances the remaining groups and performs the original ordered stitching.
On the thread that prepares a call or receives its result, consume or drop the handle before another call on the same pipeline. The pipeline raises `RuntimeError` if a handle still holds admission on that thread. Calling `wait()` leaves the handle active. Calls from other threads wait for admission.

The synchronous callback passed to `PreparedStep.forward_cached` runs while the pipeline holds admission. A call into the same pipeline from the callback thread raises `RuntimeError`. Return from the callback before waiting for a call on another thread, since that call waits for the callback to finish.

See the [H3 profile](../serving/minimax-h3.md) for supported inputs and serving.

::: furiosa_opt_engine.minimax_h3.Component

::: furiosa_opt_engine.minimax_h3.Pipeline

::: furiosa_opt_engine.minimax_h3.Transformer

::: furiosa_opt_engine.minimax_h3.TextEncoder

::: furiosa_opt_engine.minimax_h3.VideoDecoder

::: furiosa_opt_engine.minimax_h3.AudioDecoder

::: furiosa_opt_engine.minimax_h3.PreparedStep

::: furiosa_opt_engine.minimax_h3.Output

::: furiosa_opt_engine.minimax_h3.PreparedText

::: furiosa_opt_engine.minimax_h3.Encoded

::: furiosa_opt_engine.minimax_h3.PreparedVideo

::: furiosa_opt_engine.minimax_h3.VideoDecoding

::: furiosa_opt_engine.minimax_h3.PreparedAudio

::: furiosa_opt_engine.minimax_h3.AudioOutput

### Requests and cache

A call takes one `Request` per sequence and the `Cache` they append to; `Cache(spec, device, blocks)` allocates on `device` the `CacheSpec` that a `Decoder` describes.

::: furiosa_opt_engine.decoder.Request

::: furiosa_opt_engine.decoder.Keep

::: furiosa_opt_engine.decoder.Output

::: furiosa_opt_engine.decoder.CacheSpec

::: furiosa_opt_engine.decoder.Cache

::: furiosa_opt_engine.decoder.Pool

::: furiosa_opt_engine.decoder.Group

::: furiosa_opt_engine.decoder.Kind
