# Python reference

The engine is the `furiosa_opt_engine` package, which both plugins install as a dependency.
This page is generated from its type stubs and grouped by task.
For a walkthrough, see [Using the engine](../engine/python.md).

## Load a checkpoint

`Checkpoint` maps a directory's config and tensors without reading weights. `Decoder` and `Encoder` check their keyword choices against a `Checkpoint` without a device, then load caller-owned `Weights` onto a `Device`.

::: furiosa_opt_engine.Checkpoint

::: furiosa_opt_engine.Weights

## Device memory

::: furiosa_opt_engine.Placement

::: furiosa_opt_engine.Device

::: furiosa_opt_engine.HbmBuffer

::: furiosa_opt_engine.HostBuffer

::: furiosa_opt_engine.Transfer

::: furiosa_opt_engine.HostTensor

::: furiosa_opt_engine.HbmTensor

## Loaded models

Constructing `Decoder(checkpoint, ...)` selects a stateless text model executable without opening a device, and `load(checkpoint, device)` returns caller-owned `Weights`.
Each decoder's `forward(weights, cache, requests, adapters=None)` returns its device outputs once the device accepted the call; a copy of pinned `HostBuffer` memory may return before it ends, and only `Transfer.wait`, every other copy, `HbmTensor.wait` and `Device.synchronize` wait for the device ([asynchronous calls](../engine/python.md#run-calls-asynchronously)).

::: furiosa_opt_engine.Decoder

`Encoder(checkpoint, ...)` selects a stateless media encoder directly without a device. Its `load(checkpoint, device)` returns caller-owned `Weights`, and `vision` and `audio` turn media below into rows of the language model's width.

::: furiosa_opt_engine.Encoder

::: furiosa_opt_engine.encoder.Image

::: furiosa_opt_engine.encoder.Audio

## Diffusion pipelines

Each diffusion model has its own namespace and the same pipeline lifecycle: `Pipeline.check(checkpoint)`, `Pipeline.load(checkpoint, device)`, and `Pipeline.generate(...)`. Model-specific inputs and outputs stay inside that namespace.

::: furiosa_opt_engine.diffusion.GenerationOutput

`GenerationOutput.video` is the generated NumPy array. `audio` and trajectory fields are optional: H3 returns audio, while Wan returns video only.

For MiniMax H3, `diffusion.minimax_h3.Pipeline.check(checkpoint)` validates a checkpoint without reading weights or opening a device. `Pipeline.load(checkpoint, device)` returns one four-chip pipeline. H3 also exposes component calls for framework adapters that need direct access to them.

::: furiosa_opt_engine.diffusion.minimax_h3.Pipeline

::: furiosa_opt_engine.diffusion.minimax_h3.Component

::: furiosa_opt_engine.diffusion.minimax_h3.Transformer

::: furiosa_opt_engine.diffusion.minimax_h3.TextEncoder

::: furiosa_opt_engine.diffusion.minimax_h3.VideoDecoder

::: furiosa_opt_engine.diffusion.minimax_h3.AudioDecoder

::: furiosa_opt_engine.diffusion.minimax_h3.PreparedStep

::: furiosa_opt_engine.diffusion.minimax_h3.Output

::: furiosa_opt_engine.diffusion.minimax_h3.PreparedText

::: furiosa_opt_engine.diffusion.minimax_h3.Encoded

::: furiosa_opt_engine.diffusion.minimax_h3.PreparedVideo

::: furiosa_opt_engine.diffusion.minimax_h3.VideoDecoding

::: furiosa_opt_engine.diffusion.minimax_h3.PreparedAudio

::: furiosa_opt_engine.diffusion.minimax_h3.AudioOutput

A component's `prepare` checks and uploads host operands, and its prepared call's `forward` submits device work and returns an owned result. `Transformer.prepare` takes explicit prompt and media tensors, row indices, positions, timesteps and update masks. Use `wait` to wait without converting, or `to_host` to consume the result into NumPy arrays; the framework adapter converts those arrays into framework tensors.
The video result is an ongoing two-buffer decode: `wait` waits for the current group, while `to_host` advances the remaining groups and performs the original ordered stitching. On the thread that prepares a call or receives its result, consume or drop the handle before another call on the same device context. The pipeline raises `RuntimeError` if a handle still holds admission on that thread. Calling `wait()` leaves the handle active. Calls from other threads wait for admission.

The synchronous callback passed to `PreparedStep.forward_cached` runs while the pipeline holds admission. A call into either diffusion model on the same device context from the callback thread raises `RuntimeError`. Return from the callback before waiting for a call on another thread, since that call waits for the callback to finish.

`diffusion.minimax_h3.Pipeline.generate(video_noise, audio_noise, tokens=..., ...)` runs the complete Rust request and returns `GenerationOutput` with channel-first RGB and stereo audio arrays. Its optional trajectory data belongs to that request. `noise_shapes`, `output_shape`, `rates` and `default_steps` describe the supported profile. The `checkpoint(completed, total)` callback is a frontend progress/cancellation seam; solver, schedule, cache and decoder work remain in Rust.
Native precomputed text maps to `encoded_prompt` and `token_tags`; both fields are required together. Exactly one of `tokens` or `encoded_prompt` is required; passing both or neither is refused. This compiled text stream accepts role tag 1; tag 0 selects a different upstream modulation stream and is refused before device work.

For [Wan 2.1 and 2.2](../serving/diffusion.md#wan-21-and-22), `diffusion.wan.Pipeline.check(checkpoint)` validates component configurations before reading weights or opening a device. `Pipeline.load(checkpoint, device)` returns a four-chip pipeline.

::: furiosa_opt_engine.diffusion.wan.Pipeline

`diffusion.wan.Pipeline.sampling(boundary_ratio)` returns the engine's compiled steps, flow shift and high/low guidance without opening a device. Both framework adapters need these fixed Wan profile defaults before loading a device. H3 reads its shifts from the checked checkpoint and selects its solver per request, so it has no equivalent static sampling value.
Wan `generate` takes two sequences of UMT5 token IDs and initial noise and returns the shared `GenerationOutput` with the complete RGB video in `video` and no `audio`. Its optional `checkpoint(completed, total)` callback runs before preparation, between denoising steps, and after decoding. A callback failure preserves its Python exception and releases the engine request.

## Requests and cache

A call takes one `Request` per sequence and the `Cache` they append to; `Cache(spec, device, blocks)` allocates on `device` the `CacheSpec` that a `Decoder` describes.

::: furiosa_opt_engine.decoder.Request

::: furiosa_opt_engine.decoder.Keep

::: furiosa_opt_engine.decoder.Output

::: furiosa_opt_engine.decoder.CacheSpec

::: furiosa_opt_engine.decoder.Cache

::: furiosa_opt_engine.decoder.Pool

::: furiosa_opt_engine.decoder.Group

::: furiosa_opt_engine.decoder.Kind


The shared `diffusion.Pipeline` protocol describes `check`, `load`, and a model-typed `generate` call. Each concrete model keeps its own input signature and output layout; callers do not pass a bag containing unused fields for other models. Rust uses the equivalent `diffusion::execution::Pipeline` trait with associated input and output types, and a common `SharedDevice` owner. Loading can prepare streamed host weights or place resident weights, so its concrete prepared type remains in the model registry rather than becoming an untyped common constructor.
