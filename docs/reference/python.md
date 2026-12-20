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

All diffusion models use one checkpoint-dispatched Pipeline and the same pipeline lifecycle: `Pipeline.check(checkpoint)`, `Pipeline.load(checkpoint, device)`, and `Pipeline.generate(...)`. Request variants keep model-specific inputs typed, while output layout is shared.

::: furiosa_opt_engine.diffusion.GenerationOutput

`GenerationOutput.video` is the generated NumPy array. `audio` and trajectory fields are optional: H3 returns audio, while Wan returns video only.

`diffusion.Pipeline.check(checkpoint)` validates the selected diffusion model without opening a device or reading weights. `inspect(checkpoint)` returns its typed H3 or Wan profile; `load(checkpoint, device)` constructs the same public Pipeline for either family. The checkpoint is the selector, and a mismatched request tag is refused before device work.

::: furiosa_opt_engine.diffusion.Pipeline

::: furiosa_opt_engine.diffusion.GenerationRequest

::: furiosa_opt_engine.diffusion.Model

::: furiosa_opt_engine.diffusion.H3Profile

::: furiosa_opt_engine.diffusion.WanProfile

Construct `GenerationRequest.h3(video_noise, audio_noise, tokens=..., ...)` or `GenerationRequest.wan(prompt_ids, negative_ids, noise, num_frames=..., ...)`, then call `pipeline.generate(request, checkpoint=callback)`. Generation consumes its request payload once; construct a fresh request for a subsequent call. A wrong model tag is refused without consuming the payload. The request constructors have model-specific signatures; no field bag accepts unused options for another model. H3 precomputed conditioning pairs `encoded_prompt` with text-role `token_tags`; supply exactly one text input. Unsupported tag 0 is refused before device execution.

All models return `GenerationOutput.video` as BCTHW RGB in [0,1]. Audio, model-fixed FPS and trajectory fields are optional. The checkpoint callback receives `(completed, total)` before preparation, between completed steps and after decoding; an exception cancels the request and preserves its Python identity.

`Model.H3.profile`, `Model.WAN21.profile` and `Model.WAN22.profile` provide compiled metadata before a serving adapter opens a device. Wan profile data includes its steps, flow shift, guidance, expert boundary and supported noise shapes; no separate sampling wrapper is needed.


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
