# Python reference

The engine is the `furiosa_opt_engine` package, which both plugins install as a dependency.
This page documents the public Python API and groups its symbols by task.
For a walkthrough, see [Using the engine](../engine/python.md).

## Load a checkpoint

`Checkpoint` maps a directory's config and tensors without reading weights. `Decoder` and `Encoder` check their keyword choices against a `Checkpoint` without a device, then load caller-owned `Weights` onto a `Device`.

::: furiosa_opt_engine.Checkpoint

::: furiosa_opt_engine.Weights

## Device memory

::: furiosa_opt_engine.Placement

::: furiosa_opt_engine.Device

`Device.placement` is the immutable physical placement used to open that device.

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

`Pipeline.check(checkpoint)` validates a MiniMax H3 checkpoint without reading weights or opening a device, and `Pipeline.load(checkpoint, device)` returns one four-chip `Pipeline` whose component views retain the same pipeline and device.
A component's `prepare` checks and uploads host operands, and its prepared call's `forward` submits device work and returns an owned result.
`Transformer.prepare` takes explicit prompt and media tensors, row indices, positions, timesteps and update masks.
Use `wait` to wait without converting, or `to_host` to consume the result into NumPy arrays; the framework adapter converts those arrays into framework tensors.
The video result is an ongoing two-buffer decode: `wait` waits for the current group, while `to_host` advances the remaining groups and performs the original ordered stitching.
On the thread that prepares a call or receives its result, consume or drop the handle before another call on the same pipeline. The pipeline raises `RuntimeError` if a handle still holds admission on that thread. Calling `wait()` leaves the handle active. Calls from other threads wait for admission.

The synchronous callback passed to `PreparedStep.forward_cached` runs while the pipeline holds admission. A call into the same pipeline from the callback thread raises `RuntimeError`. Return from the callback before waiting for a call on another thread, since that call waits for the callback to finish.

See [Diffusion serving](../serving/diffusion.md) for the supported serving profile.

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

### Qwen-Image

`qwen_image` computes the transformer and the image decoder of `Qwen/Qwen-Image` on the same two chips.
The caller runs the text encoder, the scheduler and guidance, for example with Diffusers.

```python
import furiosa_opt_engine as engine
from furiosa_opt_engine import qwen_image

device = engine.Device(engine.Placement([0, 1], range(8)))
transformer = qwen_image.Transformer.load(engine.Checkpoint(folder / "transformer"), device)
decoder = qwen_image.Decoder.load(engine.Checkpoint(folder / "vae"), device)

prompt = transformer.prompt(64, 64, text_features)  # float32 [tokens, 3584]
schedule = transformer.schedule(sigmas[:-1])
for at in range(len(sigmas) - 1):
    step = transformer.modulate(schedule, at)
    velocity = transformer.velocity(prompt, step, latents)  # float32 [4096, 64]
    latents = latents + (sigmas[at + 1] - sigmas[at]) * velocity
```

`Decoder.decode` takes the latents unpacked and denormalized as the autoencoder's config says.

::: furiosa_opt_engine.qwen_image.Transformer

::: furiosa_opt_engine.qwen_image.Prompt

::: furiosa_opt_engine.qwen_image.Schedule

::: furiosa_opt_engine.qwen_image.Step

::: furiosa_opt_engine.qwen_image.Decoder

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

## Batch planning

[Plan framework batches](../engine/python.md#plan-framework-batches) explains these helpers.

::: furiosa_opt_engine.batch.Batch

::: furiosa_opt_engine.batch.Framing

::: furiosa_opt_engine.batch.Call

::: furiosa_opt_engine.batch.Row

::: furiosa_opt_engine.batch.Request

::: furiosa_opt_engine.batch.admit

::: furiosa_opt_engine.batch.operand

## Speculative drafting

[Draft with another decoder](../engine/python.md#draft-with-another-decoder) explains the session.

::: furiosa_opt_engine.speculative.TokenSource

::: furiosa_opt_engine.placement.draft_device

::: furiosa_opt_engine.speculative.resolve_mask_token

::: furiosa_opt_engine.speculative.validate_draft_vocabulary

::: furiosa_opt_engine.speculative.validate_draft_decoder

::: furiosa_opt_engine.speculative.validate_mask_token

::: furiosa_opt_engine.speculative.cache_memory_budget

::: furiosa_opt_engine.speculative.cache_blocks_for_memory

::: furiosa_opt_engine.speculative.draft_blocks_for_shared_budget

::: furiosa_opt_engine.speculative.DraftRequest

::: furiosa_opt_engine.speculative.DraftSession
