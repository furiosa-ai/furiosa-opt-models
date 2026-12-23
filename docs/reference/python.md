# Python reference

The engine is the `furiosa_opt_engine` package, which both plugins install as a dependency.
This page documents the public Python API and groups its symbols by task.
For a walkthrough, see [Using the engine](../engine/usage.md).

## Load a checkpoint

`Checkpoint` maps a directory's config and tensors without reading weights. `Decoder.open`, `CausalLM.open`, `Classifier.open`, `Diffusion.open`, `Vision.open`, and `Audio.open` validate their choices against a `Checkpoint` in `Storage` without a device, then `to_host()` stages weights in `Host` or `to_hbm(device)` loads weights onto a `Device`.

::: furiosa_opt_engine.Checkpoint

::: furiosa_opt_engine.Storage

::: furiosa_opt_engine.Host

::: furiosa_opt_engine.Hbm

## Device memory

::: furiosa_opt_engine.Placement

::: furiosa_opt_engine.Device

`Device.placement` is the immutable physical placement used to open that device.

::: furiosa_opt_engine.HbmBuffer

::: furiosa_opt_engine.HostBuffer

::: furiosa_opt_engine.Submitted

::: furiosa_opt_engine.Tensor

## Loaded models

`Decoder.open(checkpoint, ...)`, `CausalLM.open(checkpoint, ...)`, and `Classifier.open(checkpoint, ...)` validate text models in `Storage` without opening a device; `to_host()` stages weights in `Host`, `to_hbm(device)` loads weights into `Hbm`, and `replace(delta)` and `overwrite(delta)` apply checkpoint deltas in `Host` or `Hbm`.
Each `Hbm` model's `forward(cache, batch)` (or `__call__`) takes `Tensor[Hbm]` inputs in `Batch` and returns its device outputs directly once the device accepts the call; in-place `out=` transfers and batched `device.to_host(pairs)` / `device.to_hbm(pairs)` return a `Submitted` handle (`.done()`, `.wait()`), while `Submitted.wait`, `to_host()`, `Tensor.wait`, and `Device.synchronize` wait for the device ([asynchronous calls](../engine/usage.md#run-calls-asynchronously)).

::: furiosa_opt_engine.Decoder

::: furiosa_opt_engine.CausalLM

::: furiosa_opt_engine.Classifier

`Vision.open(checkpoint, ...)` and `Audio.open(checkpoint, ...)` validate media encoders in `Storage` without a device. Their `to_host()` stages weights in `Host`, `to_hbm(device)` loads weights into `Hbm`, `replace(delta)` and `overwrite(delta)` apply checkpoint deltas in `Host` or `Hbm`, and `forward` turns media below into rows of the language model's width.

::: furiosa_opt_engine.Vision

::: furiosa_opt_engine.Audio

::: furiosa_opt_engine.encoder.Image

::: furiosa_opt_engine.encoder.Clip

## Diffusion pipelines

`Diffusion.open(checkpoint)` validates a diffusion checkpoint in `Storage` without reading weights or opening a device, `to_host()` stages weights in `Host`, and `to_hbm(device)` loads the pipeline onto `device` where `text()`, `experts()`, `video()`, and `audio()` return component views retaining the same pipeline and device.
A component's `prepare` checks and uploads host operands, and its prepared call's `forward` submits device work and returns an owned result.
`Denoiser.prepare` takes explicit prompt and media tensors, row indices, positions, timesteps and update masks.
Use `wait` to wait without converting, or `to_host` to consume the result into NumPy arrays; the framework adapter converts those arrays into framework tensors.
The video result is an ongoing two-buffer decode: `wait` waits for the current group, while `to_host` advances the remaining groups and performs the original ordered stitching.
On the thread that prepares a call or receives its result, consume or drop the handle before another call on the same pipeline. The pipeline raises `RuntimeError` if a handle still holds admission on that thread. Calling `wait()` leaves the handle active. Calls from other threads wait for admission.

The synchronous callback passed to `PreparedStep.forward_cached` runs while the pipeline holds admission. A call into the same pipeline from the callback thread raises `RuntimeError`. Return from the callback before waiting for a call on another thread, since that call waits for the callback to finish.

See [Diffusion serving](../serving/diffusion.md) for the supported serving profile.

::: furiosa_opt_engine.Diffusion

::: furiosa_opt_engine.diffusion.Component

::: furiosa_opt_engine.diffusion.Denoiser

::: furiosa_opt_engine.diffusion.Text

::: furiosa_opt_engine.diffusion.VideoVae

::: furiosa_opt_engine.diffusion.AudioVae

::: furiosa_opt_engine.diffusion.PreparedStep

::: furiosa_opt_engine.diffusion.StepOutput

::: furiosa_opt_engine.diffusion.PreparedText

::: furiosa_opt_engine.diffusion.Encoded

::: furiosa_opt_engine.diffusion.PreparedVideo

::: furiosa_opt_engine.diffusion.VideoDecoding

::: furiosa_opt_engine.diffusion.PreparedAudio

::: furiosa_opt_engine.diffusion.AudioOutput

::: furiosa_opt_engine.diffusion.normalize_metadata

## Batches and cache

A call takes one flat `Batch` of `Tensor[Hbm]` inputs and the `Cache` its sequences append to; `Cache(spec, device, blocks)` allocates on `device` the `CacheSpec` that a `Decoder` describes.

::: furiosa_opt_engine.decoder.Batch

::: furiosa_opt_engine.decoder.Sequence

::: furiosa_opt_engine.decoder.History

::: furiosa_opt_engine.decoder.Slot

::: furiosa_opt_engine.decoder.Input

::: furiosa_opt_engine.decoder.Override

::: furiosa_opt_engine.decoder.Position

::: furiosa_opt_engine.decoder.Mask

::: furiosa_opt_engine.decoder.Keep

::: furiosa_opt_engine.decoder.Output

::: furiosa_opt_engine.decoder.CacheSpec

::: furiosa_opt_engine.decoder.Cache

::: furiosa_opt_engine.decoder.Pool

::: furiosa_opt_engine.decoder.Group

::: furiosa_opt_engine.decoder.Kind

::: furiosa_opt_engine.decoder.AdapterSpec

::: furiosa_opt_engine.decoder.Adapter

## Batch planning

[Plan framework batches](../engine/usage.md#plan-framework-batches) explains these helpers.

::: furiosa_opt_engine.batch.Batch

::: furiosa_opt_engine.batch.Framing

::: furiosa_opt_engine.batch.Call

::: furiosa_opt_engine.batch.Row

::: furiosa_opt_engine.batch.Request

::: furiosa_opt_engine.batch.admit

::: furiosa_opt_engine.batch.operand

## Speculative drafting

[Draft with another decoder](../engine/usage.md#draft-with-another-decoder) explains the session.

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
