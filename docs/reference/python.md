# Python reference

furiosa-opt-models is the `furiosa_opt_models` package, which both plugins install as a dependency.
This page documents the public Python API and groups its symbols by task.
For a walkthrough, see [Using furiosa-opt-models from Python](../serving/python.md).

## Load a checkpoint

`Checkpoint` maps a directory's config and tensors without reading weights. `Decoder.open`, `CausalLM.open`, `Classifier.open`, `Diffusion.open`, `Vision.open`, and `Audio.open` validate their choices against a `Checkpoint` in `Storage` without a device, then `to_host()` stages weights in `Host` or `to_hbm(device)` loads weights onto a `Device`.

::: furiosa_opt_models.Checkpoint

::: furiosa_opt_models.Storage

::: furiosa_opt_models.Host

::: furiosa_opt_models.Hbm

## Device memory

::: furiosa_opt_models.Placement

::: furiosa_opt_models.Device

`Device.placement` is the immutable physical placement used to open that device.

::: furiosa_opt_models.HbmBuffer

::: furiosa_opt_models.HostBuffer

::: furiosa_opt_models.Submitted

::: furiosa_opt_models.Tensor

## Loaded models

`Decoder.open(checkpoint, ...)`, `CausalLM.open(checkpoint, ...)`, and `Classifier.open(checkpoint, ...)` validate text models in `Storage` without opening a device; `to_host()` stages weights in `Host`, `to_hbm(device)` loads weights into `Hbm`, and `replace(delta)` and `overwrite(delta)` apply checkpoint deltas in `Host` or `Hbm`.
Each `Hbm` model's `forward(cache, batch)` (or `__call__`) takes `Tensor[Hbm]` inputs in `Batch` and returns its device outputs directly once the device accepts the call; in-place `out=` transfers and batched `device.to_host(pairs)` / `device.to_hbm(pairs)` return a `Submitted` handle (`.done()`, `.wait()`), while `Submitted.wait`, `to_host()`, `Tensor.wait`, and `Device.synchronize` wait for the device ([asynchronous calls](../serving/python.md#run-calls-asynchronously)).

::: furiosa_opt_models.Decoder

::: furiosa_opt_models.CausalLM

::: furiosa_opt_models.Classifier

`Vision.open(checkpoint, ...)` and `Audio.open(checkpoint, ...)` validate media encoders in `Storage` without a device. Their `to_host()` stages weights in `Host`, `to_hbm(device)` loads weights into `Hbm`, `replace(delta)` and `overwrite(delta)` apply checkpoint deltas in `Host` or `Hbm`, and `forward` turns media below into rows of the language model's width.

::: furiosa_opt_models.Vision

::: furiosa_opt_models.Audio

::: furiosa_opt_models.encoder.Image

::: furiosa_opt_models.encoder.Clip

## Diffusion pipelines

`Diffusion.open(checkpoint)` validates a diffusion checkpoint in `Storage` without reading weights or opening a device, `to_host()` stages weights in `Host`, and `to_hbm(device)` loads the pipeline onto `device` where `text()`, `experts()`, `video()`, and `audio()` return component views retaining the same pipeline and device.
A component's `prepare` takes host operands and touches no device. Its prepared call's `forward` checks those operands against the pipeline, runs them on the device, and returns the finished result in host memory.
`Denoiser.prepare` takes explicit prompt and media tensors, row indices, positions, timesteps and update masks.
Use `to_host` to consume the result into NumPy arrays; the framework adapter converts those arrays into framework tensors. A result is complete once `forward` returns, so `wait` only checks that it is still unconsumed.
On the thread that prepares a call or receives its result, consume or drop the handle before another call on the same pipeline. The pipeline raises `RuntimeError` if a handle still holds admission on that thread. Calling `wait()` leaves the handle active. A running `forward` holds the device, so calls on that device from other threads wait until it returns.

The synchronous callback passed to `PreparedStep.forward_cached` runs while the pipeline holds admission. A call into the same pipeline from the callback thread raises `RuntimeError`. Return from the callback before waiting for a call on another thread, since that call waits for the callback to finish. The running call holds the device, so using that device, or any tensor, buffer, cache or model on it, inside the callback blocks forever.

See [Diffusion serving](../serving/diffusion.md) for the supported serving profile.

::: furiosa_opt_models.Diffusion

::: furiosa_opt_models.diffusion.Component

::: furiosa_opt_models.diffusion.Denoiser

::: furiosa_opt_models.diffusion.Text

::: furiosa_opt_models.diffusion.VideoVae

::: furiosa_opt_models.diffusion.AudioVae

::: furiosa_opt_models.diffusion.PreparedStep

::: furiosa_opt_models.diffusion.StepOutput

::: furiosa_opt_models.diffusion.PreparedText

::: furiosa_opt_models.diffusion.Encoded

::: furiosa_opt_models.diffusion.PreparedVideo

::: furiosa_opt_models.diffusion.VideoDecoding

::: furiosa_opt_models.diffusion.PreparedAudio

::: furiosa_opt_models.diffusion.AudioOutput

::: furiosa_opt_models.diffusion.normalize_metadata

## Batches and cache

A call takes one flat `Batch` of `Tensor[Hbm]` inputs and the `Cache` its sequences append to; `Cache(spec, device, blocks)` allocates on `device` the `CacheSpec` that a `Decoder` describes.

::: furiosa_opt_models.decoder.Batch

::: furiosa_opt_models.decoder.Sequence

::: furiosa_opt_models.decoder.History

::: furiosa_opt_models.decoder.Slot

::: furiosa_opt_models.decoder.Input

::: furiosa_opt_models.decoder.Override

::: furiosa_opt_models.decoder.Position

::: furiosa_opt_models.decoder.Mask

::: furiosa_opt_models.decoder.Keep

::: furiosa_opt_models.decoder.Output

::: furiosa_opt_models.decoder.CacheSpec

::: furiosa_opt_models.decoder.Cache

::: furiosa_opt_models.decoder.Pool

::: furiosa_opt_models.decoder.Group

::: furiosa_opt_models.decoder.Kind

::: furiosa_opt_models.decoder.AdapterSpec

::: furiosa_opt_models.decoder.Adapter

## Batch planning

[Plan framework batches](../serving/python.md#plan-framework-batches) explains these helpers.

::: furiosa_opt_models.batch.Batch

::: furiosa_opt_models.batch.Framing

::: furiosa_opt_models.batch.Call

::: furiosa_opt_models.batch.Row

::: furiosa_opt_models.batch.Request

::: furiosa_opt_models.batch.admit

::: furiosa_opt_models.batch.operand

## Speculative drafting

[Draft with another decoder](../serving/python.md#draft-with-another-decoder) explains the session.

::: furiosa_opt_models.speculative.TokenSource

::: furiosa_opt_models.placement.draft_device

::: furiosa_opt_models.speculative.resolve_mask_token

::: furiosa_opt_models.speculative.validate_draft_vocabulary

::: furiosa_opt_models.speculative.validate_draft_decoder

::: furiosa_opt_models.speculative.validate_mask_token

::: furiosa_opt_models.speculative.cache_memory_budget

::: furiosa_opt_models.speculative.cache_blocks_for_memory

::: furiosa_opt_models.speculative.draft_blocks_for_shared_budget

::: furiosa_opt_models.speculative.DraftRequest

::: furiosa_opt_models.speculative.DraftSession
