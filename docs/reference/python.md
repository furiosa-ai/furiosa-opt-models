# Python reference

The engine is the `furiosa_opt_engine` package, which both plugins install as a dependency.
This page is generated from its type stubs and grouped by task.
For a walkthrough, see [Using the engine](../engine/python.md).

## Load a checkpoint

`LoadOptions` checks its choices against a `Checkpoint` before any weight is read, then loads the model the registry selects onto a `Device`.

::: furiosa_opt_engine.Checkpoint

::: furiosa_opt_engine.LoadOptions

## Device memory

::: furiosa_opt_engine.Placement

::: furiosa_opt_engine.Device

::: furiosa_opt_engine.HbmBuffer

::: furiosa_opt_engine.HostBuffer

::: furiosa_opt_engine.Transfer

::: furiosa_opt_engine.HostTensor

::: furiosa_opt_engine.HbmTensor

## Loaded models

A load of a text model returns an instance of its model class derived from `Decoder`.
Each decoder's `forward` returns its device outputs once the device accepted the call; a copy of pinned `HostBuffer` memory may return before it ends, and only `Transfer.wait`, every other copy, `HbmTensor.wait` and `Device.synchronize` wait for the device ([asynchronous calls](../engine/python.md#run-calls-asynchronously)).

::: furiosa_opt_engine.Decoder
{% for class in decoder_classes %}
::: furiosa_opt_engine.{{ class }}
{% endfor %}
A load of a vision-language model's media encoder alone (`LoadOptions.encoder()`) returns an `Encoder`, whatever its model, whose calls turn the media below into rows of the language model's width.

::: furiosa_opt_engine.Encoder

::: furiosa_opt_engine.vision_language.Image

::: furiosa_opt_engine.vision_language.Audio

## Diffusion pipelines

A MiniMax H3 load returns one four-chip `Pipeline` whose component views retain the same pipeline and device.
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

## Requests and cache

A call takes one `Request` per sequence and the `Cache` they append to; `Cache(spec, blocks)` allocates the `CacheSpec` that a loaded model describes.

::: furiosa_opt_engine.decoder.Request

::: furiosa_opt_engine.decoder.Keep

::: furiosa_opt_engine.decoder.Output

::: furiosa_opt_engine.decoder.CacheSpec

::: furiosa_opt_engine.decoder.Cache

::: furiosa_opt_engine.decoder.Pool

::: furiosa_opt_engine.decoder.Group

::: furiosa_opt_engine.decoder.Kind

## Batch planning

Framework adapters use these shared helpers to map scheduled rows to decoder calls.
`Identity` carries each framework's request identifier through `Row`, `Request` and `Call` typing.

::: furiosa_opt_engine.batch.Batch

::: furiosa_opt_engine.batch.Framing

::: furiosa_opt_engine.batch.Call

::: furiosa_opt_engine.batch.Row

::: furiosa_opt_engine.batch.Request

::: furiosa_opt_engine.batch.Chunk

::: furiosa_opt_engine.batch.chunks

::: furiosa_opt_engine.batch.admit

::: furiosa_opt_engine.batch.operand

## Speculative drafting

`SequenceId` carries a hashable framework request ID through `DraftRequest` and `DraftSession`.
Use `draft_device` to choose a target or disjoint physical placement; it returns the matching
`PlacedDevice` pair. `open_placed_device` opens a target placement and keeps the device paired with
the placement used to open it.

::: furiosa_opt_engine.speculative.TokenSource

::: furiosa_opt_engine.placement.PlacedDevice

::: furiosa_opt_engine.placement.open_placed_device

::: furiosa_opt_engine.placement.draft_device

::: furiosa_opt_engine.placement.has_distinct_chips

::: furiosa_opt_engine.placement.is_nonempty_pe_range

::: furiosa_opt_engine.placement.MAX_CHIP_ID

::: furiosa_opt_engine.placement.PE_COUNT

::: furiosa_opt_engine.speculative.same_tokenizer_vocabulary

::: furiosa_opt_engine.speculative.validate_draft_vocabulary

::: furiosa_opt_engine.speculative.validate_draft_decoder

::: furiosa_opt_engine.speculative.validate_mask_token

::: furiosa_opt_engine.speculative.cache_memory_budget

::: furiosa_opt_engine.speculative.cache_blocks_for_memory

::: furiosa_opt_engine.speculative.draft_blocks_for_shared_budget

::: furiosa_opt_engine.speculative.DraftRequest

::: furiosa_opt_engine.speculative.DraftSession
