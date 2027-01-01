# Models reference

`furiosa-opt-models` loads checkpoints and runs their models, with one API in Rust and Python.
A Rust path `furiosa_opt_models::decoder::cache::Spec` is `furiosa_opt_models.decoder.cache.Spec` in Python.

- **Rust:** the reference of [`furiosa_opt_models`]({{ config.site_url }}api/rust/furiosa_opt_models/index.html) is built from `main`. It also documents internal items, for developers adding a model.
- **Python:** both plugins install the `furiosa_opt_models` package as a dependency. The rest of this page documents it, grouped by task; for a walkthrough, see [Using furiosa-opt-models from Python](../serving/python.md).

## Load a checkpoint

`Checkpoint.open` reads a directory's JSON documents with `checkpoint.configs` and maps its tensors with `checkpoint.tensors`, without reading weights.
Each model root, called on a `Checkpoint`, validates its choices against it without a device and returns the root in `host.Storage`; `to_host()` then stages its weights in `host.Dram`, or `to_device(device)` loads them into `device.Dram`.

::: furiosa_opt_models.Checkpoint

::: furiosa_opt_models.checkpoint.configs

::: furiosa_opt_models.checkpoint.tensors

::: furiosa_opt_models.host.Storage

::: furiosa_opt_models.host.Dram

::: furiosa_opt_models.device.Dram

## Device memory

A model, tensor or cache does not keep its `Device`: every call and transfer takes it, and the caller keeps it for as long as anything lies on it.

::: furiosa_opt_models.Placement

::: furiosa_opt_models.Device

`Device.placement` is the immutable physical placement used to open that device.

::: furiosa_opt_models.Submitted

::: furiosa_opt_models.Tensor

`Tensor.mapping` spells a device tensor's layout as the [furiosa-opt SDK](https://github.com/furiosa-ai/furiosa-opt) writes mappings: the chips, then the elements each chip holds.
`("2", "(d0, d1)")` repeats a row-major matrix on both of two chips; a chip mapping that names an axis splits that axis over the chips instead.
Axes are `d0`, `d1` and so on in the order of `shape`, unless a model's output names its own.
In Rust, `Tensor::mapping` returns the two as `Mapping` values.

## Loaded models

The root names what a call returns of each kept row: `CausalLM` its greedy token ID, `Decoder` its hidden values and `Classifier` its scores.
`spec` holds the model's topology and limits in every memory.
`replace(updates, device=device)` and `overwrite(updates, device=device)` take a `dict` of `host.Storage` or `host.Dram` tensors by checkpoint name, with `device` as a keyword when the model lies on one.
A decoder's `metadata(sequences, caches)` packs a call on the host, `to_device(device)` places it, and `forward(device, input, metadata, caches)`, or calling the model, returns its output once the device accepts the call ([Metadata](../design/architecture.md#metadata)); a transfer into an existing tensor and the batched `device.to_host(pairs)` / `device.to_device(pairs)` / `device.copy(pairs)` return a `Submitted` handle ([asynchronous calls](../serving/python.md#run-calls-asynchronously)).

::: furiosa_opt_models.CausalLM

::: furiosa_opt_models.Decoder

::: furiosa_opt_models.Classifier

::: furiosa_opt_models.decoder.Spec

::: furiosa_opt_models.decoder.AdapterLimits

::: furiosa_opt_models.Quantization

`Vision` and `Audio` turn the media below into rows of the language model's width: `Vision.metadata(images)` packs a call that `Vision.forward(device, images, metadata)` runs, and `Audio.forward(device, clips)` reads nothing beside its clips.

::: furiosa_opt_models.Vision

::: furiosa_opt_models.Audio

::: furiosa_opt_models.encoder.Spec

::: furiosa_opt_models.encoder.Image

::: furiosa_opt_models.encoder.Clip

::: furiosa_opt_models.encoder.Metadata

## LoRA adapters

A decoder root's `adapter(checkpoint)` validates a PEFT checkpoint, and `to_device(device)` loads it for `Sequence.adapter` ([LoRA adapters](../serving/python.md#run-sequences-with-lora-adapters)).
`spec.adapters` holds the highest `rank` of an adapter and the distinct adapters one call runs at most (`slots`), and is `None` for a model that runs none.

::: furiosa_opt_models.Adapter

## Diffusion pipelines

`Diffusion.to_device(device)` loads the pipeline, whose `text()`, `experts()`, `video()` and `audio()` return component views that retain it.
`Diffusion.replace` and `Diffusion.overwrite` update staged or placed weights from tensors by checkpoint name, matching the other model roots.
Every component's `forward`, or calling the component, takes the device and operands in `device.Dram`, checks them against the pipeline, and returns tensors in `device.Dram`.
`metadata(input)` of the pipeline or a `Denoiser` packs what every step of a request shares, and its `to_device(device)` copies it without launching anything; the first denoising step then refines and conditions the prompt, once for all steps.
A `Denoiser` takes a `Step` (`time` and `Latent`) with that `Metadata` and returns an `Output` (`video` and optional `audio` velocities), and exposes stateless `embed()`, `blocks()`, and `head()` views over device tensors for framework hooks such as TeaCache or layer skipping.
`Vae` decodes video or audio latents into media samples in `device.Dram`.

See [Diffusion serving](../serving/diffusion.md) for the supported serving profile.

::: furiosa_opt_models.Diffusion

::: furiosa_opt_models.diffusion.Spec

::: furiosa_opt_models.diffusion.Denoiser

::: furiosa_opt_models.diffusion.Embedder

::: furiosa_opt_models.diffusion.Layer

::: furiosa_opt_models.diffusion.Head

::: furiosa_opt_models.diffusion.Input

::: furiosa_opt_models.diffusion.Metadata

::: furiosa_opt_models.diffusion.Step

::: furiosa_opt_models.diffusion.Latent

::: furiosa_opt_models.diffusion.Output

::: furiosa_opt_models.diffusion.Text

::: furiosa_opt_models.diffusion.Vae

## Decoder calls and caches

A call takes one flat `Input` of its sequences' rows, the `Metadata` its `Sequence`s were packed into, and a `Cache` for each `cache.Spec` of the model's `spec.cache`, in order; each `Sequence` names the entries it reads and writes of each cache in a `cache.Table`.
An entry of a `cache.Spec.Paged` cache is a block of positions, one of a `cache.Spec.Recurrent` cache a state, and one of a `cache.Spec.Partitioned` cache a page, which holds blocks of its `Role`s.
`Cache(spec, device, count)` allocates `count` entries of every layer on `device`, and `Cache.from_layers(spec, layers)` shares tensors the caller holds.
Size a cache before loading weights: `cache.Spec.fit(bytes_per_chip)` is the entry count that fits a memory budget, `total_entry_bytes` what one entry takes across all layers, and `capacity` the most entries a `Cache` can address.
`Cache.bytes` is what a cache holds on each chip.

::: furiosa_opt_models.decoder.Input

::: furiosa_opt_models.decoder.Sequence

::: furiosa_opt_models.decoder.Metadata

::: furiosa_opt_models.decoder.Position

::: furiosa_opt_models.decoder.Mask

::: furiosa_opt_models.decoder.Keep

::: furiosa_opt_models.decoder.Sampling

::: furiosa_opt_models.decoder.cache.Spec

::: furiosa_opt_models.decoder.cache.Role

::: furiosa_opt_models.decoder.cache.Window

::: furiosa_opt_models.decoder.cache.Table

::: furiosa_opt_models.decoder.cache.Pages

::: furiosa_opt_models.decoder.cache.Cache

`decoder.Cache` is the same class.
