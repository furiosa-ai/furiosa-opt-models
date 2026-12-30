# Using furiosa-opt-models from Python

This page loads a checkpoint onto one RNGD chip, runs a three-token prompt and then appends the next token in the same KV cache, without a serving framework.
Install either plugin first ([Installation](../getting-started/installation.md)); both install the `furiosa_opt_models` package, and the [models reference](../reference/models.md) lists every signature.

## Load a model

```python
from huggingface_hub import snapshot_download

import furiosa_opt_models

checkpoint = furiosa_opt_models.Checkpoint.open(snapshot_download("Qwen/Qwen3-0.6B"))
stored = furiosa_opt_models.CausalLM(checkpoint)  # (1)!
device = furiosa_opt_models.Device(furiosa_opt_models.Placement([0], range(8)))  # (2)!
model = stored.to_device(device)  # (3)!
```

1. Checks the options against the checkpoint's config, without reading any weight or opening a device, and returns a `CausalLM[host.Storage]`.
2. Opens chip 0 and its PEs 0 to 7.
3. Loads the weights into the device's HBM and returns a `CausalLM[device.Dram]`.

`Checkpoint` is a dataclass of `configs`, each JSON document by its file's path in the checkpoint, and named `tensors`, so a caller can edit `checkpoint.configs["config.json"]` before it opens a model, or build `Checkpoint(configs, tensors)` itself.
`Checkpoint.open(directory)` composes `checkpoint.configs(directory)`, which opens no weight file, with `checkpoint.tensors(directory)`: a root opens on the configs alone, so a caller can check a model before it downloads the weights.

The root names what a call returns of each row it keeps, and refuses a checkpoint that serves another:

| Root | Opens | A call returns |
| --- | --- | --- |
| `CausalLM` | `Qwen3ForCausalLM`, `LlamaForCausalLM` | Greedy token IDs |
| `Decoder` | A base model, such as `architecture="Qwen3Model"` on a causal checkpoint | Hidden values |
| `Classifier` | `Qwen3ForSequenceClassification` | Scores, whose leading `spec.num_labels` columns are the labels |

`model.spec` holds what the root serves: one launch takes at most `spec.rows` rows, and a request reaches at most `spec.window` positions.
A call that holds more rows than one launch takes runs as several launches in order, which `metadata` packs.
It is the same before the weights load, so a caller can allocate a large contiguous `Cache(spec, device, count)` for each `spec` of `stored.spec.cache` on clean HBM before calling `stored.to_device(device)`.

No model or tensor keeps its `Device`: every call and transfer takes the device, and the caller keeps it for as long as anything lies on it.
Dropping `model` frees its device memory while `stored` stays reusable for later loads.

All six roots (`CausalLM`, `Decoder`, `Classifier`, `Vision`, `Audio` and `Diffusion`) share a constructor over a checkpoint and options, `spec`, `to_host`, `to_device`, `replace` and `overwrite`.

## Run a prompt

```python
(spec,) = model.spec.cache
cache = furiosa_opt_models.decoder.Cache(spec, device, 1)  # (1)!
prompt = furiosa_opt_models.Tensor([642, 643, 644]).to_device(device)  # (2)!
table = furiosa_opt_models.decoder.cache.Table.Paged([0])
sequence = furiosa_opt_models.decoder.Sequence(3, 0, [table])  # (3)!
metadata = model.metadata([sequence], [cache]).to_device(device)  # (4)!
token = model.forward(device, furiosa_opt_models.decoder.Input.ids(prompt), metadata, [cache])
```

1. One block of every layer the model's one cache spec lists, allocated on `device`; a block holds `spec.block_size` positions, more than this page writes.
2. Token IDs of an already tokenized prompt, copied to the device as an `int32` `Tensor[device.Dram]`, the memory every `Input` lies in.
3. Three tokens appended, no position cached yet, in block `0` of the one cache. `Keep.Last()`, the default, returns the last row's greedy token.
4. What the call reads beside its token IDs: `metadata` packs it on the host alone, and `to_device` starts its copy ([Metadata](../design/architecture.md#metadata)).

!!! note "Token IDs stay within the vocabulary"
    `forward` raises `ValueError` for an ID outside the model's vocabulary.
    It knows the range of IDs copied from the host and of those a `CausalLM` returned, also after `device.copy` joined them.
    It waits for IDs of any other origin and reads them back.

## Append the next token

```python
sequence = furiosa_opt_models.decoder.Sequence(1, 3, [table])
metadata = model.metadata([sequence], [cache]).to_device(device)
following = model.forward(device, furiosa_opt_models.decoder.Input.ids(token), metadata, [cache])
print(token.to_host(device).numpy(), following.to_host(device).numpy())
```

It prints one token ID from each call.
The second sequence appends `token` after the three positions the first call wrote, so its `past` is `3` and its table is the same: position `p` lies at `p % spec.block_size` in the table's block `p // spec.block_size`.
furiosa-opt-models cannot check what the block holds: `past` must count positions this sequence already wrote.
`token` stays on the device, so the next call takes it without a copy to the host.
The metadata names no token ID either, so the second call can be packed and placed while the first still runs.

An input that mixes uploaded IDs with tokens still on the device joins them first: `device.copy([(token, ids[row : row + 1])])` copies the one-row `token` over row `row` of `ids` in place.
Embeddings in place of some rows go in the input instead, as `Input.mixed(ids, [(row, embeddings)])`.

## Run calls asynchronously

Allocating calls (`forward`, `to_host(device)`, `to_device(device)`) return their result directly once the device accepts the call, before the device finishes, as PyTorch and JAX calls do.
Pass a `Tensor[device.Dram]` output straight to the next call; reading what `to_host(device)` returned waits for the calls that write it, and `device.synchronize()` waits for every call submitted before it.
A `Tensor` in `device.Dram` or `host.Dram` has `wait()`, which waits for the work submitted on its bytes without a copy, and `done()`, which returns whether that work ended.

A transfer into an existing tensor (or a batched `device.to_host(pairs)` / `device.to_device(pairs)` / `device.copy(pairs)` copy), such as a host snapshot of a cache layer into a pre-allocated host tensor, returns a `Submitted` handle (`.done()`, `.wait()`) once submitted:

```python
layer = cache.layers[0]  # (1)!
host = furiosa_opt_models.Tensor.empty(layer.shape, layer.dtype)  # (2)!
submitted = layer.to_host(device, host)
submitted.wait()
```

1. The first cached layer's entries, a `uint8` tensor `[count, entry_bytes]` in `device.Dram`.
2. `to_host` copies the first chip's values. The batched `device.to_host(pairs)` copies every chip's in turn, into a host tensor of `layer.nbytes` for each chip.

A batched `device.to_host(pairs, bulk=True)` or `device.to_device(pairs, bulk=True)`, such as a cache offload on another thread, submits its pairs in parts and lets every waiting call go ahead of the next part.
In place of a device tensor, a pair takes `(pages, block)`, one block of every layer of a cache, where `pages = cache.pages(0)` and the host tensor holds `len(pages)` bytes.
`host.write_to_file(path, offset)` and `host.read_from_file(path, offset, size)` move the bytes of a `Tensor` in `host.Dram` to and from a file, and other calls and copies run meanwhile.

`torch.from_dlpack(tensor)` or `np.from_dlpack(tensor)` shares the memory of a `Tensor` in `host.Dram`, and so does `memoryview(tensor)`: each reads and writes the bytes in place once the copies on them ended.
While such an export is held, a copy from or into that memory raises `BufferError`, and so does `numpy()`, a file move or another export of the same bytes; drop the exported tensor first, or release a view with `with memoryview(host) as view:`.
NumPy has no `bfloat16`, so `tensor.numpy()` copies those values as `float32` instead.
`torch.frombuffer(host)` keeps no export, so give it `memoryview(host)` to have the tensor hold one.

## Update weights

A model in host memory or on the device takes new tensors by their checkpoint names, from a checkpoint or from host memory:

```python
delta = furiosa_opt_models.Checkpoint.open("/path/to/delta")
updated = model.replace(delta.tensors, device=device)  # (1)!
```

1. A new model that shares every tensor `delta` does not name; `model.overwrite(delta.tensors, device=device)` writes into `model`'s own memory instead.

A model in `host.Dram` runs no device copy, so its `replace(updates)` and `overwrite(updates)` take no `device`.

## Run sequences with LoRA adapters

A model whose projections take LoRA adapters runs `spec.adapters.slots` distinct ones a call, and any other model has `None` for `spec.adapters`; `CausalLM(checkpoint, adapters=True)` refuses such a model from its config.
`model.adapter(checkpoint)` validates a PEFT checkpoint against the model, `to_device` loads it, and each `Sequence` binds its own adapter:

```python
model = furiosa_opt_models.CausalLM(checkpoint, adapters=True).to_device(device)
lora = furiosa_opt_models.Checkpoint.open("/path/to/adapter")
adapter = model.adapter(lora).to_device(device)  # (1)!
sequence = furiosa_opt_models.decoder.Sequence(3, 0, [table], adapter=adapter)  # (2)!
metadata = model.metadata([sequence], [cache]).to_device(device)
token = model.forward(device, furiosa_opt_models.decoder.Input.ids(prompt), metadata, [cache])
```

1. The directory holds `adapter_model.safetensors` and its `adapter_config.json`; an adapter of a rank above `spec.adapters.rank`, or of a module other than an attention or MLP projection, raises before any factor reaches the device.
2. The sequence runs with `adapter`; one with `adapter=None` runs the base model alone.

A call may name more distinct adapters than `spec.adapters.slots`: `metadata` splits it into launches that each hold at most that many, and each adapter costs its updates on every row of its launch.
An adapter never changes: a call reads it where it lies, so binding it on a sequence copies nothing, and distinct sequences can reuse or swap adapters between calls.

## Errors and limits

A root raises `ValueError` for a config that no listed model serves and `NotImplementedError` for an architecture or option the model list refuses, or a checkpoint another root serves, before any weight is read.
`metadata` raises `ValueError` for sequences that break a rule of the call, such as a request beyond `spec.window`, and `NotImplementedError` for one that asks for what the model does not serve, before anything reaches the device.
`forward` raises `ValueError` for an input or caches that do not fit the metadata, or for a model, cache or tensor on another device.
Both raise `TypeError` on a model outside `device.Dram`, and `forward` on metadata outside it.
A launch that fails on the device raises `RuntimeError` from `forward`, or later from `wait()` or `to_host(device)` of a tensor it writes.
Then restart the process, load the model and replay each sequence's tokens into a new cache.
