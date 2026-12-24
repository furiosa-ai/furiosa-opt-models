# Using furiosa-opt-models from Python

This page loads a checkpoint onto one RNGD chip, runs a three-token prompt and then appends the next token in the same KV cache, without a serving framework.
Install either plugin first ([Installation](../getting-started/installation.md)); both install the `furiosa_opt_models` package, and the [Python reference](../reference/python.md) lists every signature.

## Load a model

```python
from huggingface_hub import snapshot_download

import furiosa_opt_models

checkpoint = furiosa_opt_models.Checkpoint(snapshot_download("Qwen/Qwen3-0.6B"))
storage = furiosa_opt_models.Decoder.open(checkpoint)  # (1)!
device = furiosa_opt_models.Device(furiosa_opt_models.Placement([0], range(8)))  # (2)!
decoder = storage.to_hbm(device)  # (3)!
```

1. Checks the options against the checkpoint's config and tensor names in `Storage`, without reading any weight or opening a device.
2. Opens chip 0 and its PEs 0 to 7.
3. Loads the weights into the device's HBM and returns the `Hbm` `Decoder`.

`decoder.output` is `Output.TOKENS`: a call returns the greedy token ID of each row it keeps.
A sequence classifier's `output` is `Output.SCORES` instead, and `decoder.num_labels` gives the score head's label count, the leading columns of each score row.
One call takes at most `decoder.rows` rows, and a request reaches at most `decoder.window` positions.
All six model roots (`Decoder`, `CausalLM`, `Classifier`, `Vision`, `Audio`, and `Diffusion`) share `open` in `Storage`, `to_host()` to stage weights in `Host`, and `to_hbm(device)` to load weights into `Hbm`; `Decoder`, `CausalLM`, `Classifier`, `Vision`, and `Audio` also support `to_host()` from `Hbm` and `replace(delta)` or `overwrite(delta)` to apply checkpoint deltas in `Host` or `Hbm`.
`storage.cache` is already available in `Storage`, so production callers can allocate a large contiguous `Cache(storage.cache, device, blocks)` on clean HBM before calling `storage.to_hbm(device)`.
Dropping `decoder` frees its device memory while keeping `storage` reusable for later loads.

## Run a prompt

```python
cache = furiosa_opt_models.decoder.Cache(decoder.cache, device, 1)  # (1)!
prompt = furiosa_opt_models.Tensor([642, 643, 644]).to_hbm(device)  # (2)!
history = furiosa_opt_models.decoder.History(0, [furiosa_opt_models.decoder.Slot.paged([0])])
batch = furiosa_opt_models.decoder.Batch(
    furiosa_opt_models.decoder.Input.ids(prompt),
    [furiosa_opt_models.decoder.Sequence(3, history)],
)  # (3)!
token = decoder.forward(cache, batch)
```

1. One block of every layer `decoder.cache` lists, allocated on `device`; a block holds `decoder.cache.pools[0].block` positions, more than this page writes.
2. Token IDs of an already tokenized prompt, copied to the device as an `int32` `Tensor[Hbm]` (`Batch` inputs are `Tensor[Hbm]`-only).
3. Block `0` of the cache's one group, no position cached yet, three tokens appended. `Keep.LAST`, the default, returns the last row's greedy token.

!!! warning "Keep token IDs within the vocabulary"
    furiosa-opt-models never reads an ID on the host, and an ID outside the model's vocabulary reads other device memory.

## Append the next token

```python
next_history = furiosa_opt_models.decoder.History(3, [furiosa_opt_models.decoder.Slot.paged([0])])
next_batch = furiosa_opt_models.decoder.Batch(
    furiosa_opt_models.decoder.Input.ids(token),
    [furiosa_opt_models.decoder.Sequence(1, next_history)],
)
following = decoder.forward(cache, next_batch)
print(token.to_host().numpy(), following.to_host().numpy())
```

It prints one token ID from each call.
The second sequence appends `token` after the three positions the first call wrote, so `History.tokens` is `3` and the block is the same: position `p` writes slot `p % block` of the sequence's block `p // block`.
furiosa-opt-models cannot check what the block holds: `History.tokens` must count positions this sequence already wrote.
`token` stays on the device, so the next call takes it without a copy to the host.

## Plan framework batches

`furiosa_opt_models.batch` provides shared host-side helpers for adapters that turn framework rows into decoder calls:

- `Batch.parse` snapshots a flat token buffer into per-sequence rows and cache positions.
- `Call.plan` groups contiguous rows by sequence and reports which output rows to read.
- `operand` checks token IDs against the vocabulary and converts them to `int32` for upload.

The adapters use these helpers where their framework's request and cache representation fits, then map the planned rows to `furiosa_opt_models.decoder.Batch`, `Sequence`, `History`, `Slot` and `Keep` values.

## Draft with another decoder

`furiosa_opt_models.speculative.DraftSession` runs a causal draft model over framework-owned token
and block tables. An adapter passes the loaded `Hbm` draft `Decoder` to `propose` with each
request's full known-token source, the prefix the target cache guarantees, one block table per
draft-cache group and its requested draft count. A token source can read lazily from framework
storage, so the adapter need not copy the whole token matrix.

Without a mask, the session feeds each proposed token into the next decoder call. With a mask token,
it appends the known tokens and masks together, then reads all proposed rows from those calls. Both
paths split work into calls within `decoder.rows` and its prompt slots, writing each cache slot
once a call, cap proposals at the decoder window and every cache group's block capacity, and retain
draft cache prefixes between calls. Call `retire` when the framework releases a request's blocks;
call `retain` when only a supplied set of requests remains active, or `reset` after clearing the
framework cache pool.

The framework still owns speculative configuration, target scheduling, verification and accepted
token commits. Its adapter translates request IDs, tokens and block tables to `DraftRequest`, then
maps proposed token IDs back to framework order.

furiosa-opt-models also owns the checks both adapters share: draft and target vocabulary size, causal token
output, paged-cache block layout and minimum context. `resolve_mask_token` reads a parallel draft
config's mask token as vLLM's proposer does and checks it in the draft vocabulary. Cache helpers
calculate bytes and block limits from furiosa-opt-models cache specs; adapters still choose each framework's
memory budget.

## Run calls asynchronously

Allocating calls (`forward`, `to_host()`, `to_hbm(device)`) return their result `T` directly once the device accepts the call, before the device finishes, as PyTorch and JAX calls do.
Pass a `Tensor[Hbm]` output straight to the next call; `to_host()` waits for the calls that write it and copies it, `wait()` waits without a copy, and `device.synchronize()` waits for every call submitted before it.

An in-place `out=` transfer (or a batched `device.to_host(pairs)` / `device.to_hbm(pairs)` copy), such as a host snapshot of a cache layer into a pre-allocated `HostBuffer`, returns a `Submitted` handle (`.done()`, `.wait()`) once submitted:

```python
layer = cache.layers[0]  # (1)!
host = furiosa_opt_models.HostBuffer(len(layer))  # (2)!
submitted = layer.to_host(out=host)
submitted.wait()
```

1. The first cached layer's device storage.
2. `len(layer)` bytes for each chip of the device, here one.

## Run sequences with LoRA adapters

A decoder whose projections take LoRA adapters describes them as `decoder.adapters`, a `furiosa_opt_models.decoder.AdapterSpec`, and any other decoder as `None`; calling `furiosa_opt_models.Decoder.open(checkpoint, adapters=True)` refuses any other one from its config.
An `Adapter` is a PEFT checkpoint loaded onto `device`, and each `Sequence` binds its own adapter directly:

```python
import json

spec = decoder.adapters
config = json.loads(open("/path/to/adapter/adapter_config.json").read())
adapter = furiosa_opt_models.decoder.Adapter(
    spec, device, furiosa_opt_models.Checkpoint("/path/to/adapter", config)
)  # (1)!
sequence = furiosa_opt_models.decoder.Sequence(
    3,
    furiosa_opt_models.decoder.History(0, [furiosa_opt_models.decoder.Slot.paged([0])]),
    adapter=adapter,
)  # (2)!
batch = furiosa_opt_models.decoder.Batch(
    furiosa_opt_models.decoder.Input.ids(prompt), [sequence]
)
token = decoder.forward(cache, batch)
```

1. The directory holds `adapter_model.safetensors`, opened with its `adapter_config.json` as its config; an adapter of a rank above `AdapterSpec.RANK`, or of a module other than an attention or MLP projection, raises when it loads, before any factor reaches the device.
2. The sequence runs with `adapter`; one with `adapter=None` runs the base model alone.

A batch holds at most `AdapterSpec.SLOTS` distinct adapters, and each costs its updates on every row of the call.
An adapter never changes: a call reads it where it lies, so binding it on a sequence copies nothing, and distinct sequences can reuse or swap adapters between calls.

## Errors and limits

Opening a `Decoder`, `CausalLM`, `Classifier`, `Vision`, `Audio`, or `Diffusion` model in `Storage` raises `ValueError` for a config that no listed model serves and `NotImplementedError` for an architecture or option the model list refuses, before any weight is read.
`forward` raises `TypeError` on a `Storage` or `Host` model, `ValueError` for a batch that breaks a rule of the call, such as exceeding `AdapterSpec.SLOTS` distinct adapters, and `NotImplementedError` for one that asks for what the model does not serve, before anything reaches the device.
A launch that fails on the device raises `RuntimeError` from `forward`, or later from `wait()` or `to_host()` of a tensor it writes.
Then restart the process, load the model and replay each sequence's tokens into a new cache.
