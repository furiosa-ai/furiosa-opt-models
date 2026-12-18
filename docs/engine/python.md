# Using the engine

This page loads a checkpoint onto one RNGD chip, runs a three-token prompt and then appends the next token in the same KV cache, without a serving framework.
Install either plugin first ([Installation](../getting-started/installation.md)); both install the `furiosa_opt_engine` package, and the [Python reference](../reference/python.md) lists every signature.

## Load a model

```python
from huggingface_hub import snapshot_download

import furiosa_opt_engine as engine

checkpoint = engine.Checkpoint(snapshot_download("Qwen/Qwen3-0.6B"))
decoder = engine.Decoder(checkpoint)  # (1)!
device = engine.Device(engine.Placement([0], range(8)))  # (2)!
weights = decoder.load(checkpoint, device)  # (3)!
```

1. Checks the options against the checkpoint's config and tensor names, returning a stateless `Decoder` without reading any weight or opening a device.
2. Opens chip 0 and its PEs 0 to 7.
3. Loads the weights into the device's HBM and returns caller-owned `Weights`.

`decoder.output` is `Output.TOKENS`: a call returns the greedy token ID of each row it keeps.
One call takes at most `decoder.rows` rows, and a request reaches at most `decoder.window` positions.
Dropping `weights` frees its device memory while keeping `decoder` reusable for later loads.

## Run a prompt

```python
cache = engine.decoder.Cache(decoder.cache, device, 1)  # (1)!
prompt = engine.HostTensor([642, 643, 644]).to_hbm(device)  # (2)!
token = decoder.forward(weights, cache, [engine.decoder.Request([[0]], 0, prompt)])  # (3)!
```

1. One block of every layer `decoder.cache` lists, allocated on `device`; a block holds `decoder.cache.pools[0].block` positions, more than this page writes.
2. Token IDs of an already tokenized prompt, copied to the device as `int32`.
3. Block `0` of the cache's one group, no position cached yet, three tokens appended. `Keep.LAST`, the default, returns the last row's greedy token.

!!! warning "Keep token IDs within the vocabulary"
    The engine never reads an ID on the host, and an ID outside the model's vocabulary reads other device memory.

## Append the next token

```python
following = decoder.forward(weights, cache, [engine.decoder.Request([[0]], 3, token)])
print(token.to_host().numpy(), following.to_host().numpy())
```

It prints one token ID from each call.
The second request appends `token` after the three positions the first call wrote, so `cached` is `3` and the block is the same: position `p` writes slot `p % block` of the request's block `p // block`.
The engine cannot check what the block holds: `cached` must count positions this sequence already wrote.
`token` stays on the device, so the next call takes it without a copy to the host.

## Run calls asynchronously

`forward` returns its output once the device accepted the call, before the device finishes, as PyTorch and JAX calls do.
Pass an output straight to the next call; `to_host()` waits for the calls that write it and copies it, `wait()` waits without a copy, and `device.synchronize()` waits for every call submitted before it.
`HostTensor.to_hbm` ends its copy before it returns.

A copy between a `HostBuffer` and an `HbmBuffer`, such as a host snapshot of a cache layer, returns a `Transfer` once submitted:

```python
layer = cache.layers[0]  # (1)!
host = engine.HostBuffer(len(layer))  # (2)!
transfer = layer.to_host(host)
transfer.wait()
```

1. The first cached layer's device storage.
2. `len(layer)` bytes for each chip of the device, here one.

## Run requests with LoRA adapters

A decoder whose projections take LoRA adapters describes them as `decoder.adapters`, an `engine.decoder.AdapterSpec`, and any other decoder as `None`; constructing `engine.Decoder(checkpoint, adapters=True)` refuses any other one from its config.
`HostAdapter` validates and prepares a PEFT checkpoint on the host. `Adapter(spec, device)` allocates reusable storage on the device, and `adapter.load(host)` replaces its contents. A call takes a list of device adapters that each request names by index:

```python
import json

spec = decoder.adapters
config = json.loads(open("/path/to/adapter/adapter_config.json").read())
host = engine.decoder.HostAdapter(spec, engine.Checkpoint("/path/to/adapter", config))  # (1)!
adapter = engine.decoder.Adapter(spec, device)
adapter.load(host)
request = engine.decoder.Request([[0]], 0, prompt, adapter=0)  # (2)!
token = decoder.forward(weights, cache, [request], [adapter])
```

1. The directory holds `adapter_model.safetensors`, opened with its `adapter_config.json` as its config; an adapter of a rank above `AdapterSpec.RANK`, or of a module other than an attention or MLP projection, raises while it is prepared, before any factor reaches the device.
2. The request runs with the adapter at index 0 of the list; one with `adapter=None` runs the base model alone.

A list holds at most `AdapterSpec.SLOTS` adapters. Only a slot named by at least one request adds its LoRA update path, and its row mask selects the rows that receive the update.

Loading a new host adapter reuses the device adapter's storage. The engine serializes each write with calls on the same device: a call submitted before a write reads the previous contents, and a later call reads the replacement.

A device failure can leave the storage partly written. The engine refuses calls with that adapter until a replacement write succeeds.

## Errors and limits

Constructing a `Decoder` or `Encoder` and calling `load` raise `ValueError` for a config that no listed model serves and `NotImplementedError` for an architecture or option the model list refuses, before any weight is read.
`forward` raises `ValueError` for a request that breaks a rule of the call, such as naming a slot that holds no adapter or passing weights loaded for another model, and `NotImplementedError` for one that asks for what the model does not serve, before anything reaches the device.
A launch that fails on the device raises `RuntimeError` from `forward`, or later from `wait()` or `to_host()` of a tensor it writes.
Then restart the process, load the model and replay each sequence's tokens into a new cache.
