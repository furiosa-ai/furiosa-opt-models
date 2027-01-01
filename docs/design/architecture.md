# Architecture

How a checkpoint becomes a serving call: which package owns each step, which memory each value lies in, and which way dependencies point.
Each concept has one owner. For API details, see the [models reference](../reference/models.md) and [Model composition](../develop/compose.md).

## Overview

Three crates and two framework plugins serve a checkpoint on RNGD.
Each depends only on the one before it, so each works without the ones after it: a Rust caller serves from `furiosa-opt-models` without Python, and a kernel runs without a checkpoint.

```mermaid
flowchart LR
    kernels["furiosa-opt-kernels"] --> models["furiosa-opt-models"]
    models --> python["furiosa-opt-python"]
    python --> vllm["furiosa-opt-vllm"]
    python --> sglang["furiosa-opt-sglang"]
```

An arrow points from a package to the one that depends on it.

| Package | Owns | Public surface |
| --- | --- | --- |
| `furiosa-opt-kernels` | Device computation: primitives, functions, modules, sized model trees, execution order | `Module<Args>`, model types |
| `furiosa-opt-models` | Checkpoint loading, config validation, the registry, memory transitions, KV cache storage, launches | `Checkpoint`, model roots, `Tensor`, `Metadata`, `Cache`, `Adapter` |
| `furiosa-opt-python` | The Python binding of `furiosa-opt-models`, one to one, as the `furiosa_opt_models` wheel | The same names in Python |
| `furiosa-opt-vllm`, `furiosa-opt-sglang` | Serving loop, scheduling, KV block allocation and eviction, tokenization, sampling, HTTP and OpenAI API | Each framework's plugin interfaces |

## Memory

### A type family over memory

A *memory* is a marker type with no value of its own: `host::Storage`, `host::Dram` or `device::Dram`.
It is the type parameter `X` of every value that holds bytes, so `Tensor`, a model root, `Adapter` and `Metadata` are each a family of types, one for each memory they can lie in.
Python writes the same types as `Tensor[host.Dram]`.

| Family | `X = host::Storage` | `X = host::Dram` | `X = device::Dram` |
| --- | --- | --- | --- |
| `Tensor<X>` | Checkpoint bytes, in a mapped file or in host memory | Host memory a transfer reads | Device HBM |
| `Model<X>`: any root, such as `CausalLM<X>` or `Vision<X>` | A validated config and tensor names, with no weight read | Weights in kernel layout | Weights in kernel layout, ready to run |
| `Adapter<X>` | A validated LoRA checkpoint, with no factor copied | Factors in kernel layout | Factors in kernel layout, ready to bind |
| `Metadata<X>` | None: it is packed, never stored | A call's arrays, packed | The same arrays, placed |

A transition maps `F<X>` to `F<Y>` and changes only where the bytes lie and how they are laid out.
Shapes, names and a root's `spec` stay the same, so whatever a caller learned from a model in `host::Storage`, such as its chip count and cache sizes, holds after the load.
In functional terms each family is a functor over memories: a type constructor together with a map that keeps its structure.

`furiosa-opt-kernels` repeats the pattern inside a model.
Its weight tree is generic over a memory whose one associated type, `X::Tensor<D, Chip, Element>`, is the type of every leaf, and `#[derive(Transfer)]` writes the map over the leaves.
One tree definition therefore serves as the checkpoint's description, the staged weights and the arguments of a kernel ([Weights and loading](../develop/compose.md#weights-and-loading)).

### Transitions

A value moves between memories only by these methods:

```mermaid
flowchart LR
    storage["host::Storage"] -->|"to_host()"| host["host::Dram"]
    storage -->|"to_device(device)"| device["device::Dram"]
    host -->|"to_device(device)"| device
    device -->|"to_host(device)"| host
```

- A transition borrows its source and returns a new value, so one model in `host::Storage` loads any number of times.
- `Storage` to `Dram` converts each leaf to its kernel layout; `Dram` to `Dram` copies that layout as it is.
- Loading straight to a device streams the leaves, so the host holds only what is in flight. Staging in `host::Dram` first pays that conversion once for repeated loads.
- `Metadata` starts in `host::Dram` and moves one way, to the device.

The memory also decides what a model can do:

| Operation of a model | `host::Storage` | `host::Dram` | `device::Dram` |
| --- | --- | --- | --- |
| `spec` | Yes | Yes | Yes |
| `replace`, `overwrite` | No | Yes | Yes |
| `forward` | No | No | Yes |

An operation in the wrong memory does not compile in Rust and raises `TypeError` in Python.

- `replace` builds a new model from tensors named as in the checkpoint and shares every other leaf, so calls in flight keep the weights they started with.
- `overwrite` changes the model itself. On a device it writes into the model's own HBM, refuses a model whose memory another handle shares, and leaves one that fails partway refusing later calls. In host memory it applies every tensor or none.
- An `Adapter` has neither: it never changes once loaded.

## Metadata

`Metadata<X>` is what a call reads beside its input and its weights: where each row goes, what it attends to and what the call returns.
It is a value of its own, apart from `forward`, so that the host can prepare a call while the device still runs the one before.

A call takes three steps:

1. `model.metadata(...)` checks the request and packs its arrays into `Metadata<host::Dram>`. It uses the CPU alone and submits nothing to the device.
2. `metadata.to_device(device)` copies the arrays into `Metadata<device::Dram>`.
3. `model.forward(device, ..., &metadata, ...)` launches on what is already placed.

| Family | `metadata` packs | `to_device` | `forward` |
| --- | --- | --- | --- |
| `decoder` | From `sequences` and `caches`: each row's position and cache entry, its attention work, the rows to return | One transfer for each call | `forward(device, &input, &metadata, &mut caches)` |
| `encoder` | From `images`: the launches that embed them, each patch's place in its frame | One transfer for each call | `forward(device, &images, &metadata)`; `Audio` packs nothing and takes its `clips` alone |
| `diffusion` | From `input`: the positions and prompt every denoising step of a request shares | Copies the arrays without launching; the first step refines and conditions the prompt, once for each request | `denoiser.forward(device, &step, &metadata)`, once for each step |

**Overlap.** A decoder's metadata names no token ID, because the IDs a call samples stay on the device and become the next call's input.
Call `t + 1` can therefore be packed and its copy submitted while call `t` runs, and the device goes from one to the next without waiting for the host:

| | While call `t` runs | When call `t` ends |
| --- | --- | --- |
| Host | Packs call `t + 1`, submits its copy and its launch | Prepares call `t + 2` |
| Device | Runs call `t` | Starts call `t + 1` |

**No hidden transfer.** `forward` of a decoder or an encoder waits for no transfer: it returns once the device accepts the launch, but for a decoder's last launch that returns no row ([Calls](#calls)).
A `Denoiser` differs. Each step's latents pass through host memory to be laid out for the kernels, so its `forward` is asynchronous in Rust and completes that work before it returns.

**Waiting.** Metadata's `to_device` in Python returns once the copy is submitted for a decoder or an encoder, and a launch that reads the metadata waits for it on the device.
In Rust it is `Prepared` work: `.await` completes it, `.submit()` only starts it, and `.output(&mut placed)` writes into metadata placed earlier.
A diffusion request's `to_device` returns once its arrays are copied, without launching anything; the first denoising step refines and conditions the prompt, and later steps reuse it.

## Model taxonomy

Five terms classify a model across code, registry and docs, and each answers a different question.

| Term | Meaning | Examples | Owner |
| --- | --- | --- | --- |
| `model_kind` | The structure of the network, one directory of `models/` each | `decoder`, `encoder`, `encoder_decoder`, `vision_language`, `diffusion` | `furiosa-opt-kernels` |
| `model_type` | The upstream lineage (`config.json:"model_type"`) | `qwen3`, `llama`, `gemma4` | `furiosa-opt-kernels` |
| `architecture` | The upstream class (`architectures` or `_class_name`) | `Qwen3ForCausalLM`, `MiniMaxH3Pipeline` | `furiosa-opt-models` registry |
| Root | What a call returns, one public type each | `CausalLM`, `Decoder`, `Classifier`, `Vision`, `Audio`, `Diffusion` | `furiosa-opt-models` |
| `task` | The serving or benchmark workload | `text`, `embedding`, `reranking`, `audio`, `video` | Plugins, docs, CI |

A model is a tree of modules whose leaves hold the weights, and the root is the type a caller opens on a checkpoint and calls.
A multi-component root also exposes views of its parts, such as the `Vae` of a `Diffusion`, which share its memory.

## `furiosa-opt-kernels`

Pure device computation, with no checkpoint, host staging, serving or Python dependency.

- **Five layers make up the crate, in strict dependency order: `tensor` < `primitives` < `functional` < `modules` < `models`.** A layer names only the layers before it, and [`tests/architecture.rs`](https://github.com/furiosa-ai/furiosa-opt-models/blob/{{ git.commit }}/crates/furiosa-opt-kernels/tests/architecture.rs) enforces the order.
  - `tensor` holds the data types (parameters, quantized forms, memories, live rows, caches) and runs nothing.
  - `primitives` holds the seven atomic operations (`contramap`, `map`, `zip_with`, `reduce`, `contract`, `scan`, `flat_map`), with `Fill`, `upload` and `Sink`. They are the only code that runs a pass of a Tensor Unit.
  - `functional` holds PyTorch stateless tensor ops: the canonical operations, grouped as `torch.nn.functional` groups them. It has no strategy traits or enums, no host packing, no paged KV, and no `furiosa_opt_std`, raw views or `unsafe`.
  - `modules` holds `nn.Module` mirrors: each owns its weights. It has no traits, no free functions, no strategy enums and no callbacks.
  - `models` holds the sized models under their Hugging Face or Diffusers names. `llama` is the shared origin, with thin aliases such as `qwen3.rs` and `mistral3.rs`; `minimax_h3` holds its four Diffusers components, and `vision_language/gemma4` sits beside the other vision-language models.
- **`Module<Args>` is the only public device trait.** Its `forward` takes the device and one `args` value, and its `TOPOLOGY` declares the chips and PEs it compiles for ([The `Module` contract](../develop/compose.md#the-module-contract)).
- **Execution order is apart from the model tree.** A model runs as a `Sequential` walk of its tree or as a `Scheduled` flat program from its own `schedule.rs`, and `registry/` picks the form ([Execution order](../develop/compose.md#execution-order)).

Invariants:

- Shapes, dtypes and mappings are checked at compile time. There is no CPU fallback.
- Only `primitives` run a pass of a Tensor Unit ([Kinds of module](../develop/compose.md#kinds-of-module)).
- Modules own weights and never state, so one loaded tree serves any number of requests.

## `furiosa-opt-models`

Opens a checkpoint, chooses a model for it, moves its weights between [memories](#memory) and launches its calls.

### Checkpoint and loading

- **`Checkpoint` is plain data:** JSON documents under their Hugging Face file names, and named stored tensors. It names no architecture, and a caller may build one from tensors already in memory.
  A directory is one model (`.safetensors` beside `config.json`) or a pipeline (`model_index.json` naming a folder per component, whose tensor names take the folder path as a prefix).
- **`checkpoint::Load`** maps a checkpoint to the weight tree of a model in `host::Storage`. Its impls sit in `checkpoint/load/`, filed as module, quantization or model loads. It checks each tensor's name, dtype and shape and records how the leaf reads it, without copying weight bytes.
- **`checkpoint::tree`** carries out the [transitions](#transitions) leaf by leaf: packing, sharding, tied storage, stacked layers and online quantization. Its `source`, `memory` and `motion` files hold the reads, the memory each leaf lies in, and the writes between them.

Both are crate-internal ([`checkpoint/mod.rs`](https://github.com/furiosa-ai/furiosa-opt-models/blob/{{ git.commit }}/crates/furiosa-opt-models/src/checkpoint/mod.rs)).

### Registry and sizing

- **One source of truth.** Decoders, vision encoders, audio encoders and diffusion pipelines have one table each of their implementations, by upstream architecture and size; an architecture no table lists is refused ([The model registry](../develop/compose.md#the-model-registry)).
- **Types end at the registry.** A decoder or encoder root holds its model as a `registry::Entry`, which names only what a call takes and returns, so no root is generic over a model's dimensions. Its tables alone choose between `Sequential<M>` and `Scheduled<M>`, and `registry::select` picks the one entry that serves a checkpoint.
- **Sizing comes before weights.** A root's `spec` fixes the chip count and a `cache::Spec` for each cache while HBM is still empty.
  A spec gives the entries that fit a memory budget (`fit`) and the most a cache can address (`capacity`), so a caller can allocate its caches first.

### Calls

- **Decoder:** `CausalLM`, `Decoder` and `Classifier` take an `Input` of token IDs, or of embeddings in place of some, and the call's [metadata](#metadata). Each `Sequence` of the metadata names its cached positions, a `cache::Table` for each cache, the rows to keep and its `Adapter`.
- **Cache:** one `Cache` stores the layers of one `cache::Spec`, either paged blocks of keys and values or recurrent states, back to back in one HBM allocation. A hybrid model lists several specs, and a call takes one cache for each.
  A cache allocates its layers or shares tensors the framework owns (`from_layers`), and exposes them for offload and RDMA.
- **Decoder launches:** the forms a decoder launches in ([Register it](../develop/add-model.md#register-it)) sit behind `Model::metadata` and `Model::forward`. `metadata` splits a call that one launch cannot hold over several, and `forward` runs them in order. When the last of them returns no row, `forward` waits for it, since no output tells the caller when its cache writes end.
- **Shared parameters:** decoder, encoder and diffusion models hold their weights in one `Parameters<X>` type, operated on through `parameters::Ops`.
- **Encoder:** `Vision` and `Audio` turn `Image` and `Clip` inputs into rows of the language model's width.
- **Diffusion:** a `Diffusion` holds several components that share its memory. `Text` encodes token IDs, a `Denoiser` maps a `Step` (`time` and `Latent`) to an `Output` and exposes its `embed`, `blocks` and `head` stages, and a `Vae` decodes latents.
- **Asynchronous execution:** buffer dependencies order launches on the device, so a call takes the output of the one before without a host stall. A `Tensor` copy between a host and a device is `Prepared` work, as [metadata](#metadata) is.

### Refusals

Each refusal happens at the earliest rung that can see it.

| Rung | Refused | When |
| --- | --- | --- |
| Type | A composition that does not fit, or an operation in the wrong memory | Compile; in Python, a type check or the call |
| Open | Malformed files, byte lengths that do not match, duplicate tensor names | `Checkpoint::open` |
| Construction | An unknown architecture, an unsupported option, a config or tensor the model does not match | `new`, `to_host`, `to_device` |
| Packing | Sequences or inputs that break a rule of the call | `metadata` |
| Launch | An input or cache that does not fit the metadata, or a device failure | `forward` |

## `furiosa-opt-python`

The binding adds no abstraction beyond the FFI boundary: every public type of `furiosa-opt-models` has the same name and the same transitions in the `furiosa_opt_models` wheel, whose `.pyi` stubs are generated from the binding.
Two things exist only on the Python side:

- **Copies start at once.** A copy that allocates returns its result, and an in-place or batched one returns a `Submitted` handle. `wait` and `done` observe the work.
- **Host exports.** A `Tensor[host.Dram]` shares its memory over DLPack and the buffer protocol. While Python holds such an export, a transfer of that memory is refused with `BufferError`, so no DMA races the host's reads and writes.

## `furiosa-opt-vllm` and `furiosa-opt-sglang`

Each plugin registers the RNGD platform with its framework and adapts the framework's model runner to `furiosa_opt_models`.

- **Model choice:** the plugin picks the root by what it needs of each row (token IDs, hidden values or scores) and passes the checkpoint and its options; the registry chooses the model.
- **Call path:** the plugin turns a scheduler step into sequences, packs and places their metadata, and calls `forward` ([Integrating frameworks](../develop/frameworks.md)).

Invariants:

- A plugin crosses one boundary only, the `furiosa_opt_models` package. It never touches kernels, checkpoint packing or HBM layout.
- Framework policy stays in the plugin, so `furiosa-opt-models` carries no scheduler, sampler or speculative drafting.
- The plugin keeps the `Device` for as long as anything lies on it. No model, tensor, cache or metadata holds one.

## End-to-end lifecycle

One load and call of a decoder, across the packages:

1. **Open.** `Checkpoint::open` reads the JSON documents and maps the tensors ([Checkpoint and loading](#checkpoint-and-loading)).
2. **Validate and size.** The registry resolves the config to a model in `host::Storage`, whose `spec` fixes the chip count and cache sizes ([Registry and sizing](#registry-and-sizing)).
3. **Allocate caches.** Each `Cache` takes one contiguous HBM allocation before any weight arrives.
4. **Load.** `to_device` streams each leaf to `device::Dram` in its kernel layout ([Transitions](#transitions)).
5. **Pack and place.** `metadata` packs the call on the host and `to_device` copies it ([Metadata](#metadata)).
6. **Launch.** `forward` submits the tree's `#[device]` entry and returns device tensors, which the next call can take as its input.

## Enabling a model family

Compositions exist across model types, and a model runs once every part below holds what it needs:

| Part | Holds | Blocks when |
| --- | --- | --- |
| `primitives/`, `functional/` of `furiosa-opt-kernels` | One canonical operation per name, over the primitives | A leaf operation has no implementation |
| `modules/`, `models/` of `furiosa-opt-kernels` | Compositions, sized instances | No sized instance |
| `checkpoint/` of `furiosa-opt-models` | The config checks and the load of each weight tree | The checkpoint is refused |
| `registry/` of `furiosa-opt-models` | A `registry::Entry` for each `architecture` and size | The `architecture` is refused |

An operation without an implementation is a typed contract whose `forward` is `todo!()`.
A model that uses it still compiles and loads, and its first launch fails with that operation's device panic.

[Models](../models/index.md) names the checkpoints that run.

## Measurement

The [model inventory](../models/inventory.json) feeds the [Models](../models/index.md) table and the checkpoints CI serves.
