# Architecture

How a checkpoint becomes a serving call, from the serving framework down to the device, and which way dependencies point.
Each concept has one owner. For API details, see the [models reference](../reference/models.md) and [Model composition](../develop/compose.md).

## Overview

A serving call enters at the top and descends one layer at a time.
Weights take the same path once, at load.

![Layer stack: vLLM runs on the vLLM plugin, furiosa-opt-vllm, and SGLang on the SGLang plugin, furiosa-opt-sglang; Furiosa LLM, coming soon, runs on the models, furiosa-opt-models, directly. The models run on the kernels, furiosa-opt-kernels. The plugins, the models and the kernels make up the furiosa-opt-models repository; the kernels run on the RNGD accelerator.](../assets/stack-light.svg#only-light)
![Layer stack: vLLM runs on the vLLM plugin, furiosa-opt-vllm, and SGLang on the SGLang plugin, furiosa-opt-sglang; Furiosa LLM, coming soon, runs on the models, furiosa-opt-models, directly. The models run on the kernels, furiosa-opt-kernels. The plugins, the models and the kernels make up the furiosa-opt-models repository; the kernels run on the RNGD accelerator.](../assets/stack-dark.svg#only-dark)

Dependencies point down only. No layer calls up, and each layer below works without the layers above it.
A Rust caller can drive host serving directly, and a device kernel runs with no checkpoint at all.

## Terms

Every section below uses the terms in this section.
Read them first.

### Memory states

The type parameter of a tensor or model root names the memory it lives in, and the same weights move through three states.
Rust and Python use the same names; Python writes `host::Storage` as `host.Storage`.

| State | A root holds | Callable |
| --- | --- | --- |
| `host::Storage` | A validated load plan. No weight bytes are loaded. | No |
| `host::Dram` | Weights in kernel layout, in host memory | No |
| `device::Dram` | Weights in device HBM | Yes, a call runs on a device |

### Model taxonomy

Four orthogonal terms classify a model across code, registry, and docs.
Each term varies independently of the others.

| Term | Meaning | Examples | Owner |
| --- | --- | --- | --- |
| `model_kind` | Execution contract, one per public struct | `Decoder`, `CausalLM`, `Classifier`, `Vision`, `Audio`, `Diffusion` | `furiosa-opt-models`, `furiosa-opt-python` |
| `model_type` | Upstream model lineage (`config.json:"model_type"`) | `qwen3`, `llama`, `mistral`, `gemma4`, `flux` | `furiosa-opt-kernels` |
| `architecture` | Upstream concrete class (`architectures` / `_class_name`) | `Qwen3ForCausalLM`, `ExaoneMoEForCausalLM`, `MiniMaxH3Pipeline` | `furiosa-opt-models` registry |
| `task` | Serving or benchmark workload | `text`, `embedding`, `reranking`, `audio`, `video` | Frontends, docs, CI |

## Boundaries

The three layers, caller first.
Each row owns what its responsibility column names and leaves the rest to the row below or beside it.

| Layer | Components | Responsibility | Public surface | Leaves to others |
| --- | --- | --- | --- | --- |
| Framework integrations | `furiosa-opt-vllm`, `furiosa-opt-sglang` | Serving loop, scheduling, KV block allocation and eviction, tokenization, sampling, HTTP and OpenAI API | Framework plugin interfaces | Device kernels, checkpoint packing, HBM layout |
| Host serving | `furiosa-opt-models` (Rust crate), `furiosa-opt-python` (PyO3 binding, `furiosa_opt_models` wheel) | Checkpoint loading, config validation, registry, memory lifecycle, KV cache, batch planning, model roots | `Checkpoint`, `Tensor<M>`, `Cache`, `Batch`, `Adapter<M>`, `Decoder`, `CausalLM`, `Classifier`, `Vision`, `Audio`, `Diffusion`, `new`, `spec`, `to_host`, `to_device`, `replace`, `overwrite`, and their `.pyi` stubs | Device vISA, request scheduling, cache block allocation, sampling, framework policy |
| Device kernels | `furiosa-opt-kernels` | Numerical ops, reusable modules, sized model trees, schedules | `Module<Args>` (the only public device trait), `Memory` | Checkpoint I/O, host staging, registry, batching, serving |

## 1. Framework integrations

Components: `furiosa-opt-vllm` and `furiosa-opt-sglang`.

### Responsibility

Adapt a serving framework's host to `furiosa_opt_models`.
The plugin owns the serving loop, scheduling, KV block allocation and eviction, tokenization, sampling, and the HTTP or OpenAI API.
Each plugin registers the RNGD platform with its framework.

### Public surface and contracts

- **Plugin interfaces:** the framework's own platform and model-runner hooks. Each plugin installs `furiosa_opt_models` as a dependency.
- **Call path:** a framework request becomes a `Batch` of device tensors, and the plugin calls the host serving `forward` ([Execution contracts](#execution-contracts)).
- **Model choice:** the plugin picks the root by what it needs of each row (tokens, hidden values or scores) and passes the checkpoint and its options, and the host chooses the model ([Registry and pre-weight sizing](#registry-and-pre-weight-sizing)).

### Invariants

- A plugin crosses one boundary only: the `furiosa_opt_models` Python package.
- A plugin never touches device kernels, checkpoint packing, or HBM layout.
- Framework policy stays in the plugin, so `furiosa-opt-models` carries no scheduler, sampler or speculative drafting.
- The plugin keeps the `Device` for as long as anything lies on it. No root, tensor, cache or buffer holds one.

## 2. Host serving

Components: `furiosa-opt-models`, which runs `furiosa-opt-kernels` trees from the host, and `furiosa-opt-python`, its 1:1 Python binding.
The host runs one device launch at a time and moves weights across the three [memory states](#memory-states).

### Responsibility

Open a checkpoint, validate its config, choose a model, load its weights into device memory, and submit its calls.
Batch planning and root wiring belong here too.

### Public surface and contracts

#### Checkpoint and two-stage loading

- **Checkpoint** is plain data, JSON documents under their Hugging Face file names and named stored tensors, that names no architecture. `open` composes `checkpoint::configs`, which opens no weight file, with `checkpoint::tensors`, and a caller may build one from tensors already in memory.
  A directory is one model (`.safetensors` beside `config.json`) or a pipeline (`model_index.json` naming a folder per component, whose tensor names take the folder path as a prefix).
  No weight bytes are read until a load converts and stages them ([`store.rs`](https://github.com/furiosa-ai/furiosa-opt-models/blob/{{ git.commit }}/crates/furiosa-opt-models/src/checkpoint/store.rs)).
- **Stage 1, `checkpoint::Load`** maps a checkpoint to the weight tree of a `host::Storage` root. It checks each tensor's name, dtype and shape and records how the leaf reads it, failing with `Error` ([Weights and loading](../develop/compose.md#weights-and-loading)).
- **Stage 2, `checkpoint::Transfer`** moves and patches leaves between `host::Storage`, `host::Dram`, and `device::Dram`. Reading a leaf from storage converts it to its kernel layout (packing, sharding, tied storage, stacked layer backings, and online quantization).
  Both traits are crate-internal.

#### Registry and pre-weight sizing

- **Single source of truth:** every upstream architecture appears once, with its compiled implementations or an explicit refusal ([The model registry](../develop/compose.md#the-model-registry)).
- **Pre-weight sizing:** a root's `new` fixes the exact chip count and a `cache::Spec` for each cache its calls take while HBM is still empty.
  A spec gives the entries that fit a memory budget (`fit`) and the most a cache can address (`capacity`), so callers can allocate caches before any weight is uploaded.
  `Cache::new` places a spec's layers back to back in one HBM allocation, paged or recurrent, so a kernel addresses every layer from the first at a constant stride.

#### Memory lifecycle

- **Transitions:** `to_host` and `to_device` are inherent methods that move already kernel-laid-out values losslessly between `host::Dram` and `device::Dram`.
- **Weight updates:** `replace` and `overwrite` take tensors by checkpoint name, without a config. `replace` builds a new handle and aliases untouched leaves zero-copy, so in-flight models never mutate.
  `overwrite` changes existing backings in place with zero extra HBM.
- **Runtime memory:** a `Tensor<M>` is a runtime dtype and shape over bytes in the memory `M` names. Cloning one shares its bytes, and so does slicing its leading axis on a device; Python slices host tensors too.
  A page-locked host tensor slices without re-registration for offload and RDMA.

#### Execution contracts

- **Roots** describe their serving limits in `spec`, a classifier its label count too. Component views share backing storage zero-copy with their parent.
  Each root exposes an inherent `forward` that takes the device and self-contained call inputs and launches a compiled `#[device]` entry.
- **Batch:** a decoder call takes a flat `Batch` of `device::Dram` tensors and, per sequence, its cached positions, a `cache::Table` for each cache, and its LoRA adapter (`Adapter<M>`).
  Batch rules are checked on the host, and only compact request metadata is uploaded, so one launch derives per-layer attention context on device.
- **Async execution:** buffer dependencies order later launches without host stalls. A Rust `Tensor` copy between a host and a device is `Prepared` work: `.await` runs it, `.submit()` starts it as `Submitted`, and `.output(&mut target)` writes into an existing tensor.
  A Python copy starts at once. An allocating one returns its result, and in-place `out=` and batched ones return `Submitted`. `wait` and `done` of a handle or a `Dram` tensor observe the same work.
- **Host exports:** a `Tensor[host.Dram]` shares its memory over DLPack (`torch.from_dlpack`) and the buffer protocol (`memoryview`).
  While Python holds such an export, a transfer of that memory is refused with `BufferError`, so no DMA races the host's reads and writes.
- **Cache:** one `Cache` stores the layers of one `cache::Spec`: paged blocks of keys and values, or recurrent states. A hybrid model lists several specs, and a call takes one cache for each.
  A cache allocates its layers or shares tensors the framework owns (`from_layers`), and exposes them for offload and RDMA. Physical lane packing stays private.
- **Media and diffusion:** `Vision` and `Audio` validate domain inputs (`Image`, `Clip`) into hidden rows.
  `Diffusion` validates, stages, updates (`replace`, `overwrite`), and places a multi-component pipeline whose component views retain the shared owner.
  Every component's `forward` takes the device and `device::Dram` tensors and returns `device::Dram` tensors: a stateless `Denoiser` maps `Input` (`time`, `condition`, `Latent`) to `Output` and exposes `embed`, `blocks`, and `head` views; `Text` embeds device token IDs; and `Vae` decodes video or audio latents.
  The plugin adapts framework metadata, solver steps, and caching hooks over these primitives.

#### Python surface

The extension module of `furiosa-opt-python` is a 1:1 PyO3 projection of `furiosa-opt-models`.
The crate packages the `furiosa_opt_models` wheel and generates its `.pyi` stubs, and its bindings add no abstraction beyond the FFI boundary.
Python callers open a `Checkpoint`, validate a root by calling it on one, size and allocate `Cache`, move weights with `to_host` and `to_device`, and call `device.Dram` roots directly.

### Invariants

Each refusal happens at the earliest rung that can see it.

| Rung | Refused | When |
| --- | --- | --- |
| Type | Mismatched composition or invalid typed Python usage | Compile or type check |
| Construction | Unknown or unsupported architecture, options, or mismatched weights | `new`, `to_host`, `to_device` |
| Runtime | Wrong memory (`TypeError`), invalid input or aliased `overwrite` (`ValueError`), unsupported capability (`NotImplementedError`), or device or poison failure (`RuntimeError`) | Each call |

- Malformed files, byte-length mismatches, and duplicate tensor names are refused at open time.
- An unknown architecture fails as invalid, and a refused architecture fails as unsupported, both before any weight is read.
- `overwrite` refuses aliased handles and poisons the handle on a post-admission failure.

## 3. Device kernels

Components: `furiosa-opt-kernels`.

### Responsibility

Pure device computation: numerical ops, reusable modules, sized model trees, and schedules.
This layer has no checkpoint I/O, weight loading, host staging, serving, or Python dependency.

### Public surface and contracts

- **`Module<Args>`:** the only public device trait. Its `forward` takes the device and one `args` value, and its `TOPOLOGY` declares the chip and PE topology it compiles for ([The `Module` contract](../develop/compose.md#the-module-contract)).
- **`Memory`:** implemented by `Hbm` (device tensors), by borrowed `&X` (kernel execution), and by `Layered<N, X>`, which stacks `N` layers as a `StackedTensor`.
- **Module hierarchy:** `ops/` holds leaf operations, the scheduler's targets. `modules/` holds domain blocks such as `Attention`, `Residual`, and `Backbone`. `models/` holds only the implemented models: sized definitions that fix constants and compose modules. An upstream architecture without one is listed in the registry alone.
- **Execution order:** `models/decoder/tokenwise.rs` is crate-internal and holds the order a family runs its layers in ([Execution order](../develop/compose.md#execution-order)).
- **Offline scheduling:** `tools/furiosa-opt-scheduler` generates schedules below `Module::forward`, so a schedule change never alters a serving signature.
- **Launch boundary:** a kernel meets the host at the `#[device]` entry.

### Invariants

- Shapes, dtypes, and mappings are checked at compile time. There is no CPU fallback.
- Only leaf operations touch hardware ([Kinds of module](../develop/compose.md#kinds-of-module)).
- Modules own weights and never state, so one loaded tree serves any number of requests ([The `Module` contract](../develop/compose.md#the-module-contract)).

## End-to-end lifecycle

One model load and call, traced across the three layers. Every term used here is defined above.

1. **Open.** `Checkpoint::open` reads the directory's JSON documents and maps its tensors ([section 2](#checkpoint-and-two-stage-loading)). Malformed files and duplicate names are refused here, and no weight bytes are read.
2. **Validate and size.** The registry resolves the config to a `host::Storage` root with zero bytes loaded.
   The root fixes the chip count and cache specs while HBM is still empty.
3. **Allocate cache.** `Cache` reserves contiguous KV blocks in HBM, sized from step 2, before any weight arrives.
4. **Stream weights.** Each leaf moves from `host::Storage` to `device::Dram` through its kernel layout, one leaf at a time, with no host copy kept.
5. **Forward.** A call passes the device and a `Batch` of `device::Dram` tensors and launches the `#[device]` entry of the tree ([section 3](#3-device-kernels)).
   The call returns once the device accepts it, and buffer dependencies order later launches without host stalls.

## Enabling a model family

Compositions exist across model types, and a model runs once every layer below holds what it needs:

| Layer | Holds | Blocks when |
| --- | --- | --- |
| `ops/` | One kernel per operation | A leaf operation has no kernel |
| `modules/`, `models/` | Compositions, sized instances | No sized instance |
| Registry | Concrete implementations for each `architecture` | The `architecture` is refused |
| `furiosa-opt-models` | Root `model_kind` wiring for each implementation | The root wiring is missing |

An operation without a kernel is a typed contract whose `forward` is `todo!()`.
A model that uses it still compiles and loads, and its first launch fails with that operation's device panic.

[Models](../models/index.md) names the checkpoints that run.

## Measurement

The [model inventory](../models/inventory.json) feeds the [Models](../models/index.md) table and the checkpoints CI serves.
