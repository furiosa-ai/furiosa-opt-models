# Architecture

The three components between a checkpoint and a serving call, and which way dependencies point.
Each concept has one owner. For API details, see [Python reference](../reference/python.md) and [Model composition](../develop/compose.md).

## Boundaries

| Component | Responsibility | Public trait(s) | Key API surface | Leaves to others |
| --- | --- | --- | --- | --- |
| `furiosa-opt-kernels` (device kernels) | Pure device numerical ops, reusable modules, sized model trees, schedules, and hardware tile constants | `Module<Args>` (the only public device trait), `Memory` (`Hbm`, `&X`, `Layered<N, X>`, `StackedTensor`) | `ops/`, `modules/`, `models/`, `schedule/`, `specialize/`, `tensor/` | Checkpoint I/O, host staging, registry, batching, serving |
| `furiosa-opt-models` (host serving) and `furiosa-opt-python` (PyO3 binding, `furiosa_opt_models` wheel) | Checkpoint loading, config validation, registry, memory lifecycle, KV cache, batch planning, model roots, Python bindings and `.pyi` stubs | None at the crate root; `checkpoint::{Load, Tree}` are crate-internal | `Checkpoint`, `LoadError`, `Tensor<M>`, `Cache`, `Batch`, `Adapter<M>`, `Decoder`, `CausalLM`, `Classifier`, `Vision`, `Audio`, `Diffusion`, `to_host`, `to_hbm`, `replace`, `overwrite` | Device vISA, request scheduling, cache block allocation, sampling, framework policy |
| Framework integrations (`furiosa-opt-vllm`, `furiosa-opt-sglang`, `furiosa-opt-serve`) | Serving loop, scheduling, KV block allocation and eviction, tokenization, sampling, HTTP and OpenAI API | Framework plugin interfaces | Platform and model-runner adapters that call `furiosa_opt_models` | Device kernels, checkpoint packing, HBM layout |

No component reaches back up. Every public type in `furiosa-opt-models` serves standalone Rust frontends, C-ABI plugins, and Python framework adapters alike.

## 1. Device kernels (`furiosa-opt-kernels`)

Pure device computation. This component has no checkpoint I/O, weight loading, host staging, serving, or Python dependency.

- **Trait:** every device computation implements `furiosa_opt_kernels::Module<Args>`, whose `forward` takes the device and one `args` value ([The `Module` contract](../develop/compose.md#the-module-contract)).
- **Memory:** `Memory` is implemented by `Hbm` (device tensors), by borrowed `&X` for kernel execution, and by `Layered<N, X>`, which stacks `N` layers as a `StackedTensor`.
- **Modules:** `ops/` holds leaf operations, the scheduler's targets. `modules/` holds domain blocks such as `Attention`, `Residual`, and the layer stacks `Layers` and `Interleave`. `models/` holds sized model definitions that fix constants and bind an upstream architecture to those modules.
- **Schedules:** `schedule/` and `specialize/` hold tile constants and specialization. Offline schedule generation (`tools/furiosa-opt-scheduler`) sits strictly below `Module::forward`, so schedule changes never alter serving signatures.
- **Composition:** decoders run plain loops over layers and row tiles that meet only at attention ([Execution order](../develop/compose.md#execution-order)).
- **Checked:** shapes, dtypes, and mappings are verified at compile time with no CPU fallback.

Kernels are built bottom-up and meet the host at the `#[device]` launch boundary.

## 2. Host serving (`furiosa-opt-models`)

Executes `furiosa-opt-kernels` trees from the host, one device launch at a time, across `Storage`, `Host`, and `Hbm`.

### Checkpoint and loading

`checkpoint::Load` and `checkpoint::Tree` are crate-internal traits. They are not part of the crate's public surface.

- **Checkpoint:** maps a directory's tensors and config, or wraps in-memory `Tensor<Storage>` values, without choosing an architecture. A directory is one model (`.safetensors` beside `config.json`) or a pipeline (`model_index.json` naming a folder per component, whose tensor names take the folder path as a prefix). Malformed files, byte-length mismatches, and duplicate tensor names are refused at open time. No weight bytes are read until a load converts and stages them ([`checkpoint.rs`](https://github.com/furiosa-ai/furiosa-opt-models/blob/{{ git.commit }}/crates/furiosa-opt-models/src/checkpoint/checkpoint.rs)).
- **Load:** `checkpoint::Load` maps a checkpoint to `Storage`. It parses unstructured checkpoints into kernel layouts (packing, sharding, tied storage, stacked layer backings, and online quantization), failing with `LoadError` ([Weights and loading](../develop/compose.md#weights-and-loading)).
- **Tree:** `checkpoint::Tree` moves leaves between `Storage`, `Host`, and `Hbm`.

### Registry and pre-weight sizing

The registry resolves a checkpoint's config and caller options into a `Storage` root without opening a device or reading weights.

- **Single source of truth:** every upstream architecture appears once with its compiled implementations or an explicit refusal ([The model registry](../develop/compose.md#the-model-registry)).
- **Pre-weight sizing:** opening in `Storage` fixes the exact chip count and cache spec while HBM is still empty, so callers can allocate contiguous KV caches before uploading weights.
- **Early refusal:** unknown architectures fail as invalid, and refused architectures or unsupported choices fail as unsupported before any weight is read.

#### Model terms

Four orthogonal terms classify models across code, registry, and docs:

| Term | Meaning | Examples | Owner |
| --- | --- | --- | --- |
| `model_kind` | Execution contract (1:1 with public struct) | `Decoder`, `CausalLM`, `Classifier`, `Vision`, `Audio`, `Diffusion` | `furiosa-opt-models`, `furiosa-opt-python` |
| `model_type` | Upstream model lineage (`config.json:"model_type"`) | `qwen3`, `llama`, `deepseek_v4`, `gemma4`, `wan` | `furiosa-opt-kernels` |
| `architecture` | Upstream concrete class (`architectures` / `_class_name`) | `Qwen3ForCausalLM`, `ExaoneMoEForCausalLM`, `MiniMaxH3Pipeline` | `furiosa-opt-models` registry |
| `task` | Serving or benchmark workload | `text`, `embedding`, `reranking`, `audio`, `video` | Frontends, docs, CI |

### Memory lifecycle

- **Memory (`Storage` / `Host` / `Hbm`):** `Storage` holds a validated load plan with zero bytes loaded. `Host` holds kernel-laid-out shared weights and is not callable. `Hbm` executes calls on a device.
- **Memory transitions (`to_host` / `to_hbm`):** inherent methods on tensors and model roots move already kernel-laid-out values losslessly between `Host` and `Hbm`. They complement `checkpoint::Tree`.
- **Weight updates (`replace` vs. `overwrite`):** `replace` builds a new handle while aliasing untouched leaves zero-copy, never mutating in-flight models. `overwrite` mutates existing backings in place with zero extra HBM, refusing aliased handles and poisoning the handle on post-admission failure.
- **Runtime memory:** a thin wrapper over the runtime's `Device`, `HbmBuffer`, `HostBuffer`, and typed tensors. Contiguous page-locked `HostBuffer` arenas slice without re-registration for offload and RDMA. Views retain their allocations, and a device stays open while any buffer on it lives.

### Execution contracts

- **Roots:** every root owns its serving config directly. Component views share backing storage zero-copy with their parent. Each root exposes an inherent `forward` method taking self-contained call inputs and launches a compiled `#[device]` entry directly.
- **Batch:** decoder calls take a flat `Batch` of `Tensor<Hbm>` inputs with per-sequence history and LoRA adapter bindings (`Adapter<M>`). Rules are checked on the host, and only compact request metadata is uploaded, so one launch derives per-layer attention context on device.
- **Async execution:** buffer dependencies order subsequent launches without host stalls. In-place `out=` and batched transfers return `Submitted` for non-blocking polling.
- **Cache:** `Cache` exposes semantic pools, groups, layer buffers, and block slices for offload and RDMA. Physical lane packing stays private.
- **Media encoders and diffusion:** `Vision` and `Audio` validate domain inputs (`Image`, `Clip`) into hidden rows. `Diffusion` validates, stages, and places a multi-component pipeline whose component views retain the shared owner and device.

### Refusal rungs

| Rung | Refused | When |
| --- | --- | --- |
| Type | Mismatched composition or invalid typed Python usage | Compile or type check |
| Construction | Unknown or unsupported architecture, options, or mismatched weights | `open` / `to_host` / `to_hbm` |
| Runtime | Wrong memory (`TypeError`), invalid input or aliased `overwrite` (`ValueError`), unsupported capability (`NotImplementedError`), or device/poison failure (`RuntimeError`) | Each call |

## 3. Python surface and framework integrations

### `furiosa-opt-python`

`furiosa-opt-python` is a 1:1 PyO3 projection of `furiosa-opt-models`. It packages the `furiosa_opt_models` wheel and generates its `.pyi` stubs. It adds no abstractions beyond the FFI boundary.

Python callers open a `Checkpoint`, validate a root in `Storage`, size and allocate `Cache`, move weights with `to_host` / `to_hbm`, and call `Hbm` roots directly.

### Framework integrations

`furiosa-opt-vllm`, `furiosa-opt-sglang`, and `furiosa-opt-serve` adapt `furiosa_opt_models` to their hosts. They own the serving loop, scheduling, KV block allocation and eviction, tokenization, sampling, and the HTTP or OpenAI API. They leave device kernels, checkpoint packing, and HBM layout to the lower components.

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
