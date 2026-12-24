# Architecture

The layers between a checkpoint and a serving call, and which way dependencies point.
For API details, see [Python reference](../reference/python.md) and [Model composition](../develop/compose.md).

| Layer | Owns | Guarantees | Depends on |
| --- | --- | --- | --- |
| 1. Checkpoint | A directory's mapped tensors or in-memory tensors, and config | Malformed input refused before reading weights | SDK |
| 2. Registry | Upstream architecture and config to a `Storage` root | Exact chip count and cache spec known before HBM allocation | 1, 3 |
| 3. Kernels | Numerical ops, reusable modules, sized models | Compile-time shapes, dtypes, and mappings | SDK |
| 4. Models | Rust serving roots, memory transitions (`to_host` / `to_hbm`), inherent `forward`, `Cache` | Inputs and memory checked before a launch | 2, 3, 5 |
| 5. Runtime memory | Device allocations, pinned host arenas, and views | Freed with last view | Runtime |
| 6. Python surface | 1:1 PyO3 bindings, wheel packaging, and generated stubs | Deterministic memory and runtime checks | 4, 5 |

No layer reaches back up.

## Boundaries

| Owner | Owns | Leaves to others |
| --- | --- | --- |
| `furiosa-opt-kernels` | Pure device kernels: `Module<Args>`, leaf ops (`ops/`), reusable modules (`modules/`), sized models (`models/`), tensor vocabulary (`tensor/`), schedules (`schedule/`), specialization (`specialize/`) | Checkpoints, weight loading, registry, request batching, cache pools, serving |
| `furiosa-opt-models` | `Checkpoint`, weight loading (`checkpoint::{Load, Tree}`), model configs (`config/`), registry, memory (`Storage`, `Host`, `Hbm`), `Tensor<M>`, `Cache`, `Batch`, and launches of compiled `#[device]` entries | Python bindings, scheduling, block allocation, sampling, TeaCache/CFG policy |
| `furiosa-opt-python` | 1:1 PyO3 projection, wheel packaging, generated `.pyi` stubs | New abstractions beyond the FFI boundary |
| Integrations | Framework adapters (vLLM, SGLang) | Mathematics and device lifecycle |
| Framework | Scheduling, cache block assignment, sampling | Models and engine |

Every public type in `furiosa-opt-models` serves standalone Rust frontends, C-ABI plugins, and Python framework adapters alike.

### Composition and taxonomy

Every device computation implements one trait, `furiosa_opt_kernels::Module<Args>`, whose `forward` takes the device and one `args` value.
Kernels are built bottom-up and meet the host at the `#[device]` launch boundary:

- **Device kernels (`furiosa-opt-kernels`):** leaf operations in `ops/` implement `Module` over their operands, the scheduler's targets. Domain blocks in `modules/`, such as `Attention`, `Residual`, and the layer stacks `Layers` and `Interleave`, compose child modules. Sized model definitions in `models/` fix constants and bind an upstream architecture to those modules.
- **Host roots (`furiosa-opt-models`):** top-level roots register in `registry`, load weights with `checkpoint::{Load, Tree}`, manage memory and `Cache`, and expose inherent `forward` methods taking self-contained call inputs. Each root launches a compiled `#[device]` entry directly.

Four orthogonal terms classify models across code, registry, and docs:

| Term | Meaning | Examples | Owner |
| --- | --- | --- | --- |
| `model_kind` | Engine execution contract (1:1 with public struct) | `Decoder`, `CausalLM`, `Classifier`, `Vision`, `Audio`, `Diffusion` | `furiosa-opt-models`, `furiosa-opt-python` |
| `model_type` | Upstream model lineage (`config.json:"model_type"`) | `qwen3`, `llama`, `deepseek_v4`, `gemma4`, `wan` | `furiosa-opt-kernels` |
| `architecture` | Upstream concrete class (`architectures` / `_class_name`) | `Qwen3ForCausalLM`, `ExaoneMoEForCausalLM`, `MiniMaxH3Pipeline` | `furiosa-opt-models` registry |
| `task` | Serving or benchmark workload | `text`, `embedding`, `reranking`, `audio`, `video` | Frontends, docs, CI |

Every root owns its serving config directly; component views share backing storage zero-copy with their parent.

## 1. Checkpoint

Maps a directory's tensors and config, or wraps in-memory `Tensor<Storage>` values, without choosing an architecture.
A directory is one model (`.safetensors` beside `config.json`) or a pipeline (`model_index.json` naming a folder per component, whose tensor names take the folder path as a prefix).
Malformed files, byte-length mismatches, and duplicate tensor names are refused at open time; no weight bytes are read until a load converts and stages them ([`checkpoint.rs`](https://github.com/furiosa-ai/furiosa-opt-models/blob/{{ git.commit }}/crates/furiosa-opt-models/src/checkpoint/checkpoint.rs)).

## 2. Registry

Resolves a checkpoint's config and caller options into a `Storage` root without opening a device or reading weights.

- **Single source of truth:** every upstream architecture appears once with its compiled implementations or an explicit refusal ([The model registry](../develop/compose.md#the-model-registry)).
- **Pre-weight sizing:** opening in `Storage` fixes the exact chip count and cache spec while HBM is still empty, so callers can allocate contiguous KV caches before uploading weights.
- **Early refusal:** unknown architectures fail as invalid, and refused architectures or unsupported choices fail as unsupported before any weight is read.

## 3. Kernels crate

Pure device computation: `Module<Args>` implementations and weight-tree types parameterized over `Memory`, with no checkpoint I/O, weight loading, host staging, serving, or Python dependencies.

- **Modules:** `ops/`, `modules/`, and `models/` implement `Module<Args>` under one trait ([The `Module` contract](../develop/compose.md#the-module-contract)).
- **Memory:** `Memory` is implemented by `Hbm` (device tensors), by borrowed `&X` for kernel execution, and by `Layered<N, X>`, which stacks `N` layers as a `StackedTensor`.
- **Execution order and scheduler seam:** decoders run plain loops over layers and row tiles that meet only at attention ([Execution order](../develop/compose.md#execution-order)). Offline schedule generation (`tools/furiosa-opt-scheduler`) sits strictly below `Module::forward`, so schedule changes never alter serving signatures.
- **Checked:** shapes, dtypes, and mappings are verified at compile time with no CPU fallback.

## 4. Models host composition

Executes `furiosa-opt-kernels` trees from the host, one device launch at a time, across `Storage`, `Host`, and `Hbm`.

- **Data movement (`checkpoint::Load` and `checkpoint::Tree`):** crate-internal traits parse unstructured checkpoints into kernel layouts (packing, sharding, tied storage, stacked layer backings, and online quantization), failing with `LoadError` ([Weights and loading](../develop/compose.md#weights-and-loading)). `Load` maps a checkpoint to `Storage`; `Tree` moves leaves between `Storage`, `Host`, and `Hbm`.
- **Memory (`Storage` / `Host` / `Hbm`):** `Storage` holds a validated load plan with zero bytes loaded; `Host` holds kernel-laid-out shared weights and is not callable; `Hbm` executes calls on a device. Separate `Weights` wrappers are removed so model trees share one ownership model.
- **Memory transitions (`to_host` / `to_hbm`):** inherent methods on tensors and model roots complement `checkpoint::Tree` by moving already kernel-laid-out values losslessly between `Host` and `Hbm`.
- **Weight updates (`replace` vs. `overwrite`):** `replace` builds a new handle while aliasing untouched leaves zero-copy, never mutating in-flight models; `overwrite` mutates existing backings in place with zero extra HBM, refusing aliased handles and poisoning the handle on post-admission failure.
- **Async execution and `Tensor<Hbm>`-only `Batch`:** decoder calls take a flat `Batch` of `Tensor<Hbm>` inputs with per-sequence history and LoRA adapter bindings, checking rules on host and uploading only compact request metadata so one launch derives per-layer attention context on device. Buffer dependencies order subsequent launches without host stalls; in-place `out=` and batched transfers return `Submitted` for non-blocking polling.
- **Private cache packing:** `Cache` exposes semantic pools, groups, layer buffers, and block slices for offload and RDMA while keeping physical lane packing private.
- **Media encoders and diffusion:** `Vision` and `Audio` validate domain inputs (`Image`, `Clip`) into hidden rows; `Diffusion` validates, stages, and places a multi-component pipeline whose component views retain the shared owner and device.

## 5. Runtime memory

Thin wrapper over the runtime's `Device`, `HbmBuffer`, `HostBuffer`, and typed tensors.
Contiguous page-locked `HostBuffer` arenas slice without re-registration for offload and RDMA.
Views retain their allocations, and a device stays open while any buffer on it lives.

## 6. Python surface

`furiosa-opt-python` projects `furiosa-opt-models` 1:1 to Python and owns wheel packaging and generated `.pyi` stubs.
Callers open a `Checkpoint`, validate a root in `Storage`, size and allocate `Cache`, move weights with `to_host` / `to_hbm`, and call `Hbm` roots directly.

| Rung | Refused | When |
| --- | --- | --- |
| Type | Mismatched composition or invalid typed Python usage | Engine compile / type check |
| Construction | Unknown or unsupported architecture, options, or mismatched weights | `open` / `to_host` / `to_hbm` |
| Runtime | Wrong memory (`TypeError`), invalid input or aliased `overwrite` (`ValueError`), unsupported capability (`NotImplementedError`), or device/poison failure (`RuntimeError`) | Each call |

## Enabling a model family

Compositions exist across model types, and a model runs once every layer below holds what it needs:

| Layer | Holds | Blocks when |
| --- | --- | --- |
| `ops/` | One kernel per operation | A leaf operation has no kernel |
| `modules/`, `models/` | Compositions, sized instances | No sized instance |
| Registry | Concrete implementations for each `architecture` | The `architecture` is refused |
| Engine | Root `model_kind` wiring for each implementation | The root wiring is missing |

An operation without a kernel is a typed contract whose `forward` is `todo!()`.
A model that uses it still compiles and loads, and its first launch fails with that operation's device panic.

[Models](../models/index.md) names the checkpoints that run.

## Measurement

The [model inventory](../models/inventory.json) feeds the [Models](../models/index.md) table and the checkpoints CI serves.
