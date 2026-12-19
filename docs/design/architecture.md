# Architecture

The layers between a checkpoint and a serving call, which way dependencies point, and the memory and execution contracts shared across Rust and Python.
For usage and authoring guides, see [Using the engine](../engine/python.md) and [Model composition](../develop/compose.md).

| Layer | Owns | Guarantees | Depends on |
| --- | --- | --- | --- |
| 1. Checkpoint | A directory's mapped tensors or in-memory `StorageTensor`s, and config | Malformed input refused before reading weights | SDK |
| 2. Registry | Upstream architecture and config to a `Storage`-tier root `model_kind` | Exact chips and `CacheSpec` known before HBM allocation | 1, 3 |
| 3. Models | Numerical ops, reusable modules, sized models, tensor vocabulary, `Load` | Compile-time shapes, dtypes, and mappings | 1, SDK |
| 4. Engine | Pure Rust `model_kind`s, memory-tier transitions, `AsyncModule`, `Transfer`, `Cache` | Requests and tiers checked before a launch | 2, 3, 5 |
| 5. Runtime memory | Device allocations, contiguous `HostBuffer` arenas, and views | Freed with last view | Runtime |
| 6. Python surface | 1:1 PyO3 projection of the engine, wheel packaging, and `.pyi` stubs | Deterministic tier and runtime checks | 4, 5 |

No layer reaches back up.

## Boundaries

| Owner | Owns | Leaves to others |
| --- | --- | --- |
| `furiosa-opt-models` | Numerical ops (`ops/`), reusable modules (`modules/`), sized models (`models/`), tensor vocabulary (`tensor/`), `Checkpoint` and `Load` (`load/`) | Registry, request batching, cache pools, residency policy, serving |
| `furiosa-opt-engine` | Pure Rust registry, three memory tiers (`Storage`, `Host`, `Hbm`), `AsyncModule` and `Transfer` handles, `Cache` storage and completion tracking, `model_kind` contracts | Python bindings, scheduling, block allocation policy, sampling, CFG or cache-skipping policy |
| `furiosa-opt-python` | 1:1 PyO3 bindings, `pyproject.toml`, generated `.pyi` stubs | New abstractions beyond the FFI boundary |
| Integrations | Framework conversions (vLLM, SGLang) | Mathematics and device lifecycle |
| Framework | Scheduling, cache block assignment, sampling | Models and engine |

Every public type and method in `furiosa-opt-engine` serves a standalone Rust frontend, a C-ABI plugin, and Python framework adapters alike.

### Taxonomy

Four orthogonal terms classify models across code, registry, and documentation:

| Term | Meaning | Examples | Owner |
| --- | --- | --- | --- |
| `model_kind` | Engine execution contract, 1:1 with a public API struct (`registry::Kind`) | Roots: `Decoder`, `CausalLM`, `Drafter`, `Classifier`, `encoder::Text`, `encoder::Vision`, `encoder::Audio`, `speech::Vocoder`, `speech::Speaker`, `speech::Codec`, `Diffusion`; children: `LmHead`, `Linear`, `Embedding`, `Layer`, `Denoiser`, `Vae` | `furiosa-opt-engine`, `furiosa-opt-python` |
| `model_type` | Upstream model lineage (`config.json:"model_type"`) | `qwen3`, `llama`, `deepseek_v4`, `gemma4`, `wan` | `furiosa-opt-models` |
| `architecture` | Upstream concrete class (`architectures` or `_class_name`) | `Qwen3ForCausalLM`, `ExaoneMoEForCausalLM`, `MiniMaxH3Pipeline` | `furiosa-opt-engine` registry |
| `task` | Serving or benchmark workload | `text`, `embedding`, `reranking`, `audio`, `video` | Frontends, docs, CI |

Only registered root `model_kind`s expose `open(&Checkpoint, Options)`.
Child handles are obtained from parent accessors and share backing storage zero-copy.

## 1. Checkpoint

Maps a directory's tensors and reads its config, or wraps pre-validated in-memory `StorageTensor`s via `Checkpoint::from_tensors`, and chooses no architecture.
A directory is one model (`.safetensors` files beside `config.json`) or a pipeline (`model_index.json` naming a folder per component, whose tensor names take the folder path as a prefix).
It refuses malformed files, byte-length mismatches, and duplicate tensor names.
Opening reads no weight bytes; `Checkpoint::tensor` hands out cloned `StorageTensor` handles sharing backing bytes, and loading converts and stages tensors on demand ([`checkpoint.rs`](https://github.com/furiosa-ai/furiosa-opt-models/blob/{{ git.commit }}/crates/furiosa-opt-models/src/load/checkpoint.rs)).

## 2. Registry

Resolves a checkpoint's config and caller `Options` into a root `model_kind` in the `Storage` tier without opening a device or reading weight bytes.

- **Single source of truth:** every upstream `architecture` appears once with its compiled implementations or an explicit refusal ([The model registry](../develop/compose.md#the-model-registry)).
- **Deterministic chip and cache resolution:** `Kind::<Storage>::open(&checkpoint, options)` fixes the compiled implementation and its exact chip count at `open()`. `config()` exposes exact `chips` and `CacheSpec` before any weight enters HBM, so callers can allocate contiguous multi-GB KV caches on clean HBM before calling `to_hbm`.
- **Early refusal:** unknown architectures fail as invalid, and refused architectures or unsupported choices fail as unsupported before any weight is read.

## 3. Models crate

Numerical functions over device tensors, the weight trees they read, and typed checkpoint loading, with no serving or Python knowledge.

- **Modules:** `ops/`, `modules/`, and `models/` hold plain `Module`s and leaf `Op`s composed by `Sequential`, `Then`, `Fork`, `Each`, `Layers`, and tuples under one calling convention ([The `Module` contract](../develop/compose.md#the-module-contract)).
- **Three symmetric memory tiers:** `tensor::memory` defines `Memory` over `Storage` (unloaded, zero bytes), `Host` (`Arc<HostTensor<D, m![{ C }, { S }]>>` for O(1) structural sharing), `Hbm` (`HbmTensor<D, C, S>`), and borrowed `&X`. Kernels execute on `T<&Hbm>`.
- **Loading (`Load`):** parses unstructured `Checkpoint` sources into typed kernel trees (multi-key packing, chip sharding, tied storage sharing, stacked layer backings, online quantization, config-derived tables) and converts trees between `Host` and `Hbm` ([Weights and loading](../develop/compose.md#weights-and-loading)).
- **Execution order:** a decoder runs as its schedule writes it, with plain loops over layers and row tiles that meet only at attention ([Execution order](../develop/compose.md#execution-order)).
- **Checked:** shapes, dtypes, and mappings are verified at compile time with no CPU fallback.

## 4. Engine host composition

Pure Rust serving layer that executes `furiosa-opt-models` trees one device launch at a time across three symmetric memory tiers.

- **Three tiers on every model and adapter:** `Storage` holds a validated load plan with zero weight bytes and exposes `config()`, `to_host`, and `to_hbm`. `Host` holds kernel-laid-out shared weights (`to_hbm`, `replace`) and is not callable. `Hbm` holds device storage and implements `AsyncModule::forward`, `to_host`, `replace`, and `update` (plus `Adapter::<Hbm>::alloc` and `overwrite` for zero-allocation hot-swap). Separate `Weights` wrappers and hidden residency state machines are avoided so model trees and adapters share one ownership model.
- **`Load` vs. `Transfer`:** `Load` (`furiosa-opt-models`) parses unstructured checkpoints into kernel layouts and fails with `LoadError`; `Transfer` (`furiosa-opt-engine`) moves already-laid-out bytes losslessly between tiers (`Host` and `Hbm`) in batched `device.pdma` calls and fails with `io::Error`.
- **Entry and async completion:** one `#[device]` entry, `forward`, launches any module ([The device entry](../develop/compose.md#the-device-entry)). HBM-producing calls (`AsyncModule::forward`, `to_hbm`) return `Submission<O>`, exposing `output()` immediately for device-queue chaining. Host-producing calls (`to_host`, telemetry readbacks) return `Pending<T>`, concealing host bytes until DMA completes. `Priority::Foreground` and `Priority::Bulk` lanes let decode and draft calls preempt background offload.
- **Pure-data configs and composable trees:** `Options` and `Config` structs carry plain public fields with no builder chains, and parent models never duplicate child configs (for example, `CausalLM` exposes `model()` and `lm_head()`; `Diffusion` exposes `text()`, named `experts()`, `config().boundary`, and `video()`/`audio()` `Vae` decoders, with optional `diffusion::Stages` so cache-skipping policy stays outside engine locks).
- **Unified `cache` and `Request` contracts:** `cache::Spec` exposes only semantic pools, groups (`layers` and cross-layer `aliases`), windows (`Full`, `Sliding`, `Chunked`, `Groups`), kinds (`Paged`, `Recurrent`, `Cross`, `Held`), and chip replication (`Copies::Every` vs. `Copies::One`), keeping physical lane packing private inside `Cache`. `Cache` owns its own launch completion state so dropping a caller's `Submission` never unlocks or wedges cache storage; `Cache::layer` and `Cache::lease` (returning a fenced `cache::Lease`) expose physical slices for offload and RDMA. `Request` carries 4 core fields (`blocks`, `cached`, `tokens`, `keep`) plus structured optional extensions (`adapter`, `attention`, `media`, `state`, `mirrors`).
- **Structural updates:** persistent `replace` builds a new tree while aliasing untouched leaves zero-copy (`Arc::clone` on `Host`, `HbmBuffer::alias` on `Hbm`) without mutating in-flight models; explicit in-place `update` writes into existing HBM backings only when exclusively owned.
- **No implicit tensor transfers:** operands and results stay on device; each decoder call checks requests on host and uploads only compact request history so the device derives per-layer attention context in one launch.

## 5. Runtime memory

A thin wrapper over the runtime's `Device`, `HbmBuffer`, `HostBuffer`, and typed tensors.
Contiguous page-locked `HostBuffer` arenas slice without extra registrations for offload and RDMA.
Views retain their allocations, so a slice stays valid after its source is dropped, and a device stays open while any buffer on it lives.

## 6. Python surface

`furiosa-opt-python` is a 1:1 PyO3 projection of `furiosa-opt-engine` and owns wheel packaging (`pyproject.toml`) and generated `.pyi` stubs.
A caller opens a `Checkpoint`, calls `Kind.open(checkpoint, ...)` to obtain a `Storage`-tier handle, inspects `config` to allocate a `Cache`, and transitions weights with `to_host` or `to_hbm(device)`.
Rust `Pending<T>` projects 1:1 to Python `Transfer[T]` (`.done()` and `.wait()`).
Every generic `model_kind` enforces its tier dynamically at every method boundary while `.pyi` `@typing.overload` signatures verify tier transitions statically.

| Rung | Refused | When |
| --- | --- | --- |
| Type | Mismatched composition or wrong tier in typed Python | Engine compile / static type check |
| Construction | Unknown or unsupported architecture, options, or mismatched weights | `open` / `to_host` / `to_hbm` |
| Runtime | Wrong tier (`TypeError`), invalid request or device mismatch (`ValueError`), unsupported capability (`NotImplementedError`), or device failure (`RuntimeError`) | Each call |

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
