# furiosa-opt-serve

`furiosa-opt-serve` is a reference frontend for furiosa-opt-engine's Rust APIs. You can use it to serve a model or bring your own frontend over the same engine, as vLLM and SGLang do through Python adapters.

Its public `ServeEngine` API owns model discovery, task dispatch, admission, scheduling, local data-parallel routing, and lifecycle. HTTP and CLI adapters call that API directly.

## Current support

The service runs on one host, with all required chips and model processes there and one process by default. Multi-host execution remains future work.

Decoder generation supports greedy text output and data-parallel replicas of registered single-chip token-output decoders with paged KV caches, without tensor or pipeline parallelism. Non-default sampling controls, constrained generation, and logprob requests are rejected. Pooled embedding serving and decoder media-feature overrides are unavailable. The frontend selects default engine decoder options; quantization overrides, LoRA, and batch invariance are not exposed. The MiniMax H3 media pipeline has its own four-chip placement; it does not provide decoder pipeline parallelism.

The [model inventory](../../docs/models/inventory.json) defines pinned checkpoints. The serving configuration declares task profiles, and `inspect` checks each configured checkpoint against opt-engine.

## Run the service

Build and run the CLI from the workspace with a TOML configuration file:

```bash
cargo run -p furiosa-opt-serve -- --config furiosa-opt-serve.toml
```

The configuration selects a checkpoint alias and the NPU chips for its registered topology:

```toml
bind = "127.0.0.1:8000"

[[models]]
alias = "qwen3"
checkpoint = "/models/qwen3-0.6b"
chips = [0]
```

`furiosa-opt-serve` starts the server without a subcommand. `furiosa-opt-serve --help` lists server options and the `bench` and `inspect` commands; `--version` prints the version. The global `--config` option also applies to both subcommands. The public Rust configuration and service API are in [`config.rs`](src/config.rs) and [`lib.rs`](src/lib.rs).

## Request path

An HTTP handler or Rust caller creates a typed input, then the service validates the model and task, checks request limits, admits and schedules work, routes it to an execution group, and formats the completed result. The OpenAI module owns protocol DTOs and task handlers; native HTTP owns generation/encoding wire formats and operational routes. The HTTP layer translates wire formats; the CLI parses arguments and formats the same Rust API results. The `request` module owns task payloads and routing metadata. `config` and `profiles` own declarative limits and model profiles; `ports` defines executor contracts independently of their implementations. Preprocessing consumes resolved checkpoint files, and media orchestration depends on execution for model loading and readback.

The source boundaries follow the request's transformation and resource ownership:

| Responsibility | Owning files | Central contracts |
| --- | --- | --- |
| Configuration and model profiles | `config.rs`, `profiles.rs` | `ServeConfig`, `ModelConfig`, `SchedulerConfig`, `ScoringTaskProfile` |
| Typed service inputs and outputs | `request/` | `ServiceRequest`, `GenerateInput`, `GenerationEvent`, task results |
| Executor contracts | `ports.rs` | Generation, scoring, encoding, and video executor traits |
| Composition and orchestration | `service/` | `ServeEngine`, builder, executor registry, dispatch, inspection, benchmark |
| Wire protocols | `api/http/`, `api/openai/` | HTTP server, native handlers, OpenAI DTOs, collection and streaming |
| Input preparation | `preprocessing/` | `Processor`, Gemma4 media processor, prepared media and token spans |
| Admission and scheduling | `scheduling/` | Input preflight, `Scheduler`, `DpRouter`, route leases |
| Accepted decoder work | `execution/`, `execution/group/` | `EngineExecutor`, worker state, generation/score execution, stop matching |
| Cache leases and reuse | `execution/cache/` | `PagedCache`, sequence leases, prefix index, page pools |
| Concrete model execution | `execution/model/` | Decoder load/step/cache, `media_encoding` load/upload/readback, H3 pipeline/layout |
| Media orchestration and packaging | `media/` | Encoding/video workers, URL fetching, H3 denoising schedule and MP4 packaging |

`checkpoint.rs` owns resolved model identity, `topology.rs` and `placement.rs` own logical and physical placement, and `devices.rs` owns the preopened-device handoff. `origins.rs` owns remote-origin policy. `lifecycle.rs`, `metrics.rs`, and `error.rs` provide shared cancellation, observation, and error contracts; transports and implementations consume them.

## Scheduling and cache

Each decoder group has an independent scheduler that mixes prompt prefill with token generation under a per-step token budget. It tracks prompt progress, chunks long prompts, preserves model-declared atomic media spans, and reserves a configurable share of each step for decode work.

The scheduler bounds live sequences, queued requests, queued prompt tokens, prefill chunk size, and total step tokens. Its decode profile selects the prefill/decode budget split; defaults and validation live in `SchedulerConfig`.

Data-parallel routing selects a healthy group using the configured policy and retains each request's route lease through completion. The frontend carries opaque cache leases and reuses only completed page-aligned prefixes; opt-engine provides physical page storage and model execution.

## Tasks and media

The execution adapter validates each request against the selected model profile before allocating device operands. Text generation uses device-selected tokens; standalone media encoding and the MiniMax H3 pipeline use opt-engine's existing media APIs. Gemma4 preprocessing is owned by `preprocessing::gemma4`. The `media::h3` module owns H3's worker and schedule, while `execution::model` owns its engine load/readback and latent geometry; `media::video` packages model-independent video and stereo audio as MP4. Decoder prompts requiring image, audio, or video feature overrides are rejected.

## Interfaces and deployment

The HTTP API exposes task routes and operational endpoints, while native Rust task methods accept typed inputs for media and scoring. The embeddings route remains present and returns an unsupported-task error. Authentication and resource limits are configured for deployment.

| Interface | Routes or operations |
| --- | --- |
| Health and operations | `GET /health`, `GET /ready`, `GET /metrics` |
| Model discovery | `GET /v1/models` |
| Generation | `POST /v1/chat/completions`, `POST /v1/completions`, `POST /v1/native/generate` |
| Scoring | `POST /v1/rerank`, `POST /classify` |
| Media | `POST /v1/encode`, `POST /v1/videos/sync` |

The OpenAI-compatible API preserves its documented request and response fields, and unsupported fields fail validation.

Non-loopback HTTP binds require an environment-backed API key. The server uses plain HTTP, so deployments terminate TLS at a trusted proxy; configured health and readiness routes bypass authentication, and metrics remain protected.

Request bodies, media downloads, queues, and processor work have configured bounds. Readiness requires usable model groups, weights, processors, and cache pools, and an engine accepting new requests. Shutdown stops admission and marks the service unready before draining existing work.

## Design choices

The frontend follows established scheduling, prefix-cache, and media conventions while executing models through opt-engine's shared APIs.

| Concern | Prior art | Frontend choice |
| --- | --- | --- |
| Scheduling | vLLM V1 assigns a per-step token budget and tracks computed prompt tokens. | Use one progress model for chunked prefill and decode; keep request scheduling in `furiosa-opt-serve`. |
| Prefix reuse | SGLang aligns radix-cache reuse to complete pages and namespaces equivalent token prefixes. | Reuse only completed page-aligned prefixes inside a model/runtime namespace. |
| Multimodal input | OpenAI message formats carry typed image, audio, and video content. | Convert inputs to bounded typed media before model execution; apply profile-specific capabilities. |
| Parallelism | Model execution declares concrete supported topologies. | Use single-chip decoder replicas and the separate MiniMax H3 media-pipeline placement. |

## Implementation references

The model inventory owns checkpoint metadata; the processor, score-task, and H3 integration tests cover their concrete serving contracts. Use `ServeEngine::inspect_config` or `inspect` to inspect configured checkpoints.

NPU integration tests join opt-models' shared reservation queue for their configured chip placements. The queue returns open devices, which `ServeEngineBuilder::with_devices` transfers to the execution loaders without reopening them; serving tests need no exclusive nextest override. Production device opening retains its fail-fast behavior.

- [Model inventory](../../docs/models/inventory.json)
- [Processor fixtures](tests/serving_processor_fixtures.json)
- [Score task integration](tests/qwen3_score_profiles.rs)
- [H3 integration](tests/minimax_h3_video_generation.rs)
- [Cross-frontend Rust and Python boundary](../../docs/engine/frontends.md)
- [Request scheduler](src/scheduling/scheduler.rs)
- [Data-parallel router](src/scheduling/router.rs)
- [Task execution boundary](src/execution/mod.rs)
- [HTTP routes](src/api/http/mod.rs)
- [OpenAI request and response mapping](src/api/openai/mod.rs)
