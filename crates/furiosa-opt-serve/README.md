# furiosa-opt-serve

`furiosa-opt-serve` is the Reference frontend over opt-engine's Rust APIs. Its public `ServeEngine` API owns model discovery, task dispatch, admission, scheduling, local data-parallel routing, and lifecycle; HTTP and CLI adapters call that same API directly.

“Bring Your Own Frontend” describes how applications use these engine APIs: they can choose `furiosa-opt-serve` or compose opt-engine into their own frontend. vLLM and SGLang provide peer frontends through thin Python adapters. The `furiosa-opt-serve` request path stays in Rust.

## Current support

The service runs on one host, with all required chips and model processes there and one process by default. Multi-host execution remains future work.

Decoder generation supports data-parallel replicas of registered single-chip decoders, without tensor or pipeline parallelism. The MiniMax H3 media pipeline has its own four-chip placement; it does not provide decoder pipeline parallelism.

Registered profiles cover text, image, audio, and video task inputs. The task catalog exposes generation, embedding, reranking, classification, standalone media encoding, and registered video generation when the selected model profile supports them.

## Run the service

Build and run the CLI from the workspace with a TOML configuration file:

```bash
cargo run -p furiosa-opt-serve -- serve --config furiosa-opt-serve.toml
```

The configuration selects a checkpoint alias and the NPU chips for its registered topology:

```toml
bind = "127.0.0.1:8000"

[[models]]
alias = "qwen3"
checkpoint = "/models/qwen3-0.6b"
chips = [0]
```

`cargo run -p furiosa-opt-serve -- --help` lists the `serve`, `bench`, and `inspect-model` commands. The public Rust configuration and service API are in [`config.rs`](src/config.rs) and [`lib.rs`](src/lib.rs).

## Request path

An HTTP handler or Rust caller creates a typed input, then the service validates the model and task, checks request limits, admits and schedules work, routes it to an execution group, and formats the completed result. The HTTP layer translates wire formats; the CLI parses arguments and formats the same Rust API results.

## Scheduling and cache

Each decoder group has an independent scheduler that mixes prompt prefill with token generation under a per-step token budget. It tracks prompt progress, chunks long prompts, preserves model-declared atomic media spans, and reserves a configurable share of each step for decode work.

The scheduler bounds live sequences, queued requests, queued prompt tokens, prefill chunk size, and total step tokens. Its decode profile selects the prefill/decode budget split; defaults and validation live in `SchedulerConfig`.

Data-parallel routing selects a healthy group using the configured policy and retains each request's route lease through completion. The frontend carries opaque cache leases and reuses only completed page-aligned prefixes; opt-engine provides physical page storage and model execution.

## Tasks and media

Each model profile declares the supported task, output, modalities, checkpoint constraints, and executable topology. The media path accepts typed image, audio, and video values, applies bounded preprocessing, and rejects unsupported model combinations before device execution.

The OpenAI-compatible API preserves its documented request and response fields, and unsupported fields fail validation. Native Rust task methods expose typed inputs for model-specific media and scoring.

## Interfaces and deployment

The HTTP API exposes task routes and operational endpoints, with authentication and resource limits configured for deployment.

| Interface | Routes or operations |
| --- | --- |
| Health and operations | `GET /health`, `GET /ready`, `GET /metrics` |
| Model discovery | `GET /v1/models` |
| Generation | `POST /v1/chat/completions`, `POST /v1/completions`, `POST /v1/native/generate` |
| Embedding and scoring | `POST /v1/embeddings`, `POST /v1/rerank`, `POST /classify` |
| Media | `POST /v1/encode`, `POST /v1/videos/sync` |

Non-loopback HTTP binds require an environment-backed API key. The server uses plain HTTP, so deployments terminate TLS at a trusted proxy; configured health and readiness routes bypass authentication, and metrics remain protected.

Request bodies, media downloads, queues, and processor work have configured bounds. Readiness becomes true only after required model groups, weights, processors, and cache pools are usable.

## Design choices

`furiosa-opt-serve` owns scheduling, sampling policy, cache policy, task classification, processing, and wire adapters while calling opt-engine's shared model execution, sampling, and embedding APIs. Typed output readback and media uploads remain in the frontend and use the engine's buffer and media constructors.

| Concern | Prior art | Frontend choice |
| --- | --- | --- |
| Scheduling | vLLM V1 assigns a per-step token budget and tracks computed prompt tokens. | Use one progress model for chunked prefill and decode; keep request scheduling in `furiosa-opt-serve`. |
| Prefix reuse | SGLang aligns radix-cache reuse to complete pages and namespaces equivalent token prefixes. | Reuse only completed page-aligned prefixes inside a model/runtime namespace. |
| Multimodal input | OpenAI message formats carry typed image, audio, and video content. | Convert inputs to bounded typed media before model execution; apply profile-specific capabilities. |
| Parallelism | Model execution declares concrete supported topologies. | Use single-chip decoder replicas and the separate MiniMax H3 media-pipeline placement. |

## Implementation references

The model inventory and serving-profile manifest define pinned checkpoint metadata and required profiles. The capability report is generated from those inputs and the compiled Rust registry; the integration suite compares it with the same sources.

- [Model inventory](../../docs/models/inventory.json)
- [Serving profiles](../../docs/models/serving-profiles.json)
- [Derived capability report](../../docs/models/serving-capability-matrix.json)
- [Cross-frontend Rust and Python boundary](../../docs/engine/frontends.md)
- [Request scheduler](src/scheduling/scheduler.rs)
- [Data-parallel router](src/scheduling/router.rs)
- [Task execution boundary](src/execution/mod.rs)
- [HTTP routes](src/api/http/mod.rs)
- [OpenAI request and response mapping](src/api/openai/mod.rs)
