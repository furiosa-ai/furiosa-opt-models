# furiosa-opt-serve API

`furiosa-opt-serve` supplies a Rust library and a CLI binary over [furiosa-opt-models](models.md). The binary serves by default and offers `bench` and `inspect` subcommands. Applications can call `ServingEngine` typed task methods directly, write HTTP/gRPC handlers that call them, or run the bundled `serve` function. The [crate guide](https://github.com/furiosa-ai/furiosa-opt-models/blob/{{ git.commit }}/crates/furiosa-opt-serve/README.md#install-the-binary) covers release installation and both usage forms. Public exports are defined in [lib.rs](https://github.com/furiosa-ai/furiosa-opt-models/blob/{{ git.commit }}/crates/furiosa-opt-serve/src/lib.rs); the source links below provide the method signatures. The [serving guide](../serving/index.md) is the canonical source for supported features.

## Rust serving-engine interface

The serving engine accepts typed requests, executes configured models, and retains scheduling and lifecycle state behind `ServingEngine`.

| Interface | Canonical source |
| --- | --- |
| `ServingEngineConfig`, scheduler limits, and model configuration | [config.rs](https://github.com/furiosa-ai/furiosa-opt-models/blob/{{ git.commit }}/crates/furiosa-opt-serve/src/config.rs) |
| Task profiles | [profiles.rs](https://github.com/furiosa-ai/furiosa-opt-models/blob/{{ git.commit }}/crates/furiosa-opt-serve/src/profiles.rs) |
| `ServingEngine::new` and `new_with_devices` | [engine/mod.rs](https://github.com/furiosa-ai/furiosa-opt-models/blob/{{ git.commit }}/crates/furiosa-opt-serve/src/engine/mod.rs) |
| Task methods and `shutdown` | [engine/dispatch.rs](https://github.com/furiosa-ai/furiosa-opt-models/blob/{{ git.commit }}/crates/furiosa-opt-serve/src/engine/dispatch.rs) |
| `control` for adapter and model management | [engine/control.rs](https://github.com/furiosa-ai/furiosa-opt-models/blob/{{ git.commit }}/crates/furiosa-opt-serve/src/engine/control.rs) |
| `inspect_config` and `inspect` | [engine/inspection.rs](https://github.com/furiosa-ai/furiosa-opt-models/blob/{{ git.commit }}/crates/furiosa-opt-serve/src/engine/inspection.rs) |
| `benchmark` and benchmark plans/results | [engine/benchmark.rs](https://github.com/furiosa-ai/furiosa-opt-models/blob/{{ git.commit }}/crates/furiosa-opt-serve/src/engine/benchmark.rs) |
| Requests, results, and routing metadata | [request/mod.rs](https://github.com/furiosa-ai/furiosa-opt-models/blob/{{ git.commit }}/crates/furiosa-opt-serve/src/request/mod.rs) |

Callers can transfer preopened logical devices with `ServingEngine::new_with_devices(config, Some(devices))`; each device may span multiple physical chips and loaders match devices by chip and PE placement. `new_with_devices(config, None)` and `ServingEngine::new` open devices through opt-models's runtime. HTTP handlers call the public typed engine API; decoder groups use actors for batched scheduling and KV-cache ownership.

The [crate README](https://github.com/furiosa-ai/furiosa-opt-models/blob/{{ git.commit }}/crates/furiosa-opt-serve/README.md) owns deployment, HTTP/CLI interfaces, and architecture guidance. [Serving](../serving/index.md) owns serving-engine feature availability; these reference pages describe interfaces and options.

`POST /v1/responses` exposes stateless text generation with non-streaming and SSE responses through the existing service API. Its [supported fields and wire contract](https://github.com/furiosa-ai/furiosa-opt-models/blob/{{ git.commit }}/crates/furiosa-opt-serve/README.md#responses-api) require explicit `store: false` and reject unsupported protocol features before model admission. The adapter is defined in [responses/mod.rs](https://github.com/furiosa-ai/furiosa-opt-models/blob/{{ git.commit }}/crates/furiosa-opt-serve/src/api/openai/responses/mod.rs).

`inspect_config` is asynchronous: await it to resolve pinned Hub or local checkpoints and validate native model roots without loading them onto devices. Downloads use the caller’s Tokio runtime; filesystem/model parsing runs in blocking tasks. `inspect` reports the same model metadata, configured checkpoint revision, and supported tasks of actual registered executors. The service keeps no separate native model registry or capability manifest. Model windows, row limits, and prompt slots come from native decoder specifications; typed request limits remain serving-engine configuration.

## HTTP server interface

`serve(engine, config)` takes an owned `Arc<ServingEngine>`, binds the listener, authenticates requests, enforces HTTP body limits, exposes native and OpenAI routes, records transport metrics, and runs until a process shutdown signal or server exit. The caller should pass `Arc::clone(&engine)` when it must retain the engine for `engine.shutdown()` after `serve` returns, including on error. The CLI performs this shutdown and combines serving and shutdown errors. The CLI preserves its flat TOML layout; library callers keep HTTP settings out of `ServingEngineConfig`.

| Interface | Canonical source |
| --- | --- |
| `HttpServerConfig`, including `bind`, `api_key_env`, and `max_request_bytes` | [api/http/config.rs](https://github.com/furiosa-ai/furiosa-opt-models/blob/{{ git.commit }}/crates/furiosa-opt-serve/src/api/http/config.rs) |
| `serve` | [api/http/server.rs](https://github.com/furiosa-ai/furiosa-opt-models/blob/{{ git.commit }}/crates/furiosa-opt-serve/src/api/http/server.rs) |

A serving request can span several opt-models calls, and one call can batch several requests. opt-models defines the model-call input, cache-table, and metadata contracts; the serving engine owns request progress across calls. Pending calls retain input/metadata and cache leases until accepted device work completes before reuse. Cancellation stops further scheduling; shutdown closes admission and drains accepted work. See [the model API](models.md) for native model, device, metadata and tensor lifetimes.
