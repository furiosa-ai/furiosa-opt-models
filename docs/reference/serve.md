# furiosa-opt-serve API

`furiosa-opt-serve` provides the HTTP server and CLI for the typed task API in [`furiosa-opt-engine`](models.md). The binary starts HTTP serving by default and also provides `bench` and `inspect` commands. The [crate guide](https://github.com/furiosa-ai/furiosa-opt-models/blob/{{ git.commit }}/crates/furiosa-opt-serve/README.md) covers installation, configuration, and deployment. The serving guide is the canonical source for supported features.

## Serving engine API

`furiosa-opt-engine` owns typed task requests, executor contracts, admission, scheduling, logical KV-cache state, and model lifecycle. The server uses that API to implement its HTTP routes.

| Interface | Canonical source |
| --- | --- |
| `EngineConfig`, scheduler limits, and model configuration | [config.rs](https://github.com/furiosa-ai/furiosa-opt-models/blob/{{ git.commit }}/crates/furiosa-opt-engine/src/config.rs) |
| `ServingEngine::new` and `ServingEngine::new_with_devices` | [engine/mod.rs](https://github.com/furiosa-ai/furiosa-opt-models/blob/{{ git.commit }}/crates/furiosa-opt-engine/src/engine/mod.rs) |
| Typed task methods and `shutdown` | [engine/dispatch.rs](https://github.com/furiosa-ai/furiosa-opt-models/blob/{{ git.commit }}/crates/furiosa-opt-engine/src/engine/dispatch.rs) |
| Model control | [engine/control.rs](https://github.com/furiosa-ai/furiosa-opt-models/blob/{{ git.commit }}/crates/furiosa-opt-engine/src/engine/control.rs) |
| Inspection and topology reports | [engine/inspection.rs](https://github.com/furiosa-ai/furiosa-opt-models/blob/{{ git.commit }}/crates/furiosa-opt-engine/src/engine/inspection.rs) |
| Benchmark plans and reports | [benchmark.rs](https://github.com/furiosa-ai/furiosa-opt-models/blob/{{ git.commit }}/crates/furiosa-opt-serve/src/benchmark.rs) |
| Typed requests, results, and routing metadata | [request/mod.rs](https://github.com/furiosa-ai/furiosa-opt-models/blob/{{ git.commit }}/crates/furiosa-opt-engine/src/request/mod.rs) |
| Text template rendering and tokenization | [text/processor.rs](https://github.com/furiosa-ai/furiosa-opt-models/blob/{{ git.commit }}/crates/furiosa-opt-serve/src/text/processor.rs) |
| Generated-token detokenization | [text/detokenizer.rs](https://github.com/furiosa-ai/furiosa-opt-models/blob/{{ git.commit }}/crates/furiosa-opt-serve/src/text/detokenizer.rs) |

`ServingEngine::new_with_devices(config, devices)` accepts preopened logical devices; each device may span multiple physical chips, and model loaders match devices by chip and PE placement. `ServingEngine::new` opens the configured placements through opt-models. Decoder groups use actors for batched scheduling and KV-cache ownership.

The [crate README](https://github.com/furiosa-ai/furiosa-opt-models/blob/{{ git.commit }}/crates/furiosa-opt-serve/README.md) owns deployment and HTTP/CLI guidance. These reference pages describe interfaces and options.

## OpenAI-compatible protocol

`POST /v1/responses` exposes stateless text generation with non-streaming and SSE responses through the engine's typed generation API. Its [supported fields and wire contract](https://github.com/furiosa-ai/furiosa-opt-models/blob/{{ git.commit }}/crates/furiosa-opt-serve/README.md#responses-api) require explicit `store: false` and reject unsupported protocol features before model admission. The adapter is in [protocol/responses](https://github.com/furiosa-ai/furiosa-opt-models/blob/{{ git.commit }}/crates/furiosa-opt-serve/src/protocol/responses/mod.rs).

## HTTP server

`serve(Arc<ServingEngine>, HttpServerConfig, ServeConfig)` takes an owned engine handle, binds the listener, authenticates requests, enforces HTTP body limits, exposes native and OpenAI-compatible routes, records transport metrics, and runs until a process shutdown signal or server exit. The caller can pass `Arc::clone(&engine)` to retain a handle for `engine.shutdown()` after `serve` returns, including on error. The CLI shuts down the engine and combines serving and shutdown errors. Its flat TOML layout is preserved; library callers configure HTTP and server text/protocol policy separately from `EngineConfig`.

| Interface | Canonical source |
| --- | --- |
| `HttpServerConfig`, including `bind`, `api_key_env`, and `max_request_bytes` | [http/config.rs](https://github.com/furiosa-ai/furiosa-opt-models/blob/{{ git.commit }}/crates/furiosa-opt-serve/src/http/config.rs) |
| `serve` | [http/server.rs](https://github.com/furiosa-ai/furiosa-opt-models/blob/{{ git.commit }}/crates/furiosa-opt-serve/src/http/server.rs) |
| HTTP routes | [http/routes.rs](https://github.com/furiosa-ai/furiosa-opt-models/blob/{{ git.commit }}/crates/furiosa-opt-serve/src/http/routes.rs) |
| Completions, Chat Completions, Responses, and task DTOs | [protocol/mod.rs](https://github.com/furiosa-ai/furiosa-opt-models/blob/{{ git.commit }}/crates/furiosa-opt-serve/src/protocol/mod.rs) |

A serving request can span several opt-models calls, and one call can batch several requests. opt-models defines model-call input, cache-table, and metadata contracts; `ServingEngine` owns request progress across calls. Pending calls retain input, metadata, and cache leases until accepted device work completes. Cancellation stops further scheduling; `ServingEngine::shutdown` closes admission and drains accepted work. See [the model API](models.md) for native model, device, metadata, and tensor lifetimes.
