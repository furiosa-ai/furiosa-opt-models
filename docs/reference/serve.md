# furiosa-opt-serve API

`furiosa-opt-serve` exposes a Rust service API over [furiosa-opt-engine](engine.md). Its public exports are defined in [lib.rs](https://github.com/furiosa-ai/furiosa-opt-models/blob/{{ git.commit }}/crates/furiosa-opt-serve/src/lib.rs); the source links below provide the method signatures.

## Rust service interface

The service accepts typed requests, executes configured models, and retains scheduling and lifecycle state behind `ServeEngine`. It configures default decoder options and accepts single-chip, paged-cache decoder replicas; engine features such as quantization overrides, LoRA, batch invariance, pooled embeddings, and decoder TP/PP are not exposed. Unsupported requests fail explicitly. H3 reports a fixed four-chip placement rather than a decoder TP/PP topology.

| Interface | Canonical source |
| --- | --- |
| `ServeConfig`, scheduler limits, and model configuration | [config.rs](https://github.com/furiosa-ai/furiosa-opt-models/blob/{{ git.commit }}/crates/furiosa-opt-serve/src/config.rs) |
| Task profiles | [profiles.rs](https://github.com/furiosa-ai/furiosa-opt-models/blob/{{ git.commit }}/crates/furiosa-opt-serve/src/profiles.rs) |
| `ServeEngine::builder`, `with_devices`, and `build` | [service/builder.rs](https://github.com/furiosa-ai/furiosa-opt-models/blob/{{ git.commit }}/crates/furiosa-opt-serve/src/service/builder.rs) |
| Task methods and `shutdown` | [service/dispatch.rs](https://github.com/furiosa-ai/furiosa-opt-models/blob/{{ git.commit }}/crates/furiosa-opt-serve/src/service/dispatch.rs) |
| `inspect_config` and `inspect` | [service/inspection.rs](https://github.com/furiosa-ai/furiosa-opt-models/blob/{{ git.commit }}/crates/furiosa-opt-serve/src/service/inspection.rs) |
| `benchmark` and benchmark plans/results | [service/benchmark.rs](https://github.com/furiosa-ai/furiosa-opt-models/blob/{{ git.commit }}/crates/furiosa-opt-serve/src/service/benchmark.rs) |
| HTTP `serve` entry point | [api/http/server.rs](https://github.com/furiosa-ai/furiosa-opt-models/blob/{{ git.commit }}/crates/furiosa-opt-serve/src/api/http/server.rs) |
| Requests, results, and routing metadata | [request/mod.rs](https://github.com/furiosa-ai/furiosa-opt-models/blob/{{ git.commit }}/crates/furiosa-opt-serve/src/request/mod.rs) |

Callers can transfer preopened devices with `ServeEngineBuilder::with_devices`; loaders consume them by exact chip and PE placement. The default builder opens devices through opt-engine's runtime.

The [crate README](https://github.com/furiosa-ai/furiosa-opt-models/blob/{{ git.commit }}/crates/furiosa-opt-serve/README.md) owns deployment, HTTP/CLI interfaces, and architecture guidance. [Serving](../serving/index.md) owns frontend feature availability; these reference pages describe interfaces and options.
