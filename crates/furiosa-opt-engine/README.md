# furiosa-opt-engine

[![furiosa-opt-engine's Rust API](https://img.shields.io/badge/furiosa--opt--engine-Rust_API-orange)](https://developer.furiosa.ai/furiosa-opt-models/reference/engine/#rust-api) [![furiosa-opt-engine's Python API](https://img.shields.io/badge/furiosa--opt--engine-Python_API-blue)](https://developer.furiosa.ai/furiosa-opt-models/reference/engine/#python-api)

Load furiosa-opt-models checkpoints onto RNGD and execute model calls while the frontend chooses requests and assigns cache blocks.
The Rust engine provides model execution, shared token sampling, and embedding finalization.
`furiosa-opt-serve` calls those Rust APIs directly; vLLM and SGLang use batched PyO3 calls for
the decoder bridge and embedding finalization.
The [frontend guide](../../docs/engine/frontends.md) documents the scheduled-batch call
units, planning rules, result type, and call contract. The lower-level `Decoder.forward` accepts
`decoder.Request` records, a `decoder.Cache`, and optional adapters for callers that already have
their requests planned.

- [Installation](https://developer.furiosa.ai/furiosa-opt-models/getting-started/installation/): each frontend plugin installs the `furiosa_opt_engine` Python package as a dependency.
- [Using the engine](https://developer.furiosa.ai/furiosa-opt-models/engine/python/)
- [Architecture](https://developer.furiosa.ai/furiosa-opt-models/design/architecture/#4-engine-host-composition): why the engine is shaped this way.

To add a model, follow [Adding a model](https://developer.furiosa.ai/furiosa-opt-models/develop/add-model/).
