# furiosa-opt-engine

`furiosa-opt-engine` is the transport- and codec-independent typed Rust task API. Its generation API accepts prompt token IDs and returns generated token IDs; it has no dependency on HTTP, OpenAI request/response schemas, text tokenizers, or media codecs. `furiosa-opt-serve` provides HTTP transport and media codecs around this API. The vLLM and SGLang plugins call `furiosa-opt-models` through Python and do not use `furiosa-opt-engine`.

## Construction and lifecycle

`EngineConfig` declares model roots, task profiles, placement, scheduler policy, and task limits. `Engine::new` loads the configured models; `Engine::new_with_devices` additionally takes caller-opened logical devices. The engine starts accepting work after construction. Call `Engine::shutdown` to close admission and drain accepted operations before releasing it.

Task calls hold shared access to the engine state and configured executor through the executor call; shutdown takes exclusive access before draining those executors. A generation call is admitted when its model actor acknowledges that the sequence has entered scheduling. The actor then owns the accepted sequence and drains it during shutdown, so the returned event stream does not need to keep shutdown blocked until a client finishes reading it. Choice fan-out starts its child calls lazily; shutdown can reject a child that has not yet reached executor admission.

| Interface | Canonical source |
| --- | --- |
| `EngineConfig`, model configuration, and task limits | [config.rs](https://github.com/furiosa-ai/furiosa-opt-models/blob/{{ git.commit }}/crates/furiosa-opt-engine/src/config.rs) |
| `Engine::new`, inspection, and topology | [engine/mod.rs](https://github.com/furiosa-ai/furiosa-opt-models/blob/{{ git.commit }}/crates/furiosa-opt-engine/src/engine/mod.rs) and [engine/inspection.rs](https://github.com/furiosa-ai/furiosa-opt-models/blob/{{ git.commit }}/crates/furiosa-opt-engine/src/engine/inspection.rs) |
| Typed task dispatch and shutdown | [engine/dispatch.rs](https://github.com/furiosa-ai/furiosa-opt-models/blob/{{ git.commit }}/crates/furiosa-opt-engine/src/engine/dispatch.rs) |
| Model control | [engine/control.rs](https://github.com/furiosa-ai/furiosa-opt-models/blob/{{ git.commit }}/crates/furiosa-opt-engine/src/engine/control.rs) |
| Task inputs, outputs, and token-ID generation events | [request/task.rs](https://github.com/furiosa-ai/furiosa-opt-models/blob/{{ git.commit }}/crates/furiosa-opt-engine/src/request/task.rs) |
| Sampling and token stop IDs | [request/options.rs](https://github.com/furiosa-ai/furiosa-opt-models/blob/{{ git.commit }}/crates/furiosa-opt-engine/src/request/options.rs) |
| Executor contracts | [ports.rs](https://github.com/furiosa-ai/furiosa-opt-models/blob/{{ git.commit }}/crates/furiosa-opt-engine/src/ports.rs) |

## Input and output boundary

`GenerateInput` carries token IDs, a maximum output length, sampling settings, and token-ID stop sequences. `GenerationEvent::Delta` returns token IDs. The engine does not select a tokenizer or chat template and does not decode strings.

The media `EncodeInput` contains already decoded and model-processed typed features; the engine does not parse image/audio/video bitstreams. `VideoGenerationInput` and `VideoLatents` are typed model inputs and outputs; container encoding stays in an adapter.

This lets Rust callers choose their own API and codec policy while using the same model scheduling, execution, and lifecycle implementation. The HTTP layer is documented in [opt-serve](serve.md); the vLLM and SGLang plugins use their own serving loops and the Python model API. The underlying model-call and tensor contracts are in the [models reference](models.md).
