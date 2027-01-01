# furiosa-opt-serve

`furiosa-opt-serve` is a reference serving engine for furiosa-opt-models's Rust APIs, supplied as a Rust library and a CLI binary. Call `ServingEngine` typed methods directly, build HTTP/gRPC handlers that call them, or run the bundled `serve` function. vLLM, SGLang, and `furiosa-opt-serve` are serving engines over the same model APIs; vLLM and SGLang use the repository's Python plugins.

Its public `ServingEngine` API owns model discovery, task dispatch, admission, scheduling, local data-parallel routing, and lifecycle. HTTP and CLI adapters call that API directly.

## Current support

The service runs on one host, with all required chips and model processes there and one process by default. Multi-host execution remains future work.

Decoder serving covers the capabilities provided by the repository's vLLM and SGLang adapters: greedy generation, hidden-row pooling, score profiles, speculative proposals, completed-prefix reuse and host KV copies, LoRA, checkpoint reload, sleep/wake, online FP8 per-tensor conversion, HF configuration overrides, and batch invariance. Automatic Qwen tool calls and reasoning are parsed on the host. Registered quantized checkpoints use the native loader. Non-greedy sampling, logprobs, grammar, decoder media overrides, and decoder TP/PP are refused by the current integration execution paths and remain unsupported here. The standalone Gemma4 media producer and MiniMax H3 FL2VA pipeline have separate task APIs; H3 uses its fixed four-chip geometry with configurable denoising steps, modality sigma shifts, and optional TeaCache.

The [model inventory](../../docs/models/inventory.json) defines pinned checkpoints. The serving configuration declares task profiles, and `inspect` checks each configured checkpoint against opt-models.

## Install the binary

Follow the [installation guide](../../docs/getting-started/installation.md) for the driver, host toolchain, and `cargo-binstall` setup. Install the NPU compiler, then build and install the serving binary:

```bash
cargo binstall --git https://github.com/furiosa-ai/furiosa-opt-preview cargo-furiosa-opt
cargo furiosa-opt install --git https://github.com/furiosa-ai/furiosa-opt-models --locked furiosa-opt-serve
```

`cargo install` builds in release mode by default; the `furiosa-opt` wrapper also embeds the required NPU kernels. This repository currently distributes no prebuilt serving binary for `cargo-binstall`.

## Run the service

Build and run the CLI from the workspace with a TOML configuration file:

```bash
cargo furiosa-opt run -p furiosa-opt-serve --release -- --config furiosa-opt-serve.toml
```

The configuration selects a checkpoint alias and the NPU chips for its registered topology:

```toml
bind = "127.0.0.1:8000"

[[models]]
alias = "qwen3"
checkpoint = "/models/qwen3-0.6b"
chips = [0]
```

The binary serves by default, with explicit subcommands for inspection and benchmarking:

```bash
furiosa-opt-serve --config furiosa-opt-serve.toml
furiosa-opt-serve inspect --config furiosa-opt-serve.toml --model qwen3
furiosa-opt-serve bench --config furiosa-opt-serve.toml --model qwen3 --prompt "Hello"
```

Without a subcommand, the binary runs HTTP. `inspect` validates native model roots without opening devices, and `bench` executes requests without an HTTP server. `--config` is global and can appear before or after either subcommand; `--help` lists options and `--version` prints the version.

## Use the Rust library

Add the crate to your application's dependencies and use `ServingEngine` in its Tokio runtime:

```toml
[dependencies]
furiosa-opt-serve = { git = "https://github.com/furiosa-ai/furiosa-opt-models" }
tokio = { version = "1", features = ["macros", "rt-multi-thread"] }
```

```rust
use furiosa_opt_serve::{HttpServerConfig, ServeError, ServingEngine, ServingEngineConfig, serve};
use std::sync::Arc;

#[tokio::main]
async fn main() -> Result<(), ServeError> {
    let config = ServingEngineConfig::load("models.toml")?;
    let engine = Arc::new(ServingEngine::new(config).await?);
    let serving = serve(Arc::clone(&engine), HttpServerConfig::default()).await;
    let shutdown = engine.shutdown().await;
    serving?;
    shutdown
}
```

`models.toml` contains only the model, scheduler, routing, and typed input-limit fields of the CLI example; omit `bind`, `api_key_env`, and `[limits].max_request_bytes`. Library callers configure those separately with `HttpServerConfig`. The CLI continues accepting its existing flat TOML layout and separates the two configurations before startup.

Build the application with `cargo furiosa-opt build --release`. Applications can call `generate`, `embed`, `rerank`, `classify`, `encode`, and `generate_video` directly, and use `control`, `inspect`, and `benchmark` without the bundled transport. The caller owns the engine lifetime and calls `shutdown` to drain accepted work after `serve` returns, including when serving returns an error. `serve` runs only the HTTP listener until a process shutdown signal or server exit. The CLI explicitly shuts down its engine and combines serving and shutdown errors. The public exports are in [`lib.rs`](src/lib.rs), with signatures in the [Rust service reference](../../docs/reference/serve.md).

## Request path

An HTTP handler or Rust caller submits a typed serving request to `ServingEngine`. The engine validates the model, task and limits, admits and schedules work, routes it to an execution group, and returns typed results. `serve` owns the listener lifecycle, authentication, body limit, routes, transport metrics, and graceful HTTP shutdown; the caller owns engine shutdown after `serve` returns. OpenAI handlers translate HTTP requests and results at that boundary.

opt-models owns the model-call contract: decoder `Input`, `Sequence`, cache tables and `Metadata` describe token operands, computed history, and rows to return for one call. `Model::metadata` validates and packs host descriptions; `Model::forward` submits the call against caller-owned caches. One serving request can span many calls, and one call can batch multiple serving requests. The serving engine retains pending input/metadata, cache leases, loaded models and devices until accepted work completes, even after cancellation, before cache pages or model resources can be reused. It then commits serving-request progress and releases those resources. See the [model API reference](../../docs/reference/models.md) for native lifetime and completion contracts.

The source boundaries follow the request's transformation and resource ownership. Task support comes directly from registered typed executors, and inspection reports the selected native root metadata without a separate catalog or capability declaration:

| Responsibility | Owning files | Central contracts |
| --- | --- | --- |
| Configuration and model profiles | `config.rs`, `profiles.rs` | `ServingEngineConfig`, `ModelConfig`, `SchedulerConfig`, `ScoringTaskProfile` |
| Typed service inputs and outputs | `request/` | `ServiceRequest`, `GenerateInput`, `GenerationEvent`, task results |
| Executor contracts | `ports.rs` | Worker lifecycle plus typed generation, embedding, scoring, encoding, and video tasks |
| Engine orchestration | `engine/` | `ServingEngine`, registered executors, dispatch, model inspection, benchmark |
| HTTP server and routes | `api/http/`, `api/openai/` | `serve`, `HttpServerConfig`, native handlers, Completions/Responses DTOs and streams, shared typed normalization |
| Input preparation | `preprocessing/` | Text tokenizer/chat templates and standalone Gemma4 image/audio/frame transforms |
| Admission and scheduling | `scheduling/` | Input preflight, `Scheduler`, `DpRouter`, route leases |
| Accepted decoder requests | `execution/`, `execution/group/` | `DecoderExecutor`, scheduler worker state, generation/score execution, stop matching |
| Cache leases and reuse | `execution/cache/` | `PagedCache`, sequence leases, prefix index, page pools |
| Native model execution | `execution/model/` | `decoder` load/steps/group cache, `encoder` load/operands, `diffusion/minimax_h3` pipeline/layout; inspection and shared readback |
| Media orchestration and packaging | `media/` | Encoding/video workers, H3 denoising schedule and MP4 packaging |

`checkpoint.rs` owns resolved model identity, `topology.rs` and `placement.rs` own logical and physical placement, and `devices.rs` owns the preopened-device handoff. `lifecycle.rs`, `metrics.rs`, and `error.rs` provide shared cancellation, observation, and error contracts; transports and implementations consume them.

## Scheduling and cache

Each decoder group has an independent scheduler that mixes prompt prefill with token generation under a per-step token budget. It tracks prompt progress, chunks long text prompts, and reserves a configurable share of each step for decode work.

The scheduler always bounds live sequences, prefill chunk size, and total step tokens. Optional per-group `max_queued_requests` and `max_queued_prompt_tokens` limits both default to `None`; configure them to cap waiting work and its retained prompt IDs. Each data-parallel group enforces these limits independently. These limits count requests only after scheduler admission: a request waiting to send through the bounded actor mailbox is not counted and may still retain its prepared host payload. This is not a global in-flight admission cap.

Data-parallel routing selects a healthy group using the configured policy and retains each request's route lease through completion. The serving engine carries opaque cache leases and reuses only completed page-aligned prefixes; opt-models provides physical page storage and model execution.

Known next-prefill token operands and native metadata are prepared and uploaded after the current launch, before its completion wait. The pending step keeps the only cache lease; the next launch uses prepared operands only after successful commit and an exact input match. An internal retained fence row lets logically empty output steps overlap without publishing a token. Greedy decode depends on the prior token, so this lookahead applies to known prefills. Cancellation is checked before uploads/submission and after completion; prepared operands never submit a cancelled request's next cache write.

Generation decodes token chunks incrementally, holding incomplete UTF-8 until it can produce text. At an output limit or EOS, it checks the full-token decode and sends any remaining tail through the same stop matcher without adding an output token. A tokenizer that revises already emitted text returns an explicit generation error because the Delta protocol cannot replace earlier text.

Target verification accepts a draft prefix plus the first mismatch or bonus token. Only its accepted input positions commit; rejected draft KV is private and overwritten by the next call. Ngram proposals use request history, suffix proposals also use bounded completed responses, and a native draft model runs causal chains or configured parallel masks. Drafts must match tokenizer IDs and paged block sizes and cover the target window. Colocated target/draft KV shares the configured byte budget; an explicit disjoint draft placement is also accepted.

Host KV copies retain completed prefixes within `host_kv_cache_bytes`. Restores allocate fresh device pages and keep model, tenant, and adapter namespaces separate. Cache pressure retracts other requests' KV and recomputes their known tokens while one request progresses; output tokens and stop state survive this serving-engine scheduling choice. A context that cannot fit even alone still reports capacity failure.

## Tasks and media

The execution adapter validates each request against the selected model profile before allocating device operands. Text generation uses device-selected tokens; standalone media encoding and the MiniMax H3 pipeline use opt-models's existing media APIs. Gemma4 preprocessing is owned by `preprocessing::gemma4`. Native execution follows opt-models's model kinds: `execution::model::{decoder, encoder, diffusion}`, with MiniMax H3 under `diffusion::minimax_h3`. Its layout and TeaCache hook translate the fixed FL2VA request through native components; weights and model functions remain in opt-models. `media::minimax_h3` owns the serving engine's worker, denoising schedule, and artifact conversion, while `media::video` packages model-independent video and stereo audio as MP4.

Decoder prompts requiring image, audio, or video feature overrides are rejected. Native media encoders split large calls at their own compiled limits; cancellation is checked before upload, before submission, and after completion, so an accepted call finishes its internal chunks before cancellation is observed.

Text tokenization for generation, embeddings, reranking, classification, and H3 stays inline when the estimated input is at most 4 KiB; larger estimates and prompt variants with model-specific media or tool processing use Tokio's blocking pool. Tensor conversion, model loading, and large readback conversions also use that pool rather than occupying async executor workers. The caller that creates the Tokio runtime is responsible for sizing `max_blocking_threads`; the blocking pool has no priority scheduling, so under saturation latency is not guaranteed. `furiosa-opt-serve` does not add a second per-engine CPU semaphore or own the runtime.

Token-embedding output has an existing per-request raw-value limit of 256 MiB. JSON serialization runs on Tokio's blocking pool without waiting for a separate application semaphore. This per-request limit does not bound aggregate memory across concurrent requests.


## Model options and management

`architecture`, `quantization = "fp8_per_tensor"`, `batch_invariant`, and `hf_overrides` feed the validated native root. Use `decoder_output = "hidden"` with an embedding root (or `architecture = "Qwen3Model"` for a causal Qwen3 checkpoint) to pool hidden rows. `tool_parser = "qwen25"` and `reasoning_parser = "qwen3"` parse automatic calls and thinking; `chat_template_kwargs` controls the checkpoint template, including `enable_thinking`. Forced tool choices remain grammar requests and are refused.

`enable_lora`, `adapter_capacity`, and optional named `adapters` configure PEFT handles. Requests select an `adapter`; management operations load, unload, pin, list, or replace its checkpoint. Unpinned handles evict by recency; pinned handles respect native slots, and prefix namespaces include the adapter name. Loaded or replaced weights invalidate cached prefixes.

`enable_sleep_mode` retains host weights for level-1 sleep. `sleep`, `wake`, and `reload` operate on weight/KV tags; level 2 rereads the checkpoint. Management requires idle groups and serializes admission while it operates. Accepted management finishes if its HTTP caller disconnects. The native offload connector's sleep/offload exclusion is preserved. Draft weights and scratch KV follow target lifecycle operations.

H3 video requests accept `num_inference_steps` from 1 through 1,000 and `[video, audio]` `sigma_shift_scales`; omitted values keep 50 steps and checkpoint shifts. A model's `tea_cache` config accepts the stock H3 threshold and five polynomial coefficients and resets residual/probe state for every request. Width, height, frame count, and audio/video latent packing remain the compiled FL2VA profile.

## Interfaces and deployment

The HTTP API exposes task routes and operational endpoints; typed Rust methods cover the same tasks. Hidden-output models serve `/v1/embeddings` with FIRST, LAST, MEAN, or token pooling, optional dimension truncation before normalization, and float/base64 response encoding. Text and token-ID batches are accepted. Authentication and resource limits are configured for deployment.

| Interface | Routes or operations |
| --- | --- |
| Health and operations | `GET /health`, `GET /ready`, `GET /metrics` |
| Model discovery | `GET /v1/models` |
| Generation | `POST /v1/chat/completions`, `POST /v1/completions`, `POST /v1/native/generate` |
| Stateless text Responses | `POST /v1/responses` |
| Embeddings | `POST /v1/embeddings` |
| Model management | `POST /v1/models/{model}/control` |
| Scoring | `POST /v1/rerank`, `POST /classify` |
| Media | `POST /v1/encode`, `POST /v1/videos/sync` |

The OpenAI-compatible API preserves its documented request and response fields, and unsupported fields fail validation.

Omitted output limits for Chat Completions, Responses, and native generation use `limits.input.max_output_tokens` (default 8,192). This avoids a fixed 128-token chat default: pinned vLLM leaves Chat Completions open-ended, while SGLang defaults it to 128. Text Completions keeps the pinned vLLM/SGLang default of 16 tokens; all endpoints accept an explicit limit up to the configured request limit.

### Responses API

`POST /v1/responses` exposes foreground, stateless generation and automatic function tools through the same `ServingEngine::generate` path. Its request, response, and streaming contracts follow the Responses wire shapes in the pinned vLLM 0.31.0 and SGLang 0.5.22 APIs; supported fields are listed below, and other features return explicit errors.

```json
{
  "model": "qwen3",
  "input": "Explain paged attention briefly.",
  "instructions": "Use plain language.",
  "max_output_tokens": 1024,
  "store": false
}
```

`input` accepts a string or a nonempty array of messages with `role` and `content`, plus an optional `type: "message"`. Content accepts strings or nonempty `input_text`/`output_text` part arrays. Completed/incomplete message IDs and empty output annotations are accepted for replay without server-side lookup. Messages preserve their order through the shared chat adapter; `instructions` prepends a system message. Supported message roles are system, developer, user, and assistant. Omitted `max_output_tokens` uses the configured `limits.input.max_output_tokens` value, shared with native generation and Chat Completions. Optional `user`, `adapter`, and `request_id` use existing request metadata. The pinned vLLM/SGLang extensions `stop`, `stop_token_ids`, `include_stop_str_in_output`, `ignore_eos`, and `skip_special_tokens` use the same stopping controls as Chat Completions.

Flat function `tools` accept name, description, parameters, and `strict: false`. Automatic calls require a configured model tool parser and use the same parser as Chat Completions; `parallel_tool_calls` controls whether multiple calls are accepted. Responses emit `function_call` items with IDs, call IDs, names, and JSON argument strings. Input history accepts `function_call` and text `function_call_output` items, merging assistant function calls into the shared chat representation. `tool_choice: "none"` disables tools; `"auto"` is the default. Forced/named calls and `strict: true` require constrained model generation and are rejected by both protocols.

The response contains a `resp_` ID, an assistant `message` with `output_text`, and input/output/total token usage including cached input tokens. A stop produces `status: "completed"`; the output limit produces `status: "incomplete"` and `incomplete_details.reason: "max_output_tokens"`, preserving the generated text. Generation failures use the existing HTTP error envelope. Disconnect cancellation reaches the same generation request.

With `stream: true`, named SSE events carry matching `type` and monotonically increasing `sequence_number` fields: `response.created`, `response.in_progress`, message/content-part additions, `response.output_text.delta`, text/content/item completion, and `response.completed` or `response.incomplete`. Function items emit argument delta/done events; tool-aware output is buffered until the shared parser validates it, as in Chat Completions. The terminal response matches the non-streaming response, including usage. Mid-stream failures emit `error` and `response.failed`, retaining emitted partial text; Responses streams have no `[DONE]` marker. Dropping the response cancels generation even before the first body poll. Chat Completions keeps its own chunk format, optional usage chunk, and `[DONE]` terminator; both protocols enforce start, finish, and usage ordering.

Explicit `store: false` is required because the upstream schemas default to storage. The service has no persistent response/conversation API, so storage, previous-response/conversation references, retrieval/cancel routes, and background work are unavailable; clients provide their history on each request. Decoder media overrides and constrained formats require unsupported native model paths. Reasoning requests and configured reasoning profiles are rejected unless `chat_template_kwargs.enable_thinking` explicitly disables thinking: the generation API reports total output tokens but cannot attribute reasoning tokens accurately for Responses usage; Chat Completions retains its existing reasoning-text support. Automatic truncation, include expansions, metadata, and other fields are rejected. Sampling and template extensions use the same validation as Chat Completions: defaults are greedy, `top_k: 1` can also select greedy output, and non-greedy penalties, masks, and logprobs fail explicitly. Supported no-op forms include `background: false`, empty `include`, `truncation: "disabled"`, and `text: {"format": {"type": "text"}}`.

Non-loopback HTTP binds require an environment-backed API key. The server uses plain HTTP, so deployments terminate TLS at a trusted proxy; configured health and readiness routes bypass authentication, and metrics remain protected.

Request bodies, media downloads, queues, and processor work have configured bounds. Readiness requires usable model groups, weights, processors, and cache pools, and an engine accepting new requests. Shutdown stops admission and marks the service unready before draining existing work.

## Design choices

The serving engine follows established scheduling, prefix-cache, and media conventions while executing models through opt-models's shared APIs.

| Concern | Prior art | Serving-engine choice |
| --- | --- | --- |
| Scheduling | vLLM V1 assigns a per-step token budget and tracks computed prompt tokens. | Use one progress model for chunked prefill and decode; keep request scheduling in `furiosa-opt-serve`. |
| Prefix reuse | SGLang aligns radix-cache reuse to complete pages and namespaces equivalent token prefixes. | Reuse only completed page-aligned prefixes inside a model/runtime namespace. |
| Multimodal input | OpenAI message formats carry typed image, audio, and video content. | Convert inputs to bounded typed media before model execution; apply profile-specific capabilities. |
| Parallelism | Model execution declares concrete supported topologies. | Use single-chip decoder replicas and the separate MiniMax H3 media-pipeline placement. |

## Implementation references

The capability union is traced to the active repository integration paths below. vLLM/SGLang scheduler classes, stock samplers that the adapters refuse, and connector wire protocols are not additional model capabilities.

| Capability | Integration source (under `integrations/`) | Serving-engine owner (under `src/`) |
| --- | --- | --- |
| Greedy output, keep contracts, prompt slots, vocabulary admission | vLLM `decoder/runner.py`, `decoder/inputs.py`; SGLang `decoder/runner.py`, `decoder/inputs.py` | `execution/group/generation.rs`, `execution/model/decoder/step/` |
| Hidden FIRST/LAST/MEAN/token pooling and score heads | vLLM `decoder/runner.py::Pooling`; SGLang `decoder/runner.py::Pooling` | `execution/embedding.rs`, `execution/group/tasks.rs`, `execution/scoring.rs` |
| Prefix reuse and native host KV copies | Both `decoder/cache/` paths | `execution/cache/`, `execution/model/decoder/group/offload.rs` |
| Ngram, suffix, causal draft chains, parallel masks | vLLM `decoder/speculative/`; SGLang `decoder/speculative/` (ngram/model/masks) | `execution/speculative.rs`, `execution/model/decoder/group/draft.rs` |
| Online FP8 tensor conversion, stored quantization, HF overrides, batch invariance | vLLM `decoder/config.py`, `checkpoint.py`; SGLang `decoder/config.py`, `checkpoint.py` | `config.rs`, `checkpoint.rs`, `execution/model/decoder/load.rs` |
| LoRA load/remove/pin/reload | vLLM `decoder/lora.py` | `execution/model/decoder/residency.rs`, `execution/control.rs` |
| Weight/KV sleep, wake and checkpoint reload | Both `decoder/runner.py` control paths | `execution/group/control.rs`, `execution/model/decoder/group/instance.rs` |
| Automatic tools, reasoning, template options | SGLang stock server path reached by `decoder/runner.py`; repository `tests/npu/test_server.py` | `engine/tool_call.rs`, `api/openai/`, `preprocessing/` |
| Gemma4 image/audio/video tensor producer | Both `encoder/runner.py`, `encoder/inputs.py` paths | `media/executor.rs`, `execution/model/encoder/` |
| H3 FL2VA schedule and TeaCache | vLLM `diffusion/inputs.py`, `diffusion/runner.py`, `diffusion/teacache.py`; SGLang `diffusion/` | `media/minimax_h3/`, `execution/model/diffusion/minimax_h3/` |

Decoder media consumption, prompt embeddings, non-greedy sampling/logprobs/logit changes, forced grammar, watermarking, FP8 KV, decoder TP/PP, EAGLE/MTP/Medusa/MLP, and non-FL2VA diffusion components are refused by both current integration paths. These remain explicit rejections. The standalone encoder emits cacheable tensor payloads through its HTTP API; vLLM and SGLang each keep their own producer connector protocol and encoder-cache scheduling. Native encoders finish their internal chunks before cancellation is observed, and model management runs only on idle groups.

The model inventory owns checkpoint metadata; the processor, score-task, and H3 integration tests cover their concrete serving contracts. Use `ServingEngine::inspect_config(&config, alias).await` to resolve and inspect configured checkpoints; `inspect` synchronously reports metadata already held by the service. Hub downloads use the caller’s Tokio runtime, while checkpoint/model parsing runs off that runtime.

NPU integration tests lease available chips through opt-kernels' shared reservation queue and configure replicas from the devices' actual placements. H3 leases one four-chip pipeline topology. The queue returns open devices, which `ServingEngine::new_with_devices` transfers to the execution loaders without reopening them; serving tests need no exclusive nextest override. Production device opening retains its fail-fast behavior.

- [Model inventory](../../docs/models/inventory.json)
- [Processor fixtures](tests/serving_processor_fixtures.json)
- [NPU HTTP generation contract](src/api/http/server.rs)
- [Score task integration](tests/qwen3_score_profiles.rs)
- [H3 integration](tests/minimax_h3_video_generation.rs)
- [vLLM and SGLang integration boundary](../../docs/develop/frameworks.md)
- [Request scheduler](src/scheduling/scheduler.rs)
- [Data-parallel router](src/scheduling/router.rs)
- [Task execution boundary](src/execution/mod.rs)
- [HTTP routes](src/api/http/mod.rs)
- [OpenAI request and response mapping](src/api/openai/mod.rs)
