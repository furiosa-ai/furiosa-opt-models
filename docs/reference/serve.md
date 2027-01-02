# furiosa-opt-serve HTTP reference

`furiosa-opt-serve` is the Rust HTTP serving engine. It uses `furiosa-opt-engine` for transport- and codec-independent typed task execution, then provides HTTP transport, protocol mapping, text processing, media codecs, and model-specific media processing around it. The engine accepts generation token IDs and returns token IDs. vLLM and SGLang are independent serving engines; their plugins call `furiosa-opt-models` through Python and do not use `furiosa-opt-engine`.

The [opt-engine reference](engine.md) documents typed task inputs, outputs, limits, and lifecycle. This page is the canonical contract for opt-serve routes, wire fields, defaults, HTTP configuration, and HTTP error mapping. The [crate guide](https://github.com/furiosa-ai/furiosa-opt-models/blob/{{ git.commit }}/crates/furiosa-opt-serve/README.md) covers installation, CLI use, and application setup.

## Request and response boundary

HTTP handlers parse the wire request, prepare text or media inputs, call `Engine`, and serialize the typed result. `TextProcessor` loads checkpoint tokenizers and templates; it tokenizes text, renders chat, converts string stops to token sequences, and detokenizes generated IDs. Token-ID prompts bypass tokenization. `codec` decodes and encodes media bitstreams, while `processor` applies model-specific media transforms. The engine receives token IDs, model-ready media features, or other typed task inputs, and returns typed results.

`EngineError` describes engine requests and execution. `HttpError` describes HTTP transport, protocol and body validation, serialization, and server failures. Opt-serve maps an `EngineError` to an HTTP status and error body at the HTTP edge using one shared mapping; the engine has no dependency on `HttpError`.

## Start and stop the HTTP server

`serve(Arc<Engine>, HttpConfig, ProcessingConfig)` binds the listener, loads configured text and media processors, installs the routes below, and runs until a process shutdown signal or server exit. It stops the HTTP listener but does not shut down the engine. The caller retains its `Arc<Engine>` and calls `Engine::shutdown` after `serve` returns, including when `serve` returns an error. The CLI performs both steps and reports both failures if serving and engine shutdown fail.

The server uses plain HTTP. Terminate TLS at a trusted proxy. Requests require a Bearer token when `api_key_env` is configured. `/health` and `/ready` bypass authentication; `/metrics` and task routes require it. `/ready` reports whether the engine accepts work and every configured model executor is ready. Processor loading happens before the listener starts.

## Configuration

### `HttpConfig`

`HttpConfig` configures the HTTP listener and serialized request-body limit. Defaults are loopback `127.0.0.1:8000`, no API-key environment variable, and a 16 MiB body limit.

| Field | Default | Contract |
| --- | --- | --- |
| `bind` | `127.0.0.1:8000` | Non-loopback addresses require `api_key_env`. |
| `api_key_env` | `None` | Name of the environment variable containing the Bearer key. Key material stays out of TOML. The value must be nonempty visible ASCII. |
| `max_request_bytes` | `16777216` | Positive maximum serialized body size, independent of typed task and processed-input limits. |

The CLI keeps the existing flat TOML form: `bind`, `api_key_env`, and `[limits].max_request_bytes` are split into `HttpConfig` before startup. A Rust library caller passes `HttpConfig` directly.

### `ProcessingConfig`

`ProcessingConfig` holds text/protocol choices and text/media limits for every configured model, including multimodal encoder models. Media processors are selected from checkpoint metadata; the per-model `models` map contains only optional chat parsers and reranking templates.

| Setting | Default | Contract |
| --- | --- | --- |
| `input_limits.max_text_bytes` | 16 MiB | Total text bytes processed for a request. |
| `input_limits.max_media_bytes` | 32 MiB | Total compressed media bytes in a request. |
| `input_limits.max_media_pixels` | 40,000,000 | Per-image decoded pixel limit; Gemma4 also applies it to the aggregate patch pixels in one encode request. |
| `input_limits.max_video_frames` | 128 | Frame limit for a request. |
| `input_limits.max_video_seconds` | 120 | Duration limit for input video. |
| `input_limits.max_audio_seconds` | 600 | Duration limit for input audio. |
| `input_limits.max_decoded_audio_bytes` | 128 MiB | Maximum decoded interleaved audio sample bytes across the request. |
| `models.<alias>.tool_parser` | unset | Optional parser for automatic chat function calls. |
| `models.<alias>.reasoning_parser` | unset | Optional chat reasoning parser. |
| `models.<alias>.rerank_pair_template` | unset | Required when the engine registers a reranking task; rejected when it does not. |

All input bounds must be positive. The CLI extracts the text, compressed media, decoded audio byte, pixel, frame, and duration fields from `[limits.input]`; token limits remain in `EngineConfig`. It extracts `tool_parser`, `reasoning_parser`, and a rerank `task_profile.pair_template` from each flat `[[models]]` entry. Library callers pass `ProcessingConfig` separately.

## Routes

| Method and path | Contract |
| --- | --- |
| `GET /health` | Liveness response. No authentication. |
| `GET /ready` | `200` when the engine is ready, otherwise `503`. No authentication. |
| `GET /metrics` | Prometheus metrics. Requires authentication when configured. |
| `GET /v1/models` | Configured model aliases. |
| `POST /v1/models/{model}/control` | Native decoder status, sleep/wake/reload, and adapter management. |
| `POST /v1/chat/completions` | Text-only Chat Completions. |
| `POST /v1/completions` | Text Completions for text or token-ID prompts and batches. |
| `POST /v1/responses` | Stateless, text-only Responses API. |
| `POST /v1/native/generate` | Opt-serve typed prompt and generation controls in JSON. |
| `POST /v1/embeddings` | Text or token-ID embedding inputs. |
| `POST /v1/rerank` | Text query/document scoring. |
| `POST /classify` | Text classification for a configured score profile. |
| `POST /v1/encode` | Base64 image, audio, and video inputs for native media encoders. |
| `POST /v1/videos/sync` | Text-to-video-and-audio generation; returns `video/mp4`. |

All request bodies are bounded by `HttpConfig.max_request_bytes`. Task routes also enforce the engine token/batch limits and the shared `ProcessingConfig.input_limits`.

## Text generation

Chat and Text Completions accept only text content. Decoder prompts containing image, audio, or video parts are rejected. Greedy generation is supported; non-greedy sampling, logprobs, constrained formats, and unsupported fields fail explicitly.

`POST /v1/completions` accepts `prompt` as a string, a token-ID array, an array of strings, or an array of token-ID arrays. `n` defaults to `1` and is bounded by `EngineConfig.limits.max_choices` (default `16`). `max_tokens` defaults to `16` for Text Completions. `echo` defaults to `false`; when true, text prompts are prepended as text and token-ID prompts are detokenized with the checkpoint tokenizer before being prepended. Echo works for single and batched prompts in streaming and non-streaming responses.

`POST /v1/chat/completions` accepts `messages`, optional function `tools`, `tool_choice`, `parallel_tool_calls`, request metadata, and generation controls. Message content is text-only. `n` defaults to `1`. If neither `max_tokens` nor `max_completion_tokens` is set, the configured `EngineConfig.limits.input.max_output_tokens` is used. When both fields are present, they must agree. Automatic function calls require a configured `tool_parser`; forced or named tool choices require constrained generation and are refused. Chat `echo` prepends the last assistant message's text when one is present.

`POST /v1/native/generate` accepts a tagged `Prompt` and an optional `max_output_tokens`. For example:

```json
{
  "model": "qwen3",
  "prompt": {"kind": "token_ids", "value": [1, 2, 3]},
  "max_output_tokens": 128,
  "sampling": {}
}
```

Omitted `max_output_tokens` uses `EngineConfig.limits.input.max_output_tokens`. The `sampling` object contains engine sampling options plus opt-serve text controls such as string `stop`, `ignore_eos`, `skip_special_tokens`, and `chat_template_kwargs`. The route returns a JSON server-sent-event stream of text-generation events.

On Chat Completions, Text Completions, and Responses, stop strings are tokenized by opt-serve into `TokenStopSequence` IDs before they cross into the engine. `stop_token_ids` remain token IDs and are validated against the decoder vocabulary before sequence reservation. Generated token IDs are detokenized in opt-serve. The engine itself accepts only token-ID stop sequences and emits token-ID deltas.

Both OpenAI Completions routes default `stream` to `false`. Streaming responses use each protocol's own chunk format, usage ordering, and terminal marker. Dropping a stream cancels its generation request.

## Responses API

`POST /v1/responses` is foreground and stateless. `store: false` is required because the service has no response store. Clients provide conversation history on each request; background generation, previous-response references, conversation state, retrieval, cancellation routes, and stored responses are unavailable.

`input` is a string or a nonempty array of text message, `function_call`, and `function_call_output` items. Message roles are `system`, `developer`, `user`, and `assistant`; an optional `instructions` string is prepended as a system message. Text content may be a string or nonempty `input_text`/`output_text` part array. Completed/incomplete item IDs and annotations can be replayed; the service does not look them up. Function-call outputs must match a preceding call in the supplied history.

Flat function `tools` support `name`, `description`, `parameters`, and `strict: false`. Automatic calls require the model's configured tool parser. `tool_choice` supports `none` and `auto`; forced/named calls and `strict: true` are refused. `parallel_tool_calls` controls whether multiple parsed calls may be returned. The response contains an assistant message with `output_text`, a `resp_` ID, and token usage. A stop completes the response; reaching the output limit returns an incomplete response with `incomplete_details.reason: "max_output_tokens"`.

`max_output_tokens` defaults to `EngineConfig.limits.input.max_output_tokens`. Supported extensions include `user`, `adapter`, `request_id`, `stop`, `stop_token_ids`, `include_stop_str_in_output`, `ignore_eos`, and `skip_special_tokens`. `background: false`, empty `include`, `truncation: "disabled"`, and `text.format.type: "text"` are accepted. Other fields, automatic truncation, include expansions, constrained formats, and unsupported sampling fail explicitly. Reasoning profiles are refused unless `chat_template_kwargs.enable_thinking` is explicitly `false`, because the engine reports total output-token usage but cannot attribute reasoning tokens.

With `stream: true`, named SSE events carry a monotonically increasing `sequence_number`. The stream emits response creation/progress, message and content-part events, text deltas, completed or incomplete terminal events, and tool-argument events when applicable. The terminal response matches non-streaming output and includes usage. Mid-stream failures emit an error and `response.failed`, retaining partial text already sent. Responses streams do not emit `[DONE]`; dropping the response cancels generation.

## Task routes

### Embeddings

`POST /v1/embeddings` accepts one text, a text batch, one token-ID sequence, or a token-ID batch. `encoding_format` defaults to `float` and also accepts `base64`. Pooling defaults to `last`; supported values are `first`, `last`, `mean`, and `all` (token embeddings). `normalize` defaults to `true`. Optional `dimensions` truncates each vector before normalization. `return_token_embeddings` defaults to `false`; `pooling: "all"` returns token-level rows.

### Reranking and classification

`POST /v1/rerank` accepts `query`, one or more `documents`, and optional positive `top_n`; when omitted, all documents are returned in descending score order. The configured model must expose a rerank task and have a `rerank_pair_template` in `ProcessingConfig`.

`POST /classify` accepts one or more texts. The configured model must expose a classification score profile. `use_activation` defaults to `true`; set it to `false` for raw score-head outputs.

### Media encoding and video generation

`POST /v1/encode` accepts `items` tagged as `image`, `audio`, or `video`, with base64 `data` and a `mime_type`; video items contain timestamped base64 frames. Opt-serve decodes compressed media and applies model-specific processing before the engine's typed encode task. The response contains model-ready features, not an encoded media artifact.

`POST /v1/videos/sync` accepts `model`, a text `prompt`, and optional `seed`, `num_inference_steps`, and `[video, audio]` `sigma_shift_scales`. The supported text-to-video-and-audio profile fixes size at `1344x768`, duration at `5` seconds, frame rate at `24`, and frame count at `124`; explicitly supplied values must match. It returns an MP4 body with `x-request-id`, `x-model`, and `x-inference-time-s` headers. The [diffusion serving guide](../serving/diffusion.md) documents MiniMax H3 as one supported diffusion profile and describes its runtime workflow.

## Model control

`POST /v1/models/{model}/control` accepts a tagged object such as `{"operation":"status"}`. Operations include `status`, `sleep`, `wake`, `reload`, `load_adapter`, `unload_adapter`, `pin_adapter`, and `list_adapters`. Sleep accepts level `1` or `2` and `weights`/`kv_cache` tags; wake accepts tags. Adapter load accepts `name`, `checkpoint`, optional `revision`, `pinned`, and `replace`. Only native decoder roots expose model control. Mutating operations require idle groups, close that model's admission, and finish their resume transaction even if the HTTP caller disconnects.

## Error responses

JSON error responses use `{"error":{"message":"...","type":"..."}}`. HTTP body parsing and size failures are reported by `HttpError`. At the route boundary, engine failures map to these HTTP statuses without copying engine error variants into an HTTP-specific enum:

| HTTP status | Engine result |
| --- | --- |
| `400` | Invalid request |
| `422` | Unsupported operation |
| `429` | Capacity |
| `413` | Request too large |
| `504` | Timeout |
| `408` | Cancelled |
| `404` | Model not found |
| `503` | Model unavailable |
| `500` | Device, internal, or server failure |

Authentication failures return `401`. A missing or invalid API-key environment value prevents server startup.
