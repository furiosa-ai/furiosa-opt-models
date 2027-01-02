//! Pinned Completions wire contracts and early unsupported-input refusal.

use super::*;
use crate::RequestId;
use crate::text::{TextGenerationEvent as GenerationEvent, TextGenerationStream};
use crate::{
    EngineError,
    engine::GenerationStream,
    request::{
        FinishReason, GenerateInput, GenerationEvent as EngineGenerationEvent, RequestContext,
    },
    text::{ContentPart, Prompt},
};
use axum::http::header;
use serde_json::{Value, json};

const CHAT_REQUEST: &str = include_str!("../../../fixtures/http/chat-completions.request.json");
const CHAT_RESPONSE: &str = include_str!("../../../fixtures/http/chat-completions.response.json");
const CHAT_STREAM: &str = include_str!("../../../fixtures/http/chat-completions.sse.json");
const COMPLETION_REQUEST: &str = include_str!("../../../fixtures/http/completions.request.json");
const COMPLETION_RESPONSE: &str = include_str!("../../../fixtures/http/completions.response.json");
const COMPLETION_STREAM: &str = include_str!("../../../fixtures/http/completions.sse.json");

fn state(
    engine: &std::sync::Arc<crate::Engine>,
) -> axum::extract::State<std::sync::Arc<crate::http::HttpState>> {
    axum::extract::State(crate::http::HttpState::with_test_text(
        std::sync::Arc::clone(engine),
        "transport-fixture",
    ))
}

fn state_with_processing_config(
    engine: &std::sync::Arc<crate::Engine>,
    config: crate::ModelProcessingConfig,
) -> axum::extract::State<std::sync::Arc<crate::http::HttpState>> {
    axum::extract::State(crate::http::HttpState::with_test_processing_model(
        std::sync::Arc::clone(engine),
        "transport-fixture",
        config,
    ))
}

struct GenerationCapture {
    calls: std::sync::Mutex<Vec<(GenerateInput, RequestContext)>>,
    output_tokens: Vec<u32>,
}

impl Default for GenerationCapture {
    fn default() -> Self {
        Self {
            calls: std::sync::Mutex::new(Vec::new()),
            output_tokens: vec![31],
        }
    }
}

impl GenerationCapture {
    fn with_output_tokens(output_tokens: Vec<u32>) -> Self {
        Self {
            calls: std::sync::Mutex::new(Vec::new()),
            output_tokens,
        }
    }
}

#[async_trait::async_trait]
impl crate::ports::Executor for GenerationCapture {
    fn is_ready(&self) -> bool {
        true
    }

    async fn shutdown(&self) -> Result<(), EngineError> {
        Ok(())
    }
}

#[async_trait::async_trait]
impl crate::ports::GenerationExecutor for GenerationCapture {
    fn context_window(&self) -> usize {
        128
    }

    fn supports_choice_fanout(&self) -> bool {
        true
    }

    async fn generate(
        &self,
        input: GenerateInput,
        context: RequestContext,
        _: CancellationToken,
    ) -> Result<GenerationStream, EngineError> {
        let choice = context.choice_index();
        self.calls.lock().unwrap().push((input, context));
        let output_tokens = self.output_tokens.clone();
        Ok(Box::pin(futures_util::stream::iter([
            Ok(EngineGenerationEvent::Started {
                id: RequestId::new(),
            }),
            Ok(EngineGenerationEvent::Delta {
                choice,
                token_ids: output_tokens,
            }),
            Ok(EngineGenerationEvent::Finished {
                choice,
                reason: FinishReason::Stop,
            }),
            Ok(EngineGenerationEvent::Usage {
                prompt_tokens: 2,
                cached_tokens: 0,
                completion_tokens: 1,
            }),
        ])))
    }
}

#[tokio::test]
async fn completion_route_forwards_supported_sampling_and_request_metadata() {
    let executor = std::sync::Arc::new(GenerationCapture::default());
    let engine =
        crate::engine::test_support::engine(crate::EngineConfig::default(), executor.clone());
    let engine = std::sync::Arc::new(engine);
    let request: CompletionRequest = serde_json::from_value(json!({
        "model": "transport-fixture",
        "prompt": [11, 12],
        "max_tokens": 7,
        "temperature": 0.0,
        "top_p": 1.0,
        "min_p": 0.2,
        "seed": 42,
        "stop": "END",
        "include_stop_str_in_output": true,
        "stop_token_ids": [3, 9],
        "ignore_eos": true,
        "skip_special_tokens": false,
        "user": "tenant-completion",
        "adapter": "adapter-a"
    }))
    .unwrap();

    let response = completions(state(&engine), Ok(Json(request)))
        .await
        .unwrap();
    assert_eq!(response.status(), axum::http::StatusCode::OK);
    let captured = executor.calls.lock().unwrap();
    let (input, context) = captured.first().unwrap();
    assert_eq!(input.prompt_tokens(), [11, 12]);
    assert_eq!(input.max_output_tokens(), 7);
    assert_eq!(input.sampling().seed, Some(42));
    assert_eq!(input.sampling().temperature, 0.0);
    assert_eq!(input.sampling().top_p, 1.0);
    assert_eq!(input.sampling().min_p, Some(0.2));
    assert_eq!(input.sampling().stop_token_ids, [3, 9]);
    assert_eq!(input.stop_sequences()[0].token_ids, [8]);
    assert!(input.stop_sequences()[0].include_in_output);
    assert_eq!(context.tenant(), Some("tenant-completion"));
    assert_eq!(context.adapter(), Some("adapter-a"));
    drop(captured);
    engine.shutdown().await.unwrap();
}

#[tokio::test]
async fn chat_route_forwards_supported_sampling_and_request_metadata() {
    let executor = std::sync::Arc::new(GenerationCapture::default());
    let engine =
        crate::engine::test_support::engine(crate::EngineConfig::default(), executor.clone());
    let engine = std::sync::Arc::new(engine);
    let request: ChatCompletionRequest = serde_json::from_value(json!({
        "model": "transport-fixture",
        "messages": [{"role": "user", "content": "hello"}],
        "max_completion_tokens": 5,
        "temperature": 0.0,
        "top_p": 1.0,
        "min_p": 0.3,
        "seed": 17,
        "stop": ["STOP"],
        "user": "tenant-chat",
        "adapter": "adapter-chat"
    }))
    .unwrap();

    let response = chat_completions(state(&engine), Ok(Json(request)))
        .await
        .unwrap();
    assert_eq!(response.status(), axum::http::StatusCode::OK);
    let captured = executor.calls.lock().unwrap();
    let (input, context) = captured.first().unwrap();
    assert_eq!(input.prompt_tokens(), [4, 2, 5]);
    assert_eq!(input.max_output_tokens(), 5);
    assert_eq!(input.sampling().seed, Some(17));
    assert_eq!(input.sampling().min_p, Some(0.3));
    assert_eq!(input.stop_sequences()[0].token_ids, [0]);
    assert_eq!(context.tenant(), Some("tenant-chat"));
    assert_eq!(context.adapter(), Some("adapter-chat"));
    drop(captured);
    engine.shutdown().await.unwrap();
}

#[tokio::test]
async fn chat_auto_function_tools_are_returned_in_both_response_modes() {
    for streaming in [false, true] {
        let executor = std::sync::Arc::new(GenerationCapture::with_output_tokens(vec![32]));
        let engine = std::sync::Arc::new(crate::engine::test_support::engine(
            crate::EngineConfig::default(),
            executor,
        ));
        let request: ChatCompletionRequest = serde_json::from_value(json!({
            "model": "transport-fixture",
            "messages": [{"role": "user", "content": "What's the weather?"}],
            "tools": [{"type": "function", "function": {
                "name": "weather",
                "description": "Current weather",
                "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}
            }}],
            "tool_choice": "auto",
            "parallel_tool_calls": false,
            "max_completion_tokens": 1,
            "stream": streaming
        }))
        .unwrap();
        let config = crate::ModelProcessingConfig {
            tool_parser: Some(crate::protocol::ChatToolParser::OpenAiJson),
            ..crate::ModelProcessingConfig::default()
        };

        let response = chat_completions(
            state_with_processing_config(&engine, config),
            Ok(Json(request)),
        )
        .await
        .unwrap();
        let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .unwrap();
        if streaming {
            let body = String::from_utf8(bytes.to_vec()).unwrap();
            let chunks = body
                .lines()
                .filter_map(|line| line.strip_prefix("data:"))
                .map(str::trim_start)
                .filter(|data| *data != "[DONE]")
                .map(|data| serde_json::from_str::<Value>(data).unwrap())
                .collect::<Vec<_>>();
            assert!(chunks.iter().any(|chunk| {
                chunk["choices"][0]["delta"]["tool_calls"]
                    .as_array()
                    .is_some_and(|calls| {
                        calls
                            .iter()
                            .any(|call| call["function"]["name"] == "weather")
                    })
            }));
            assert!(
                chunks
                    .iter()
                    .any(|chunk| { chunk["choices"][0]["finish_reason"] == "tool_calls" })
            );
        } else {
            let body: Value = serde_json::from_slice(&bytes).unwrap();
            let choice = &body["choices"][0];
            assert_eq!(choice["finish_reason"], "tool_calls");
            assert_eq!(
                choice["message"]["tool_calls"][0]["function"]["name"],
                "weather"
            );
            assert_eq!(
                choice["message"]["tool_calls"][0]["function"]["arguments"],
                "{\"city\":\"Seoul\"}"
            );
        }
        engine.shutdown().await.unwrap();
    }
}

#[tokio::test]
async fn omitted_chat_output_limit_uses_configured_request_limit() {
    let executor = std::sync::Arc::new(GenerationCapture::default());
    let engine = std::sync::Arc::new(crate::engine::test_support::engine(
        crate::EngineConfig::default(),
        executor.clone(),
    ));
    let request: ChatCompletionRequest = serde_json::from_value(json!({
        "model": "transport-fixture",
        "messages": [{"role": "user", "content": "hello"}]
    }))
    .unwrap();

    chat_completions(state(&engine), Ok(Json(request)))
        .await
        .unwrap();
    assert_eq!(
        executor.calls.lock().unwrap()[0].0.max_output_tokens(),
        crate::RequestLimits::default().input.max_output_tokens
    );
    engine.shutdown().await.unwrap();
}

#[tokio::test]
async fn chat_route_fans_out_two_choices_with_distinct_indexes() {
    let executor = std::sync::Arc::new(GenerationCapture::default());
    let engine =
        crate::engine::test_support::engine(crate::EngineConfig::default(), executor.clone());
    let engine = std::sync::Arc::new(engine);
    let request: ChatCompletionRequest = serde_json::from_value(json!({
        "model": "transport-fixture",
        "messages": [{"role":"user", "content":"hello"}],
        "n": 2,
        "max_completion_tokens": 1
    }))
    .unwrap();

    let response = chat_completions(state(&engine), Ok(Json(request)))
        .await
        .unwrap();
    let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
        .await
        .unwrap();
    let body: Value = serde_json::from_slice(&bytes).unwrap();
    let indexes = body["choices"]
        .as_array()
        .unwrap()
        .iter()
        .map(|choice| choice["index"].as_u64().unwrap())
        .collect::<Vec<_>>();
    assert_eq!(indexes, [0, 1]);
    assert_eq!(executor.calls.lock().unwrap().len(), 2);
    engine.shutdown().await.unwrap();
}

#[tokio::test]
async fn text_completion_route_fans_out_two_choices_with_distinct_indexes() {
    let executor = std::sync::Arc::new(GenerationCapture::default());
    let engine =
        crate::engine::test_support::engine(crate::EngineConfig::default(), executor.clone());
    let engine = std::sync::Arc::new(engine);
    let request: CompletionRequest = serde_json::from_value(json!({
        "model": "transport-fixture",
        "prompt": [11],
        "n": 2,
        "max_tokens": 1
    }))
    .unwrap();

    let response = completions(state(&engine), Ok(Json(request)))
        .await
        .unwrap();
    let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
        .await
        .unwrap();
    let body: Value = serde_json::from_slice(&bytes).unwrap();
    let indexes = body["choices"]
        .as_array()
        .unwrap()
        .iter()
        .map(|choice| choice["index"].as_u64().unwrap())
        .collect::<Vec<_>>();
    assert_eq!(indexes, [0, 1]);
    assert_eq!(executor.calls.lock().unwrap().len(), 2);
    engine.shutdown().await.unwrap();
}

#[tokio::test]
async fn completion_echo_decodes_single_and_batched_token_id_prompts_in_both_modes() {
    for (prompt, prefixes) in [
        (json!([11, 12]), vec!["Reply Continue"]),
        (json!([[12], [9]]), vec!["Continue", "First"]),
    ] {
        for streaming in [false, true] {
            let executor = std::sync::Arc::new(GenerationCapture::default());
            let engine = std::sync::Arc::new(crate::engine::test_support::engine(
                crate::EngineConfig::default(),
                executor,
            ));
            let request: CompletionRequest = serde_json::from_value(json!({
                "model": "transport-fixture",
                "prompt": prompt.clone(),
                "echo": true,
                "stream": streaming,
                "max_tokens": 1
            }))
            .unwrap();

            let response = completions(state(&engine), Ok(Json(request)))
                .await
                .unwrap();
            let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
                .await
                .unwrap();
            let actual = if streaming {
                let body = String::from_utf8(bytes.to_vec()).unwrap();
                let mut texts = vec![String::new(); prefixes.len()];
                for line in body.lines() {
                    let Some(data) = line.strip_prefix("data:") else {
                        continue;
                    };
                    let data = data.trim_start();
                    if data == "[DONE]" {
                        continue;
                    }
                    let value: Value = serde_json::from_str(data).unwrap();
                    for choice in value["choices"].as_array().into_iter().flatten() {
                        let index = choice["index"].as_u64().unwrap() as usize;
                        if let Some(text) = choice["text"].as_str() {
                            texts[index].push_str(text);
                        }
                    }
                }
                texts
            } else {
                let body: Value = serde_json::from_slice(&bytes).unwrap();
                body["choices"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|choice| choice["text"].as_str().unwrap().to_owned())
                    .collect()
            };
            let expected = prefixes
                .iter()
                .map(|prefix| format!("{prefix}ok"))
                .collect::<Vec<_>>();
            assert_eq!(actual, expected, "prompt={prompt}, stream={streaming}");
            engine.shutdown().await.unwrap();
        }
    }
}

#[test]
fn decoder_media_is_rejected_before_payload_decoding_or_network_io() {
    for part in [
        json!({"type":"image_url","image_url":{"url":"https://127.0.0.1:1/image.png"}}),
        json!({"type":"input_audio","input_audio":{"data":"invalid base64", "format":"wav"}}),
        json!({"type":"video_url","video_url":{"url":"data:video/mp4;base64,invalid"}}),
        json!({"type":"video", "frames":[]}),
    ] {
        assert!(matches!(
            super::super::input::chat_text_content_part(&part),
            Err(error) if error.status() == axum::http::StatusCode::UNPROCESSABLE_ENTITY
        ));
    }
    assert_eq!(
        super::super::input::chat_text_content_part(&json!({"type":"text", "text":"hello"}))
            .unwrap(),
        "hello"
    );
}

#[tokio::test]
async fn pinned_chat_request_fixture_maps_wire_fields_to_shared_generation_input() {
    let fixture: Value = serde_json::from_str(CHAT_REQUEST).unwrap();
    let request: ChatCompletionRequest =
        serde_json::from_value(fixture["request"].clone()).unwrap();
    let expected = &fixture["expected"];

    assert_eq!(request.model, expected["model"].as_str().unwrap());
    assert_eq!(requested_choices(request.n).unwrap(), 2);
    assert_eq!(request.max_tokens, Some(8));
    assert_eq!(request.max_completion_tokens, Some(8));
    assert_eq!(request.seed, expected["sampling"]["seed"].as_i64());
    assert_eq!(request.stream, Some(true));
    assert_eq!(
        request.stream_options.as_ref().unwrap().include_usage,
        Some(true)
    );
    assert_eq!(request.user.as_deref(), Some("tenant-a"));
    assert!(request.tools.as_ref().unwrap().is_empty());
    assert_eq!(request.tool_choice, Some(json!("none")));

    let prompt = prompt(request.messages, None).unwrap();
    let Prompt::Chat(messages) = prompt else {
        panic!("chat request did not produce chat prompt");
    };
    assert_eq!(messages.len(), 2);
    assert_eq!(messages[0].role, "system");
    assert_eq!(messages[1].role, "user");
    assert!(matches!(&messages[0].content[0], ContentPart::Text(text) if text == "Be concise."));
    assert!(matches!(&messages[1].content[0], ContentPart::Text(text) if text == "Hello."));

    let result = OpenAiSamplingOptions {
        temperature: request.temperature,
        top_p: request.top_p,
        top_k: request.top_k,
        min_p: request.min_p,
        seed: request.seed,
        stop: request.stop,
        include_stop_str_in_output: request.include_stop_str_in_output,
        stop_token_ids: request.stop_token_ids,
        min_tokens: request.min_tokens,
        repetition_penalty: request.repetition_penalty,
        presence_penalty: request.presence_penalty,
        frequency_penalty: request.frequency_penalty,
        logit_bias: request.logit_bias,
        allowed_token_ids: request.allowed_token_ids,
        prompt_logprobs: request.prompt_logprobs,
    }
    .into_generation_settings();
    assert!(matches!(
        result,
        Err(error) if error.status() == axum::http::StatusCode::UNPROCESSABLE_ENTITY
    ));
}

#[test]
fn chat_request_fixture_rejects_unknown_fields() {
    let fixture: Value = serde_json::from_str(CHAT_REQUEST).unwrap();
    let mut request = fixture["request"].clone();
    request["future_field"] = json!(true);
    assert!(serde_json::from_value::<ChatCompletionRequest>(request).is_err());
}

#[test]
fn supported_sampling_controls_map_to_the_shared_greedy_config() {
    let sampling = OpenAiSamplingOptions {
        temperature: Some(0.0),
        top_p: Some(1.0),
        top_k: None,
        min_p: None,
        seed: Some(17),
        stop: Some(StopParam::One("STOP".into())),
        include_stop_str_in_output: Some(true),
        stop_token_ids: None,
        min_tokens: None,
        repetition_penalty: None,
        presence_penalty: None,
        frequency_penalty: None,
        logit_bias: None,
        allowed_token_ids: None,
        prompt_logprobs: None,
    }
    .into_generation_settings()
    .unwrap();

    assert_eq!(sampling.sampler.seed, Some(17));
    assert_eq!(sampling.sampler.temperature, 0.0);
    assert_eq!(sampling.sampler.top_p, 1.0);
    assert_eq!(sampling.stop, ["STOP"]);
    assert!(sampling.include_stop_str_in_output);
}

#[test]
fn negative_seed_is_rejected_instead_of_wrapping() {
    let result = OpenAiSamplingOptions {
        temperature: None,
        top_p: None,
        top_k: None,
        min_p: None,
        seed: Some(-1),
        stop: None,
        include_stop_str_in_output: None,
        stop_token_ids: None,
        min_tokens: None,
        repetition_penalty: None,
        presence_penalty: None,
        frequency_penalty: None,
        logit_bias: None,
        allowed_token_ids: None,
        prompt_logprobs: None,
    }
    .into_generation_settings();

    assert!(matches!(
        result,
        Err(error) if error.status() == axum::http::StatusCode::BAD_REQUEST
    ));
}

#[test]
fn pinned_completion_request_fixture_maps_fields_to_shared_generation_input() {
    let fixture: Value = serde_json::from_str(COMPLETION_REQUEST).unwrap();
    let request: CompletionRequest = serde_json::from_value(fixture["request"].clone()).unwrap();
    let expected = &fixture["expected"];

    assert_eq!(request.model, expected["model"].as_str().unwrap());
    assert_eq!(request.max_tokens, Some(4));
    assert_eq!(request.seed, expected["sampling"]["seed"].as_i64());
    assert_eq!(requested_choices(request.n).unwrap(), 2);
    assert_eq!(request.stream, Some(true));
    assert_eq!(
        request.stream_options.as_ref().unwrap().include_usage,
        Some(true)
    );
    assert_eq!(request.user.as_deref(), Some("tenant-a"));
    assert!(matches!(request.prompt, CompletionPrompt::TokenIds(ref ids) if ids == &[11, 12]));

    let result = OpenAiSamplingOptions {
        temperature: request.temperature,
        top_p: request.top_p,
        top_k: request.top_k,
        min_p: request.min_p,
        seed: request.seed,
        stop: request.stop,
        include_stop_str_in_output: request.include_stop_str_in_output,
        stop_token_ids: request.stop_token_ids,
        min_tokens: request.min_tokens,
        repetition_penalty: request.repetition_penalty,
        presence_penalty: request.presence_penalty,
        frequency_penalty: request.frequency_penalty,
        logit_bias: request.logit_bias,
        allowed_token_ids: request.allowed_token_ids,
        prompt_logprobs: request.prompt_logprobs,
    }
    .into_generation_settings();
    assert!(matches!(
        result,
        Err(error) if error.status() == axum::http::StatusCode::UNPROCESSABLE_ENTITY
    ));
}

#[test]
fn completion_request_fixture_rejects_unknown_fields() {
    let fixture: Value = serde_json::from_str(COMPLETION_REQUEST).unwrap();
    let mut request = fixture["request"].clone();
    request["future_field"] = json!(true);
    assert!(serde_json::from_value::<CompletionRequest>(request).is_err());
}

#[tokio::test]
async fn pinned_chat_response_fixture_matches_non_streaming_response() {
    let fixture: Value = serde_json::from_str(CHAT_RESPONSE).unwrap();
    let request_id = RequestId::new();
    let events = vec![
        Ok(GenerationEvent::Started { id: request_id }),
        Ok(GenerationEvent::Delta {
            choice: 0,
            text: "Hello".into(),
        }),
        Ok(GenerationEvent::Finished {
            choice: 0,
            reason: FinishReason::Stop,
        }),
        Ok(GenerationEvent::Usage {
            prompt_tokens: 3,
            cached_tokens: 0,
            completion_tokens: 1,
        }),
    ];
    let stream: TextGenerationStream = Box::pin(futures_util::stream::iter(events));
    let response = collect_response(stream, "fixture-model".into(), 1, 1, None)
        .await
        .unwrap();
    let mut actual = serde_json::to_value(response).unwrap();
    assert!(actual["id"].as_str().unwrap().starts_with("chatcmpl-"));
    actual["id"] = Value::String("chatcmpl-<request-id>".into());
    assert_eq!(actual, fixture["response"]);
}

#[tokio::test]
async fn pinned_chat_sse_fixture_matches_chunks_usage_and_terminal_frame() {
    let fixture: Value = serde_json::from_str(CHAT_STREAM).unwrap();
    let events = vec![
        Ok(GenerationEvent::Started {
            id: RequestId::new(),
        }),
        Ok(GenerationEvent::Delta {
            choice: 0,
            text: "Hello".into(),
        }),
        Ok(GenerationEvent::Finished {
            choice: 0,
            reason: FinishReason::Stop,
        }),
        Ok(GenerationEvent::Usage {
            prompt_tokens: 3,
            cached_tokens: 0,
            completion_tokens: 1,
        }),
    ];
    let stream: TextGenerationStream = Box::pin(futures_util::stream::iter(events));
    let response = stream_response(
        stream,
        CancellationToken::new(),
        ChatCompletionStream::new("fixture-model".into(), 1, 1, None, None),
        true,
        1,
    );
    assert_eq!(response.headers()[header::CACHE_CONTROL], "no-cache");
    assert_eq!(
        response.headers()[header::CONTENT_TYPE],
        "text/event-stream"
    );

    let body = axum::body::to_bytes(response.into_body(), usize::MAX)
        .await
        .unwrap();
    let body = String::from_utf8(body.to_vec()).unwrap();
    let mut actual = Vec::new();
    for line in body.lines() {
        let Some(data) = line.strip_prefix("data:") else {
            continue;
        };
        let data = data.trim_start();
        if data == "[DONE]" {
            actual.push(Value::String(data.to_owned()));
        } else {
            let mut value: Value = serde_json::from_str(data).unwrap();
            if let Some(id) = value.get("id").and_then(Value::as_str) {
                assert!(id.starts_with("chatcmpl-"));
                value["id"] = Value::String("<request-id>".into());
            }
            actual.push(value);
        }
    }
    assert_eq!(
        actual.as_slice(),
        fixture["events"].as_array().unwrap().as_slice()
    );
}

#[tokio::test]
async fn chat_sse_without_usage_finishes_with_done_and_no_usage_chunk() {
    let events = vec![
        Ok(GenerationEvent::Started {
            id: RequestId::new(),
        }),
        Ok(GenerationEvent::Delta {
            choice: 0,
            text: "ok".into(),
        }),
        Ok(GenerationEvent::Finished {
            choice: 0,
            reason: FinishReason::Stop,
        }),
        Ok(GenerationEvent::Usage {
            prompt_tokens: 2,
            cached_tokens: 0,
            completion_tokens: 1,
        }),
    ];
    let stream: TextGenerationStream = Box::pin(futures_util::stream::iter(events));
    let response = stream_response(
        stream,
        CancellationToken::new(),
        ChatCompletionStream::new("fixture-model".into(), 1, 1, None, None),
        false,
        1,
    );
    let body = axum::body::to_bytes(response.into_body(), usize::MAX)
        .await
        .unwrap();
    let body = String::from_utf8(body.to_vec()).unwrap();
    assert!(body.contains("data: [DONE]"));
    assert!(body.contains("\"reasoning_content\":\"ok\"") || body.contains("\"content\":\"ok\""));
    assert!(!body.contains("\"usage\""));
}

#[tokio::test]
async fn text_sse_without_usage_finishes_with_done_and_no_usage_chunk() {
    let events = vec![
        Ok(GenerationEvent::Started {
            id: RequestId::new(),
        }),
        Ok(GenerationEvent::Delta {
            choice: 0,
            text: "ok".into(),
        }),
        Ok(GenerationEvent::Finished {
            choice: 0,
            reason: FinishReason::Stop,
        }),
        Ok(GenerationEvent::Usage {
            prompt_tokens: 2,
            cached_tokens: 0,
            completion_tokens: 1,
        }),
    ];
    let stream: TextGenerationStream = Box::pin(futures_util::stream::iter(events));
    let response = stream_response(
        stream,
        CancellationToken::new(),
        TextCompletionStream::new("fixture-model".into(), 1, 1, vec![None]),
        false,
        1,
    );
    let body = axum::body::to_bytes(response.into_body(), usize::MAX)
        .await
        .unwrap();
    let body = String::from_utf8(body.to_vec()).unwrap();
    assert!(body.contains("data: [DONE]"));
    assert!(body.contains("\"text\":\"ok\""));
    assert!(!body.contains("\"usage\""));
}

#[tokio::test]
async fn pinned_completion_response_fixture_matches_non_streaming_choices() {
    let fixture: Value = serde_json::from_str(COMPLETION_RESPONSE).unwrap();
    let events = vec![
        Ok(GenerationEvent::Started {
            id: RequestId::new(),
        }),
        Ok(GenerationEvent::Delta {
            choice: 0,
            text: "Hello".into(),
        }),
        Ok(GenerationEvent::Delta {
            choice: 1,
            text: "Hi".into(),
        }),
        Ok(GenerationEvent::Finished {
            choice: 0,
            reason: FinishReason::Stop,
        }),
        Ok(GenerationEvent::Finished {
            choice: 1,
            reason: FinishReason::Stop,
        }),
        Ok(GenerationEvent::Usage {
            prompt_tokens: 3,
            cached_tokens: 0,
            completion_tokens: 2,
        }),
    ];
    let stream: TextGenerationStream = Box::pin(futures_util::stream::iter(events));
    let response = collect_text_completion(stream, "fixture-model".into(), 1, 2)
        .await
        .unwrap();
    let mut actual = serde_json::to_value(response).unwrap();
    assert!(actual["id"].as_str().unwrap().starts_with("cmpl-"));
    actual["id"] = Value::String("cmpl-<request-id>".into());
    assert_eq!(actual, fixture["response"]);
}

#[tokio::test]
async fn pinned_completion_sse_fixture_matches_choice_order_and_usage() {
    let fixture: Value = serde_json::from_str(COMPLETION_STREAM).unwrap();
    let events = vec![
        Ok(GenerationEvent::Started {
            id: RequestId::new(),
        }),
        Ok(GenerationEvent::Delta {
            choice: 0,
            text: "Hello".into(),
        }),
        Ok(GenerationEvent::Delta {
            choice: 1,
            text: "Hi".into(),
        }),
        Ok(GenerationEvent::Finished {
            choice: 0,
            reason: FinishReason::Stop,
        }),
        Ok(GenerationEvent::Finished {
            choice: 1,
            reason: FinishReason::Stop,
        }),
        Ok(GenerationEvent::Usage {
            prompt_tokens: 3,
            cached_tokens: 0,
            completion_tokens: 2,
        }),
    ];
    let stream: TextGenerationStream = Box::pin(futures_util::stream::iter(events));
    let response = stream_response(
        stream,
        CancellationToken::new(),
        TextCompletionStream::new("fixture-model".into(), 1, 1, vec![None]),
        true,
        2,
    );
    assert_eq!(response.headers()[header::CACHE_CONTROL], "no-cache");
    assert_eq!(
        response.headers()[header::CONTENT_TYPE],
        "text/event-stream"
    );

    let body = axum::body::to_bytes(response.into_body(), usize::MAX)
        .await
        .unwrap();
    let body = String::from_utf8(body.to_vec()).unwrap();
    let mut actual = Vec::new();
    for line in body.lines() {
        let Some(data) = line.strip_prefix("data:") else {
            continue;
        };
        let data = data.trim_start();
        if data == "[DONE]" {
            actual.push(Value::String(data.to_owned()));
        } else {
            let mut value: Value = serde_json::from_str(data).unwrap();
            if let Some(id) = value.get("id").and_then(Value::as_str) {
                assert!(id.starts_with("cmpl-"));
                value["id"] = Value::String("cmpl-<request-id>".into());
            }
            actual.push(value);
        }
    }
    assert_eq!(
        actual.as_slice(),
        fixture["events"].as_array().unwrap().as_slice()
    );
}

#[test]
fn strict_chat_tools_are_explicitly_rejected() {
    let strict_chat_tool = json!({"type":"function","function":{"name":"weather","strict":true}});
    assert!(matches!(
        input::chat_tools(Some(vec![strict_chat_tool])),
        Err(error) if error.status() == axum::http::StatusCode::UNPROCESSABLE_ENTITY
    ));
}
