//! CPU contracts use an injected executor; no checkpoints or devices are opened.

use std::{
    sync::{Arc, Mutex},
    time::Duration,
};

use axum::{body::to_bytes, http::StatusCode};
use tokio::sync::Notify;

use super::*;
use crate::{
    RequestId,
    config::EngineConfig,
    ports::{Executor, GenerationExecutor, GenerationStream},
    request::{FinishReason, GenerationEvent, RequestContext},
};

#[derive(Default)]
struct Probe {
    calls: Mutex<Vec<(GenerateInput, RequestContext, CancellationToken)>>,
    events: Mutex<Option<Vec<Result<GenerationEvent, EngineError>>>>,
    admitted: Notify,
    wait_in_admission: bool,
}

#[async_trait::async_trait]
impl Executor for Probe {
    fn is_ready(&self) -> bool {
        true
    }
    async fn shutdown(&self) -> Result<(), EngineError> {
        Ok(())
    }
}

#[async_trait::async_trait]
impl GenerationExecutor for Probe {
    fn context_window(&self) -> usize {
        1024
    }
    async fn generate(
        &self,
        input: GenerateInput,
        context: RequestContext,
        cancel: CancellationToken,
    ) -> Result<GenerationStream, EngineError> {
        self.calls.lock().unwrap().push((input, context, cancel));
        self.admitted.notify_one();
        if self.wait_in_admission {
            std::future::pending::<()>().await;
        }
        let events = self.events.lock().unwrap().take().unwrap_or_default();
        Ok(Box::pin(futures_util::stream::iter(events)))
    }
}

fn engine(probe: Arc<Probe>) -> ServingEngine {
    crate::engine::test_support::engine(EngineConfig::default(), probe)
}

fn request() -> Value {
    json!({"model": "transport-fixture", "input": "Hello", "store": false,
        "max_output_tokens": 8, "request_id": "responses-fixture"})
}

fn completed(reason: FinishReason) -> Arc<Probe> {
    Arc::new(Probe {
        events: Mutex::new(Some(vec![
            Ok(GenerationEvent::Started {
                id: RequestId::parse("responses-fixture").unwrap(),
            }),
            Ok(GenerationEvent::Delta {
                choice: 0,
                token_ids: vec![1],
            }),
            Ok(GenerationEvent::Delta {
                choice: 0,
                token_ids: vec![2],
            }),
            Ok(GenerationEvent::Finished { choice: 0, reason }),
            Ok(GenerationEvent::Usage {
                prompt_tokens: 7,
                cached_tokens: 3,
                completion_tokens: 2,
            }),
        ])),
        ..Probe::default()
    })
}

async fn call(engine: ServingEngine, body: Value) -> Result<Response, EngineError> {
    call_with_model_config(engine, body, crate::ServeModelConfig::default()).await
}

async fn call_with_model_config(
    engine: ServingEngine,
    body: Value,
    model_config: crate::ServeModelConfig,
) -> Result<Response, EngineError> {
    let engine = Arc::new(engine);
    responses(
        State(crate::ServeState::with_test_serve_model(
            engine,
            "transport-fixture",
            model_config,
        )),
        Ok(Json(serde_json::from_value(body).unwrap())),
    )
    .await
}

async fn body(response: Response) -> Value {
    serde_json::from_slice(&to_bytes(response.into_body(), 65536).await.unwrap()).unwrap()
}

#[tokio::test]
async fn text_response_preserves_generation_identity_text_usage_and_request_metadata() {
    let probe = completed(FinishReason::Stop);
    let mut wire = request();
    wire["instructions"] = json!("Be concise.");
    wire["user"] = json!("tenant-a");
    wire["adapter"] = json!("adapter-a");
    wire["temperature"] = json!(0);
    wire["top_p"] = json!(1);
    let before = unix_seconds();
    let response = call(engine(probe.clone()), wire).await.unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    assert!(
        response.headers()["content-type"]
            .to_str()
            .unwrap()
            .starts_with("application/json")
    );
    let response = body(response).await;
    assert_eq!(response["id"], "resp_responses-fixture");
    assert_eq!(response["object"], "response");
    assert_eq!(response["model"], "transport-fixture");
    assert!((before..=unix_seconds()).contains(&response["created_at"].as_u64().unwrap()));
    assert_eq!(response["status"], "completed");
    assert!(response["incomplete_details"].is_null());
    assert!(response["error"].is_null());
    assert_eq!(
        response["output"],
        json!([{"id":"msg_responses-fixture", "type":"message", "role":"assistant", "status":"completed",
        "content":[{"type":"output_text", "text":"Hello 세계", "annotations":[]}]}])
    );
    assert_eq!(
        response["usage"],
        json!({"input_tokens":7, "input_tokens_details":{"cached_tokens":3,"cache_write_tokens":0},
        "output_tokens":2,"output_tokens_details":{"reasoning_tokens":0},"total_tokens":9})
    );
    assert_eq!(response["store"], false);
    assert_eq!(response["background"], false);
    assert_eq!(response["instructions"], "Be concise.");
    assert_eq!(response["max_output_tokens"], 8);
    assert_eq!(response["user"], "tenant-a");
    let calls = probe.calls.lock().unwrap();
    assert_eq!(calls.len(), 1);
    let (input, context, cancel) = &calls[0];
    let Prompt::Chat(messages) = input.prompt() else {
        panic!("Responses must use the shared chat prompt path")
    };
    assert_eq!(messages.len(), 2);
    assert_eq!(messages[0].role, "system");
    assert!(matches!(&messages[0].content[..], [ContentPart::Text(text)] if text == "Be concise."));
    assert_eq!(messages[1].role, "user");
    assert!(matches!(&messages[1].content[..], [ContentPart::Text(text)] if text == "Hello"));
    assert_eq!(input.max_output_tokens(), 8);
    assert_eq!(context.id().as_str(), "responses-fixture");
    assert_eq!(context.tenant(), Some("tenant-a"));
    assert_eq!(context.adapter(), Some("adapter-a"));
    assert!(cancel.is_cancelled());
}

#[tokio::test]
async fn message_history_maps_text_parts_in_order_and_uses_the_shared_default_limit() {
    let mut wire = request();
    wire.as_object_mut().unwrap().remove("max_output_tokens");
    wire["input"] = json!([
        {"role":"user","content":[{"type":"input_text","text":"First"},{"type":"input_text","text":" second"}]},
        {"type":"message","role":"assistant","content":[{"type":"output_text","text":"Reply"}]},
        {"role":"user","content":"Continue"},
    ]);
    let wire: ResponsesRequest = serde_json::from_value(wire).unwrap();
    let default_output = crate::RequestLimits::default().input.max_output_tokens;
    let text_processors = crate::text::TextProcessors::with_test_model("transport-fixture");
    let cancel = CancellationToken::new();
    let (request, _, _, _) = wire
        .into_generation(None, default_output, &text_processors, &cancel)
        .await
        .unwrap();
    let (_, _, input) = request.into_parts();
    assert_eq!(input.max_output_tokens(), default_output);
    assert!(!input.prompt_tokens().is_empty());
}

#[tokio::test]
async fn output_limit_returns_an_incomplete_response_with_the_generated_text() {
    let response = body(
        call(engine(completed(FinishReason::Length)), request())
            .await
            .unwrap(),
    )
    .await;
    assert_eq!(response["status"], "incomplete");
    assert_eq!(
        response["incomplete_details"],
        json!({"reason":"max_output_tokens"})
    );
    assert_eq!(response["output"][0]["status"], "incomplete");
    assert_eq!(response["output"][0]["content"][0]["text"], "Hello 세계");
    assert_eq!(response["usage"]["output_tokens"], 2);
}

#[tokio::test]
async fn unsupported_protocol_features_are_rejected_before_executor_admission() {
    let cases = [
        ("store", json!(true)),
        ("store", Value::Null),
        ("background", json!(true)),
        ("previous_response_id", json!("resp_previous")),
        ("conversation", json!("conversation-a")),
        ("tools", json!([{"type":"function","name":"weather"}])),
        ("tool_choice", json!("required")),
        ("max_tool_calls", json!(1)),
        ("reasoning", json!({"effort":"high"})),
        ("text", json!({"format":{"type":"json_object"}})),
        ("truncation", json!("auto")),
        ("include", json!(["message.output_text.logprobs"])),
        ("temperature", json!(0.7)),
        ("temperature", json!(1e-100)),
        ("metadata", json!({"key":"value"})),
        ("unknown_option", json!(true)),
        ("input", json!([{"role":"tool","content":"result"}])),
        (
            "input",
            json!([{"role":"user","content":[{"type":"input_text","text":"Describe"},{"type":"input_image","image_url":"https://example.com/image.png"}]}]),
        ),
        (
            "input",
            json!([{"role":"user","content":[{"type":"input_audio","input_audio":{"data":"AA==","format":"wav"}}]}]),
        ),
    ];
    for (field, value) in cases {
        let probe = Arc::new(Probe::default());
        let mut wire = request();
        wire[field] = value;
        let error = call(engine(probe.clone()), wire).await.unwrap_err();
        assert!(
            matches!(error, EngineError::Unsupported(_)),
            "{field}: {error}"
        );
        let response = error.into_response();
        assert_eq!(
            response.status(),
            StatusCode::UNPROCESSABLE_ENTITY,
            "{field}"
        );
        assert_eq!(
            body(response).await["error"]["type"],
            "unsupported_operation"
        );
        assert!(probe.calls.lock().unwrap().is_empty(), "{field}");
    }
    let mut wire = request();
    wire.as_object_mut().unwrap().remove("store");
    assert!(
        matches!(call(engine(Arc::new(Probe::default())), wire).await, Err(EngineError::Unsupported(message)) if message.contains("store"))
    );
}

#[tokio::test]
async fn malformed_text_requests_are_rejected_and_inert_defaults_are_accepted() {
    for (field, value) in [
        ("max_output_tokens", json!(0)),
        ("input", json!([])),
        ("input", json!(123)),
        ("input", json!([{"role":"invalid-role","content":"Hello"}])),
        ("input", json!([{"role":"user","content":null}])),
        (
            "input",
            json!([{"type":"function_call_output","call_id":"missing","output":"result"}]),
        ),
        (
            "input",
            json!([{"role":"user","content":[{"text":"Hello"}]}]),
        ),
        (
            "input",
            json!([{"role":"user","content":[{"type":123,"text":"Hello"}]}]),
        ),
        ("temperature", json!(-1)),
        ("top_p", json!(2)),
        ("min_p", json!(-0.1)),
    ] {
        let mut wire = request();
        wire[field] = value;
        let error = call(engine(Arc::new(Probe::default())), wire)
            .await
            .unwrap_err();
        assert!(
            matches!(error, EngineError::InvalidRequest(_)),
            "{field}: {error}"
        );
        assert_eq!(
            crate::protocol::error::http_status(&error),
            StatusCode::BAD_REQUEST
        );
    }
    let mut wire = request();
    for (field, value) in [
        ("stream", json!(false)),
        ("background", json!(false)),
        ("tools", json!([])),
        ("tool_choice", json!("none")),
        ("include", json!([])),
        ("truncation", json!("disabled")),
        ("text", json!({"format":{"type":"text"}})),
    ] {
        wire[field] = value;
    }
    let response = body(
        call(engine(completed(FinishReason::Stop)), wire)
            .await
            .unwrap(),
    )
    .await;
    assert_eq!(response["tool_choice"], "none");
    assert_eq!(response["text"], json!({"format":{"type":"text"}}));
}

#[tokio::test]
async fn generation_errors_and_unfinished_streams_never_become_success_responses() {
    for events in [
        vec![Err(EngineError::Device("fixture failure".into()))],
        vec![Ok(GenerationEvent::Started {
            id: RequestId::new(),
        })],
    ] {
        let probe = Arc::new(Probe {
            events: Mutex::new(Some(events)),
            ..Probe::default()
        });
        let error = call(engine(probe.clone()), request()).await.unwrap_err();
        assert_eq!(
            crate::protocol::error::http_status(&error),
            StatusCode::INTERNAL_SERVER_ERROR
        );
        assert!(probe.calls.lock().unwrap()[0].2.is_cancelled());
    }
}

#[tokio::test]
async fn dropping_response_admission_cancels_the_existing_generation_request() {
    let probe = Arc::new(Probe {
        wait_in_admission: true,
        ..Probe::default()
    });
    let engine = engine(probe.clone());
    let task = tokio::spawn(call(engine, request()));
    tokio::time::timeout(Duration::from_secs(1), probe.admitted.notified())
        .await
        .unwrap();
    let cancel = probe.calls.lock().unwrap()[0].2.clone();
    task.abort();
    assert!(task.await.unwrap_err().is_cancelled());
    tokio::time::timeout(Duration::from_secs(1), cancel.cancelled())
        .await
        .unwrap();
}

async fn stream_events(response: Response) -> Vec<Value> {
    assert_eq!(response.headers()["content-type"], "text/event-stream");
    assert_eq!(response.headers()["cache-control"], "no-cache");
    let bytes = to_bytes(response.into_body(), 65536).await.unwrap();
    let text = String::from_utf8(bytes.to_vec()).unwrap();
    assert!(
        !text.contains("[DONE]"),
        "Responses terminates with a response event"
    );
    let mut values = Vec::new();
    for block in text.split("\n\n").filter(|block| !block.is_empty()) {
        let kind = block
            .lines()
            .find_map(|line| line.strip_prefix("event: "))
            .unwrap();
        let data = block
            .lines()
            .find_map(|line| line.strip_prefix("data: "))
            .unwrap();
        let value: Value = serde_json::from_str(data).unwrap();
        assert_eq!(value["type"], kind);
        assert_eq!(value["sequence_number"], values.len());
        values.push(value);
    }
    values
}

#[tokio::test]
async fn streaming_response_preserves_full_lifecycle_and_matches_nonstream_output() {
    for reason in [FinishReason::Stop, FinishReason::Length] {
        let nonstream = body(
            call(engine(completed(reason.clone())), request())
                .await
                .unwrap(),
        )
        .await;
        let mut wire = request();
        wire["stream"] = json!(true);
        let events =
            stream_events(call(engine(completed(reason.clone())), wire).await.unwrap()).await;
        let expected_terminal = if reason == FinishReason::Length {
            "response.incomplete"
        } else {
            "response.completed"
        };
        assert_eq!(
            events
                .iter()
                .map(|event| event["type"].as_str().unwrap())
                .collect::<Vec<_>>(),
            [
                "response.created",
                "response.in_progress",
                "response.output_item.added",
                "response.content_part.added",
                "response.output_text.delta",
                "response.output_text.delta",
                "response.output_text.done",
                "response.content_part.done",
                "response.output_item.done",
                expected_terminal
            ]
        );
        assert_eq!(events[0]["response"]["status"], "in_progress");
        assert_eq!(events[0]["response"]["output"], json!([]));
        assert!(events[0]["response"]["usage"].is_null());
        assert_eq!(events[2]["item"]["id"], "msg_responses-fixture");
        assert_eq!(events[2]["item"]["status"], "in_progress");
        assert_eq!(events[3]["item_id"], "msg_responses-fixture");
        assert_eq!(events[4]["delta"], "Hello ");
        assert_eq!(events[5]["delta"], "세계");
        assert_eq!(events[6]["text"], "Hello 세계");
        assert_eq!(events[7]["part"], nonstream["output"][0]["content"][0]);
        assert_eq!(events[8]["item"], nonstream["output"][0]);
        let mut terminal = events.last().unwrap()["response"].clone();
        let mut nonstream = nonstream;
        terminal.as_object_mut().unwrap().remove("created_at");
        nonstream.as_object_mut().unwrap().remove("created_at");
        assert_eq!(terminal, nonstream);
    }
}

#[tokio::test]
async fn streaming_errors_preserve_partial_text_and_end_with_failed_response() {
    let probe = completed(FinishReason::Stop);
    probe
        .events
        .lock()
        .unwrap()
        .as_mut()
        .unwrap()
        .insert(2, Err(EngineError::Device("fixture failure".into())));
    let mut wire = request();
    wire["stream"] = json!(true);
    let events = stream_events(call(engine(probe.clone()), wire).await.unwrap()).await;
    let error = &events[events.len() - 2];
    assert_eq!(error["type"], "error");
    assert_eq!(error["code"], "server_error");
    let failed = events.last().unwrap();
    assert_eq!(failed["type"], "response.failed");
    assert_eq!(failed["response"]["status"], "failed");
    assert_eq!(failed["response"]["error"]["code"], "server_error");
    assert_eq!(
        failed["response"]["output"][0]["content"][0]["text"],
        "Hello "
    );
    assert!(failed["response"]["usage"].is_null());
    assert!(probe.calls.lock().unwrap()[0].2.is_cancelled());
}

#[tokio::test]
async fn malformed_streams_fail_instead_of_emitting_completed_response() {
    let started = GenerationEvent::Started {
        id: RequestId::parse("responses-fixture").unwrap(),
    };
    let finished = GenerationEvent::Finished {
        choice: 0,
        reason: FinishReason::Stop,
    };
    let usage = GenerationEvent::Usage {
        prompt_tokens: 1,
        cached_tokens: 0,
        completion_tokens: 0,
    };
    for events in [
        vec![started.clone(), usage.clone()],
        vec![started.clone(), finished.clone()],
        vec![started.clone(), started.clone()],
        vec![
            started.clone(),
            finished.clone(),
            usage.clone(),
            usage.clone(),
        ],
        vec![GenerationEvent::Delta {
            choice: 0,
            token_ids: vec![1],
            text: "out of order".into(),
        }],
        vec![
            started,
            GenerationEvent::Delta {
                choice: 1,
                token_ids: vec![1],
                text: "wrong choice".into(),
            },
        ],
    ] {
        let probe = Arc::new(Probe {
            events: Mutex::new(Some(events.into_iter().map(Ok).collect())),
            ..Probe::default()
        });
        let mut wire = request();
        wire["stream"] = json!(true);
        let events = stream_events(call(engine(probe), wire).await.unwrap()).await;
        assert_eq!(events.last().unwrap()["type"], "response.failed");
        assert!(
            !events
                .iter()
                .any(|event| event["type"] == "response.completed")
        );
    }
}

#[tokio::test]
async fn dropping_an_unpolled_stream_body_cancels_generation() {
    let probe = completed(FinishReason::Stop);
    let mut wire = request();
    wire["stream"] = json!(true);
    let response = call(engine(probe.clone()), wire).await.unwrap();
    let cancel = probe.calls.lock().unwrap()[0].2.clone();
    assert!(!cancel.is_cancelled());
    drop(response);
    assert!(cancel.is_cancelled());
}

fn tool_engine(probe: Arc<Probe>) -> ServingEngine {
    let config = EngineConfig::default()
        .with_model(
            serde_json::from_value(json!({"alias":"transport-fixture","checkpoint":"transport-fixture","chips":[0],"tool_parser":"openai_json"})).unwrap(),
        )
        .unwrap();
    crate::engine::test_support::engine(config, probe)
}

fn function_tool() -> Value {
    json!({"type":"function","name":"weather","description":"Current weather","parameters":{"type":"object","properties":{"city":{"type":"string"}}}})
}

#[tokio::test]
async fn automatic_function_tools_use_the_shared_parser_and_stream_argument_lifecycle() {
    for streaming in [false, true] {
        let probe = completed(FinishReason::Stop);
        let output =
            json!({"tool_calls":[{"name":"weather","arguments":{"city":"Seoul"}}]}).to_string();
        {
            let events = &mut *probe.events.lock().unwrap();
            let events = events.as_mut().unwrap();
            events[1] = Ok(GenerationEvent::Delta {
                choice: 0,
                token_ids: vec![1],
                text: output,
            });
            let _ = events.remove(2);
        }
        let mut wire = request();
        wire["tools"] = json!([function_tool()]);
        wire["stream"] = json!(streaming);
        wire["parallel_tool_calls"] = json!(false);
        let response = call(tool_engine(probe.clone()), wire).await.unwrap();
        let response = if streaming {
            let events = stream_events(response).await;
            assert_eq!(
                events
                    .iter()
                    .map(|event| event["type"].as_str().unwrap())
                    .collect::<Vec<_>>(),
                [
                    "response.created",
                    "response.in_progress",
                    "response.output_item.added",
                    "response.function_call_arguments.delta",
                    "response.function_call_arguments.done",
                    "response.output_item.done",
                    "response.completed"
                ]
            );
            assert_eq!(events[2]["item"]["arguments"], "");
            assert_eq!(events[3]["delta"], "{\"city\":\"Seoul\"}");
            assert_eq!(events[4]["arguments"], events[3]["delta"]);
            assert_eq!(events[3]["item_id"], events[2]["item"]["id"]);
            events.last().unwrap()["response"].clone()
        } else {
            body(response).await
        };
        assert_eq!(response["status"], "completed");
        assert_eq!(response["output"].as_array().unwrap().len(), 1);
        let item = &response["output"][0];
        assert_eq!(item["type"], "function_call");
        assert_eq!(item["name"], "weather");
        assert_eq!(item["arguments"], "{\"city\":\"Seoul\"}");
        assert!(item["call_id"].as_str().unwrap().starts_with("call_"));
        assert_eq!(response["parallel_tool_calls"], false);
        assert_eq!(response["tools"], json!([function_tool()]));
        let calls = probe.calls.lock().unwrap();
        assert!(matches!(calls[0].0.prompt(),Prompt::ChatWithTools {tools,..} if tools.len()==1));
        assert!(!calls[0].0.sampling().skip_special_tokens);
    }
}

#[tokio::test]
async fn function_history_and_stop_controls_map_to_existing_generation_contracts() {
    let mut wire = request();
    wire["tools"] = json!([function_tool()]);
    wire["stop"] = json!(["END"]);
    wire["stop_token_ids"] = json!([3]);
    wire["ignore_eos"] = json!(true);
    wire["include_stop_str_in_output"] = json!(true);
    wire["skip_special_tokens"] = json!(false);
    wire["input"] = json!([
        {"role":"user","content":"Weather?"},
        {"type":"message","id":"msg_previous","status":"completed","role":"assistant","content":[{"type":"output_text","text":"Checking","annotations":[]}]},
        {"type":"function_call","id":"fc_previous","status":"completed","call_id":"call_previous","name":"weather","arguments":"{\"city\":\"Seoul\"}"},
        {"type":"function_call_output","call_id":"call_previous","output":"Sunny"},
        {"role":"user","content":"Summarize"},
    ]);
    let probe = completed(FinishReason::Stop);
    call(tool_engine(probe.clone()), wire).await.unwrap();
    let calls = probe.calls.lock().unwrap();
    let Prompt::ChatWithTools { messages, .. } = calls[0].0.prompt() else {
        panic!("expected tool history")
    };
    assert_eq!(messages.len(), 4);
    assert_eq!(messages[1].tool_calls.len(), 1);
    assert_eq!(messages[1].tool_calls[0].id, "call_previous");
    assert_eq!(messages[2].role, "tool");
    assert_eq!(messages[2].tool_call_id.as_deref(), Some("call_previous"));
    let sampling = calls[0].0.sampling();
    assert_eq!(sampling.stop, ["END"]);
    assert_eq!(sampling.sampler.stop_token_ids, [3]);
    assert!(sampling.ignore_eos);
    assert!(sampling.include_stop_str_in_output);
    assert!(!sampling.skip_special_tokens);
}

#[tokio::test]
async fn forced_strict_and_unknown_tools_are_explicitly_rejected() {
    for (field, value) in [
        ("tool_choice", json!("required")),
        ("tool_choice", json!({"type":"function","name":"weather"})),
        ("tools", json!([{"type":"web_search_preview"}])),
        (
            "tools",
            json!([{"type":"function","name":"weather","strict":true}]),
        ),
    ] {
        let probe = Arc::new(Probe::default());
        let mut wire = request();
        wire["tools"] = json!([function_tool()]);
        wire[field] = value;
        assert!(matches!(
            call(tool_engine(probe.clone()), wire).await,
            Err(EngineError::Unsupported(_))
        ));
        assert!(probe.calls.lock().unwrap().is_empty());
    }
}

#[tokio::test]
async fn configured_reasoning_is_rejected_when_accurate_usage_is_unavailable() {
    let probe = Arc::new(Probe::default());
    let config = EngineConfig::default()
        .with_model(
            serde_json::from_value(json!({"alias":"transport-fixture","checkpoint":"transport-fixture","chips":[0],"reasoning_parser":"qwen3"})).unwrap(),
        )
        .unwrap();
    let error = call(
        crate::engine::test_support::engine(config, probe.clone()),
        request(),
    )
    .await
    .unwrap_err();
    assert!(
        matches!(error,EngineError::Unsupported(message) if message.contains("reasoning-token usage"))
    );
    assert!(probe.calls.lock().unwrap().is_empty());
}

#[tokio::test]
async fn shared_greedy_sampling_and_template_controls_are_preserved() {
    let probe = completed(FinishReason::Stop);
    let mut wire = request();
    wire["temperature"] = json!(0.7);
    wire["top_k"] = json!(1);
    wire["top_p"] = json!(0.9);
    wire["seed"] = json!(42);
    wire["chat_template_kwargs"] = json!({"enable_thinking":false});
    let response = body(call(engine(probe.clone()), wire.clone()).await.unwrap()).await;
    assert_eq!(response["temperature"], json!(0.7));
    assert_eq!(response["top_p"], json!(0.9));
    wire["stream"] = json!(true);
    let events = stream_events(
        call(engine(completed(FinishReason::Stop)), wire)
            .await
            .unwrap(),
    )
    .await;
    assert_eq!(
        events.last().unwrap()["response"]["temperature"],
        response["temperature"]
    );
    assert_eq!(
        events.last().unwrap()["response"]["top_p"],
        response["top_p"]
    );
    let calls = probe.calls.lock().unwrap();
    let sampling = calls[0].0.sampling();
    assert_eq!(sampling.sampler.top_k, Some(1));
    assert_eq!(sampling.sampler.seed, Some(42));
    assert_eq!(sampling.chat_template_kwargs["enable_thinking"], false);
}

#[tokio::test]
async fn explicit_thinking_opt_out_uses_text_response_on_reasoning_profile() {
    let config = EngineConfig::default()
        .with_model(
            serde_json::from_value(json!({"alias":"transport-fixture","checkpoint":"transport-fixture","chips":[0],"reasoning_parser":"qwen3"})).unwrap(),
        )
        .unwrap();
    let mut wire = request();
    wire["chat_template_kwargs"] = json!({"enable_thinking":false});
    let response = body(
        call(
            crate::engine::test_support::engine(config, completed(FinishReason::Stop)),
            wire,
        )
        .await
        .unwrap(),
    )
    .await;
    assert_eq!(response["status"], "completed");
    assert_eq!(
        response["usage"]["output_tokens_details"]["reasoning_tokens"],
        0
    );
}
