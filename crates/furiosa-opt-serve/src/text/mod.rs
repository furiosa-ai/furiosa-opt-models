//! Serving-side text preparation, tokenization, and generated-token detokenization.

use std::{collections::HashMap, sync::Arc};

use serde_json::Value;
use tokio_util::sync::CancellationToken;

mod detokenizer;
mod generation;
mod input;
mod processor;
mod reasoning;
pub(crate) use detokenizer::IncrementalDetokenizer;
pub use generation::{TextGenerationEvent, TextGenerationStream, detokenize_generation};
pub(crate) use input::{
    validate_chat_conversation, validate_chat_conversation_with,
    validate_chat_tool_definitions_with,
};
pub use input::{
    AudioInputTask, ChatConversationMessage, ChatFunctionCall, ChatFunctionDefinition, ChatMessage,
    ChatToolCall, ChatToolDefinition, ContentPart, ImageDetail, Prompt,
};
pub use processor::PreparedGeneration;
pub use processor::{GenerationSettings, RerankPairTemplate, TextModelProcessor, TextProcessor};
pub use reasoning::ReasoningParser;
pub(crate) use reasoning::{ReasoningStream, split as split_reasoning};

#[cfg(test)]
mod tests;

use crate::{
    EngineError, ProcessingInputLimits,
    checkpoint::{CheckpointRevision, CheckpointSnapshot},
    engine::Engine,
    processing_config::ProcessingConfig,
    request::GenerateInput,
    tasks::TaskKind,
};
use processor::TextModelProcessor as LoadedTextModelProcessor;

#[derive(Clone, Default)]
pub struct TextProcessors {
    models: HashMap<String, LoadedTextModelProcessor>,
}

impl TextProcessors {
    pub async fn load(engine: &Engine, config: &ProcessingConfig) -> Result<Self, EngineError> {
        let report = engine.inspect(None)?;
        config.validate_for(engine, &report)?;
        let mut models = HashMap::new();
        for model in engine.config().models() {
            let Some(info) = report
                .models
                .iter()
                .find(|entry| entry.model.alias == model.alias)
            else {
                continue;
            };
            let needs_text = info.supported_tasks.iter().any(|task| {
                matches!(
                    task,
                    TaskKind::Generate
                        | TaskKind::Embed
                        | TaskKind::Rerank
                        | TaskKind::Classify
                        | TaskKind::GenerateVideo
                )
            });
            if !needs_text {
                continue;
            }
            let revision = model
                .revision
                .as_deref()
                .map(CheckpointRevision::parse)
                .transpose()?;
            let snapshot = CheckpointSnapshot::resolve(&model.checkpoint, revision)
                .await?
                .with_overrides(&model.hf_overrides);
            let processor_snapshot = snapshot.clone();
            let processor =
                tokio::task::spawn_blocking(move || TextProcessor::load(&processor_snapshot))
                    .await
                    .map_err(|error| {
                        EngineError::Internal(format!(
                            "load tokenizer for {:?}: {error}",
                            model.alias
                        ))
                    })??;
            if let Some(crate::profiles::SpeculationConfig::DraftModel {
                checkpoint,
                revision,
                ..
            }) = &model.speculation
            {
                let revision = revision
                    .as_deref()
                    .map(CheckpointRevision::parse)
                    .transpose()?;
                let draft_snapshot = CheckpointSnapshot::resolve(checkpoint, revision).await?;
                let draft_processor =
                    tokio::task::spawn_blocking(move || TextProcessor::load(&draft_snapshot))
                        .await
                        .map_err(|error| {
                            EngineError::Internal(format!(
                                "load draft tokenizer for {:?}: {error}",
                                model.alias
                            ))
                        })??;
                if !processor.same_vocabulary(&draft_processor) {
                    return Err(EngineError::Config(format!(
                        "target and draft token-to-ID mappings differ for model {:?}",
                        model.alias
                    )));
                }
            }
            let model_config = config.model(&model.alias);
            models.insert(
                model.alias.clone(),
                TextModelProcessor {
                    processor: Arc::new(processor),
                    input_limits: config.input_limits().clone(),
                    max_prompt_tokens: engine.config().limits().input.max_prompt_tokens,
                    rerank_template: model_config.rerank_pair_template,
                    tool_parser: model_config.tool_parser,
                    reasoning_parser: model_config.reasoning_parser,
                },
            );
        }
        Ok(Self { models })
    }

    pub fn get(&self, alias: &str) -> Result<&TextModelProcessor, EngineError> {
        self.models.get(alias).ok_or_else(|| {
            EngineError::Unsupported(format!("model {alias:?} has no configured text processor"))
        })
    }

    #[cfg(test)]
    pub(crate) fn with_test_model(alias: &str) -> Self {
        Self::with_test_model_config(
            alias,
            crate::ModelProcessingConfig {
                tool_parser: Some(crate::protocol::ChatToolParser::Qwen3),
                reasoning_parser: Some(ReasoningParser::Qwen3),
                rerank_pair_template: Some(RerankPairTemplate::Qwen3),
            },
        )
    }

    #[cfg(test)]
    pub(crate) fn with_test_model_config(
        alias: &str,
        config: crate::ModelProcessingConfig,
    ) -> Self {
        let processor = Arc::new(TextProcessor::test());
        Self {
            models: HashMap::from([(
                alias.to_owned(),
                TextModelProcessor {
                    processor,
                    input_limits: ProcessingInputLimits::default(),
                    max_prompt_tokens: furiosa_opt_engine::InputLimits::default().max_prompt_tokens,
                    rerank_template: config.rerank_pair_template,
                    tool_parser: config.tool_parser,
                    reasoning_parser: config.reasoning_parser,
                },
            )]),
        }
    }

    pub async fn prepare_generation(
        &self,
        alias: &str,
        prompt: Prompt,
        max_output_tokens: usize,
        settings: GenerationSettings,
        cancel: &CancellationToken,
    ) -> Result<PreparedGeneration, EngineError> {
        let estimated_bytes = generation_work_bytes(&prompt, &settings);
        if !uses_blocking_text_work(estimated_bytes) {
            crate::lifecycle::check_lifecycle(cancel, None)?;
            let skip_special_tokens = settings.skip_special_tokens;
            let prepared = if let Some(model) = self.models.get(alias) {
                PreparedGeneration {
                    input: model.prepare_generation(&prompt, max_output_tokens, settings)?,
                    processor: Some(model.processor_handle()),
                    skip_special_tokens,
                }
            } else {
                let Prompt::TokenIds(prompt_tokens) = prompt else {
                    return Err(EngineError::Unsupported(format!(
                        "model {alias:?} has no configured text processor"
                    )));
                };
                settings.validate()?;
                if !settings.stop.is_empty() || !settings.chat_template_kwargs.is_empty() {
                    return Err(EngineError::Unsupported(
                        "tokenized prompts cannot use string stops or chat template options without a tokenizer".into(),
                    ));
                }
                PreparedGeneration {
                    input: GenerateInput::new(
                        prompt_tokens,
                        max_output_tokens,
                        settings.sampler,
                        Vec::new(),
                    )?,
                    processor: None,
                    skip_special_tokens,
                }
            };
            crate::lifecycle::check_lifecycle(cancel, None)?;
            return Ok(prepared);
        }

        let model = self.models.get(alias).cloned();
        let alias = alias.to_owned();
        run_text_work(cancel, estimated_bytes, "text prompt tokenization", move || {
            settings.validate()?;
            let skip_special_tokens = settings.skip_special_tokens;
            if let Some(model) = model {
                let input = model.prepare_generation(&prompt, max_output_tokens, settings)?;
                return Ok(PreparedGeneration {
                    input,
                    processor: Some(Arc::clone(&model.processor)),
                    skip_special_tokens,
                });
            }
            let Prompt::TokenIds(prompt_tokens) = prompt else {
                return Err(EngineError::Unsupported(format!(
                    "model {alias:?} has no configured text processor"
                )));
            };
            if !settings.stop.is_empty() || !settings.chat_template_kwargs.is_empty() {
                return Err(EngineError::Unsupported(
                    "tokenized prompts cannot use string stops or chat template options without a tokenizer".into(),
                ));
            }
            let sampler = settings.sampler;
            let input = GenerateInput::new(prompt_tokens, max_output_tokens, sampler, Vec::new())?;
            Ok(PreparedGeneration { input, processor: None, skip_special_tokens })
        }).await
    }

    pub async fn prepare_embedding_batch(
        &self,
        alias: &str,
        input: Vec<String>,
        cancel: &CancellationToken,
    ) -> Result<Vec<Vec<u32>>, EngineError> {
        let model = self.get(alias)?.clone();
        let estimated_bytes = input
            .iter()
            .map(String::len)
            .fold(32usize, usize::saturating_add);
        let worker_cancel = cancel.clone();
        run_text_work(
            cancel,
            estimated_bytes,
            "embedding input tokenization",
            move || {
                input
                    .iter()
                    .map(|text| {
                        crate::lifecycle::check_lifecycle(&worker_cancel, None)?;
                        model.prepare_embedding(text)
                    })
                    .collect()
            },
        )
        .await
    }

    pub async fn prepare_rerank_batch(
        &self,
        alias: &str,
        query: String,
        documents: Arc<[String]>,
        cancel: &CancellationToken,
    ) -> Result<Vec<Vec<u32>>, EngineError> {
        let model = self.get(alias)?.clone();
        let estimated_bytes = documents
            .iter()
            .map(String::len)
            .fold(query.len().saturating_add(32), usize::saturating_add);
        let worker_cancel = cancel.clone();
        run_text_work(
            cancel,
            estimated_bytes,
            "rerank input tokenization",
            move || {
                documents
                    .iter()
                    .map(|document| {
                        crate::lifecycle::check_lifecycle(&worker_cancel, None)?;
                        model.prepare_rerank(&query, document)
                    })
                    .collect()
            },
        )
        .await
    }

    pub async fn prepare_classification_batch(
        &self,
        alias: &str,
        input: Vec<String>,
        cancel: &CancellationToken,
    ) -> Result<Vec<Vec<u32>>, EngineError> {
        let model = self.get(alias)?.clone();
        let estimated_bytes = input
            .iter()
            .map(String::len)
            .fold(32usize, usize::saturating_add);
        let worker_cancel = cancel.clone();
        run_text_work(
            cancel,
            estimated_bytes,
            "classification input tokenization",
            move || {
                input
                    .iter()
                    .map(|text| {
                        crate::lifecycle::check_lifecycle(&worker_cancel, None)?;
                        model.prepare_classification(text)
                    })
                    .collect()
            },
        )
        .await
    }

    pub async fn prepare_video_prompt(
        &self,
        alias: &str,
        text: String,
        cancel: &CancellationToken,
    ) -> Result<Vec<u32>, EngineError> {
        let model = self.get(alias)?.clone();
        let estimated_bytes = text.len().saturating_add(32);
        run_text_work(
            cancel,
            estimated_bytes,
            "video prompt tokenization",
            move || model.prepare_video_prompt(&text),
        )
        .await
    }
}

const INLINE_TEXT_WORK_BYTES: usize = 4 * 1024;

fn uses_blocking_text_work(estimated_bytes: usize) -> bool {
    estimated_bytes > INLINE_TEXT_WORK_BYTES
}

async fn run_text_work<T, F>(
    cancel: &CancellationToken,
    estimated_bytes: usize,
    task: &'static str,
    work: F,
) -> Result<T, EngineError>
where
    T: Send + 'static,
    F: FnOnce() -> Result<T, EngineError> + Send + 'static,
{
    if !uses_blocking_text_work(estimated_bytes) {
        crate::lifecycle::check_lifecycle(cancel, None)?;
        let result = work()?;
        crate::lifecycle::check_lifecycle(cancel, None)?;
        return Ok(result);
    }

    let worker_cancel = cancel.clone();
    crate::lifecycle::spawn_blocking(cancel, None, task, move || {
        crate::lifecycle::check_lifecycle(&worker_cancel, None)?;
        let result = work()?;
        crate::lifecycle::check_lifecycle(&worker_cancel, None)?;
        Ok(result)
    })
    .await
}

fn generation_work_bytes(prompt: &Prompt, settings: &GenerationSettings) -> usize {
    let prompt_bytes = match prompt {
        Prompt::Text(text) => text.len(),
        Prompt::Chat(messages) => messages.iter().fold(0usize, |total, message| {
            total
                .saturating_add(message.role.len())
                .saturating_add(content_bytes(&message.content).unwrap_or(usize::MAX))
        }),
        Prompt::ChatWithTools { messages, tools } => {
            let messages = messages.iter().fold(0usize, |total, message| {
                total
                    .saturating_add(message.role.len())
                    .saturating_add(message.name.as_ref().map_or(0, String::len))
                    .saturating_add(message.tool_call_id.as_ref().map_or(0, String::len))
                    .saturating_add(content_bytes(&message.content).unwrap_or(usize::MAX))
            });
            tools.iter().fold(messages, |total, tool| {
                total
                    .saturating_add(tool.function.name.len())
                    .saturating_add(tool.function.description.as_ref().map_or(0, String::len))
                    .saturating_add(json_value_bytes(&tool.function.parameters))
            })
        }
        Prompt::TokenIds(_) => 0,
        Prompt::Media(_) => usize::MAX,
    };
    let stops = settings
        .stop
        .iter()
        .map(String::len)
        .fold(0usize, usize::saturating_add);
    let template_args = settings
        .chat_template_kwargs
        .values()
        .map(json_value_bytes)
        .fold(0usize, usize::saturating_add);
    prompt_bytes
        .saturating_add(stops)
        .saturating_add(template_args)
        .saturating_add(32)
}

fn content_bytes(content: &[ContentPart]) -> Option<usize> {
    content.iter().try_fold(0usize, |total, part| match part {
        ContentPart::Text(text) => Some(total.saturating_add(text.len())),
        ContentPart::Image(_)
        | ContentPart::ImageWithDetail { .. }
        | ContentPart::Audio { .. }
        | ContentPart::Video { .. }
        | ContentPart::VideoContainer(_) => None,
    })
}

fn json_value_bytes(value: &Value) -> usize {
    match value {
        Value::Null => 4,
        Value::Bool(_) => 5,
        Value::Number(_) => 24,
        Value::String(value) => value.len(),
        Value::Array(values) => values
            .iter()
            .map(json_value_bytes)
            .fold(0usize, usize::saturating_add),
        Value::Object(values) => values.iter().fold(0usize, |total, (key, value)| {
            total
                .saturating_add(key.len())
                .saturating_add(json_value_bytes(value))
        }),
    }
}

#[cfg(test)]
mod text_work_policy_tests {
    use super::*;

    #[test]
    fn inline_estimate_includes_overhead_and_tool_schema() {
        let settings = GenerationSettings::default();
        let below = Prompt::Text("x".repeat(INLINE_TEXT_WORK_BYTES - 33));
        let above = Prompt::Text("x".repeat(INLINE_TEXT_WORK_BYTES - 31));
        assert_eq!(
            generation_work_bytes(&below, &settings),
            INLINE_TEXT_WORK_BYTES - 1
        );
        assert_eq!(
            generation_work_bytes(&above, &settings),
            INLINE_TEXT_WORK_BYTES + 1
        );
        assert!(!uses_blocking_text_work(generation_work_bytes(
            &below, &settings
        )));
        assert!(uses_blocking_text_work(generation_work_bytes(
            &above, &settings
        )));

        let tool_prompt = Prompt::ChatWithTools {
            messages: vec![ChatConversationMessage {
                role: "user".into(),
                content: vec![ContentPart::Text("hello".into())],
                name: None,
                tool_call_id: None,
                tool_calls: Vec::new(),
            }],
            tools: vec![ChatToolDefinition {
                function: ChatFunctionDefinition {
                    name: "weather".into(),
                    description: None,
                    parameters: Value::String("x".repeat(INLINE_TEXT_WORK_BYTES)),
                    strict: None,
                },
            }],
        };
        assert!(uses_blocking_text_work(generation_work_bytes(
            &tool_prompt,
            &settings
        )));

        let media_prompt = Prompt::Media(vec![ContentPart::Image(crate::codec::MediaInput {
            bytes: Vec::new(),
            mime_type: "image/png".into(),
        })]);
        assert!(uses_blocking_text_work(generation_work_bytes(
            &media_prompt,
            &settings
        )));
    }

    #[test]
    fn token_ids_stay_inline_without_text_controls() {
        let prompt = Prompt::TokenIds(vec![1, 2, 3]);
        assert!(!uses_blocking_text_work(generation_work_bytes(
            &prompt,
            &GenerationSettings::default(),
        )));
    }

    #[tokio::test(flavor = "current_thread")]
    async fn small_prompt_work_runs_inline() {
        let caller = std::thread::current().id();
        let cancel = CancellationToken::new();
        let actual = run_text_work(&cancel, INLINE_TEXT_WORK_BYTES, "inline test work", || {
            Ok(std::thread::current().id())
        })
        .await
        .unwrap();

        assert_eq!(actual, caller);
    }

    #[tokio::test(flavor = "current_thread")]
    async fn large_prompt_work_uses_blocking_pool() {
        let caller = std::thread::current().id();
        let cancel = CancellationToken::new();
        let actual = run_text_work(
            &cancel,
            INLINE_TEXT_WORK_BYTES + 1,
            "blocking test work",
            || Ok(std::thread::current().id()),
        )
        .await
        .unwrap();

        assert_ne!(actual, caller);
    }
}
