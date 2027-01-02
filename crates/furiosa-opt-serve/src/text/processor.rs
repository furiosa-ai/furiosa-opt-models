use std::{
    collections::{BTreeMap, HashSet},
    fs,
    path::Path,
    sync::Arc,
    time::Duration,
};

use minijinja::{Environment, Error, ErrorKind};
use sentencepiece_rust::{PieceType, SentencePieceProcessor};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tokenizers::Tokenizer;

use super::{
    ContentPart, Prompt, ReasoningParser,
    input::{ChatConversationMessage, ChatMessage, ChatToolDefinition, validate_chat_conversation},
};
use crate::{ProcessingInputLimits, protocol::ChatToolParser};
use furiosa_opt_engine::{
    EngineError,
    checkpoint::CheckpointSnapshot,
    request::{GenerateInput, SamplingOptions, TokenStopSequence},
};

/// Checkpoint-specific template used to tokenize reranker query/document pairs.
#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum RerankPairTemplate {
    Qwen3,
}

/// Per-checkpoint text codec for chat rendering, tokenization, and generated-ID decoding.
pub struct TextProcessor {
    tokenizer: TokenizerBackend,
    chat_environment: Environment<'static>,
    has_chat_template: bool,
    has_tool_chat_template: bool,
    tool_chat_template_uses_tools: bool,
    bos_token: Option<String>,
    eos_token: Option<String>,
    eos_token_ids: Vec<u32>,
}

/// Applies one model's processing policy around its checkpoint text codec.
#[derive(Clone)]
pub struct TextModelProcessor {
    pub(super) processor: Arc<TextProcessor>,
    pub(super) input_limits: ProcessingInputLimits,
    pub(super) max_prompt_tokens: usize,
    pub(super) rerank_template: Option<RerankPairTemplate>,
    pub(super) tool_parser: Option<ChatToolParser>,
    pub(super) reasoning_parser: Option<ReasoningParser>,
}

/// Token-ID engine request plus the optional text codec needed to decode its response.
pub struct PreparedGeneration {
    pub input: GenerateInput,
    pub processor: Option<Arc<TextProcessor>>,
    pub skip_special_tokens: bool,
}

impl TextModelProcessor {
    pub fn processor(&self) -> &TextProcessor {
        &self.processor
    }
    pub fn processor_handle(&self) -> Arc<TextProcessor> {
        Arc::clone(&self.processor)
    }
    pub fn input_limits(&self) -> &ProcessingInputLimits {
        &self.input_limits
    }
    pub fn max_prompt_tokens(&self) -> usize {
        self.max_prompt_tokens
    }
    pub fn rerank_template(&self) -> Option<RerankPairTemplate> {
        self.rerank_template
    }
    pub fn tool_parser(&self) -> Option<crate::protocol::ChatToolParser> {
        self.tool_parser
    }
    pub fn reasoning_parser(&self) -> Option<ReasoningParser> {
        self.reasoning_parser
    }

    pub fn prepare_generation(
        &self,
        prompt: &Prompt,
        max_output_tokens: usize,
        settings: GenerationSettings,
    ) -> Result<GenerateInput, EngineError> {
        settings.validate()?;
        let prompt_tokens = self.processor.prepare_prompt(
            prompt,
            &settings.chat_template_kwargs,
            &self.input_limits,
            self.max_prompt_tokens,
        )?;
        let mut stop_sequences = settings
            .stop
            .iter()
            .map(|stop| {
                let token_ids = self.processor.tokenize_text(stop, false)?;
                if token_ids.is_empty() {
                    return Err(EngineError::InvalidRequest(
                        "stop string tokenized to an empty sequence".into(),
                    ));
                }
                Ok(TokenStopSequence {
                    token_ids,
                    include_in_output: settings.include_stop_str_in_output,
                })
            })
            .collect::<Result<Vec<_>, EngineError>>()?;
        let mut sampling = settings.sampler;
        if !settings.ignore_eos {
            sampling
                .stop_token_ids
                .extend(self.processor.eos_token_ids().iter().copied());
        }
        sampling.stop_token_ids.sort_unstable();
        sampling.stop_token_ids.dedup();
        // Keep the protocol's order for string stops while allowing direct token stops in the
        // model request's separate stop-token list.
        stop_sequences.shrink_to_fit();
        GenerateInput::new(prompt_tokens, max_output_tokens, sampling, stop_sequences)
    }

    pub fn prepare_embedding(&self, text: &str) -> Result<Vec<u32>, EngineError> {
        self.processor
            .prepare_text(text, &self.input_limits, self.max_prompt_tokens)
    }

    pub fn prepare_rerank(&self, query: &str, document: &str) -> Result<Vec<u32>, EngineError> {
        let template = self.rerank_template.ok_or_else(|| {
            EngineError::Unsupported("model has no reranking pair template".into())
        })?;
        self.processor.prepare_rerank_pair(
            query,
            document,
            template,
            &self.input_limits,
            self.max_prompt_tokens,
        )
    }

    pub fn prepare_classification(&self, text: &str) -> Result<Vec<u32>, EngineError> {
        self.processor
            .prepare_text(text, &self.input_limits, self.max_prompt_tokens)
    }

    pub fn prepare_video_prompt(&self, text: &str) -> Result<Vec<u32>, EngineError> {
        self.processor
            .prepare_text(text, &self.input_limits, self.max_prompt_tokens)
    }

    pub fn prepare_embedding_batch(
        &self,
        input: Vec<String>,
    ) -> Result<Vec<Vec<u32>>, EngineError> {
        input
            .iter()
            .map(|text| self.prepare_embedding(text))
            .collect()
    }

    pub fn prepare_classification_batch(
        &self,
        input: Vec<String>,
    ) -> Result<Vec<Vec<u32>>, EngineError> {
        input
            .iter()
            .map(|text| self.prepare_classification(text))
            .collect()
    }
}

/// Wire-independent text generation controls. Stop strings and templates are resolved here,
/// before a token-only request enters `furiosa-opt-engine`.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(default, deny_unknown_fields)]
pub struct GenerationSettings {
    #[serde(flatten)]
    pub sampler: SamplingOptions,
    pub stop: Vec<String>,
    pub include_stop_str_in_output: bool,
    pub prompt_logprobs: Option<usize>,
    pub ignore_eos: bool,
    pub skip_special_tokens: bool,
    pub chat_template_kwargs: BTreeMap<String, Value>,
}

impl Default for GenerationSettings {
    fn default() -> Self {
        Self {
            sampler: SamplingOptions::default(),
            stop: Vec::new(),
            include_stop_str_in_output: false,
            prompt_logprobs: None,
            ignore_eos: false,
            skip_special_tokens: true,
            chat_template_kwargs: BTreeMap::new(),
        }
    }
}

impl GenerationSettings {
    pub fn validate(&self) -> Result<(), EngineError> {
        self.sampler.validate()?;
        if ["messages", "tools", "bos_token", "eos_token"]
            .iter()
            .any(|key| self.chat_template_kwargs.contains_key(*key))
        {
            return Err(EngineError::InvalidRequest(
                "chat_template_kwargs cannot replace request messages, tools or checkpoint tokens"
                    .into(),
            ));
        }
        if self.prompt_logprobs.is_some() {
            return Err(EngineError::Unsupported(
                "prompt logprobs require vocabulary logits, which the engine does not expose"
                    .into(),
            ));
        }
        if self.stop.iter().any(String::is_empty) {
            return Err(EngineError::InvalidRequest(
                "stop strings must not be empty".into(),
            ));
        }
        Ok(())
    }
}

enum TokenizerBackend {
    HuggingFace(Tokenizer),
    SentencePiece {
        processor: SentencePieceProcessor,
        add_bos_token: bool,
        add_eos_token: bool,
        bos_token_id: Option<u32>,
        eos_token_id: Option<u32>,
        special_token_ids: HashSet<u32>,
    },
}

const QWEN3_RERANK_CHAT_TEMPLATE: &str = include_str!("qwen3_reranker.jinja");

fn chat_environment(
    chat_template: Option<String>,
    tool_chat_template: Option<String>,
) -> Result<Environment<'static>, EngineError> {
    let mut environment = Environment::new();
    environment.add_function("raise_exception", |message: String| -> Result<(), Error> {
        Err(Error::new(ErrorKind::InvalidOperation, message))
    });
    environment.set_unknown_method_callback(|_, value, method, args| {
        let Some(value) = value.as_str() else {
            return Err(Error::from(ErrorKind::UnknownMethod));
        };
        let [argument] = args else {
            return Err(Error::from(ErrorKind::UnknownMethod));
        };
        let Some(argument) = argument.as_str() else {
            return Err(Error::from(ErrorKind::UnknownMethod));
        };
        let result = match method {
            "startswith" => value.starts_with(argument),
            "endswith" => value.ends_with(argument),
            _ => return Err(Error::from(ErrorKind::UnknownMethod)),
        };
        Ok(minijinja::Value::from(result))
    });
    environment
        .add_template_owned("rerank", QWEN3_RERANK_CHAT_TEMPLATE.to_owned())
        .map_err(|error| EngineError::Config(format!("invalid rerank chat_template: {error}")))?;
    if let Some(template) = chat_template {
        environment
            .add_template_owned("chat", template)
            .map_err(|error| EngineError::Config(format!("invalid chat_template: {error}")))?;
    }
    if let Some(template) = tool_chat_template {
        environment
            .add_template_owned("tools", template)
            .map_err(|error| {
                EngineError::Config(format!("invalid tool-use chat_template: {error}"))
            })?;
    }
    Ok(environment)
}

impl TokenizerBackend {
    fn token_id(&self, token: &str) -> Option<u32> {
        match self {
            Self::HuggingFace(tokenizer) => tokenizer.token_to_id(token),
            Self::SentencePiece { processor, .. } => processor
                .vocab()
                .piece_to_id(token.as_bytes())
                .and_then(|id| u32::try_from(id).ok()),
        }
    }

    fn contains_id(&self, id: u32) -> bool {
        match self {
            Self::HuggingFace(tokenizer) => tokenizer.id_to_token(id).is_some(),
            Self::SentencePiece { processor, .. } => {
                usize::try_from(id).is_ok_and(|index| index < processor.vocab().len())
            }
        }
    }
}

impl TextProcessor {
    pub(crate) fn same_vocabulary(&self, other: &Self) -> bool {
        fn mapping(backend: &TokenizerBackend) -> std::collections::BTreeMap<String, u32> {
            match backend {
                TokenizerBackend::HuggingFace(tokenizer) => {
                    tokenizer.get_vocab(true).into_iter().collect()
                }
                TokenizerBackend::SentencePiece { processor, .. } => (0..processor.vocab().len())
                    .filter_map(|id| {
                        let id = i32::try_from(id).ok()?;
                        processor
                            .id_to_piece(id)
                            .map(|piece| (piece.to_owned(), id as u32))
                    })
                    .collect(),
            }
        }
        mapping(&self.tokenizer) == mapping(&other.tokenizer)
    }

    pub fn load(snapshot: &CheckpointSnapshot) -> Result<Self, EngineError> {
        let checkpoint = snapshot.path();
        let config_path = checkpoint.join("tokenizer_config.json");
        let config = if config_path.exists() {
            let bytes = fs::read(&config_path)?;
            serde_json::from_slice::<Value>(&bytes)?
        } else {
            Value::Null
        };
        let tokenizer = load_tokenizer(checkpoint, &config)?;
        let chat_template = match select_chat_template(config.get("chat_template"))? {
            Some(template) => Some(template),
            None => {
                let path = checkpoint.join("chat_template.jinja");
                path.exists()
                    .then(|| fs::read_to_string(path))
                    .transpose()?
            }
        };
        let tool_chat_template =
            select_tool_chat_template(config.get("chat_template"))?.or_else(|| {
                chat_template
                    .as_ref()
                    .filter(|template| template.contains("tools"))
                    .cloned()
            });
        let has_chat_template = chat_template.is_some();
        let has_tool_chat_template = tool_chat_template.is_some();
        let tool_chat_template_uses_tools = tool_chat_template
            .as_deref()
            .is_some_and(|template| template.contains("tools"));
        let chat_environment = chat_environment(chat_template, tool_chat_template)?;
        let checkpoint_config = snapshot.config("config.json")?;
        let root_config = &checkpoint_config;
        let root_config = root_config.get("text_config").unwrap_or(root_config);
        let generation_path = checkpoint.join("generation_config.json");
        let generation: Value = if generation_path.exists() {
            serde_json::from_slice(&fs::read(generation_path)?)?
        } else {
            Value::Null
        };
        let mut eos_token_ids = Vec::new();
        for value in [
            generation.get("eos_token_id"),
            root_config.get("eos_token_id"),
        ]
        .into_iter()
        .flatten()
        {
            if let Some(values) = value.as_array() {
                eos_token_ids.extend(
                    values
                        .iter()
                        .filter_map(Value::as_u64)
                        .filter_map(|v| u32::try_from(v).ok()),
                );
            } else if let Some(value) = value.as_u64().and_then(|v| u32::try_from(v).ok()) {
                eos_token_ids.push(value);
            }
        }
        if let Some(token) = special_token(&config, "eos_token")
            .as_deref()
            .and_then(|token| tokenizer.token_id(token))
        {
            eos_token_ids.push(token);
        }
        eos_token_ids.sort_unstable();
        eos_token_ids.dedup();
        Ok(Self {
            tokenizer,
            chat_environment,
            has_chat_template,
            has_tool_chat_template,
            tool_chat_template_uses_tools,
            bos_token: special_token(&config, "bos_token"),
            eos_token: special_token(&config, "eos_token"),
            eos_token_ids,
        })
    }

    #[cfg(test)]
    pub(super) fn test() -> Self {
        use tokenizers::{
            Tokenizer, models::wordlevel::WordLevel, pre_tokenizers::whitespace::Whitespace,
        };
        let vocab = [
            ("<unk>", 0),
            ("Hello", 1),
            ("hello", 2),
            ("world", 3),
            ("ok", 31),
            ("user", 4),
            ("assistant", 5),
            ("system", 6),
            ("Checking.", 7),
            ("END", 8),
            ("First", 9),
            ("second", 10),
            ("Reply", 11),
            ("Continue", 12),
            (
                r#"{"tool_calls":[{"name":"weather","arguments":{"city":"Seoul"}}]}"#,
                32,
            ),
        ]
        .into_iter()
        .map(|(token, id)| (token.to_owned(), id))
        .collect();
        let model = WordLevel::builder()
            .vocab(vocab)
            .unk_token("<unk>".into())
            .build()
            .expect("test word-level tokenizer is valid");
        let mut tokenizer = Tokenizer::new(model);
        tokenizer.with_pre_tokenizer(Some(Whitespace::default()));
        Self {
            tokenizer: TokenizerBackend::HuggingFace(tokenizer),
            chat_environment: chat_environment(
                Some("{% for message in messages %}{{ message.role }} {{ message.content }} {% endfor %}assistant".into()),
                Some("{% for message in messages %}{{ message.role }} {{ message.content }} {% endfor %}assistant".into()),
            ).expect("test chat templates are valid"),
            has_chat_template: true,
            has_tool_chat_template: true,
            tool_chat_template_uses_tools: true,
            bos_token: None,
            eos_token: None,
            eos_token_ids: Vec::new(),
        }
    }

    pub(crate) fn eos_token_ids(&self) -> &[u32] {
        &self.eos_token_ids
    }
    pub fn detokenize_tokens(
        &self,
        tokens: &[u32],
        skip_special_tokens: bool,
    ) -> Result<String, EngineError> {
        match &self.tokenizer {
            TokenizerBackend::HuggingFace(tokenizer) => tokenizer
                .decode(tokens, skip_special_tokens)
                .map_err(|error| {
                    EngineError::Device(format!("tokenizer detokenization failed: {error}"))
                }),
            TokenizerBackend::SentencePiece {
                processor,
                special_token_ids,
                ..
            } => {
                detokenize_sentencepiece(processor, special_token_ids, tokens, skip_special_tokens)
            }
        }
    }

    pub fn validate_chat_tool_support(&self) -> Result<(), EngineError> {
        if !self.has_tool_chat_template {
            return Err(EngineError::Unsupported(
                "tool parser requires a checkpoint tool-use chat template".into(),
            ));
        }
        if !self.tool_chat_template_uses_tools {
            return Err(EngineError::Unsupported(
                "tool parser requires a chat template that consumes the tools context".into(),
            ));
        }
        Ok(())
    }

    fn encode_prompt(
        &self,
        prompt: &Prompt,
        kwargs: &std::collections::BTreeMap<String, Value>,
    ) -> Result<Vec<u32>, EngineError> {
        let (text, add_special_tokens) = match prompt {
            Prompt::Text(text) => (text.clone(), true),
            Prompt::TokenIds(token_ids) => {
                if token_ids.is_empty() {
                    return Err(EngineError::InvalidRequest(
                        "token ID prompt must not be empty".into(),
                    ));
                }
                if let Some(token_id) = token_ids
                    .iter()
                    .copied()
                    .find(|&token_id| !self.tokenizer.contains_id(token_id))
                {
                    return Err(EngineError::InvalidRequest(format!(
                        "token ID {token_id} is outside the checkpoint tokenizer vocabulary"
                    )));
                }
                return Ok(token_ids.clone());
            }
            Prompt::Chat(messages) => {
                if kwargs.is_empty() {
                    (self.render_chat_with_thinking(messages, None)?, false)
                } else {
                    if !self.has_chat_template {
                        return Err(EngineError::Unsupported(
                            "checkpoint has no tokenizer chat_template".into(),
                        ));
                    }
                    let messages = messages
                        .iter()
                        .map(|m| ChatConversationMessage {
                            role: m.role.clone(),
                            content: m.content.clone(),
                            name: None,
                            tool_call_id: None,
                            tool_calls: Vec::new(),
                        })
                        .collect::<Vec<_>>();
                    (
                        self.render_chat_template("chat", &messages, None, None, Some(kwargs))?,
                        false,
                    )
                }
            }
            Prompt::ChatWithTools { messages, tools } => {
                if kwargs.is_empty() {
                    (self.render_chat_with_tools(messages, tools)?, false)
                } else {
                    if !self.has_tool_chat_template {
                        return Err(EngineError::Unsupported(
                            "checkpoint has no tool-use chat_template".into(),
                        ));
                    }
                    (
                        self.render_chat_template(
                            "tools",
                            messages,
                            None,
                            Some(tools),
                            Some(kwargs),
                        )?,
                        false,
                    )
                }
            }
            Prompt::Media(parts) => {
                let mut text = String::new();
                for part in parts {
                    match part {
                        ContentPart::Text(segment) => text.push_str(segment),
                        ContentPart::Image(_)
                        | ContentPart::ImageWithDetail { .. }
                        | ContentPart::Audio { .. }
                        | ContentPart::Video { .. }
                        | ContentPart::VideoContainer(_) => {
                            return Err(EngineError::Unsupported(
                                "this checkpoint's text model does not accept media prompts".into(),
                            ));
                        }
                    }
                }
                (text, true)
            }
        };
        self.tokenize_text(&text, add_special_tokens)
    }

    /// Validate and prepare a full request before the serving engine admits it to device work.
    pub fn prepare_prompt(
        &self,
        prompt: &Prompt,
        chat_template_kwargs: &std::collections::BTreeMap<String, Value>,
        limits: &ProcessingInputLimits,
        max_prompt_tokens: usize,
    ) -> Result<Vec<u32>, EngineError> {
        preflight_prompt(prompt, chat_template_kwargs, limits, max_prompt_tokens)?;
        check_prompt_length(
            self.encode_prompt(prompt, chat_template_kwargs)?,
            max_prompt_tokens,
        )
    }

    /// Tokenize a raw model prompt without adding tokenizer special tokens.
    pub fn prepare_text_without_special_tokens(
        &self,
        text: &str,
        limits: &ProcessingInputLimits,
        max_prompt_tokens: usize,
    ) -> Result<Vec<u32>, EngineError> {
        preflight_texts([text], limits)?;
        let tokens = self.tokenize_text(text, false)?;
        if tokens.is_empty() {
            return Err(EngineError::InvalidRequest(
                "tokenizer produced an empty text input".into(),
            ));
        }
        check_prompt_length(tokens, max_prompt_tokens)
    }

    /// Render and tokenize one reranking pair with the selected checkpoint task template.
    pub fn prepare_rerank_pair(
        &self,
        query: &str,
        document: &str,
        template: RerankPairTemplate,
        limits: &ProcessingInputLimits,
        max_prompt_tokens: usize,
    ) -> Result<Vec<u32>, EngineError> {
        if query.trim().is_empty() || document.trim().is_empty() {
            return Err(EngineError::InvalidRequest(
                "rerank query and document must not be empty".into(),
            ));
        }
        preflight_texts([query, document], limits)?;
        let rendered = match template {
            RerankPairTemplate::Qwen3 => {
                let messages = vec![
                    ChatConversationMessage {
                        role: "system".into(),
                        content: vec![ContentPart::Text(
                            "Given a web search query, retrieve relevant passages that answer the query"
                                .into(),
                        )],
                        name: None,
                        tool_call_id: None,
                        tool_calls: Vec::new(),
                    },
                    ChatConversationMessage {
                        role: "query".into(),
                        content: vec![ContentPart::Text(query.to_owned())],
                        name: None,
                        tool_call_id: None,
                        tool_calls: Vec::new(),
                    },
                    ChatConversationMessage {
                        role: "document".into(),
                        content: vec![ContentPart::Text(document.to_owned())],
                        name: None,
                        tool_call_id: None,
                        tool_calls: Vec::new(),
                    },
                ];
                self.render_chat_template("rerank", &messages, Some(false), None, None)?
            }
        };
        let tokens = self.tokenize_text(&rendered, false)?;
        check_prompt_length(tokens, max_prompt_tokens)
    }

    /// Tokenize one independent text input with the checkpoint tokenizer and enforce its token bound.
    pub fn prepare_text(
        &self,
        text: &str,
        limits: &ProcessingInputLimits,
        max_prompt_tokens: usize,
    ) -> Result<Vec<u32>, EngineError> {
        if text.trim().is_empty() {
            return Err(EngineError::InvalidRequest(
                "text input must not be empty".into(),
            ));
        }
        preflight_texts([text], limits)?;
        let tokens = self.tokenize_text(text, true)?;
        if tokens.is_empty() {
            return Err(EngineError::InvalidRequest(
                "tokenizer produced an empty text input".into(),
            ));
        }
        check_prompt_length(tokens, max_prompt_tokens)
    }

    fn render_chat_with_tools(
        &self,
        messages: &[ChatConversationMessage],
        tools: &[ChatToolDefinition],
    ) -> Result<String, EngineError> {
        if !self.has_tool_chat_template {
            return Err(EngineError::Unsupported(
                "checkpoint has no tool-use chat template".into(),
            ));
        }
        self.render_chat_template("tools", messages, None, Some(tools), None)
    }

    fn render_chat_with_thinking(
        &self,
        messages: &[ChatMessage],
        enable_thinking: Option<bool>,
    ) -> Result<String, EngineError> {
        if !self.has_chat_template {
            return Err(EngineError::Unsupported(
                "checkpoint has no tokenizer chat_template".into(),
            ));
        }
        let messages = messages
            .iter()
            .map(|message| ChatConversationMessage {
                role: message.role.clone(),
                content: message.content.clone(),
                name: None,
                tool_call_id: None,
                tool_calls: Vec::new(),
            })
            .collect::<Vec<_>>();
        self.render_chat_template("chat", &messages, enable_thinking, None, None)
    }

    fn render_chat_template(
        &self,
        template_name: &str,
        messages: &[ChatConversationMessage],
        enable_thinking: Option<bool>,
        tools: Option<&[ChatToolDefinition]>,
        kwargs: Option<&std::collections::BTreeMap<String, Value>>,
    ) -> Result<String, EngineError> {
        let messages = messages
            .iter()
            .map(|message| {
                let mut content = String::new();
                for part in &message.content {
                    match part {
                        ContentPart::Text(text) => content.push_str(text),
                        ContentPart::Image(_)
                        | ContentPart::ImageWithDetail { .. }
                        | ContentPart::Audio { .. }
                        | ContentPart::Video { .. }
                        | ContentPart::VideoContainer(_) => {
                            return Err(EngineError::Unsupported(
                                "chat media requires a native model media processor".into(),
                            ));
                        }
                    }
                }
                let mut value = json!({"role": message.role, "content": content});
                if let Some(name) = &message.name {
                    value["name"] = json!(name);
                }
                if let Some(tool_call_id) = &message.tool_call_id {
                    value["tool_call_id"] = json!(tool_call_id);
                }
                if !message.tool_calls.is_empty() {
                    value["tool_calls"] = json!(
                        message
                            .tool_calls
                            .iter()
                            .map(|call| json!({
                                "id": call.id,
                                "type": "function",
                                "function": call.function,
                            }))
                            .collect::<Vec<_>>()
                    );
                }
                Ok(value)
            })
            .collect::<Result<Vec<_>, EngineError>>()?;
        self.chat_environment
            .get_template(template_name)
            .and_then(|template| {
                let mut context = json!({
                    "messages": messages,
                    "add_generation_prompt": true,
                    "bos_token": self.bos_token,
                    "eos_token": self.eos_token,
                });
                if let Some(enable_thinking) = enable_thinking {
                    context["enable_thinking"] = json!(enable_thinking);
                }
                if let Some(tools) = tools {
                    context["tools"] = json!(
                        tools
                            .iter()
                            .map(|tool| json!({
                                "type": "function",
                                "function": tool.function,
                            }))
                            .collect::<Vec<_>>()
                    );
                }
                if let Some(kwargs) = kwargs {
                    context
                        .as_object_mut()
                        .expect("template context object")
                        .extend(
                            kwargs
                                .iter()
                                .map(|(key, value)| (key.clone(), value.clone())),
                        );
                }
                template.render(context)
            })
            .map_err(|error| {
                EngineError::InvalidRequest(format!("chat template render failed: {error}"))
            })
    }

    fn tokenize_text(&self, text: &str, add_special_tokens: bool) -> Result<Vec<u32>, EngineError> {
        match &self.tokenizer {
            TokenizerBackend::HuggingFace(tokenizer) => tokenizer
                .encode(text, add_special_tokens)
                .map(|encoding| encoding.get_ids().to_vec())
                .map_err(|error| {
                    EngineError::InvalidRequest(format!("tokenizer rejected text: {error}"))
                }),
            TokenizerBackend::SentencePiece {
                processor,
                add_bos_token,
                add_eos_token,
                bos_token_id,
                eos_token_id,
                ..
            } => {
                let mut tokens = processor.encode(text).map_err(|error| {
                    EngineError::InvalidRequest(format!("SentencePiece rejected text: {error}"))
                })?;
                if add_special_tokens {
                    if *add_bos_token {
                        let bos = bos_token_id.ok_or_else(|| {
                            EngineError::Config(
                                "SentencePiece tokenizer requests BOS but has no BOS token".into(),
                            )
                        })?;
                        tokens.insert(
                            0,
                            i32::try_from(bos).map_err(|_| {
                                EngineError::Config("BOS token ID exceeds i32".into())
                            })?,
                        );
                    }
                    if *add_eos_token {
                        let eos = eos_token_id.ok_or_else(|| {
                            EngineError::Config(
                                "SentencePiece tokenizer requests EOS but has no EOS token".into(),
                            )
                        })?;
                        tokens.push(
                            i32::try_from(eos).map_err(|_| {
                                EngineError::Config("EOS token ID exceeds i32".into())
                            })?,
                        );
                    }
                }
                tokens
                    .into_iter()
                    .map(|token| {
                        u32::try_from(token).map_err(|_| {
                            EngineError::Config("SentencePiece token ID is negative".into())
                        })
                    })
                    .collect()
            }
        }
    }
}

fn load_tokenizer(checkpoint: &Path, config: &Value) -> Result<TokenizerBackend, EngineError> {
    let tokenizer_path = checkpoint.join("tokenizer.json");
    if tokenizer_path.exists() {
        return Tokenizer::from_file(&tokenizer_path)
            .map(TokenizerBackend::HuggingFace)
            .map_err(|error| {
                EngineError::Config(format!("tokenizer {:?}: {error}", tokenizer_path))
            });
    }

    let sentencepiece_path = ["tokenizer.model", "sentencepiece.bpe.model", "spiece.model"]
        .into_iter()
        .map(|file| checkpoint.join(file))
        .find(|path| path.exists())
        .ok_or_else(|| {
            EngineError::Config(format!(
                "checkpoint {:?} has neither tokenizer.json nor a supported SentencePiece model",
                checkpoint
            ))
        })?;
    let processor = SentencePieceProcessor::open(&sentencepiece_path).map_err(|error| {
        EngineError::Config(format!(
            "SentencePiece model {:?}: {error}",
            sentencepiece_path
        ))
    })?;
    let piece_id = |name: &str| {
        special_token(config, name)
            .and_then(|piece| processor.vocab().piece_to_id(piece.as_bytes()))
            .and_then(|id| u32::try_from(id).ok())
    };
    let bos_token_id =
        piece_id("bos_token").or_else(|| u32::try_from(processor.vocab().bos_id).ok());
    let eos_token_id =
        piece_id("eos_token").or_else(|| u32::try_from(processor.vocab().eos_id).ok());
    let mut special_token_ids = HashSet::new();
    for id in 0..processor.piece_size() {
        if let Ok(id) = i32::try_from(id)
            && processor.vocab().kind(id) == Some(PieceType::Control)
            && let Ok(id) = u32::try_from(id)
        {
            special_token_ids.insert(id);
        }
    }
    for name in [
        "bos_token",
        "eos_token",
        "unk_token",
        "pad_token",
        "sep_token",
        "cls_token",
        "mask_token",
    ] {
        if let Some(id) = piece_id(name) {
            special_token_ids.insert(id);
        }
    }
    if let Some(tokens) = config
        .get("additional_special_tokens")
        .and_then(Value::as_array)
    {
        for token in tokens {
            if let Some(piece) = token
                .as_str()
                .or_else(|| token.get("content").and_then(Value::as_str))
                && let Some(id) = processor.vocab().piece_to_id(piece.as_bytes())
                && let Ok(id) = u32::try_from(id)
            {
                special_token_ids.insert(id);
            }
        }
    }
    Ok(TokenizerBackend::SentencePiece {
        processor,
        add_bos_token: config
            .get("add_bos_token")
            .and_then(Value::as_bool)
            .unwrap_or(false),
        add_eos_token: config
            .get("add_eos_token")
            .and_then(Value::as_bool)
            .unwrap_or(false),
        bos_token_id,
        eos_token_id,
        special_token_ids,
    })
}

fn detokenize_sentencepiece(
    processor: &SentencePieceProcessor,
    special_token_ids: &HashSet<u32>,
    tokens: &[u32],
    skip_special_tokens: bool,
) -> Result<String, EngineError> {
    let tokens = tokens
        .iter()
        .map(|token| {
            i32::try_from(*token)
                .map_err(|_| EngineError::Device("token ID exceeds SentencePiece range".into()))
        })
        .collect::<Result<Vec<_>, _>>()?;
    if skip_special_tokens {
        let tokens = tokens
            .into_iter()
            .filter(|token| {
                u32::try_from(*token)
                    .ok()
                    .is_none_or(|token| !special_token_ids.contains(&token))
            })
            .collect::<Vec<_>>();
        return processor.decode(&tokens).map_err(|error| {
            EngineError::Device(format!("tokenizer detokenization failed: {error}"))
        });
    }

    let mut decoded = String::new();
    let mut ordinary = Vec::new();
    for token in tokens {
        if u32::try_from(token)
            .ok()
            .is_some_and(|token| special_token_ids.contains(&token))
        {
            decoded.push_str(&processor.decode(&ordinary).map_err(|error| {
                EngineError::Device(format!("tokenizer detokenization failed: {error}"))
            })?);
            ordinary.clear();
            decoded.push_str(processor.id_to_piece(token).ok_or_else(|| {
                EngineError::Device("tokenizer returned an unknown special token ID".into())
            })?);
        } else {
            ordinary.push(token);
        }
    }
    decoded.push_str(&processor.decode(&ordinary).map_err(|error| {
        EngineError::Device(format!("tokenizer detokenization failed: {error}"))
    })?);
    Ok(decoded)
}

fn check_prompt_length(
    tokens: Vec<u32>,
    max_prompt_tokens: usize,
) -> Result<Vec<u32>, EngineError> {
    if tokens.len() > max_prompt_tokens {
        return Err(EngineError::InvalidRequest(format!(
            "tokenized prompt exceeds configured limit {}",
            max_prompt_tokens
        )));
    }
    Ok(tokens)
}

fn preflight_texts<'a>(
    texts: impl IntoIterator<Item = &'a str>,
    limits: &ProcessingInputLimits,
) -> Result<(), EngineError> {
    limits.validate()?;
    let mut usage = PromptUsage::default();
    for text in texts {
        usage.add_text(text, limits)?;
    }
    Ok(())
}

#[derive(Default)]
struct PromptUsage {
    text_bytes: usize,
    media_bytes: usize,
    video_frames: usize,
}

impl PromptUsage {
    fn add_text(&mut self, text: &str, limits: &ProcessingInputLimits) -> Result<(), EngineError> {
        if text.is_empty() {
            return Err(EngineError::InvalidRequest(
                "text input must not be empty".into(),
            ));
        }
        self.text_bytes = self
            .text_bytes
            .checked_add(text.len())
            .ok_or_else(|| EngineError::RequestTooLarge("text byte count overflow".into()))?;
        if self.text_bytes > limits.max_text_bytes {
            return Err(EngineError::RequestTooLarge(format!(
                "text input exceeds configured byte limit {}",
                limits.max_text_bytes
            )));
        }
        Ok(())
    }

    fn add_media(
        &mut self,
        media: &crate::MediaInput,
        limits: &ProcessingInputLimits,
    ) -> Result<(), EngineError> {
        if media.bytes.is_empty() || media.mime_type.trim().is_empty() {
            return Err(EngineError::InvalidRequest(
                "media payload and MIME type must not be empty".into(),
            ));
        }
        self.media_bytes = self
            .media_bytes
            .checked_add(media.bytes.len())
            .ok_or_else(|| EngineError::RequestTooLarge("media byte count overflow".into()))?;
        if self.media_bytes > limits.max_media_bytes {
            return Err(EngineError::RequestTooLarge(format!(
                "media input exceeds configured byte limit {}",
                limits.max_media_bytes
            )));
        }
        Ok(())
    }

    fn add_parts(
        &mut self,
        parts: &[ContentPart],
        limits: &ProcessingInputLimits,
    ) -> Result<(), EngineError> {
        for part in parts {
            match part {
                ContentPart::Text(text) => self.add_text(text, limits)?,
                ContentPart::Image(media)
                | ContentPart::ImageWithDetail { input: media, .. }
                | ContentPart::Audio { input: media, .. } => self.add_media(media, limits)?,
                ContentPart::Video { frames, audio } => {
                    if frames.is_empty() {
                        return Err(EngineError::InvalidRequest(
                            "video must contain at least one frame".into(),
                        ));
                    }
                    self.video_frames =
                        self.video_frames.checked_add(frames.len()).ok_or_else(|| {
                            EngineError::RequestTooLarge("video frame count overflow".into())
                        })?;
                    if self.video_frames > limits.max_video_frames {
                        return Err(EngineError::InvalidRequest(format!(
                            "video frame count exceeds configured limit {}",
                            limits.max_video_frames
                        )));
                    }
                    let mut previous = None;
                    for frame in frames {
                        if frame.timestamp
                            > Duration::from_secs(u64::from(limits.max_video_seconds))
                            || previous.is_some_and(|timestamp| frame.timestamp <= timestamp)
                        {
                            return Err(EngineError::InvalidRequest(
                                "video timestamps exceed configured limits or are not increasing"
                                    .into(),
                            ));
                        }
                        previous = Some(frame.timestamp);
                        self.add_media(&frame.image, limits)?;
                    }
                    if let Some(audio) = audio {
                        self.add_media(audio, limits)?;
                    }
                }
                ContentPart::VideoContainer(media) => self.add_media(media, limits)?,
            }
        }
        Ok(())
    }
}

fn preflight_prompt(
    prompt: &Prompt,
    kwargs: &BTreeMap<String, Value>,
    limits: &ProcessingInputLimits,
    max_prompt_tokens: usize,
) -> Result<(), EngineError> {
    limits.validate()?;
    let mut usage = PromptUsage::default();
    match prompt {
        Prompt::Text(text) => usage.add_text(text, limits)?,
        Prompt::TokenIds(tokens) => {
            if tokens.is_empty() || tokens.len() > max_prompt_tokens {
                return Err(EngineError::InvalidRequest(format!(
                    "prompt token count must be within 1..={max_prompt_tokens}"
                )));
            }
        }
        Prompt::Chat(messages) => {
            if messages.is_empty() {
                return Err(EngineError::InvalidRequest(
                    "chat prompt must contain a message".into(),
                ));
            }
            for message in messages {
                if message.role.trim().is_empty() {
                    return Err(EngineError::InvalidRequest(
                        "chat message role must not be empty".into(),
                    ));
                }
                usage.add_text(&message.role, limits)?;
                usage.add_parts(&message.content, limits)?;
            }
        }
        Prompt::ChatWithTools { messages, tools } => {
            validate_chat_conversation(messages, tools)?;
            for message in messages {
                usage.add_text(&message.role, limits)?;
                if let Some(name) = &message.name {
                    usage.add_text(name, limits)?;
                }
                if let Some(id) = &message.tool_call_id {
                    usage.add_text(id, limits)?;
                }
                for call in &message.tool_calls {
                    usage.add_text(&call.id, limits)?;
                    usage.add_text(&call.function.name, limits)?;
                }
                usage.add_parts(&message.content, limits)?;
            }
            for tool in tools {
                usage.add_text(&serde_json::to_string(tool)?, limits)?;
            }
        }
        Prompt::Media(parts) => usage.add_parts(parts, limits)?,
    }
    for (key, value) in kwargs {
        usage.add_text(key, limits)?;
        usage.add_text(&serde_json::to_string(value)?, limits)?;
    }
    Ok(())
}

fn select_chat_template(value: Option<&Value>) -> Result<Option<String>, EngineError> {
    let Some(value) = value else {
        return Ok(None);
    };
    if let Some(template) = value.as_str() {
        return Ok(Some(template.to_owned()));
    }
    let Some(entries) = value.as_array() else {
        return Err(EngineError::Config(
            "tokenizer_config chat_template must be a string or named template list".into(),
        ));
    };
    let selected = entries
        .iter()
        .find(|entry| entry.get("name").and_then(Value::as_str) == Some("default"))
        .or_else(|| entries.first())
        .and_then(|entry| entry.get("template"))
        .and_then(Value::as_str)
        .ok_or_else(|| EngineError::Config("chat_template list has no template string".into()))?;
    Ok(Some(selected.to_owned()))
}

fn select_tool_chat_template(value: Option<&Value>) -> Result<Option<String>, EngineError> {
    let Some(value) = value else {
        return Ok(None);
    };
    if let Some(template) = value.as_str() {
        return Ok(Some(template.to_owned()));
    }
    let Some(entries) = value.as_array() else {
        return Err(EngineError::Config(
            "tokenizer_config chat_template must be a string or named template list".into(),
        ));
    };
    Ok(entries
        .iter()
        .find(|entry| entry.get("name").and_then(Value::as_str) == Some("tool_use"))
        .and_then(|entry| entry.get("template"))
        .and_then(Value::as_str)
        .map(str::to_owned))
}

fn special_token(config: &Value, name: &str) -> Option<String> {
    let value = config.get(name)?;
    value
        .as_str()
        .or_else(|| value.get("content").and_then(Value::as_str))
        .map(str::to_owned)
}
