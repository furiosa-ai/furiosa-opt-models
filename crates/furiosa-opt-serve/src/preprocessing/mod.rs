use std::{collections::HashSet, fs, ops::Range, path::Path, time::Duration};

use minijinja::{Environment, Error, ErrorKind};
use sentencepiece_rust::{PieceType, SentencePieceProcessor};
use serde_json::{Value, json};
use tokenizers::Tokenizer;

mod gemma4;
mod video;

pub(crate) use gemma4::Gemma4MediaProcessor;
#[cfg(test)]
use gemma4::Gemma4MediaProfile;
use gemma4::MediaTokenIds;

use crate::config::InputLimits;
use crate::{
    ServeError,
    checkpoint::CheckpointSnapshot,
    request::{
        ChatConversationMessage, ChatMessage, ChatToolDefinition, ContentPart, EncodeInput,
        EncodeItem, GenerateInput, ImageDetail, MediaDigest, MediaInput, Modality, Prompt,
        RerankPairTemplate,
    },
    scheduling::{preflight_encode_input, preflight_generate, preflight_texts},
};
use video::decode_h264_mp4;

#[cfg(test)]
mod tests;

/// Checkpoint-owned text preprocessing. Media payload decoding and model-specific media
/// alignment stay in a native modality processor selected by the engine capability manifest.
pub struct Processor {
    tokenizer: TokenizerBackend,
    media_processor: Option<Gemma4MediaProcessor>,
    media_token_ids: Option<MediaTokenIds>,
    chat_template: Option<String>,
    tool_chat_template: Option<String>,
    bos_token: Option<String>,
    eos_token: Option<String>,
    eos_token_ids: Vec<u32>,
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

/// Checkpoint-native image, audio, and video-frame preprocessing for a media task.

/// A request after checkpoint tokenization and media preprocessing, before device execution.
#[derive(Debug)]
pub struct PreparedPrompt {
    token_ids: Vec<u32>,
    media: Vec<PreparedMediaSegment>,
    media_digest: Option<MediaDigest>,
}

impl PreparedPrompt {
    /// Consume prepared input into token IDs, media spans, and cache identity.
    pub fn into_parts(self) -> (Vec<u32>, Vec<PreparedMediaSegment>, Option<MediaDigest>) {
        (self.token_ids, self.media, self.media_digest)
    }
}

/// Preprocessed feature rows aligned to token positions in one prepared prompt.
#[derive(Debug)]
pub struct PreparedMediaSegment {
    modality: Modality,
    atomic_token_span: Range<usize>,
    feature_token_span: Range<usize>,
    media: ProcessedMedia,
}

impl PreparedMediaSegment {
    /// Image, audio, or video-frame modality represented by these feature rows.
    pub const fn modality(&self) -> Modality {
        self.modality
    }

    /// Full marker and feature span. Prefill must not split this model-declared media unit.
    pub fn atomic_token_span(&self) -> Range<usize> {
        self.atomic_token_span.clone()
    }

    /// Placeholder token span replaced by feature rows at the decoder embedding boundary.
    pub fn feature_token_span(&self) -> Range<usize> {
        self.feature_token_span.clone()
    }

    /// Checkpoint-preprocessed host media rows and geometry.
    pub const fn media(&self) -> &ProcessedMedia {
        &self.media
    }
}

#[derive(Debug)]
pub enum ProcessedMedia {
    Image {
        values: Vec<f32>,
        shape: [usize; 2],
        positions: Vec<[i32; 2]>,
        timestamp: Option<Duration>,
    },
    Audio {
        values: Vec<f32>,
        shape: [usize; 2],
    },
}

impl Processor {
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

    pub fn load(snapshot: &CheckpointSnapshot) -> Result<Self, ServeError> {
        let checkpoint = snapshot.path();
        let config_path = checkpoint.join("tokenizer_config.json");
        let config = if config_path.exists() {
            let bytes = fs::read(&config_path)?;
            serde_json::from_slice::<Value>(&bytes)?
        } else {
            Value::Null
        };
        let tokenizer = load_tokenizer(checkpoint, &config)?;
        let media_processor = Gemma4MediaProcessor::load_optional(snapshot)?;
        let media_token_ids = media_processor
            .as_ref()
            .map(|processor| processor.token_ids(&tokenizer))
            .transpose()?;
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
            media_processor,
            media_token_ids,
            chat_template,
            tool_chat_template,
            bos_token: special_token(&config, "bos_token"),
            eos_token: special_token(&config, "eos_token"),
            eos_token_ids,
        })
    }

    pub(crate) fn eos_token_ids(&self) -> &[u32] {
        &self.eos_token_ids
    }
    pub fn decode_tokens(
        &self,
        tokens: &[u32],
        skip_special_tokens: bool,
    ) -> Result<String, ServeError> {
        match &self.tokenizer {
            TokenizerBackend::HuggingFace(tokenizer) => tokenizer
                .decode(tokens, skip_special_tokens)
                .map_err(|error| ServeError::Device(format!("tokenizer decode failed: {error}"))),
            TokenizerBackend::SentencePiece {
                processor,
                special_token_ids,
                ..
            } => decode_sentencepiece(processor, special_token_ids, tokens, skip_special_tokens),
        }
    }

    pub fn validate_chat_tool_support(&self) -> Result<(), ServeError> {
        let Some(template) = &self.tool_chat_template else {
            return Err(ServeError::Unsupported(
                "tool parser requires a checkpoint tool-use chat template".into(),
            ));
        };
        if !template.contains("tools") {
            return Err(ServeError::Unsupported(
                "tool parser requires a chat template that consumes the tools context".into(),
            ));
        }
        Ok(())
    }

    fn encode_prompt(
        &self,
        prompt: &Prompt,
        kwargs: &std::collections::BTreeMap<String, Value>,
    ) -> Result<Vec<u32>, ServeError> {
        let (text, add_special_tokens) = match prompt {
            Prompt::Text(text) => (text.clone(), true),
            Prompt::TokenIds(token_ids) => {
                if token_ids.is_empty() {
                    return Err(ServeError::InvalidRequest(
                        "token ID prompt must not be empty".into(),
                    ));
                }
                if let Some(token_id) = token_ids
                    .iter()
                    .copied()
                    .find(|&token_id| !self.tokenizer.contains_id(token_id))
                {
                    return Err(ServeError::InvalidRequest(format!(
                        "token ID {token_id} is outside the checkpoint tokenizer vocabulary"
                    )));
                }
                return Ok(token_ids.clone());
            }
            Prompt::Chat(messages) => {
                if kwargs.is_empty() {
                    (self.render_chat(messages)?, false)
                } else {
                    let template = self.chat_template.as_ref().ok_or_else(|| {
                        ServeError::Unsupported("checkpoint has no tokenizer chat_template".into())
                    })?;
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
                        self.render_chat_template(template, &messages, None, None, Some(kwargs))?,
                        false,
                    )
                }
            }
            Prompt::ChatWithTools { messages, tools } => {
                if kwargs.is_empty() {
                    (self.render_chat_with_tools(messages, tools)?, false)
                } else {
                    let template = self.tool_chat_template.as_ref().ok_or_else(|| {
                        ServeError::Unsupported("checkpoint has no tool-use chat_template".into())
                    })?;
                    (
                        self.render_chat_template(
                            template,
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
                            return Err(ServeError::Unsupported(
                                "this checkpoint has no native media-conditioned decoder processor"
                                    .into(),
                            ));
                        }
                    }
                }
                (text, true)
            }
        };
        self.encode_text(&text, add_special_tokens)
    }

    /// Validate and prepare a full request before a frontend admits it to device work.
    #[cfg(test)]
    pub fn prepare_prompt(
        &self,
        request: &GenerateInput,
        limits: &InputLimits,
    ) -> Result<Vec<u32>, ServeError> {
        preflight_generate(request, limits)?;
        check_prompt_length(
            self.encode_prompt(request.prompt(), &request.sampling().chat_template_kwargs)?,
            limits,
        )
    }

    /// Tokenize text and preprocess media into placeholder-aligned features for decoder execution.
    pub fn prepare_generation(
        &self,
        request: &GenerateInput,
        limits: &InputLimits,
        step_row_budget: usize,
    ) -> Result<PreparedPrompt, ServeError> {
        gemma4::prepare_generation(self, request, limits, step_row_budget)
    }

    /// Tokenize a raw model prompt without adding tokenizer special tokens.
    pub fn prepare_text_without_special_tokens(
        &self,
        text: &str,
        limits: &InputLimits,
    ) -> Result<Vec<u32>, ServeError> {
        preflight_texts([text], limits)?;
        let tokens = self.encode_text(text, false)?;
        if tokens.is_empty() {
            return Err(ServeError::InvalidRequest(
                "tokenizer produced an empty text input".into(),
            ));
        }
        check_prompt_length(tokens, limits)
    }

    /// Render and tokenize one reranking pair with the selected checkpoint task template.
    pub fn prepare_rerank_pair(
        &self,
        query: &str,
        document: &str,
        template: RerankPairTemplate,
        limits: &InputLimits,
    ) -> Result<Vec<u32>, ServeError> {
        if query.trim().is_empty() || document.trim().is_empty() {
            return Err(ServeError::InvalidRequest(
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
                self.render_chat_template(
                    QWEN3_RERANK_CHAT_TEMPLATE,
                    &messages,
                    Some(false),
                    None,
                    None,
                )?
            }
        };
        let tokens = self.encode_text(&rendered, false)?;
        check_prompt_length(tokens, limits)
    }

    /// Tokenize one independent text input with the checkpoint tokenizer and enforce its token bound.
    pub fn prepare_text(&self, text: &str, limits: &InputLimits) -> Result<Vec<u32>, ServeError> {
        if text.trim().is_empty() {
            return Err(ServeError::InvalidRequest(
                "text input must not be empty".into(),
            ));
        }
        preflight_texts([text], limits)?;
        let tokens = self.encode_text(text, true)?;
        if tokens.is_empty() {
            return Err(ServeError::InvalidRequest(
                "tokenizer produced an empty text input".into(),
            ));
        }
        check_prompt_length(tokens, limits)
    }

    fn render_chat(&self, messages: &[ChatMessage]) -> Result<String, ServeError> {
        self.render_chat_with_thinking(messages, None)
    }

    fn render_chat_with_tools(
        &self,
        messages: &[ChatConversationMessage],
        tools: &[ChatToolDefinition],
    ) -> Result<String, ServeError> {
        let template = self.tool_chat_template.as_ref().ok_or_else(|| {
            ServeError::Unsupported("checkpoint has no tool-use chat template".into())
        })?;
        self.render_chat_template(template, messages, None, Some(tools), None)
    }

    fn render_chat_with_thinking(
        &self,
        messages: &[ChatMessage],
        enable_thinking: Option<bool>,
    ) -> Result<String, ServeError> {
        let template = self.chat_template.as_ref().ok_or_else(|| {
            ServeError::Unsupported("checkpoint has no tokenizer chat_template".into())
        })?;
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
        self.render_chat_template(template, &messages, enable_thinking, None, None)
    }

    fn render_chat_template(
        &self,
        template: &str,
        messages: &[ChatConversationMessage],
        enable_thinking: Option<bool>,
        tools: Option<&[ChatToolDefinition]>,
        kwargs: Option<&std::collections::BTreeMap<String, Value>>,
    ) -> Result<String, ServeError> {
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
                            return Err(ServeError::Unsupported(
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
            .collect::<Result<Vec<_>, ServeError>>()?;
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
            .add_template("chat", template)
            .map_err(|error| ServeError::Config(format!("invalid chat_template: {error}")))?;
        environment
            .get_template("chat")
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
                ServeError::InvalidRequest(format!("chat template render failed: {error}"))
            })
    }

    fn encode_text(&self, text: &str, add_special_tokens: bool) -> Result<Vec<u32>, ServeError> {
        match &self.tokenizer {
            TokenizerBackend::HuggingFace(tokenizer) => tokenizer
                .encode(text, add_special_tokens)
                .map(|encoding| encoding.get_ids().to_vec())
                .map_err(|error| {
                    ServeError::InvalidRequest(format!("tokenizer rejected text: {error}"))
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
                    ServeError::InvalidRequest(format!("SentencePiece rejected text: {error}"))
                })?;
                if add_special_tokens {
                    if *add_bos_token {
                        let bos = bos_token_id.ok_or_else(|| {
                            ServeError::Config(
                                "SentencePiece tokenizer requests BOS but has no BOS token".into(),
                            )
                        })?;
                        tokens.insert(
                            0,
                            i32::try_from(bos).map_err(|_| {
                                ServeError::Config("BOS token ID exceeds i32".into())
                            })?,
                        );
                    }
                    if *add_eos_token {
                        let eos = eos_token_id.ok_or_else(|| {
                            ServeError::Config(
                                "SentencePiece tokenizer requests EOS but has no EOS token".into(),
                            )
                        })?;
                        tokens.push(
                            i32::try_from(eos).map_err(|_| {
                                ServeError::Config("EOS token ID exceeds i32".into())
                            })?,
                        );
                    }
                }
                tokens
                    .into_iter()
                    .map(|token| {
                        u32::try_from(token).map_err(|_| {
                            ServeError::Config("SentencePiece token ID is negative".into())
                        })
                    })
                    .collect()
            }
        }
    }
}

fn load_tokenizer(checkpoint: &Path, config: &Value) -> Result<TokenizerBackend, ServeError> {
    let tokenizer_path = checkpoint.join("tokenizer.json");
    if tokenizer_path.exists() {
        return Tokenizer::from_file(&tokenizer_path)
            .map(TokenizerBackend::HuggingFace)
            .map_err(|error| {
                ServeError::Config(format!("tokenizer {:?}: {error}", tokenizer_path))
            });
    }

    let sentencepiece_path = ["tokenizer.model", "sentencepiece.bpe.model", "spiece.model"]
        .into_iter()
        .map(|file| checkpoint.join(file))
        .find(|path| path.exists())
        .ok_or_else(|| {
            ServeError::Config(format!(
                "checkpoint {:?} has neither tokenizer.json nor a supported SentencePiece model",
                checkpoint
            ))
        })?;
    let processor = SentencePieceProcessor::open(&sentencepiece_path).map_err(|error| {
        ServeError::Config(format!(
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

fn decode_sentencepiece(
    processor: &SentencePieceProcessor,
    special_token_ids: &HashSet<u32>,
    tokens: &[u32],
    skip_special_tokens: bool,
) -> Result<String, ServeError> {
    let tokens = tokens
        .iter()
        .map(|token| {
            i32::try_from(*token)
                .map_err(|_| ServeError::Device("token ID exceeds SentencePiece range".into()))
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
        return processor
            .decode(&tokens)
            .map_err(|error| ServeError::Device(format!("tokenizer decode failed: {error}")));
    }

    let mut decoded = String::new();
    let mut ordinary = Vec::new();
    for token in tokens {
        if u32::try_from(token)
            .ok()
            .is_some_and(|token| special_token_ids.contains(&token))
        {
            decoded.push_str(&processor.decode(&ordinary).map_err(|error| {
                ServeError::Device(format!("tokenizer decode failed: {error}"))
            })?);
            ordinary.clear();
            decoded.push_str(processor.id_to_piece(token).ok_or_else(|| {
                ServeError::Device("tokenizer returned an unknown special token ID".into())
            })?);
        } else {
            ordinary.push(token);
        }
    }
    decoded.push_str(
        &processor
            .decode(&ordinary)
            .map_err(|error| ServeError::Device(format!("tokenizer decode failed: {error}")))?,
    );
    Ok(decoded)
}

fn check_prompt_length(tokens: Vec<u32>, limits: &InputLimits) -> Result<Vec<u32>, ServeError> {
    if tokens.len() > limits.max_prompt_tokens {
        return Err(ServeError::InvalidRequest(format!(
            "tokenized prompt exceeds configured limit {}",
            limits.max_prompt_tokens
        )));
    }
    Ok(tokens)
}

fn select_chat_template(value: Option<&Value>) -> Result<Option<String>, ServeError> {
    let Some(value) = value else {
        return Ok(None);
    };
    if let Some(template) = value.as_str() {
        return Ok(Some(template.to_owned()));
    }
    let Some(entries) = value.as_array() else {
        return Err(ServeError::Config(
            "tokenizer_config chat_template must be a string or named template list".into(),
        ));
    };
    let selected = entries
        .iter()
        .find(|entry| entry.get("name").and_then(Value::as_str) == Some("default"))
        .or_else(|| entries.first())
        .and_then(|entry| entry.get("template"))
        .and_then(Value::as_str)
        .ok_or_else(|| ServeError::Config("chat_template list has no template string".into()))?;
    Ok(Some(selected.to_owned()))
}

fn select_tool_chat_template(value: Option<&Value>) -> Result<Option<String>, ServeError> {
    let Some(value) = value else {
        return Ok(None);
    };
    if let Some(template) = value.as_str() {
        return Ok(Some(template.to_owned()));
    }
    let Some(entries) = value.as_array() else {
        return Err(ServeError::Config(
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

#[cfg(test)]
mod gemma4_reference_tests {
    use super::gemma4::process_audio_bytes;
    use super::gemma4::resize_gemma4_rgb_bicubic;
    use super::{Gemma4MediaProfile, InputLimits};

    fn gemma4_audio_profile() -> Gemma4MediaProfile {
        Gemma4MediaProfile {
            patch_size: 16,
            pooling_kernel: 3,
            image_tokens: 280,
            video_tokens: 280,
            audio_samples_per_token: 640,
            audio_sampling_rate: 16_000,
        }
    }

    fn process_gemma4_audio_fixture(input: &[u8], reference: &[u8]) -> (Vec<f32>, Vec<f32>) {
        let profile = gemma4_audio_profile();
        let actual = process_audio_bytes(input, profile, &InputLimits::default())
            .expect("decode fixture audio")
            .expect("fixture contains audio");
        let expected = reference
            .chunks_exact(std::mem::size_of::<f32>())
            .map(|bytes| f32::from_le_bytes(bytes.try_into().expect("f32 fixture element")))
            .collect::<Vec<_>>();

        assert_eq!(actual.len(), 2 * profile.audio_samples_per_token);
        assert_eq!(expected.len(), actual.len());
        (actual, expected)
    }

    fn assert_audio_matches_within(actual: &[f32], expected: &[f32], tolerance: f32) {
        let (max_at, max_error) = actual
            .iter()
            .zip(expected)
            .enumerate()
            .map(|(index, (actual, expected))| (index, (actual - expected).abs()))
            .max_by(|left, right| left.1.total_cmp(&right.1))
            .unwrap_or((0, 0.0));
        assert!(
            max_error <= tolerance,
            "maximum sample error was {max_error} at sample {max_at}: Rust={}, reference={}",
            actual[max_at],
            expected[max_at]
        );
    }

    #[test]
    fn gemma4_bicubic_resize_matches_transformers_5_13_cpu_reference() {
        let source =
            image::load_from_memory(include_bytes!("../../../../docs/assets/favicon-64.png"))
                .expect("decode source image")
                .into_rgb8();
        let expected = image::load_from_memory(include_bytes!(
            "../../tests/fixtures/gemma4/favicon-resized-transformers-5.13.0.png"
        ))
        .expect("decode pinned Transformers output")
        .into_rgb8();

        assert_eq!(source.dimensions(), (64, 64));
        assert_eq!(expected.dimensions(), (768, 768));
        let actual = resize_gemma4_rgb_bicubic(&source, 768, 768);
        let max_channel_error = actual
            .as_raw()
            .iter()
            .zip(expected.as_raw())
            .map(|(actual, expected)| actual.abs_diff(*expected))
            .max()
            .unwrap_or(0);
        assert!(
            max_channel_error <= 1,
            "maximum uint8 channel error was {max_channel_error}"
        );
    }

    #[test]
    fn gemma4_audio_frames_match_transformers_5_13_16khz_pcm_reference() {
        let (actual, expected) = process_gemma4_audio_fixture(
            include_bytes!("../../tests/fixtures/gemma4/mono-16khz-pcm16-657-samples.wav"),
            include_bytes!("../../tests/fixtures/gemma4/mono-16khz-transformers-5.13.0.f32le"),
        );
        assert_eq!(actual, expected);
    }

    #[test]
    fn gemma4_audio_downmix_and_resampling_match_transformers_5_13_reference() {
        let (actual, expected) = process_gemma4_audio_fixture(
            include_bytes!("../../tests/fixtures/gemma4/stereo-48khz-pcm16-1973-samples.wav"),
            include_bytes!("../../tests/fixtures/gemma4/stereo-48khz-transformers-5.13.0.f32le"),
        );
        assert_audio_matches_within(&actual, &expected, 1e-6);
    }

    #[test]
    fn gemma4_audio_44100hz_downmix_and_resampling_match_transformers_5_13_reference() {
        let (actual, expected) = process_gemma4_audio_fixture(
            include_bytes!("../../tests/fixtures/gemma4/stereo-44100hz-pcm16-1816-samples.wav"),
            include_bytes!("../../tests/fixtures/gemma4/stereo-44100hz-transformers-5.13.0.f32le"),
        );
        assert_audio_matches_within(&actual, &expected, 2e-6);
    }
}
