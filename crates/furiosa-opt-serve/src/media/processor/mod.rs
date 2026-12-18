use std::{collections::HashSet, fs, ops::Range, path::Path, time::Duration};

use llguidance::{token_bytes_from_tokenizer_json, toktrie::TokTrie};
use minijinja::{Environment, Error, ErrorKind};
use sentencepiece_rust::{PieceType, SentencePieceProcessor};
use serde_json::{Value, json};
use tokenizers::Tokenizer;

mod audio_processing;
mod image_processing;
mod media_prompt;
mod video;

use audio_processing::process_audio;
use image_processing::process_image;

use crate::config::InputLimits;
use crate::{
    ServeError,
    execution::CheckpointSnapshot,
    execution::constraint::{ConstraintFactory, ConstraintSession},
    scheduling::admission::{preflight_encode_input, preflight_generate, preflight_texts},
    types::{
        ChatConversationMessage, ChatMessage, ChatToolDefinition, ContentPart, EncodeInput,
        EncodeItem, GenerateInput, GenerationConstraint, ImageDetail, MediaDigest, MediaInput,
        Modality, Prompt, RerankPairTemplate,
    },
};
use video::decode_h264_mp4;

#[cfg(test)]
mod tests;

/// Checkpoint-owned text preprocessing. Media payload decoding and model-specific media
/// alignment stay in a native modality processor selected by the engine capability manifest.
pub struct Processor {
    tokenizer: TokenizerBackend,
    media_processor: Option<MediaProcessor>,
    media_token_ids: Option<MediaTokenIds>,
    constraint_backend: ConstraintBackend,
    chat_template: Option<String>,
    tool_chat_template: Option<String>,
    bos_token: Option<String>,
    eos_token: Option<String>,
}

enum ConstraintBackend {
    Available(ConstraintFactory),
    Unavailable,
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
pub struct MediaProcessor {
    profile: MediaProfile,
    tokens: Gemma4MediaTokens,
}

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

#[derive(Clone, Copy, Debug)]
struct MediaProfile {
    pub patch_size: usize,
    pub pooling_kernel: usize,
    pub image_tokens: usize,
    pub video_tokens: usize,
    pub audio_samples_per_token: usize,
    pub audio_sampling_rate: u32,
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

#[derive(Clone, Debug)]
struct Gemma4MediaTokens {
    boi: String,
    eoi: String,
    image: String,
    boa: String,
    eoa: String,
    audio: String,
    video: String,
}

#[derive(Clone, Copy, Debug)]
struct MediaTokenIds {
    boi: u32,
    eoi: u32,
    image: u32,
    boa: u32,
    eoa: u32,
    audio: u32,
    video: u32,
}

struct PendingMediaMarker {
    sentinel: String,
    replacement: String,
    modality: Modality,
    opening_token_id: u32,
    feature_token_id: u32,
    closing_token_id: u32,
    expected_rows: usize,
    media: ProcessedMedia,
}

impl Processor {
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
        let media_processor = MediaProcessor::load_optional(snapshot)?;
        let media_token_ids = media_processor
            .as_ref()
            .map(|processor| processor.token_ids(&tokenizer))
            .transpose()?;
        let constraint_backend = match load_constraint_factory(checkpoint, &config, &tokenizer) {
            Ok(factory) => ConstraintBackend::Available(factory),
            Err(_) => ConstraintBackend::Unavailable,
        };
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
        Ok(Self {
            tokenizer,
            media_processor,
            media_token_ids,
            constraint_backend,
            chat_template,
            tool_chat_template,
            bos_token: special_token(&config, "bos_token"),
            eos_token: special_token(&config, "eos_token"),
        })
    }

    /// Whether this checkpoint has a native processor for media-conditioned generation.
    pub fn supports_media_generation(&self) -> bool {
        self.media_processor.is_some()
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

    /// Compile one request constraint against this checkpoint's tokenizer.
    pub fn start_constraint(
        &self,
        constraint: &GenerationConstraint,
    ) -> Result<ConstraintSession, ServeError> {
        match &self.constraint_backend {
            ConstraintBackend::Available(factory) => factory.start(constraint),
            ConstraintBackend::Unavailable => Err(ServeError::Unsupported(
                "checkpoint tokenizer has no supported structured-output grammar backend".into(),
            )),
        }
    }

    /// Preflight the chat-template and grammar dependencies required by function tool profiles.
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
        if matches!(&self.constraint_backend, ConstraintBackend::Unavailable) {
            return Err(ServeError::Unsupported(
                "tool parser requires a tokenizer with the JSON grammar backend".into(),
            ));
        }
        Ok(())
    }

    fn encode_prompt(&self, prompt: &Prompt) -> Result<Vec<u32>, ServeError> {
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
            Prompt::Chat(messages) => (self.render_chat(messages)?, false),
            Prompt::ChatWithTools { messages, tools } => {
                (self.render_chat_with_tools(messages, tools)?, false)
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
        check_prompt_length(self.encode_prompt(request.prompt())?, limits)
    }

    /// Tokenize text and preprocess media into placeholder-aligned features for decoder execution.
    pub fn prepare_generation(
        &self,
        request: &GenerateInput,
        limits: &InputLimits,
        step_row_budget: usize,
    ) -> Result<PreparedPrompt, ServeError> {
        media_prompt::prepare_generation(self, request, limits, step_row_budget)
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
                self.render_chat_template(QWEN3_RERANK_CHAT_TEMPLATE, &messages, Some(false), None)?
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
        self.render_chat_template(template, messages, None, Some(tools))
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
        self.render_chat_template(template, &messages, enable_thinking, None)
    }

    fn render_chat_template(
        &self,
        template: &str,
        messages: &[ChatConversationMessage],
        enable_thinking: Option<bool>,
        tools: Option<&[ChatToolDefinition]>,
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

impl Gemma4MediaTokens {
    fn all(&self) -> [&str; 7] {
        [
            &self.boi,
            &self.eoi,
            &self.image,
            &self.boa,
            &self.eoa,
            &self.audio,
            &self.video,
        ]
    }
}

impl MediaProcessor {
    /// Load only the supported native media processor for this checkpoint.
    pub fn load(snapshot: &CheckpointSnapshot) -> Result<Self, ServeError> {
        Self::load_optional(snapshot)?.ok_or_else(|| {
            ServeError::Unsupported("checkpoint has no native media processor profile".into())
        })
    }

    fn load_optional(snapshot: &CheckpointSnapshot) -> Result<Option<Self>, ServeError> {
        let Some(profile) = load_media_profile(snapshot.path())? else {
            return Ok(None);
        };
        let tokens = load_gemma4_media_tokens(snapshot.path())?;
        Ok(Some(Self { profile, tokens }))
    }

    fn token_ids(&self, tokenizer: &TokenizerBackend) -> Result<MediaTokenIds, ServeError> {
        let token_id = |name: &str, token: &str| {
            tokenizer.token_id(token).ok_or_else(|| {
                ServeError::Config(format!(
                    "Gemma4 Unified tokenizer does not register {name} token {token:?}"
                ))
            })
        };
        for (name, token) in [
            ("boi", self.tokens.boi.as_str()),
            ("eoi", self.tokens.eoi.as_str()),
            ("image", self.tokens.image.as_str()),
            ("boa", self.tokens.boa.as_str()),
            ("eoa", self.tokens.eoa.as_str()),
            ("audio", self.tokens.audio.as_str()),
            ("video", self.tokens.video.as_str()),
        ] {
            let _ = token_id(name, token)?;
        }
        let ids = MediaTokenIds {
            boi: token_id("boi", &self.tokens.boi)?,
            eoi: token_id("eoi", &self.tokens.eoi)?,
            image: token_id("image", &self.tokens.image)?,
            boa: token_id("boa", &self.tokens.boa)?,
            eoa: token_id("eoa", &self.tokens.eoa)?,
            audio: token_id("audio", &self.tokens.audio)?,
            video: token_id("video", &self.tokens.video)?,
        };
        if ids.image == ids.audio || ids.image == ids.video || ids.audio == ids.video {
            return Err(ServeError::Config(
                "Gemma4 image, audio, and video placeholder tokens must have distinct IDs".into(),
            ));
        }
        Ok(ids)
    }

    /// Validate and preprocess a complete media request under checkpoint-native rules.
    pub fn process(
        &self,
        request: EncodeInput,
        limits: &InputLimits,
    ) -> Result<Vec<ProcessedMedia>, ServeError> {
        preflight_encode_input(&request, limits)?;
        preprocess_encode_request(self.profile, request, limits)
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

fn load_constraint_factory(
    checkpoint: &Path,
    config: &Value,
    tokenizer: &TokenizerBackend,
) -> Result<ConstraintFactory, ServeError> {
    match tokenizer {
        TokenizerBackend::HuggingFace(tokenizer) => {
            let path = checkpoint.join("tokenizer.json");
            let tokenizer_json = serde_json::from_slice::<Value>(&fs::read(&path)?)?;
            let token_bytes =
                token_bytes_from_tokenizer_json(&tokenizer_json).map_err(|error| {
                    ServeError::Unsupported(format!(
                        "tokenizer {:?} has no supported byte decoder: {error}",
                        path
                    ))
                })?;
            let eos_token_id = special_token(config, "eos_token")
                .and_then(|token| tokenizer.token_to_id(&token))
                .or_else(|| {
                    config
                        .get("eos_token_id")
                        .and_then(Value::as_u64)
                        .and_then(|id| u32::try_from(id).ok())
                })
                .ok_or_else(|| {
                    ServeError::Unsupported(
                        "tokenizer config does not declare an EOS token for grammar decoding"
                            .into(),
                    )
                })?;
            ConstraintFactory::new(token_bytes, eos_token_id)
        }
        TokenizerBackend::SentencePiece {
            processor,
            eos_token_id: Some(eos_token_id),
            ..
        } => {
            let mut token_bytes = Vec::with_capacity(processor.piece_size());
            for index in 0..processor.piece_size() {
                let id = i32::try_from(index).map_err(|_| {
                    ServeError::Config("SentencePiece vocabulary exceeds i32".into())
                })?;
                let piece = processor.id_to_piece(id).ok_or_else(|| {
                    ServeError::Config(format!("SentencePiece vocabulary has no piece {id}"))
                })?;
                let bytes = match processor.vocab().kind(id) {
                    Some(PieceType::Byte) => {
                        let hex = piece
                            .strip_prefix("<0x")
                            .and_then(|piece| piece.strip_suffix('>'))
                            .ok_or_else(|| {
                                ServeError::Config(format!(
                                    "invalid SentencePiece byte token {piece:?}"
                                ))
                            })?;
                        vec![u8::from_str_radix(hex, 16).map_err(|error| {
                            ServeError::Config(format!(
                                "invalid SentencePiece byte token {piece:?}: {error}"
                            ))
                        })?]
                    }
                    Some(PieceType::Control | PieceType::Unknown | PieceType::Unused) => {
                        let mut bytes = Vec::with_capacity(piece.len() + 1);
                        bytes.push(TokTrie::SPECIAL_TOKEN_MARKER);
                        bytes.extend_from_slice(piece.as_bytes());
                        bytes
                    }
                    _ => piece.replace('▁', " ").into_bytes(),
                };
                token_bytes.push(bytes);
            }
            ConstraintFactory::new(token_bytes, *eos_token_id)
        }
        TokenizerBackend::SentencePiece {
            eos_token_id: None, ..
        } => Err(ServeError::Unsupported(
            "SentencePiece tokenizer has no EOS token for grammar decoding".into(),
        )),
    }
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

fn load_media_profile(checkpoint: &Path) -> Result<Option<MediaProfile>, ServeError> {
    let path = checkpoint.join("processor_config.json");
    if !path.exists() {
        return Ok(None);
    }
    let config = serde_json::from_slice::<Value>(&fs::read(&path)?)?;
    let Some(processor) = config.get("processor_class").and_then(Value::as_str) else {
        return Ok(None);
    };
    if processor != "Gemma4UnifiedProcessor" {
        return Ok(None);
    }
    let integer = |object: &Value, key: &str| {
        object
            .get(key)
            .and_then(Value::as_u64)
            .and_then(|value| usize::try_from(value).ok())
    };
    let image = config.get("image_processor").ok_or_else(|| {
        ServeError::Config("Gemma4 Unified processor has no image_processor section".into())
    })?;
    let video = config.get("video_processor").ok_or_else(|| {
        ServeError::Config("Gemma4 Unified processor has no video_processor section".into())
    })?;
    let audio = config.get("feature_extractor").ok_or_else(|| {
        ServeError::Config("Gemma4 Unified processor has no feature_extractor section".into())
    })?;
    let profile = MediaProfile {
        patch_size: integer(image, "patch_size").unwrap_or(0),
        pooling_kernel: integer(image, "pooling_kernel_size").unwrap_or(0),
        image_tokens: integer(image, "max_soft_tokens").unwrap_or(0),
        video_tokens: integer(video, "max_soft_tokens").unwrap_or(0),
        audio_samples_per_token: integer(audio, "audio_samples_per_token").unwrap_or(0),
        audio_sampling_rate: audio
            .get("sampling_rate")
            .and_then(Value::as_u64)
            .and_then(|value| u32::try_from(value).ok())
            .unwrap_or(0),
    };
    if profile.patch_size != 16
        || profile.pooling_kernel != 3
        || !matches!(profile.image_tokens, 70 | 140 | 280 | 560 | 1120)
        || !matches!(profile.video_tokens, 70 | 140 | 280 | 560 | 1120)
        || profile.audio_samples_per_token != 640
        || profile.audio_sampling_rate != 16_000
    {
        return Err(ServeError::Unsupported(format!(
            "Gemma4 Unified processor geometry is unsupported: {profile:?}"
        )));
    }
    Ok(Some(profile))
}

fn load_gemma4_media_tokens(checkpoint: &Path) -> Result<Gemma4MediaTokens, ServeError> {
    let path = checkpoint.join("tokenizer_config.json");
    let config = serde_json::from_slice::<Value>(&fs::read(&path)?)?;
    let token = |name: &str| {
        special_token(&config, name)
            .or_else(|| {
                config
                    .get("model_specific_special_tokens")
                    .and_then(|tokens| special_token(tokens, name))
            })
            .ok_or_else(|| {
                ServeError::Config(format!(
                    "Gemma4 Unified tokenizer config has no {name} token"
                ))
            })
    };
    let video = special_token(&config, "video_token").or_else(|| {
        config
            .get("extra_special_tokens")
            .and_then(Value::as_array)
            .and_then(|tokens| tokens.iter().find_map(Value::as_str))
            .filter(|token| *token == "<|video|>")
            .map(str::to_owned)
    });
    let video = video.ok_or_else(|| {
        ServeError::Config("Gemma4 Unified tokenizer config has no <|video|> special token".into())
    })?;
    Ok(Gemma4MediaTokens {
        boi: token("boi_token")?,
        eoi: token("eoi_token")?,
        image: token("image_token")?,
        boa: token("boa_token")?,
        eoa: token("eoa_token")?,
        audio: token("audio_token")?,
        video,
    })
}

fn preprocess_encode_request(
    profile: MediaProfile,
    request: EncodeInput,
    limits: &InputLimits,
) -> Result<Vec<ProcessedMedia>, ServeError> {
    let mut output = Vec::new();
    for item in request.into_items() {
        match item {
            EncodeItem::Image { input } => {
                output.push(process_image(
                    &input,
                    profile,
                    profile.image_tokens,
                    limits.max_media_pixels,
                    None,
                )?);
            }
            EncodeItem::Audio { input } => {
                let values = process_audio(&input, profile, limits)?;
                let frame = profile.audio_samples_per_token;
                output.push(ProcessedMedia::Audio {
                    shape: [values.len() / frame, frame],
                    values,
                });
            }
            EncodeItem::Video { frames } => {
                for frame in frames {
                    output.push(process_image(
                        &frame.image,
                        profile,
                        profile.video_tokens,
                        limits.max_media_pixels,
                        Some(frame.timestamp),
                    )?);
                }
            }
        }
    }
    Ok(output)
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
    use super::audio_processing::process_audio_bytes;
    use super::image_processing::resize_gemma4_rgb_bicubic;
    use super::{InputLimits, MediaProfile};

    fn gemma4_audio_profile() -> MediaProfile {
        MediaProfile {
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
            image::load_from_memory(include_bytes!("../../../../../docs/assets/favicon-64.png"))
                .expect("decode source image")
                .into_rgb8();
        let expected = image::load_from_memory(include_bytes!(
            "../../../tests/fixtures/gemma4/favicon-resized-transformers-5.13.0.png"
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
            include_bytes!("../../../tests/fixtures/gemma4/mono-16khz-pcm16-657-samples.wav"),
            include_bytes!("../../../tests/fixtures/gemma4/mono-16khz-transformers-5.13.0.f32le"),
        );
        assert_eq!(actual, expected);
    }

    #[test]
    fn gemma4_audio_downmix_and_resampling_match_transformers_5_13_reference() {
        let (actual, expected) = process_gemma4_audio_fixture(
            include_bytes!("../../../tests/fixtures/gemma4/stereo-48khz-pcm16-1973-samples.wav"),
            include_bytes!("../../../tests/fixtures/gemma4/stereo-48khz-transformers-5.13.0.f32le"),
        );
        assert_audio_matches_within(&actual, &expected, 1e-6);
    }

    #[test]
    fn gemma4_audio_44100hz_downmix_and_resampling_match_transformers_5_13_reference() {
        let (actual, expected) = process_gemma4_audio_fixture(
            include_bytes!("../../../tests/fixtures/gemma4/stereo-44100hz-pcm16-1816-samples.wav"),
            include_bytes!(
                "../../../tests/fixtures/gemma4/stereo-44100hz-transformers-5.13.0.f32le"
            ),
        );
        assert_audio_matches_within(&actual, &expected, 2e-6);
    }
}
