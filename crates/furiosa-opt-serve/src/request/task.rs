use std::num::NonZeroUsize;
use std::sync::Arc;
use std::time::Duration;

use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest as Sha2Digest, Sha256};

use crate::request::{RequestId, SamplingOptions};

use crate::error::ServeError;

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "kind", content = "value", rename_all = "snake_case")]
pub enum Prompt {
    Text(String),
    Chat(Vec<ChatMessage>),
    ChatWithTools {
        messages: Vec<ChatConversationMessage>,
        tools: Vec<ChatToolDefinition>,
    },
    TokenIds(Vec<u32>),
    Media(Vec<ContentPart>),
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ChatMessage {
    #[serde(deserialize_with = "deserialize_nonempty_role")]
    pub role: String,
    pub content: Vec<ContentPart>,
}

impl ChatMessage {
    pub fn new(role: String, content: Vec<ContentPart>) -> Result<Self, ServeError> {
        if role.trim().is_empty() {
            return Err(ServeError::InvalidRequest(
                "chat message role must not be empty".into(),
            ));
        }
        Ok(Self { role, content })
    }
}

/// Chat turn with optional OpenAI function-calling context for checkpoint templates.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ChatConversationMessage {
    #[serde(deserialize_with = "deserialize_nonempty_role")]
    pub role: String,
    pub content: Vec<ContentPart>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tool_calls: Vec<ChatToolCall>,
}

fn deserialize_nonempty_role<'de, D>(deserializer: D) -> Result<String, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let role = String::deserialize(deserializer)?;
    if role.trim().is_empty() {
        return Err(serde::de::Error::custom(
            "chat message role must not be empty",
        ));
    }
    Ok(role)
}

/// One function definition supplied to a checkpoint chat template.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ChatToolDefinition {
    pub function: ChatFunctionDefinition,
}

/// Name, description, and JSON Schema passed through tokenizer templates.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ChatFunctionDefinition {
    pub name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    pub parameters: Value,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub strict: Option<bool>,
}

/// One assistant function call retained in later chat turns.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ChatToolCall {
    pub id: String,
    pub function: ChatFunctionCall,
}

/// Function name and structured arguments from an earlier assistant turn.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ChatFunctionCall {
    pub name: String,
    pub arguments: Value,
}

pub(crate) fn validate_chat_conversation(
    messages: &[ChatConversationMessage],
    tools: &[ChatToolDefinition],
) -> Result<(), ServeError> {
    if messages.is_empty() {
        return Err(ServeError::InvalidRequest(
            "messages must contain at least one item".into(),
        ));
    }
    for message in messages {
        if !matches!(
            message.role.as_str(),
            "system" | "developer" | "user" | "assistant" | "tool"
        ) {
            return Err(ServeError::InvalidRequest(format!(
                "unsupported chat role {:?}",
                message.role
            )));
        }
        if !message.tool_calls.is_empty() && message.role != "assistant" {
            return Err(ServeError::InvalidRequest(
                "tool_calls are valid only on assistant messages".into(),
            ));
        }
        if message.role == "tool"
            && message
                .tool_call_id
                .as_deref()
                .unwrap_or_default()
                .trim()
                .is_empty()
        {
            return Err(ServeError::InvalidRequest(
                "tool messages require tool_call_id and content".into(),
            ));
        }
        if message.role != "tool" && message.tool_call_id.is_some() {
            return Err(ServeError::InvalidRequest(
                "tool_call_id is valid only on tool messages".into(),
            ));
        }
        for call in &message.tool_calls {
            if call.id.trim().is_empty()
                || call.function.name.trim().is_empty()
                || !call.function.arguments.is_object()
            {
                return Err(ServeError::InvalidRequest(
                    "assistant tool calls require a nonempty ID, function name and JSON object arguments"
                        .into(),
                ));
            }
        }
    }
    for tool in tools {
        if tool.function.name.trim().is_empty()
            || (!tool.function.parameters.is_object() && !tool.function.parameters.is_boolean())
        {
            return Err(ServeError::InvalidRequest(
                "chat function tools require a name and object or boolean parameters schema".into(),
            ));
        }
        if tool.function.strict == Some(true) {
            return Err(ServeError::Unsupported(
                "strict constrained tool generation is not supported".into(),
            ));
        }
    }
    Ok(())
}

#[cfg(test)]
mod chat_tool_validation_tests {
    use super::*;

    fn message() -> ChatConversationMessage {
        ChatConversationMessage {
            role: "user".into(),
            content: vec![ContentPart::Text("hello".into())],
            name: None,
            tool_call_id: None,
            tool_calls: Vec::new(),
        }
    }

    fn tool(strict: Option<bool>) -> ChatToolDefinition {
        ChatToolDefinition {
            function: ChatFunctionDefinition {
                name: "lookup".into(),
                description: None,
                parameters: serde_json::json!({"type":"object"}),
                strict,
            },
        }
    }

    #[test]
    fn strict_tool_contract_is_rejected_but_non_strict_tool_is_retained() {
        assert!(matches!(
            validate_chat_conversation(&[message()], &[tool(Some(true))]),
            Err(ServeError::Unsupported(_))
        ));
        assert!(validate_chat_conversation(&[message()], &[tool(Some(false))]).is_ok());
        assert!(validate_chat_conversation(&[message()], &[tool(None)]).is_ok());
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
pub enum ContentPart {
    Text(String),
    Image(MediaInput),
    ImageWithDetail {
        input: MediaInput,
        detail: ImageDetail,
    },
    Audio {
        input: MediaInput,
        task: AudioInputTask,
    },
    Video {
        frames: Vec<VideoFrame>,
        audio: Option<MediaInput>,
    },
    VideoContainer(MediaInput),
}

/// Processor detail hint for one prompt image.
#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ImageDetail {
    /// Bound image features to the lowest supported Gemma4 resolution tier.
    Low,
    /// Let the model processor choose resolution within its configured profile.
    Auto,
    /// Use the highest image resolution allowed by the model processor profile.
    High,
}

impl ImageDetail {
    const fn cache_tag(self) -> u8 {
        match self {
            Self::Low => 1,
            Self::Auto => 2,
            Self::High => 3,
        }
    }
}

/// Stable identity of ordered media payloads used to isolate prefix-cache entries.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct MediaDigest([u8; 32]);

impl Prompt {
    /// Hash ordered media inputs without text; token IDs already identify the text prefix.
    pub fn media_digest(&self) -> Option<MediaDigest> {
        let mut hash = Sha256::new();
        hash.update(b"furiosa-opt.prompt-media.v2\0");
        let mut count = 0usize;
        let mut visit = |parts: &[ContentPart]| update_media_parts(&mut hash, &mut count, parts);
        match self {
            Self::Text(_) | Self::TokenIds(_) => {}
            Self::Media(parts) => visit(parts),
            Self::Chat(messages) => {
                for message in messages {
                    visit(&message.content);
                }
            }
            Self::ChatWithTools { messages, .. } => {
                for message in messages {
                    visit(&message.content);
                }
            }
        }
        if count == 0 {
            return None;
        }
        Some(MediaDigest(hash.finalize().into()))
    }
}

fn update_media_parts(hash: &mut Sha256, count: &mut usize, parts: &[ContentPart]) {
    for part in parts {
        match part {
            ContentPart::Text(_) => {}
            ContentPart::Image(input) => {
                hash.update([1]);
                hash.update([ImageDetail::Auto.cache_tag()]);
                update_media_input(hash, input);
                *count += 1;
            }
            ContentPart::ImageWithDetail { input, detail } => {
                hash.update([1]);
                hash.update([detail.cache_tag()]);
                update_media_input(hash, input);
                *count += 1;
            }
            ContentPart::Audio { input, task } => {
                hash.update([2]);
                hash.update([match task {
                    AudioInputTask::Perception => 1,
                    AudioInputTask::Transcription => 2,
                    AudioInputTask::Translation => 3,
                }]);
                update_media_input(hash, input);
                *count += 1;
            }
            ContentPart::Video { frames, audio } => {
                hash.update([3]);
                hash.update((frames.len() as u64).to_le_bytes());
                for frame in frames {
                    hash.update(frame.timestamp.as_secs().to_le_bytes());
                    hash.update(frame.timestamp.subsec_nanos().to_le_bytes());
                    update_media_input(hash, &frame.image);
                }
                match audio {
                    Some(input) => {
                        hash.update([1]);
                        update_media_input(hash, input);
                    }
                    None => hash.update([0]),
                }
                *count += 1;
            }
            ContentPart::VideoContainer(input) => {
                hash.update([4]);
                update_media_input(hash, input);
                *count += 1;
            }
        }
    }
}

fn update_media_input(hash: &mut Sha256, input: &MediaInput) {
    update_media_bytes(hash, input.mime_type.as_bytes());
    update_media_bytes(hash, &input.bytes);
}

fn update_media_bytes(hash: &mut Sha256, bytes: &[u8]) {
    hash.update((bytes.len() as u64).to_le_bytes());
    hash.update(bytes);
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MediaInput {
    pub bytes: Vec<u8>,
    pub mime_type: String,
}

impl MediaInput {
    pub(crate) fn validate(&self) -> Result<(), ServeError> {
        if self.bytes.is_empty() {
            return Err(ServeError::InvalidRequest(
                "media payload must not be empty".into(),
            ));
        }
        if self.mime_type.trim().is_empty() {
            return Err(ServeError::InvalidRequest(
                "media MIME type must not be empty".into(),
            ));
        }
        Ok(())
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct VideoFrame {
    pub timestamp: Duration,
    pub image: MediaInput,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
pub enum EncodeItem {
    Image { input: MediaInput },
    Audio { input: MediaInput },
    Video { frames: Vec<VideoFrame> },
}

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum AudioInputTask {
    Perception,
    Transcription,
    Translation,
}

#[derive(Clone, Copy, Debug, Deserialize, Eq, Hash, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Modality {
    Text,
    Image,
    Audio,
    Video,
}

/// One owned batch of image, audio, or ordered video-frame inputs.
#[derive(Debug)]
pub struct EncodeInput {
    items: Vec<EncodeItem>,
}

impl EncodeInput {
    pub fn new(items: Vec<EncodeItem>) -> Result<Self, ServeError> {
        let input = Self { items };
        input.validate()?;
        Ok(input)
    }

    pub fn items(&self) -> &[EncodeItem] {
        &self.items
    }

    pub(crate) fn into_items(self) -> Vec<EncodeItem> {
        self.items
    }

    fn validate(&self) -> Result<(), ServeError> {
        if self.items.is_empty() {
            return Err(ServeError::InvalidRequest(
                "encode request must contain at least one media item".into(),
            ));
        }
        for item in &self.items {
            match item {
                EncodeItem::Image { input } | EncodeItem::Audio { input } => {
                    input.validate()?;
                }
                EncodeItem::Video { frames } => {
                    if frames.is_empty() {
                        return Err(ServeError::InvalidRequest(
                            "video encode item must contain at least one frame".into(),
                        ));
                    }
                    let mut previous = None;
                    for frame in frames {
                        if previous.is_some_and(|timestamp| frame.timestamp <= timestamp) {
                            return Err(ServeError::InvalidRequest(
                                "video frame timestamps must be strictly increasing".into(),
                            ));
                        }
                        previous = Some(frame.timestamp);
                        frame.image.validate()?;
                    }
                }
            }
        }
        Ok(())
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct EncodeResponse {
    pub items: Vec<EncodedMedia>,
}

impl EncodeResponse {
    pub(crate) fn validate(&self) -> Result<(), ServeError> {
        if self.items.is_empty() {
            return Err(ServeError::Device(
                "media encoder returned no encoded items".into(),
            ));
        }
        for item in &self.items {
            item.validate()?;
        }
        Ok(())
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct EncodedMedia {
    modality: Modality,
    timestamp: Option<Duration>,
    shape: Vec<usize>,
    dtype: String,
    values: Vec<f32>,
}

impl EncodedMedia {
    /// Construct validated encoder output. Video features require their source timestamp.
    pub fn new(
        modality: Modality,
        timestamp: Option<Duration>,
        shape: Vec<usize>,
        dtype: String,
        values: Vec<f32>,
    ) -> Result<Self, ServeError> {
        let media = Self {
            modality,
            timestamp,
            shape,
            dtype,
            values,
        };
        media.validate()?;
        Ok(media)
    }

    pub const fn modality(&self) -> Modality {
        self.modality
    }

    pub const fn timestamp(&self) -> Option<Duration> {
        self.timestamp
    }

    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    pub fn dtype(&self) -> &str {
        &self.dtype
    }

    pub fn values(&self) -> &[f32] {
        &self.values
    }

    fn validate(&self) -> Result<(), ServeError> {
        let element_count = self
            .shape
            .iter()
            .try_fold(1usize, |count, dimension| count.checked_mul(*dimension));
        if self.shape.is_empty()
            || self.shape.contains(&0)
            || element_count != Some(self.values.len())
            || !matches!(self.dtype.as_str(), "BF16" | "F32")
            || self.values.iter().any(|value| !value.is_finite())
            || (self.modality == Modality::Video) != self.timestamp.is_some()
        {
            return Err(ServeError::Device(
                "media encoder returned inconsistent modality, timestamp, shape, dtype or values"
                    .into(),
            ));
        }
        Ok(())
    }
}

/// One owned completion input with a positive output-token bound.
#[derive(Clone, Debug)]
pub struct GenerateInput {
    prompt: Arc<Prompt>,
    max_output_tokens: NonZeroUsize,
    sampling: SamplingConfig,
}

/// One owned text-embedding batch with one optional output width.
#[derive(Debug)]
pub struct EmbeddingInput {
    inputs: EmbeddingInputs,
    dimensions: Option<usize>,
    pooling: crate::profiles::EmbeddingPooling,
    normalize: bool,
    return_tokens: bool,
}

#[derive(Debug)]
pub(crate) enum EmbeddingInputs {
    Text(Vec<String>),
    TokenIds(Vec<Vec<u32>>),
}

impl EmbeddingInput {
    pub fn new(inputs: Vec<String>, dimensions: Option<usize>) -> Result<Self, ServeError> {
        Self::from_inputs(EmbeddingInputs::Text(inputs), dimensions)
    }
    pub fn from_token_ids(
        tokens: Vec<Vec<u32>>,
        dimensions: Option<usize>,
    ) -> Result<Self, ServeError> {
        Self::from_inputs(EmbeddingInputs::TokenIds(tokens), dimensions)
    }
    fn from_inputs(inputs: EmbeddingInputs, dimensions: Option<usize>) -> Result<Self, ServeError> {
        let input = Self {
            inputs,
            dimensions,
            pooling: Default::default(),
            normalize: true,
            return_tokens: false,
        };
        input.validate()?;
        Ok(input)
    }
    pub fn token_ids(&self) -> Option<&[Vec<u32>]> {
        match &self.inputs {
            EmbeddingInputs::TokenIds(tokens) => Some(tokens),
            EmbeddingInputs::Text(_) => None,
        }
    }
    pub fn count(&self) -> usize {
        match &self.inputs {
            EmbeddingInputs::Text(texts) => texts.len(),
            EmbeddingInputs::TokenIds(tokens) => tokens.len(),
        }
    }
    pub fn text_inputs(&self) -> Option<&[String]> {
        match &self.inputs {
            EmbeddingInputs::Text(texts) => Some(texts),
            EmbeddingInputs::TokenIds(_) => None,
        }
    }

    pub const fn dimensions(&self) -> Option<usize> {
        self.dimensions
    }

    pub fn with_pooling(mut self, pooling: crate::profiles::EmbeddingPooling) -> Self {
        self.pooling = pooling;
        self
    }
    pub fn with_normalization(mut self, normalize: bool) -> Self {
        self.normalize = normalize;
        self
    }
    pub fn with_token_embeddings(mut self, enabled: bool) -> Self {
        self.return_tokens = enabled;
        self
    }
    pub fn pooling(&self) -> crate::profiles::EmbeddingPooling {
        self.pooling
    }
    pub fn normalize(&self) -> bool {
        self.normalize
    }
    pub fn return_token_embeddings(&self) -> bool {
        self.return_tokens || self.pooling == crate::profiles::EmbeddingPooling::All
    }

    pub(crate) fn into_parts(
        self,
    ) -> (
        EmbeddingInputs,
        Option<usize>,
        crate::profiles::EmbeddingPooling,
        bool,
        bool,
    ) {
        (
            self.inputs,
            self.dimensions,
            self.pooling,
            self.normalize,
            self.return_tokens,
        )
    }

    fn validate(&self) -> Result<(), ServeError> {
        match &self.inputs {
            EmbeddingInputs::Text(texts)
                if texts.is_empty() || texts.iter().any(|text| text.trim().is_empty()) =>
            {
                return Err(ServeError::InvalidRequest(
                    "embedding inputs must contain non-empty text".into(),
                ));
            }
            EmbeddingInputs::TokenIds(tokens)
                if tokens.is_empty() || tokens.iter().any(Vec::is_empty) =>
            {
                return Err(ServeError::InvalidRequest(
                    "embedding token sequences must be nonempty".into(),
                ));
            }
            _ => {}
        }
        if self.dimensions == Some(0) {
            return Err(ServeError::InvalidRequest(
                "embedding dimensions must be positive".into(),
            ));
        }
        Ok(())
    }
}

/// One text query and its candidate documents for a model's reranking profile.
#[derive(Debug)]
pub struct RerankInput {
    query: String,
    documents: Arc<[String]>,
    top_n: Option<NonZeroUsize>,
}

impl RerankInput {
    pub fn new(
        query: String,
        documents: impl Into<Arc<[String]>>,
        top_n: Option<NonZeroUsize>,
    ) -> Result<Self, ServeError> {
        let input = Self {
            query,
            documents: documents.into(),
            top_n,
        };
        input.validate()?;
        Ok(input)
    }

    pub fn query(&self) -> &str {
        &self.query
    }

    pub fn documents(&self) -> &[String] {
        &self.documents
    }

    pub const fn top_n(&self) -> Option<NonZeroUsize> {
        self.top_n
    }

    pub(crate) fn into_parts(self) -> (String, Arc<[String]>, Option<NonZeroUsize>) {
        (self.query, self.documents, self.top_n)
    }

    fn validate(&self) -> Result<(), ServeError> {
        if self.query.trim().is_empty() {
            return Err(ServeError::InvalidRequest(
                "rerank query must not be empty".into(),
            ));
        }
        if self.documents.is_empty() || self.documents.iter().any(|text| text.trim().is_empty()) {
            return Err(ServeError::InvalidRequest(
                "rerank documents must contain non-empty text".into(),
            ));
        }
        Ok(())
    }
}

/// One candidate's normalized reranking score and original document index.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RerankResult {
    pub index: usize,
    pub score: f32,
}

/// All candidate documents ranked by descending score with stable input-order ties.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RerankResponse {
    pub prompt_tokens: usize,
    pub results: Vec<RerankResult>,
}

impl RerankResponse {
    pub fn validate_for(
        &self,
        document_count: usize,
        top_n: Option<NonZeroUsize>,
    ) -> Result<(), ServeError> {
        let expected_count = top_n.map_or(document_count, |limit| limit.get().min(document_count));
        if self.prompt_tokens == 0 || self.results.len() != expected_count {
            return Err(ServeError::Device(
                "reranker returned zero token usage or the wrong candidate count".into(),
            ));
        }
        let mut seen = vec![false; document_count];
        for result in &self.results {
            let Some(index_seen) = seen.get_mut(result.index) else {
                return Err(ServeError::Device(
                    "reranker returned an out-of-range document index".into(),
                ));
            };
            if *index_seen || !result.score.is_finite() || !(0.0..=1.0).contains(&result.score) {
                return Err(ServeError::Device(
                    "reranker returned a duplicate index or invalid score".into(),
                ));
            }
            *index_seen = true;
        }
        if self.results.windows(2).any(|pair| {
            pair[0].score < pair[1].score
                || (pair[0].score == pair[1].score && pair[0].index > pair[1].index)
        }) {
            return Err(ServeError::Device(
                "reranker results are not stably sorted by descending score".into(),
            ));
        }
        Ok(())
    }
}

/// Text inputs for a checkpoint profile with a fixed label set.
#[derive(Debug)]
pub struct ClassificationInput {
    inputs: Vec<String>,
    use_activation: bool,
}

impl ClassificationInput {
    pub fn new(inputs: Vec<String>, use_activation: bool) -> Result<Self, ServeError> {
        let input = Self {
            inputs,
            use_activation,
        };
        input.validate()?;
        Ok(input)
    }

    pub fn inputs(&self) -> &[String] {
        &self.inputs
    }

    pub const fn use_activation(&self) -> bool {
        self.use_activation
    }

    pub(crate) fn into_parts(self) -> (Vec<String>, bool) {
        (self.inputs, self.use_activation)
    }

    fn validate(&self) -> Result<(), ServeError> {
        if self.inputs.is_empty() || self.inputs.iter().any(|text| text.trim().is_empty()) {
            return Err(ServeError::InvalidRequest(
                "classification inputs must contain non-empty text".into(),
            ));
        }
        Ok(())
    }
}

/// One profile-declared label and its finite, optionally activated score.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LabelScore {
    pub label: String,
    pub score: f32,
}

/// Scores for one input, retaining its original batch index.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ClassificationResult {
    pub index: usize,
    pub labels: Vec<LabelScore>,
}

/// Full fixed-label classification result in original input order.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ClassificationResponse {
    pub prompt_tokens: usize,
    pub results: Vec<ClassificationResult>,
}

impl ClassificationResponse {
    pub fn validate_for(
        &self,
        input_count: usize,
        expected_labels: &[String],
        use_activation: bool,
    ) -> Result<(), ServeError> {
        if self.prompt_tokens == 0 || self.results.len() != input_count {
            return Err(ServeError::Device(
                "classifier returned zero token usage or the wrong input count".into(),
            ));
        }
        if expected_labels.is_empty() {
            return Err(ServeError::Internal(
                "classification profile has no labels".into(),
            ));
        }
        for (expected_index, result) in self.results.iter().enumerate() {
            if result.index != expected_index || result.labels.len() != expected_labels.len() {
                return Err(ServeError::Device(
                    "classifier results must preserve input order and the profile label count"
                        .into(),
                ));
            }
            for (label, expected) in result.labels.iter().zip(expected_labels) {
                if label.label != *expected
                    || !label.score.is_finite()
                    || (use_activation && !(0.0..=1.0).contains(&label.score))
                {
                    return Err(ServeError::Device(
                        "classifier returned labels outside the profile order or invalid scores"
                            .into(),
                    ));
                }
            }
        }
        Ok(())
    }
}

/// One prompt for the immutable MiniMax H3 video/audio generation profile.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SigmaShifts {
    pub video: f32,
    pub audio: f32,
}

/// One prompt for the immutable MiniMax H3 video/audio generation profile.
#[derive(Debug)]
pub struct VideoGenerationInput {
    prompt: String,
    seed: Option<u64>,
    steps: usize,
    shifts: Option<SigmaShifts>,
}

/// H3 request default documented by the serving profile.
pub const DEFAULT_VIDEO_INFERENCE_STEPS: usize = 50;
/// Largest H3 schedule accepted by this serving profile.
pub const MAX_VIDEO_INFERENCE_STEPS: usize = 1000;

impl VideoGenerationInput {
    pub fn new(prompt: String, seed: Option<u64>) -> Result<Self, ServeError> {
        let input = Self {
            prompt,
            seed,
            steps: DEFAULT_VIDEO_INFERENCE_STEPS,
            shifts: None,
        };
        input.validate()?;
        Ok(input)
    }

    pub fn with_schedule(
        mut self,
        steps: Option<usize>,
        shifts: Option<SigmaShifts>,
    ) -> Result<Self, ServeError> {
        self.steps = steps.unwrap_or(DEFAULT_VIDEO_INFERENCE_STEPS);
        self.shifts = shifts;
        self.validate()?;
        Ok(self)
    }
    pub const fn steps(&self) -> usize {
        self.steps
    }
    pub const fn shifts(&self) -> Option<SigmaShifts> {
        self.shifts
    }
    pub fn prompt(&self) -> &str {
        &self.prompt
    }

    pub const fn seed(&self) -> Option<u64> {
        self.seed
    }

    pub(crate) fn validate(&self) -> Result<(), ServeError> {
        if self.steps == 0
            || self.steps > MAX_VIDEO_INFERENCE_STEPS
            || self.shifts.is_some_and(|shifts| {
                [shifts.video, shifts.audio]
                    .iter()
                    .any(|value| !value.is_finite() || *value <= 0.0)
            })
        {
            return Err(ServeError::InvalidRequest(format!(
                "H3 requires 1..={MAX_VIDEO_INFERENCE_STEPS} inference steps and positive finite sigma shifts"
            )));
        }
        if self.prompt.trim().is_empty() {
            return Err(ServeError::InvalidRequest(
                "video prompt must not be empty".into(),
            ));
        }
        Ok(())
    }
}

#[cfg(test)]
mod video_generation_input_tests {
    use super::*;

    #[test]
    fn h3_step_count_is_bounded_at_request_construction() {
        assert_eq!(
            VideoGenerationInput::new("hello".into(), None)
                .unwrap()
                .steps(),
            DEFAULT_VIDEO_INFERENCE_STEPS
        );
        assert!(
            VideoGenerationInput::new("hello".into(), None)
                .unwrap()
                .with_schedule(Some(MAX_VIDEO_INFERENCE_STEPS), None)
                .is_ok()
        );
        for steps in [0, MAX_VIDEO_INFERENCE_STEPS + 1, usize::MAX] {
            assert!(
                VideoGenerationInput::new("hello".into(), None)
                    .unwrap()
                    .with_schedule(Some(steps), None)
                    .is_err(),
                "steps={steps}"
            );
        }
    }
}

/// Completed MP4 video/audio artifact from one synchronous pipeline request.
#[derive(Clone, Debug)]
pub struct VideoGenerationResponse {
    pub mp4: Vec<u8>,
}

impl VideoGenerationResponse {
    pub fn validate(&self) -> Result<(), ServeError> {
        if self.mp4.is_empty() {
            return Err(ServeError::Device(
                "video pipeline returned an empty MP4 artifact".into(),
            ));
        }
        Ok(())
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EmbeddingResponse {
    pub embeddings: Vec<Vec<f32>>,
    pub prompt_tokens: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub token_embeddings: Option<Vec<Vec<Vec<f32>>>>,
}

impl GenerateInput {
    pub fn new(
        prompt: Prompt,
        max_output_tokens: usize,
        sampling: SamplingConfig,
    ) -> Result<Self, ServeError> {
        match &prompt {
            Prompt::Chat(messages) => {
                if messages
                    .iter()
                    .any(|message| message.role.trim().is_empty())
                {
                    return Err(ServeError::InvalidRequest(
                        "chat message role must not be empty".into(),
                    ));
                }
            }
            Prompt::ChatWithTools { messages, tools } => {
                validate_chat_conversation(messages, tools)?;
            }
            _ => {}
        }
        let max_output_tokens = NonZeroUsize::new(max_output_tokens).ok_or_else(|| {
            ServeError::InvalidRequest("max_output_tokens must be positive".into())
        })?;
        if sampling.sampler.min_tokens > max_output_tokens.get() {
            return Err(ServeError::InvalidRequest(
                "min_tokens cannot exceed max_output_tokens".into(),
            ));
        }
        sampling.validate()?;
        Ok(Self {
            prompt: Arc::new(prompt),
            max_output_tokens,
            sampling,
        })
    }

    pub fn prompt(&self) -> &Prompt {
        self.prompt.as_ref()
    }

    pub const fn max_output_tokens(&self) -> usize {
        self.max_output_tokens.get()
    }

    pub fn sampling(&self) -> &SamplingConfig {
        &self.sampling
    }
}

/// Parsed greedy-generation options and stopping controls; the service owns choice fan-out.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(default, deny_unknown_fields)]
pub struct SamplingConfig {
    #[serde(flatten)]
    pub sampler: SamplingOptions,
    pub stop: Vec<String>,
    pub include_stop_str_in_output: bool,
    pub prompt_logprobs: Option<usize>,
    pub ignore_eos: bool,
    pub skip_special_tokens: bool,
    pub chat_template_kwargs: std::collections::BTreeMap<String, Value>,
}

impl Default for SamplingConfig {
    fn default() -> Self {
        Self {
            sampler: SamplingOptions::default(),
            stop: Vec::new(),
            include_stop_str_in_output: false,
            prompt_logprobs: None,
            ignore_eos: false,
            skip_special_tokens: true,
            chat_template_kwargs: Default::default(),
        }
    }
}

impl SamplingConfig {
    pub fn validate(&self) -> Result<(), ServeError> {
        self.sampler.validate()?;
        if ["messages", "tools", "bos_token", "eos_token"]
            .iter()
            .any(|key| self.chat_template_kwargs.contains_key(*key))
        {
            return Err(ServeError::InvalidRequest(
                "chat_template_kwargs cannot replace request messages, tools or checkpoint tokens"
                    .into(),
            ));
        }
        if self.prompt_logprobs.is_some() {
            return Err(ServeError::Unsupported(
                "prompt logprobs require vocabulary logits, which this serving engine does not expose"
                    .into(),
            ));
        }
        if self.stop.iter().any(String::is_empty) {
            return Err(ServeError::InvalidRequest(
                "stop strings must not be empty".into(),
            ));
        }
        Ok(())
    }
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum FinishReason {
    Stop,
    Length,
    ToolCalls,
}

#[derive(Clone, Debug, Serialize)]
#[serde(tag = "event", rename_all = "snake_case")]
pub enum GenerationEvent {
    Started {
        id: RequestId,
    },
    Delta {
        choice: usize,
        token_ids: Vec<u32>,
        text: String,
    },

    MediaDelta {
        choice: usize,
        modality: Modality,
        mime_type: String,
        bytes: Vec<u8>,
        timestamp: Option<Duration>,
        final_chunk: bool,
    },
    Usage {
        prompt_tokens: usize,
        cached_tokens: usize,
        completion_tokens: usize,
    },
    Finished {
        choice: usize,
        reason: FinishReason,
    },
}

#[cfg(test)]
mod embedding_input_tests {
    use super::*;
    #[test]
    fn text_and_token_batches_keep_one_input_kind_and_shared_output_defaults() {
        let text = EmbeddingInput::new(vec!["hello".into()], Some(3)).unwrap();
        assert_eq!(text.count(), 1);
        assert_eq!(text.text_inputs().unwrap(), ["hello"]);
        assert!(text.token_ids().is_none());
        let tokens = EmbeddingInput::from_token_ids(vec![vec![1, 2], vec![3]], Some(3)).unwrap();
        assert_eq!(tokens.count(), 2);
        assert_eq!(tokens.token_ids().unwrap(), [vec![1, 2], vec![3]]);
        assert!(tokens.text_inputs().is_none());
        assert_eq!(text.dimensions(), tokens.dimensions());
        assert_eq!(text.pooling(), tokens.pooling());
        assert_eq!(text.normalize(), tokens.normalize());
        assert!(EmbeddingInput::new(vec![" ".into()], None).is_err());
        assert!(EmbeddingInput::from_token_ids(vec![vec![]], None).is_err());
        assert!(EmbeddingInput::from_token_ids(vec![vec![1]], Some(0)).is_err());
    }
}

#[cfg(test)]
mod encoded_media_tests {
    use super::*;

    fn image() -> EncodedMedia {
        EncodedMedia::new(
            Modality::Image,
            None,
            vec![2, 3],
            "BF16".into(),
            vec![0.0; 6],
        )
        .unwrap()
    }

    #[test]
    fn encoded_media_requires_consistent_shape_dtype_values_and_timestamp() {
        assert!(image().validate().is_ok());
        let mut invalid = image();
        invalid.shape = vec![2, usize::MAX];
        assert!(invalid.validate().is_err());
        let mut invalid = image();
        invalid.dtype = "F16".into();
        assert!(invalid.validate().is_err());
        let mut invalid = image();
        invalid.values[0] = f32::NAN;
        assert!(invalid.validate().is_err());
        let mut invalid = image();
        invalid.modality = Modality::Video;
        assert!(invalid.validate().is_err());
        let video = EncodedMedia::new(
            Modality::Video,
            Some(Duration::from_secs(1)),
            vec![2, 3],
            "BF16".into(),
            vec![0.0; 6],
        )
        .unwrap();
        assert!(video.validate().is_ok());
        assert!(
            EncodedMedia::new(
                Modality::Audio,
                Some(Duration::from_secs(1)),
                vec![1],
                "F32".into(),
                vec![0.0],
            )
            .is_err()
        );
    }
}

#[cfg(test)]
mod chat_role_tests {
    use super::*;

    #[test]
    fn chat_roles_must_be_nonempty_but_custom_roles_are_preserved() {
        let custom = ChatMessage::new("analysis_custom".into(), Vec::new()).unwrap();
        assert!(
            GenerateInput::new(Prompt::Chat(vec![custom]), 1, SamplingConfig::default(),).is_ok()
        );

        assert!(ChatMessage::new(" \t".into(), Vec::new()).is_err());
        assert!(
            serde_json::from_value::<ChatMessage>(serde_json::json!({
                "role": " ", "content": []
            }))
            .is_err()
        );
        assert!(
            GenerateInput::new(
                Prompt::Chat(vec![ChatMessage {
                    role: "".into(),
                    content: vec![],
                }]),
                1,
                SamplingConfig::default(),
            )
            .is_err()
        );
    }
}
