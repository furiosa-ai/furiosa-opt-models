use std::time::Duration;
use std::{num::NonZeroUsize, sync::Arc};

use serde::{Deserialize, Serialize};

use crate::request::{RequestId, SamplingOptions};

use crate::error::EngineError;

#[derive(Clone, Copy, Debug, Deserialize, Eq, Hash, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Modality {
    Text,
    Image,
    Audio,
    Video,
}

/// Model-ready image, audio, or video-frame values returned by a serve-side processor.
#[derive(Debug)]
pub enum ProcessedMedia {
    Image {
        values: Vec<f32>,
        shape: [usize; 2],
        positions: Vec<[i32; 2]>,
    },
    VideoFrame {
        values: Vec<f32>,
        shape: [usize; 2],
        positions: Vec<[i32; 2]>,
        timestamp: Duration,
    },
    Audio {
        values: Vec<f32>,
        shape: [usize; 2],
    },
}

impl ProcessedMedia {
    fn validate(&self) -> Result<(), EngineError> {
        let (values, shape, positions) = match self {
            Self::Image {
                values,
                shape,
                positions,
            }
            | Self::VideoFrame {
                values,
                shape,
                positions,
                ..
            } => (values, shape, Some(positions)),
            Self::Audio { values, shape } => (values, shape, None),
        };
        let count = shape[0].checked_mul(shape[1]);
        if shape.contains(&0)
            || count != Some(values.len())
            || values.iter().any(|value| !value.is_finite())
            || positions.is_some_and(|positions| positions.len() != shape[0])
        {
            return Err(EngineError::InvalidRequest(
                "processed media has inconsistent shape, values, or positions".into(),
            ));
        }
        Ok(())
    }
}

/// One owned batch of model-ready media values.
#[derive(Debug)]
pub struct EncodeInput {
    items: Vec<ProcessedMedia>,
}

impl EncodeInput {
    pub fn new(items: Vec<ProcessedMedia>) -> Result<Self, EngineError> {
        let input = Self { items };
        input.validate()?;
        Ok(input)
    }

    pub fn items(&self) -> &[ProcessedMedia] {
        &self.items
    }

    pub(crate) fn into_items(self) -> Vec<ProcessedMedia> {
        self.items
    }

    fn validate(&self) -> Result<(), EngineError> {
        if self.items.is_empty() {
            return Err(EngineError::InvalidRequest(
                "encode request must contain at least one media item".into(),
            ));
        }
        for item in &self.items {
            item.validate()?;
        }
        Ok(())
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct EncodeResponse {
    pub items: Vec<EncodedFeatures>,
}

impl EncodeResponse {
    pub(crate) fn validate(&self) -> Result<(), EngineError> {
        if self.items.is_empty() {
            return Err(EngineError::Device(
                "media encoder returned no feature items".into(),
            ));
        }
        for item in &self.items {
            item.validate()?;
        }
        Ok(())
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct EncodedFeatures {
    /// Source modality represented by the model-produced features.
    modality: Modality,
    /// Source frame timestamp for video features.
    timestamp: Option<Duration>,
    shape: Vec<usize>,
    dtype: String,
    values: Vec<f32>,
}

impl EncodedFeatures {
    /// Construct validated model-encoder output. Video features require their source timestamp.
    pub fn new(
        modality: Modality,
        timestamp: Option<Duration>,
        shape: Vec<usize>,
        dtype: String,
        values: Vec<f32>,
    ) -> Result<Self, EngineError> {
        let features = Self {
            modality,
            timestamp,
            shape,
            dtype,
            values,
        };
        features.validate()?;
        Ok(features)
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

    fn validate(&self) -> Result<(), EngineError> {
        let element_count = self
            .shape
            .iter()
            .try_fold(1usize, |count, dimension| count.checked_mul(*dimension));
        if self.shape.is_empty()
            || self.shape.contains(&0)
            || element_count != Some(self.values.len())
            || !matches!(self.dtype.as_str(), "BF16" | "F32")
            || self.values.iter().any(|value| !value.is_finite())
            || self.modality == Modality::Text
            || (self.modality == Modality::Video) != self.timestamp.is_some()
        {
            return Err(EngineError::Device(
                "media encoder returned inconsistent feature modality, timestamp, shape, dtype or values"
                    .into(),
            ));
        }
        Ok(())
    }
}

/// One owned completion input with a positive output-token bound.
#[derive(Clone, Debug)]
pub struct GenerateInput {
    prompt_tokens: Arc<[u32]>,
    max_output_tokens: NonZeroUsize,
    sampling: SamplingOptions,
    stop_sequences: Vec<TokenStopSequence>,
}

/// A tokenized stop sequence prepared by the serving layer from a wire-level stop string.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct TokenStopSequence {
    pub token_ids: Vec<u32>,
    pub include_in_output: bool,
}

/// One owned text-embedding batch with one optional output width.
#[derive(Debug)]
pub struct EmbeddingInput {
    token_ids: Vec<Vec<u32>>,
    dimensions: Option<usize>,
    pooling: crate::profiles::EmbeddingPooling,
    normalize: bool,
    return_tokens: bool,
}

impl EmbeddingInput {
    pub fn new(tokens: Vec<Vec<u32>>, dimensions: Option<usize>) -> Result<Self, EngineError> {
        let input = Self {
            token_ids: tokens,
            dimensions,
            pooling: Default::default(),
            normalize: true,
            return_tokens: false,
        };
        input.validate()?;
        Ok(input)
    }
    pub fn token_ids(&self) -> &[Vec<u32>] {
        &self.token_ids
    }
    pub fn count(&self) -> usize {
        self.token_ids.len()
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
        Vec<Vec<u32>>,
        Option<usize>,
        crate::profiles::EmbeddingPooling,
        bool,
        bool,
    ) {
        (
            self.token_ids,
            self.dimensions,
            self.pooling,
            self.normalize,
            self.return_tokens,
        )
    }

    fn validate(&self) -> Result<(), EngineError> {
        if self.token_ids.is_empty() || self.token_ids.iter().any(Vec::is_empty) {
            return Err(EngineError::InvalidRequest(
                "embedding token sequences must be nonempty".into(),
            ));
        }
        if self.dimensions == Some(0) {
            return Err(EngineError::InvalidRequest(
                "embedding dimensions must be positive".into(),
            ));
        }
        Ok(())
    }
}

/// Tokenized query-document pairs for a model's reranking profile.
#[derive(Debug)]
pub struct RerankInput {
    pair_tokens: Vec<Vec<u32>>,
    top_n: Option<NonZeroUsize>,
}

impl RerankInput {
    pub fn new(
        pair_tokens: Vec<Vec<u32>>,
        top_n: Option<NonZeroUsize>,
    ) -> Result<Self, EngineError> {
        let input = Self { pair_tokens, top_n };
        input.validate()?;
        Ok(input)
    }

    pub fn pair_tokens(&self) -> &[Vec<u32>] {
        &self.pair_tokens
    }

    pub const fn top_n(&self) -> Option<NonZeroUsize> {
        self.top_n
    }

    pub(crate) fn into_parts(self) -> (Vec<Vec<u32>>, Option<NonZeroUsize>) {
        (self.pair_tokens, self.top_n)
    }

    fn validate(&self) -> Result<(), EngineError> {
        if self.pair_tokens.is_empty() || self.pair_tokens.iter().any(Vec::is_empty) {
            return Err(EngineError::InvalidRequest(
                "rerank pair token sequences must be nonempty".into(),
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
    ) -> Result<(), EngineError> {
        let expected_count = top_n.map_or(document_count, |limit| limit.get().min(document_count));
        if self.prompt_tokens == 0 || self.results.len() != expected_count {
            return Err(EngineError::Device(
                "reranker returned zero token usage or the wrong candidate count".into(),
            ));
        }
        let mut seen = vec![false; document_count];
        for result in &self.results {
            let Some(index_seen) = seen.get_mut(result.index) else {
                return Err(EngineError::Device(
                    "reranker returned an out-of-range document index".into(),
                ));
            };
            if *index_seen || !result.score.is_finite() || !(0.0..=1.0).contains(&result.score) {
                return Err(EngineError::Device(
                    "reranker returned a duplicate index or invalid score".into(),
                ));
            }
            *index_seen = true;
        }
        if self.results.windows(2).any(|pair| {
            pair[0].score < pair[1].score
                || (pair[0].score == pair[1].score && pair[0].index > pair[1].index)
        }) {
            return Err(EngineError::Device(
                "reranker results are not stably sorted by descending score".into(),
            ));
        }
        Ok(())
    }
}

/// Text inputs for a checkpoint profile with a fixed label set.
#[derive(Debug)]
pub struct ClassificationInput {
    token_ids: Vec<Vec<u32>>,
    use_activation: bool,
}

impl ClassificationInput {
    pub fn new(token_ids: Vec<Vec<u32>>, use_activation: bool) -> Result<Self, EngineError> {
        let input = Self {
            token_ids,
            use_activation,
        };
        input.validate()?;
        Ok(input)
    }

    pub fn token_ids(&self) -> &[Vec<u32>] {
        &self.token_ids
    }

    pub const fn use_activation(&self) -> bool {
        self.use_activation
    }

    pub(crate) fn into_parts(self) -> (Vec<Vec<u32>>, bool) {
        (self.token_ids, self.use_activation)
    }

    fn validate(&self) -> Result<(), EngineError> {
        if self.token_ids.is_empty() || self.token_ids.iter().any(Vec::is_empty) {
            return Err(EngineError::InvalidRequest(
                "classification token sequences must be nonempty".into(),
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
    ) -> Result<(), EngineError> {
        if self.prompt_tokens == 0 || self.results.len() != input_count {
            return Err(EngineError::Device(
                "classifier returned zero token usage or the wrong input count".into(),
            ));
        }
        if expected_labels.is_empty() {
            return Err(EngineError::Internal(
                "classification profile has no labels".into(),
            ));
        }
        for (expected_index, result) in self.results.iter().enumerate() {
            if result.index != expected_index || result.labels.len() != expected_labels.len() {
                return Err(EngineError::Device(
                    "classifier results must preserve input order and the profile label count"
                        .into(),
                ));
            }
            for (label, expected) in result.labels.iter().zip(expected_labels) {
                if label.label != *expected
                    || !label.score.is_finite()
                    || (use_activation && !(0.0..=1.0).contains(&label.score))
                {
                    return Err(EngineError::Device(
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
    prompt_tokens: Vec<u32>,
    seed: Option<u64>,
    steps: usize,
    shifts: Option<SigmaShifts>,
}

/// H3 request default documented by the serving profile.
pub const DEFAULT_VIDEO_INFERENCE_STEPS: usize = 50;
/// Largest H3 schedule accepted by this serving profile.
pub const MAX_VIDEO_INFERENCE_STEPS: usize = 1000;

impl VideoGenerationInput {
    pub fn new(prompt_tokens: Vec<u32>, seed: Option<u64>) -> Result<Self, EngineError> {
        let input = Self {
            prompt_tokens,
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
    ) -> Result<Self, EngineError> {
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
    pub fn prompt_tokens(&self) -> &[u32] {
        &self.prompt_tokens
    }

    pub const fn seed(&self) -> Option<u64> {
        self.seed
    }

    pub(crate) fn validate(&self) -> Result<(), EngineError> {
        if self.steps == 0
            || self.steps > MAX_VIDEO_INFERENCE_STEPS
            || self.shifts.is_some_and(|shifts| {
                [shifts.video, shifts.audio]
                    .iter()
                    .any(|value| !value.is_finite() || *value <= 0.0)
            })
        {
            return Err(EngineError::InvalidRequest(format!(
                "H3 requires 1..={MAX_VIDEO_INFERENCE_STEPS} inference steps and positive finite sigma shifts"
            )));
        }
        if self.prompt_tokens.is_empty() {
            return Err(EngineError::InvalidRequest(
                "video prompt token sequence must not be empty".into(),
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
            VideoGenerationInput::new(vec![1, 2], None).unwrap().steps(),
            DEFAULT_VIDEO_INFERENCE_STEPS
        );
        assert!(
            VideoGenerationInput::new(vec![1, 2], None)
                .unwrap()
                .with_schedule(Some(MAX_VIDEO_INFERENCE_STEPS), None)
                .is_ok()
        );
        for steps in [0, MAX_VIDEO_INFERENCE_STEPS + 1, usize::MAX] {
            assert!(
                VideoGenerationInput::new(vec![1, 2], None)
                    .unwrap()
                    .with_schedule(Some(steps), None)
                    .is_err(),
                "steps={steps}"
            );
        }
    }
}

/// Codec-independent video/audio latent output from one iterative pipeline request.
#[derive(Clone, Debug)]
pub struct VideoLatents {
    pub video: Vec<f32>,
    pub audio: Vec<f32>,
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
        prompt_tokens: Vec<u32>,
        max_output_tokens: usize,
        sampling: SamplingOptions,
        stop_sequences: Vec<TokenStopSequence>,
    ) -> Result<Self, EngineError> {
        if prompt_tokens.is_empty() {
            return Err(EngineError::InvalidRequest(
                "prompt token sequence must not be empty".into(),
            ));
        }
        if stop_sequences.iter().any(|stop| stop.token_ids.is_empty()) {
            return Err(EngineError::InvalidRequest(
                "tokenized stop sequences must not be empty".into(),
            ));
        }
        let max_output_tokens = NonZeroUsize::new(max_output_tokens).ok_or_else(|| {
            EngineError::InvalidRequest("max_output_tokens must be positive".into())
        })?;
        if sampling.min_tokens > max_output_tokens.get() {
            return Err(EngineError::InvalidRequest(
                "min_tokens cannot exceed max_output_tokens".into(),
            ));
        }
        sampling.validate()?;
        Ok(Self {
            prompt_tokens: prompt_tokens.into(),
            max_output_tokens,
            sampling,
            stop_sequences,
        })
    }

    pub fn prompt_tokens(&self) -> &[u32] {
        &self.prompt_tokens
    }

    pub(crate) fn shared_prompt_tokens(&self) -> Arc<[u32]> {
        Arc::clone(&self.prompt_tokens)
    }

    pub const fn max_output_tokens(&self) -> usize {
        self.max_output_tokens.get()
    }

    pub fn sampling(&self) -> &SamplingOptions {
        &self.sampling
    }

    pub fn stop_sequences(&self) -> &[TokenStopSequence] {
        &self.stop_sequences
    }
}

#[cfg(test)]
mod generate_input_tests {
    use super::*;

    #[test]
    fn cloned_generation_inputs_share_immutable_prompt_tokens() {
        let input =
            GenerateInput::new(vec![1, 2, 3], 4, SamplingOptions::default(), Vec::new()).unwrap();
        let clone = input.clone();

        assert!(Arc::ptr_eq(&input.prompt_tokens, &clone.prompt_tokens));
        assert_eq!(clone.prompt_tokens(), [1, 2, 3]);
    }
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum FinishReason {
    Stop,
    Length,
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
    fn token_batches_keep_shared_output_defaults() {
        let first = EmbeddingInput::new(vec![vec![1, 2]], Some(3)).unwrap();
        assert_eq!(first.count(), 1);
        assert_eq!(first.token_ids(), [vec![1, 2]]);
        let tokens = EmbeddingInput::new(vec![vec![1, 2], vec![3]], Some(3)).unwrap();
        assert_eq!(tokens.count(), 2);
        assert_eq!(tokens.token_ids(), [vec![1, 2], vec![3]]);
        assert_eq!(first.dimensions(), tokens.dimensions());
        assert_eq!(first.pooling(), tokens.pooling());
        assert_eq!(first.normalize(), tokens.normalize());
        assert!(EmbeddingInput::new(vec![vec![]], None).is_err());
        assert!(EmbeddingInput::new(vec![vec![1]], Some(0)).is_err());
    }
}

#[cfg(test)]
mod encoded_features_tests {
    use super::*;

    fn image() -> EncodedFeatures {
        EncodedFeatures::new(
            Modality::Image,
            None,
            vec![2, 3],
            "BF16".into(),
            vec![0.0; 6],
        )
        .unwrap()
    }

    #[test]
    fn encoded_features_require_consistent_shape_dtype_values_and_timestamp() {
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
        let video = EncodedFeatures::new(
            Modality::Video,
            Some(Duration::from_secs(1)),
            vec![2, 3],
            "BF16".into(),
            vec![0.0; 6],
        )
        .unwrap();
        assert!(video.validate().is_ok());
        assert!(
            EncodedFeatures::new(
                Modality::Audio,
                Some(Duration::from_secs(1)),
                vec![1],
                "F32".into(),
                vec![0.0],
            )
            .is_err()
        );
        assert!(
            EncodedFeatures::new(
                Modality::Text,
                None,
                vec![1],
                "F32".into(),
                vec![0.0],
            )
            .is_err()
        );
    }
}
