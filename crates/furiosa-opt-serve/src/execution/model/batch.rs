use crate::{
    ServeError,
    execution::cache::{PagedCache, SequenceCacheLease},
    media::encoding::EncodedPromptMediaRows,
    scheduling::ids::SequenceId,
};
use furiosa_opt_engine::decoder;
use furiosa_opt_std::prelude::bf16;
use std::collections::BTreeSet;

/// Task output kind exposed by a loaded serving decoder.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DecoderOutput {
    /// Decoder selects one token ID for each kept row.
    Tokens,
    /// Decoder returns vocabulary logits for host-side sampling.
    Logits,
    /// Decoder returns hidden values for pooling or embeddings.
    Hidden,
    /// Decoder returns model-specific scores.
    Scores,
}

impl From<decoder::Output> for DecoderOutput {
    fn from(output: decoder::Output) -> Self {
        match output {
            decoder::Output::Tokens => Self::Tokens,
            decoder::Output::Logits => Self::Logits,
            decoder::Output::Hidden => Self::Hidden,
            decoder::Output::Scores => Self::Scores,
        }
    }
}

impl From<DecoderOutput> for decoder::Output {
    fn from(output: DecoderOutput) -> Self {
        match output {
            DecoderOutput::Tokens => Self::Tokens,
            DecoderOutput::Logits => Self::Logits,
            DecoderOutput::Hidden => Self::Hidden,
            DecoderOutput::Scores => Self::Scores,
        }
    }
}

/// Stable serving limits for one loaded decoder, without model cache internals.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct DecoderProfile {
    context_window: usize,
    row_limit: usize,
    output: DecoderOutput,
    output_width: Option<usize>,
    input_override_width: Option<usize>,
    stage_input_width: Option<usize>,
}

/// One sequence's token append and the cache lease whose position it advances on completion.
#[derive(Debug)]
pub struct DecoderCall {
    pub(super) sequence_id: Option<SequenceId>,
    pub(super) lease: SequenceCacheLease,
    pub(super) input_start: usize,
    pub(super) token_ids: Vec<u32>,
    pub(super) keep: decoder::Keep,
    pub(super) media_features: Vec<EncodedPromptMediaRows>,
}

/// Owned decoder-call inputs returned when a call is consumed into an error or retry path.
#[derive(Debug)]
pub struct DecoderCallParts {
    pub sequence_id: Option<SequenceId>,
    pub lease: SequenceCacheLease,
    pub media_features: Vec<EncodedPromptMediaRows>,
}

impl DecoderCall {
    /// Pair one append with its sequence lease; model limits are checked by `DecoderInstance`.
    pub fn new(
        sequence_id: Option<SequenceId>,
        lease: SequenceCacheLease,
        input_start: usize,
        token_ids: Vec<u32>,
        keep: decoder::Keep,
    ) -> Self {
        Self {
            sequence_id,
            lease,
            input_start,
            token_ids,
            keep,
            media_features: Vec::new(),
        }
    }

    /// Attach same-device HBM media rows to the prompt span they replace.
    pub fn with_media_features(mut self, features: EncodedPromptMediaRows) -> Self {
        self.media_features.push(features);
        self
    }

    /// Consume the call into its owned append and attached media rows.
    pub fn into_parts(self) -> DecoderCallParts {
        let Self {
            sequence_id,
            lease,
            input_start: _,
            token_ids: _,
            media_features,
            ..
        } = self;
        DecoderCallParts {
            sequence_id,
            lease,
            media_features,
        }
    }
}

/// A frontend-planned non-empty decoder batch with one call per sequence lease.
#[derive(Debug)]
pub struct DecoderBatch {
    pub(super) calls: Vec<DecoderCall>,
}

impl DecoderBatch {
    /// Validate batch ownership and retain original calls on pre-submit rejection.
    pub fn try_new(calls: Vec<DecoderCall>) -> Result<Self, DecoderBatchBuildError> {
        if calls.is_empty() {
            return Err(DecoderBatchBuildError {
                calls,
                cause: ServeError::InvalidRequest(
                    "decoder batch must contain at least one sequence".into(),
                ),
            });
        }
        let mut leases = BTreeSet::new();
        let mut sequences = BTreeSet::new();
        for call in &calls {
            if call.token_ids.is_empty() {
                return Err(DecoderBatchBuildError {
                    calls,
                    cause: ServeError::InvalidRequest(
                        "decoder calls must append at least one token".into(),
                    ),
                });
            }
            if !leases.insert(call.lease.id()) {
                return Err(DecoderBatchBuildError {
                    calls,
                    cause: ServeError::InvalidRequest(
                        "decoder batch contains a sequence lease more than once".into(),
                    ),
                });
            }
            if call
                .sequence_id
                .is_some_and(|sequence_id| !sequences.insert(sequence_id))
            {
                return Err(DecoderBatchBuildError {
                    calls,
                    cause: ServeError::InvalidRequest(
                        "decoder batch contains a sequence more than once".into(),
                    ),
                });
            }
            if call.input_start != call.lease.committed_tokens() {
                return Err(DecoderBatchBuildError {
                    calls,
                    cause: ServeError::InvalidRequest(
                        "decoder append must start at the lease's committed position".into(),
                    ),
                });
            }
            if kept_rows(call.keep, call.token_ids.len()) == usize::MAX {
                return Err(DecoderBatchBuildError {
                    calls,
                    cause: ServeError::InvalidRequest(
                        "decoder output selection is outside appended rows".into(),
                    ),
                });
            }
            if let Err(cause) = validate_media_features(call) {
                return Err(DecoderBatchBuildError { calls, cause });
            }
        }
        Ok(Self { calls })
    }

    /// Return calls unchanged after a batch-construction error.
    pub fn into_calls(self) -> Vec<DecoderCall> {
        self.calls
    }
}

fn validate_media_features(call: &DecoderCall) -> Result<(), ServeError> {
    let append_end = call
        .input_start
        .checked_add(call.token_ids.len())
        .ok_or_else(|| ServeError::InvalidRequest("decoder append extent overflows".into()))?;
    let mut previous_atomic_end = None;
    let mut feature_width = None;
    for media in &call.media_features {
        let atomic = media.atomic_token_span();
        let features = media.feature_token_span();
        if atomic.start >= features.start
            || features.start >= features.end
            || features.end >= atomic.end
            || atomic.start < call.input_start
            || atomic.end > append_end
        {
            return Err(ServeError::InvalidRequest(
                "media marker and feature spans must fit wholly within one decoder append".into(),
            ));
        }
        if previous_atomic_end.is_some_and(|end| atomic.start < end) {
            return Err(ServeError::InvalidRequest(
                "decoder call media spans must be ordered and non-overlapping".into(),
            ));
        }
        let rows = media.rows();
        let [row_count, width] = rows.shape();
        if row_count != features.len() || width == 0 || rows.dtype() != "BF16" {
            return Err(ServeError::InvalidRequest(
                "media override rows must match placeholder count and use BF16 features".into(),
            ));
        }
        if feature_width.is_some_and(|previous| previous != width) {
            return Err(ServeError::InvalidRequest(
                "decoder call media features must share one hidden width".into(),
            ));
        }
        feature_width = Some(width);
        previous_atomic_end = Some(atomic.end);
    }
    Ok(())
}

pub(super) fn decoder_input_overrides(
    call: &DecoderCall,
) -> Result<Vec<(usize, decoder::HbmTensor)>, ServeError> {
    let bf16_dtype = furiosa_opt_models::tensor::memory::dtype::<bf16>()
        .map_err(|error| ServeError::Internal(format!("resolve BF16 dtype: {error}")))?;
    let mut overrides = Vec::new();
    for media in &call.media_features {
        let feature_span = media.feature_token_span();
        let rows = media.rows();
        let [expected_rows, width] = rows.shape();
        let mut offset = feature_span
            .start
            .checked_sub(call.input_start)
            .ok_or_else(|| {
                ServeError::InvalidRequest("media feature precedes decoder append".into())
            })?;
        let first_offset = offset;
        for chunk in rows.chunks() {
            if chunk.shape.len() != 2
                || chunk.shape[0] == 0
                || chunk.shape[1] != width
                || chunk.dtype != bf16_dtype
            {
                return Err(ServeError::Internal(
                    "encoded media chunk has invalid BF16 row geometry".into(),
                ));
            }
            overrides.push((
                offset,
                decoder::HbmTensor {
                    buffer: chunk.buffer.alias(..).map_err(|error| {
                        ServeError::Device(format!("alias media rows: {error}"))
                    })?,
                    shape: chunk.shape.clone(),
                    dtype: chunk.dtype,
                },
            ));
            offset = offset
                .checked_add(chunk.shape[0])
                .ok_or_else(|| ServeError::Internal("media row offset overflows".into()))?;
        }
        if offset.checked_sub(first_offset) != Some(expected_rows)
            || offset != feature_span.end - call.input_start
        {
            return Err(ServeError::Internal(
                "encoded media chunks do not cover their placeholder span".into(),
            ));
        }
    }
    Ok(overrides)
}

/// Batch-construction failure with original calls available for retry or cleanup.
#[derive(Debug)]
pub struct DecoderBatchBuildError {
    calls: Vec<DecoderCall>,
    cause: ServeError,
}

impl DecoderBatchBuildError {
    /// Return the pre-submit validation cause.
    pub fn cause(&self) -> &ServeError {
        &self.cause
    }

    /// Recover every original sequence call without losing its cache lease.
    pub fn into_calls(self) -> Vec<DecoderCall> {
        self.calls
    }
}

/// Completed host-readable output rows in decoder-call order.
#[derive(Debug)]
pub struct DecoderRows {
    pub(super) output: DecoderOutput,
    pub(super) shape: Vec<usize>,
    pub(super) rows_per_call: Vec<usize>,
    pub(super) tokens: Option<Vec<i32>>,
    pub(super) values: Option<Vec<f32>>,
}

impl DecoderRows {
    /// Return the decoder output contract used by this batch.
    pub const fn output(&self) -> DecoderOutput {
        self.output
    }

    /// Return the completed host-output shape.
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    /// Return output-row counts in original call order.
    pub fn rows_per_call(&self) -> &[usize] {
        &self.rows_per_call
    }

    /// Return token IDs when the decoder uses its token-output head.
    pub fn tokens(&self) -> Option<&[i32]> {
        self.tokens.as_deref()
    }

    /// Return floating-point logits, hidden rows, or scores.
    pub fn values(&self) -> Option<&[f32]> {
        self.values.as_deref()
    }
}

/// A sequence identity paired with its lease after successful decoder completion.
#[derive(Debug)]
pub struct CompletedSequence {
    pub(super) sequence_id: Option<SequenceId>,
    pub(super) lease: SequenceCacheLease,
}

impl CompletedSequence {
    /// Return the committed lease without retaining completed input token buffers.
    pub fn into_parts(self) -> (Option<SequenceId>, SequenceCacheLease) {
        (self.sequence_id, self.lease)
    }
}

/// Fully completed decoder output and its updated sequence leases.
#[derive(Debug)]
pub struct DecoderBatchResult {
    pub(super) rows: DecoderRows,
    pub(super) sequences: Vec<CompletedSequence>,
}

impl DecoderBatchResult {
    /// Return output rows and leases in original input order.
    pub fn into_parts(self) -> (DecoderRows, Vec<CompletedSequence>) {
        (self.rows, self.sequences)
    }
}

/// Decoder-step failure distinguishes safe retry, invalidated cache, and uncertain device writes.
#[derive(Debug, thiserror::Error)]
pub enum DecoderStepError {
    /// No decoder launch was accepted and rollback succeeded; original calls remain retryable.
    #[error("decoder step rejected before submission: {cause}")]
    Rejected {
        /// The unchanged batch and sequence leases.
        batch: DecoderBatch,
        /// Why validation or submission failed.
        #[source]
        cause: ServeError,
    },
    /// Cache or group is unusable, so no batch can safely be retried.
    #[error("decoder cache is invalid: {0}")]
    CacheInvalidated(#[source] ServeError),
    /// Device accepted work but completion or output validation failed; leases are retired.
    #[error("decoder step failed after submission: {0}")]
    FailedAfterAccept(#[source] ServeError),
}

impl DecoderStepError {
    /// Whether the loaded group must be discarded before more work can run.
    pub(super) const fn retires_group(&self) -> bool {
        matches!(self, Self::CacheInvalidated(_) | Self::FailedAfterAccept(_))
    }
}

pub(super) fn kept_rows(keep: decoder::Keep, token_count: usize) -> usize {
    match keep {
        decoder::Keep::None => 0,
        decoder::Keep::Last => 1,
        decoder::Keep::All => token_count,
        decoder::Keep::Range(start, end) if start < end && end <= token_count => end - start,
        decoder::Keep::Range(_, _) => usize::MAX,
    }
}

fn rollback_batch_reservations<'a>(
    batch: &mut DecoderBatch,
    page_counts: impl IntoIterator<Item = &'a [usize]>,
) -> Result<(), ServeError> {
    let page_counts = page_counts.into_iter().collect::<Vec<_>>();
    if batch.calls.len() != page_counts.len() {
        return Err(ServeError::Internal(
            "decoder batch changed while rolling back cache reservations".into(),
        ));
    }
    for (call, counts) in batch.calls.iter_mut().zip(page_counts) {
        call.lease.rollback_growth(counts)?;
    }
    Ok(())
}

pub(super) fn reject_after_growth<'a>(
    mut batch: DecoderBatch,
    page_counts: impl IntoIterator<Item = &'a [usize]>,
    cache: &PagedCache,
    cause: ServeError,
) -> DecoderStepError {
    if let Err(rollback_error) = rollback_batch_reservations(&mut batch, page_counts) {
        cache.retire();
        drop(batch);
        return DecoderStepError::CacheInvalidated(ServeError::Internal(format!(
            "pre-submit reservation rollback failed: {rollback_error}; original cause: {cause}"
        )));
    }
    DecoderStepError::Rejected { batch, cause }
}

impl DecoderProfile {
    pub(super) const fn new(
        context_window: usize,
        row_limit: usize,
        output: DecoderOutput,
        output_width: Option<usize>,
        input_override_width: Option<usize>,
        stage_input_width: Option<usize>,
    ) -> Self {
        Self {
            context_window,
            row_limit,
            output,
            output_width,
            input_override_width,
            stage_input_width,
        }
    }

    /// Maximum absolute token position accepted by this decoder.
    pub const fn context_window(self) -> usize {
        self.context_window
    }

    /// Maximum input rows accepted by one decoder call.
    pub const fn row_limit(self) -> usize {
        self.row_limit
    }

    /// Output contract implemented by this decoder.
    pub const fn output(self) -> DecoderOutput {
        self.output
    }

    /// Static width of each output row, when known.
    pub const fn output_width(self) -> Option<usize> {
        self.output_width
    }

    /// Whether this decoder replaces token embeddings with typed BF16 input rows.
    pub const fn supports_input_overrides(self) -> bool {
        self.input_override_width.is_some()
    }

    /// Hidden width accepted from the preceding pipeline stage.
    pub const fn stage_input_width(self) -> Option<usize> {
        self.stage_input_width
    }

    /// Bound one sequential pipeline group by its narrowest stage and final output contract.
    pub(super) fn pipeline(stages: &[Self]) -> Result<Self, ServeError> {
        let Some(first) = stages.first() else {
            return Err(ServeError::Internal(
                "decoder group has no pipeline stages".into(),
            ));
        };
        for (producer, consumer) in stages.iter().zip(stages.iter().skip(1)) {
            if producer.output != DecoderOutput::Hidden {
                return Err(ServeError::Unsupported(
                    "every non-final pipeline stage must return hidden rows".into(),
                ));
            }
            let produced = producer
                .output_width
                .filter(|width| *width > 0)
                .ok_or_else(|| {
                    ServeError::Unsupported(
                        "pipeline stage does not declare its hidden output width".into(),
                    )
                })?;
            let consumed = consumer
                .stage_input_width
                .filter(|width| *width > 0)
                .ok_or_else(|| {
                    ServeError::Unsupported(
                        "pipeline stage does not declare its hidden input width".into(),
                    )
                })?;
            if produced != consumed {
                return Err(ServeError::Unsupported(format!(
                    "pipeline stage hidden width {produced} does not match next stage width {consumed}"
                )));
            }
        }
        let last = stages.last().expect("non-empty pipeline stages");
        Ok(Self::new(
            stages
                .iter()
                .map(|stage| stage.context_window)
                .min()
                .expect("non-empty pipeline stages"),
            stages
                .iter()
                .map(|stage| stage.row_limit)
                .min()
                .expect("non-empty pipeline stages"),
            last.output,
            last.output_width,
            first.input_override_width,
            None,
        ))
    }
}
