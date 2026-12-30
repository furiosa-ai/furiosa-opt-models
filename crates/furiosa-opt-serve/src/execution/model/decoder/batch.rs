use crate::{
    ServeError,
    config::DecoderOutputMode,
    execution::cache::{PagedCache, SequenceCacheLease},
    execution::model::EncodedPromptMediaRows,
    scheduling::SequenceId,
};
use furiosa_opt_models::decoder;
use std::collections::BTreeSet;

/// Task output kind exposed by a loaded serving decoder.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DecoderOutput {
    /// Decoder selects one token ID for each kept row.
    Tokens,
    /// Decoder returns hidden values for pooling or embeddings.
    Hidden,
    /// Decoder returns model-specific scores.
    Scores,
}

impl From<decoder::Kind> for DecoderOutput {
    fn from(output: decoder::Kind) -> Self {
        match output {
            decoder::Kind::Tokens => Self::Tokens,
            decoder::Kind::Hidden => Self::Hidden,
            decoder::Kind::Scores => Self::Scores,
        }
    }
}

impl From<DecoderOutput> for decoder::Kind {
    fn from(output: DecoderOutput) -> Self {
        match output {
            DecoderOutput::Tokens => Self::Tokens,
            DecoderOutput::Hidden => Self::Hidden,
            DecoderOutput::Scores => Self::Scores,
        }
    }
}

impl DecoderOutputMode {
    /// Convert an explicit config choice to execution output; `auto` delegates to the registry.
    pub(crate) const fn execution_output(self) -> Option<DecoderOutput> {
        match self {
            Self::Auto => None,
            Self::Tokens => Some(DecoderOutput::Tokens),
            Self::Hidden => Some(DecoderOutput::Hidden),
            Self::Scores => Some(DecoderOutput::Scores),
        }
    }
}

/// Stable serving limits for one loaded decoder, without model cache internals.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct DecoderProfile {
    context_window: usize,
    row_limit: usize,
    prompt_slots: Option<usize>,
    vocabulary: usize,
    output: DecoderOutput,
    output_width: Option<usize>,
}

/// One sequence's token append and the cache lease whose position it advances on completion.
#[derive(Debug)]
pub struct DecoderCall {
    pub(super) sequence_id: Option<SequenceId>,
    pub(super) lease: SequenceCacheLease,
    pub(super) input_start: usize,
    pub(super) token_ids: Vec<u32>,
    pub(super) keep: decoder::Keep,
    pub(super) verify_drafts: bool,
    pub(super) lifecycle: Option<(
        tokio_util::sync::CancellationToken,
        Option<std::time::Instant>,
    )>,
    pub(super) adapter: Option<decoder::Adapter>,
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
            verify_drafts: false,
            lifecycle: None,
            adapter: None,
            media_features: Vec::new(),
        }
    }

    pub(crate) fn with_lifecycle(
        mut self,
        cancel: tokio_util::sync::CancellationToken,
        deadline: Option<std::time::Instant>,
    ) -> Self {
        self.lifecycle = Some((cancel, deadline));
        self
    }
    pub(super) fn check_lifecycle(&self) -> Result<(), ServeError> {
        if let Some((cancel, deadline)) = &self.lifecycle {
            crate::lifecycle::check_lifecycle(cancel, *deadline)?;
        }
        Ok(())
    }
    pub(crate) fn verifying(mut self) -> Self {
        self.verify_drafts = true;
        self
    }

    pub(crate) fn with_adapter(mut self, adapter: Option<decoder::Adapter>) -> Self {
        self.adapter = adapter;
        self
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
            if kept_rows(call.keep.clone(), call.token_ids.len()) == usize::MAX {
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

    /// Return floating-point hidden rows or scores.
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
        decoder::Keep::Range(range) if range.start < range.end && range.end <= token_count => {
            range.len()
        }
        decoder::Keep::Range(_) => usize::MAX,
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
        prompt_slots: Option<usize>,
        vocabulary: usize,
        output: DecoderOutput,
        output_width: Option<usize>,
    ) -> Self {
        Self {
            context_window,
            row_limit,
            prompt_slots,
            vocabulary,
            output,
            output_width,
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

    pub const fn prompt_slots(self) -> Option<usize> {
        self.prompt_slots
    }

    pub const fn vocabulary(self) -> usize {
        self.vocabulary
    }

    /// Output contract implemented by this decoder.
    pub const fn output(self) -> DecoderOutput {
        self.output
    }

    /// Static width of each output row, when known.
    pub const fn output_width(self) -> Option<usize> {
        self.output_width
    }
}
