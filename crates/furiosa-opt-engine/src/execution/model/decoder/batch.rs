use crate::{
    EngineError,
    config::DecoderOutputMode,
    execution::cache::{PagedCache, SequenceCacheLease},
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
}

/// Owned decoder-call inputs returned when a call is consumed into an error or retry path.
#[derive(Debug)]
pub struct DecoderCallParts {
    pub sequence_id: Option<SequenceId>,
    pub lease: SequenceCacheLease,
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
    pub(super) fn check_lifecycle(&self) -> Result<(), EngineError> {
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

    /// Recover the sequence identity and lease for completion or retry.
    pub fn into_parts(self) -> DecoderCallParts {
        let Self {
            sequence_id, lease, ..
        } = self;
        DecoderCallParts { sequence_id, lease }
    }
}

/// A serving-engine-planned non-empty decoder batch with one call per sequence lease.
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
                cause: EngineError::InvalidRequest(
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
                    cause: EngineError::InvalidRequest(
                        "decoder calls must append at least one token".into(),
                    ),
                });
            }
            if call.verify_drafts && (call.token_ids.len() < 2 || call.keep != decoder::Keep::All) {
                return Err(DecoderBatchBuildError {
                    calls,
                    cause: EngineError::InvalidRequest(
                        "speculative verification requires draft tokens and all target rows".into(),
                    ),
                });
            }
            if !leases.insert(call.lease.id()) {
                return Err(DecoderBatchBuildError {
                    calls,
                    cause: EngineError::InvalidRequest(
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
                    cause: EngineError::InvalidRequest(
                        "decoder batch contains a sequence more than once".into(),
                    ),
                });
            }
            if call.input_start != call.lease.committed_tokens() {
                return Err(DecoderBatchBuildError {
                    calls,
                    cause: EngineError::InvalidRequest(
                        "decoder append must start at the lease's committed position".into(),
                    ),
                });
            }
            if let Err(cause) = kept_rows(call.keep.clone(), call.token_ids.len()) {
                return Err(DecoderBatchBuildError { calls, cause });
            }
            if call.input_start.checked_add(call.token_ids.len()).is_none() {
                return Err(DecoderBatchBuildError {
                    calls,
                    cause: EngineError::InvalidRequest("decoder append extent overflows".into()),
                });
            }
        }
        Ok(Self { calls })
    }

    /// Return calls unchanged after a batch-construction error.
    pub fn into_calls(self) -> Vec<DecoderCall> {
        self.calls
    }
}

/// Batch-construction failure with original calls available for retry or cleanup.
#[derive(Debug)]
pub struct DecoderBatchBuildError {
    calls: Vec<DecoderCall>,
    cause: EngineError,
}

impl DecoderBatchBuildError {
    /// Return the pre-submit validation cause.
    pub fn cause(&self) -> &EngineError {
        &self.cause
    }

    /// Recover every original sequence call without losing its cache lease.
    pub fn into_calls(self) -> Vec<DecoderCall> {
        self.calls
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::execution::cache::PagedPoolConfig;

    #[test]
    fn speculative_verification_requires_drafts_and_all_rows() {
        for (token_ids, keep) in [
            (vec![7], decoder::Keep::All),
            (vec![7, 8], decoder::Keep::Last),
        ] {
            let cache = PagedCache::new(vec![PagedPoolConfig::new(4, 8).unwrap()]).unwrap();
            let call =
                DecoderCall::new(None, cache.allocate_sequence().unwrap(), 0, token_ids, keep)
                    .verifying();
            let error = DecoderBatch::try_new(vec![call]).unwrap_err();
            assert!(matches!(error.cause(), EngineError::InvalidRequest(_)));
            assert_eq!(error.into_calls().len(), 1);
        }
    }
}

/// Completed host-readable output rows in decoder-call order.
#[derive(Debug)]
pub struct DecoderRows {
    pub(super) data: DecoderRowsData,
    pub(super) shape: Vec<usize>,
    pub(super) rows_per_call: Vec<usize>,
}

#[derive(Debug)]
pub(super) enum DecoderRowsData {
    Tokens(Vec<i32>),
    Hidden(Vec<f32>),
    Scores(Vec<f32>),
}

impl DecoderRows {
    /// Return the decoder output contract used by this batch.
    pub const fn output(&self) -> DecoderOutput {
        match &self.data {
            DecoderRowsData::Tokens(_) => DecoderOutput::Tokens,
            DecoderRowsData::Hidden(_) => DecoderOutput::Hidden,
            DecoderRowsData::Scores(_) => DecoderOutput::Scores,
        }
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
        match &self.data {
            DecoderRowsData::Tokens(tokens) => Some(tokens),
            DecoderRowsData::Hidden(_) | DecoderRowsData::Scores(_) => None,
        }
    }

    /// Return floating-point hidden rows or scores.
    pub fn values(&self) -> Option<&[f32]> {
        match &self.data {
            DecoderRowsData::Hidden(values) | DecoderRowsData::Scores(values) => Some(values),
            DecoderRowsData::Tokens(_) => None,
        }
    }

    pub(super) fn replace_tokens(&mut self, tokens: Vec<i32>) -> Result<(), EngineError> {
        if !matches!(self.data, DecoderRowsData::Tokens(_)) {
            return Err(EngineError::Device(
                "speculative verification requires token output".into(),
            ));
        }
        self.shape = vec![tokens.len()];
        self.data = DecoderRowsData::Tokens(tokens);
        Ok(())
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
        cause: EngineError,
    },
    /// Cache or group is unusable, so no batch can safely be retried.
    #[error("decoder cache is invalid: {0}")]
    CacheInvalidated(#[source] EngineError),
    /// Device accepted work but completion or output validation failed; leases are retired.
    #[error("decoder step failed after submission: {0}")]
    FailedAfterAccept(#[source] EngineError),
}

impl DecoderStepError {
    /// Whether the loaded group must be discarded before more work can run.
    pub(crate) const fn retires_group(&self) -> bool {
        matches!(self, Self::CacheInvalidated(_) | Self::FailedAfterAccept(_))
    }
}

pub(super) fn kept_rows(keep: decoder::Keep, token_count: usize) -> Result<usize, EngineError> {
    Ok(match keep {
        decoder::Keep::None => 0,
        decoder::Keep::Last => 1,
        decoder::Keep::All => token_count,
        decoder::Keep::Range(range) if range.start < range.end && range.end <= token_count => {
            range.len()
        }
        decoder::Keep::Range(_) => {
            return Err(EngineError::InvalidRequest(
                "decoder output selection is outside appended rows".into(),
            ));
        }
    })
}

fn rollback_batch_reservations<'a>(
    batch: &mut DecoderBatch,
    page_counts: impl IntoIterator<Item = &'a [usize]>,
) -> Result<(), EngineError> {
    let page_counts = page_counts.into_iter().collect::<Vec<_>>();
    if batch.calls.len() != page_counts.len() {
        return Err(EngineError::Internal(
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
    cause: EngineError,
) -> DecoderStepError {
    if let Err(rollback_error) = rollback_batch_reservations(&mut batch, page_counts) {
        cache.retire();
        drop(batch);
        return DecoderStepError::CacheInvalidated(EngineError::Internal(format!(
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
