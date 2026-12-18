//! One decoder step's validation, device work, output collection, and commit boundary.

mod complete;
mod prepare;

use super::super::batch::{
    CompletedSequence, DecoderBatch, DecoderBatchResult, DecoderProfile, DecoderStepError,
    reject_after_growth,
};
use super::DecoderInstance;
use crate::{ServeError, execution::cache::PagedCache};
use complete::{TrackedStepError, read_output, submit_and_wait};
use furiosa_opt_engine::{Submission, decoder};
use furiosa_opt_std::prelude::Device;
use prepare::{reserve_cache, upload_requests, validate_batch};

/// A completed local decoder call whose KV leases have not advanced yet.
pub(crate) struct PendingDecoderStep {
    batch: DecoderBatch,
    plan: prepare::StepPlan,
    output: Submission<decoder::HbmTensor>,
    request_cache: PagedCache,
}

impl PendingDecoderStep {
    /// Return the still-uncommitted batch and its completed stage output for pipeline transfer.
    pub(crate) fn into_stage_output(self) -> (DecoderBatch, Submission<decoder::HbmTensor>) {
        (self.batch, self.output)
    }

    /// Validate device output and commit all sequence positions as one cache transaction.
    pub(crate) async fn complete(
        self,
        device: &mut Device,
        profile: DecoderProfile,
    ) -> Result<DecoderBatchResult, DecoderStepError> {
        let Self {
            mut batch,
            plan,
            output,
            request_cache,
        } = self;
        if let Err(error) = output.completion.ended().await {
            request_cache.retire();
            return Err(DecoderStepError::FailedAfterAccept(ServeError::Device(
                format!("decoder completion failed: {error}"),
            )));
        }
        let rows = match read_output(device, &output.output, profile, &plan).await {
            Ok(rows) => rows,
            Err(cause) => {
                request_cache.retire();
                return Err(DecoderStepError::FailedAfterAccept(cause));
            }
        };
        for call in &mut batch.calls {
            if let Err(cause) = call
                .lease
                .commit_append(call.input_start, call.token_ids.len())
            {
                request_cache.retire();
                return Err(DecoderStepError::FailedAfterAccept(cause));
            }
        }

        Ok(DecoderBatchResult {
            rows,
            sequences: batch
                .calls
                .into_iter()
                .map(|call| CompletedSequence {
                    sequence_id: call.sequence_id,
                    lease: call.lease,
                })
                .collect(),
        })
    }
}

impl DecoderInstance {
    /// Validate one group batch before any pipeline stage accepts device work.
    pub(crate) fn validate_group_batch(
        &self,
        batch: &DecoderBatch,
        request_cache: &PagedCache,
        profile: DecoderProfile,
    ) -> Result<(), ServeError> {
        validate_batch(batch, request_cache, profile, false).map(|_| ())
    }

    /// Run one frontend-planned batch and commit leases only after output collection succeeds.
    #[cfg(test)]
    pub async fn run_step(
        &self,
        device: &mut Device,
        batch: DecoderBatch,
    ) -> Result<DecoderBatchResult, DecoderStepError> {
        self.run_step_uncommitted(device, batch)
            .await?
            .complete(device, self.profile)
            .await
    }

    /// Execute one local root while leaving sequence leases uncommitted for group coordination.
    #[cfg(test)]
    pub(crate) async fn run_step_uncommitted(
        &self,
        device: &mut Device,
        batch: DecoderBatch,
    ) -> Result<PendingDecoderStep, DecoderStepError> {
        self.run_step_uncommitted_with_input(
            device,
            batch,
            crate::execution::model::decoder::StageInput::Tokens,
            false,
        )
        .await
    }

    /// Execute a stage while keeping the shared batch and cache transaction uncommitted.
    pub(crate) async fn run_step_uncommitted_with_input(
        &self,
        device: &mut Device,
        mut batch: DecoderBatch,
        input: crate::execution::model::decoder::StageInput<'_>,
        keep_all_rows: bool,
    ) -> Result<PendingDecoderStep, DecoderStepError> {
        let reject = |batch, cause| DecoderStepError::Rejected { batch, cause };
        let Some(request_cache) = self.request_cache.as_ref() else {
            return Err(reject(
                batch,
                ServeError::Config("decoder request cache has not been created".into()),
            ));
        };

        let plan = match validate_batch(&batch, request_cache, self.profile, keep_all_rows) {
            Ok(plan) => plan,
            Err(cause) => return Err(reject(batch, cause)),
        };
        if let Err(cause) = reserve_cache(&mut batch, request_cache, &plan) {
            return Err(reject(batch, cause));
        }

        let requests = match upload_requests(
            self,
            device,
            request_cache,
            &batch,
            &plan,
            keep_all_rows,
        )
        .await
        {
            Ok(requests) => requests,
            Err(cause) => {
                return Err(reject_after_growth(
                    batch,
                    plan.calls.iter().map(|call| call.page_counts.as_slice()),
                    request_cache,
                    cause,
                ));
            }
        };

        let submission = submit_and_wait(self, device, &requests, input).await;
        drop(requests);
        let output = match submission {
            Ok(output) => output,
            Err(TrackedStepError::NotSubmitted(cause)) => {
                return Err(reject_after_growth(
                    batch,
                    plan.calls.iter().map(|call| call.page_counts.as_slice()),
                    request_cache,
                    cause,
                ));
            }
            Err(TrackedStepError::FailedAfterAccept(cause)) => {
                request_cache.retire();
                return Err(DecoderStepError::FailedAfterAccept(cause));
            }
        };
        Ok(PendingDecoderStep {
            batch,
            plan,
            output,
            request_cache: request_cache.clone(),
        })
    }
}
