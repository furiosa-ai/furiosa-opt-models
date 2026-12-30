//! One decoder step's validation, device work, output collection, and commit boundary.

mod complete;
mod prepare;

use super::super::batch::{
    CompletedSequence, DecoderBatch, DecoderBatchResult, DecoderProfile, DecoderStepError,
    reject_after_growth,
};
use super::{DecoderInstance, decoder_output_name, record_decoder_phase};
use crate::{ServeError, execution::cache::PagedCache};
use complete::{read_output, submit};
use furiosa_opt_models::decoder;
use furiosa_opt_std::prelude::Device;
use prepare::{reserve_cache, upload_requests, validate_batch};
use std::time::Instant;

/// A completed local decoder call whose KV leases have not advanced yet.
pub(crate) struct PendingDecoderStep {
    batch: DecoderBatch,
    plan: prepare::StepPlan,
    output: furiosa_opt_models::Tensor,
    _input: decoder::Input,
    _metadata: decoder::Metadata,
    request_cache: PagedCache,
    submitted_at: Instant,
}

impl PendingDecoderStep {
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
            _input,
            _metadata,
            request_cache,
            submitted_at,
        } = self;
        let completion_started = Instant::now();
        let completed = output.ready().await;
        let outcome = if completed.is_ok() {
            "success"
        } else {
            "failed"
        };
        record_decoder_phase(
            "opt_engine_decoder_completion_wait_duration_seconds",
            profile.output(),
            outcome,
            completion_started.elapsed().as_secs_f64(),
        );
        metrics::histogram!("opt_engine_decoder_launch_to_completion_duration_seconds", "output" => decoder_output_name(profile.output()), "outcome" => outcome).record(submitted_at.elapsed().as_secs_f64());
        if let Err(error) = completed {
            request_cache.retire();
            return Err(DecoderStepError::FailedAfterAccept(ServeError::Device(
                format!("decoder completion failed: {error}"),
            )));
        }
        let rows = match read_output(device, &output, profile, &plan).await {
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
    /// Run one frontend-planned batch and commit leases only after output collection succeeds.
    pub async fn run_step(
        &mut self,
        device: &mut Device,
        batch: DecoderBatch,
    ) -> Result<DecoderBatchResult, DecoderStepError> {
        self.run_step_uncommitted(device, batch)
            .await?
            .complete(device, self.profile)
            .await
    }

    /// Execute one token-input decoder while retaining cache leases until completion.
    pub(crate) async fn run_step_uncommitted(
        &mut self,
        device: &mut Device,
        mut batch: DecoderBatch,
    ) -> Result<PendingDecoderStep, DecoderStepError> {
        let reject = |batch, cause| DecoderStepError::Rejected { batch, cause };
        let Some(request_cache) = self.request_cache.clone() else {
            return Err(reject(
                batch,
                ServeError::Config("decoder request cache has not been created".into()),
            ));
        };

        let plan = match validate_batch(&batch, &request_cache, self.profile) {
            Ok(plan) => plan,
            Err(cause) => return Err(reject(batch, cause)),
        };
        if let Err(cause) = reserve_cache(&mut batch, &request_cache, &plan) {
            return Err(reject(batch, cause));
        }

        let (input, metadata) =
            match upload_requests(self, device, &request_cache, &batch, &plan).await {
                Ok(requests) => requests,
                Err(cause) => {
                    return Err(reject_after_growth(
                        batch,
                        plan.calls.iter().map(|call| call.page_counts.as_slice()),
                        &request_cache,
                        cause,
                    ));
                }
            };

        let submitted_at = Instant::now();
        let output = match submit(self, device, &input, &metadata) {
            Ok(output) => output,
            Err(cause) => {
                return Err(reject_after_growth(
                    batch,
                    plan.calls.iter().map(|call| call.page_counts.as_slice()),
                    &request_cache,
                    cause,
                ));
            }
        };
        Ok(PendingDecoderStep {
            batch,
            plan,
            output,
            _input: input,
            _metadata: metadata,
            request_cache: request_cache.clone(),
            submitted_at,
        })
    }
}
