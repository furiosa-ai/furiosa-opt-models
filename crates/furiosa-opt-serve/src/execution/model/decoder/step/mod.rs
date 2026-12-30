//! One decoder step's validation, device work, output collection, and commit boundary.

mod complete;
mod lookahead;
pub(crate) use lookahead::PrefillLookahead;
pub(super) use lookahead::PreparedPrefill;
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
        let mut rows = match read_output(device, &output, profile, &plan).await {
            Ok(rows) => rows,
            Err(cause) => {
                request_cache.retire();
                return Err(DecoderStepError::FailedAfterAccept(cause));
            }
        };
        let mut at = 0;
        let mut verified = Vec::new();
        for (index, call) in batch.calls.iter_mut().enumerate() {
            let retained = rows.rows_per_call[index];
            let accepted = if call.verify_drafts {
                let targets = rows.tokens.as_ref().ok_or_else(|| {
                    DecoderStepError::FailedAfterAccept(ServeError::Device(
                        "speculation requires token output".into(),
                    ))
                })?;
                let end = at + retained;
                let selected = crate::execution::speculative::accepted(
                    &targets[at..end],
                    &call.token_ids[1..],
                );
                verified.extend_from_slice(&targets[at..at + selected]);
                rows.rows_per_call[index] = selected;
                selected
            } else {
                if let Some(tokens) = &rows.tokens {
                    verified.extend_from_slice(&tokens[at..at + retained]);
                }
                call.token_ids.len()
            };
            at += retained;
            if let Err(cause) = call.lease.commit_append(call.input_start, accepted) {
                request_cache.retire();
                return Err(DecoderStepError::FailedAfterAccept(cause));
            }
        }

        if rows.tokens.is_some() {
            rows.shape = vec![verified.len()];
            rows.tokens = Some(verified);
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
    pub(crate) fn preflight(&self, batch: &DecoderBatch) -> Result<(), ServeError> {
        let cache = self
            .request_cache
            .as_ref()
            .ok_or_else(|| ServeError::ModelUnavailable("KV cache is asleep".into()))?;
        validate_batch(batch, cache, self.profile).map(|_| ())
    }
    /// Run one frontend-planned batch and commit leases only after output collection succeeds.
    pub async fn run_step(
        &mut self,
        device: &mut Device,
        batch: DecoderBatch,
    ) -> Result<DecoderBatchResult, DecoderStepError> {
        self.run_step_lookahead(device, batch, Vec::new()).await
    }

    pub(crate) async fn run_step_lookahead(
        &mut self,
        device: &mut Device,
        batch: DecoderBatch,
        hints: Vec<PrefillLookahead>,
    ) -> Result<DecoderBatchResult, DecoderStepError> {
        let mut pending = self
            .run_step_uncommitted(device, batch, !hints.is_empty())
            .await?;
        // Capacity or a changed plan only forfeits lookahead. Prior accepted work still drains,
        // validates, and commits through the same completion path.
        let prepared = pending.prepare_prefill(self, device, hints).await;
        let result = pending.complete(device, self.profile).await?;
        self.prepared_prefill = match prepared {
            Ok(prepared) => prepared,
            Err(
                ServeError::Capacity(_)
                | ServeError::InvalidRequest(_)
                | ServeError::Cancelled
                | ServeError::Timeout,
            ) => None,
            Err(cause) => {
                if let Some(cache) = &self.request_cache {
                    cache.retire();
                }
                return Err(DecoderStepError::FailedAfterAccept(cause));
            }
        };
        Ok(result)
    }

    /// Execute one token-input decoder while retaining cache leases until completion.
    pub(crate) async fn run_step_uncommitted(
        &mut self,
        device: &mut Device,
        mut batch: DecoderBatch,
        fence_empty: bool,
    ) -> Result<PendingDecoderStep, DecoderStepError> {
        let reject = |batch, cause| DecoderStepError::Rejected { batch, cause };
        let Some(request_cache) = self.request_cache.clone() else {
            return Err(reject(
                batch,
                ServeError::Config("decoder request cache has not been created".into()),
            ));
        };

        let mut plan = match validate_batch(&batch, &request_cache, self.profile) {
            Ok(plan) => plan,
            Err(cause) => return Err(reject(batch, cause)),
        };
        if fence_empty && plan.expected_output_rows == 0 {
            plan.fence_empty();
        }
        if let Err(cause) = reserve_cache(&mut batch, &request_cache, &plan) {
            return Err(reject(batch, cause));
        }

        let prepared = self
            .prepared_prefill
            .take()
            .filter(|prepared| prepared.matches(&batch, plan.fence_call.is_some()));
        let uploaded = match prepared {
            Some(prepared) => Ok(prepared.into_inputs()),
            None => upload_requests(self, device, &request_cache, &batch, &plan).await,
        };
        let (input, metadata) = match uploaded {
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

        if let Some(cause) = batch
            .calls
            .iter()
            .find_map(|call| call.check_lifecycle().err())
        {
            return Err(reject_after_growth(
                batch,
                plan.calls.iter().map(|call| call.page_counts.as_slice()),
                &request_cache,
                cause,
            ));
        }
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
