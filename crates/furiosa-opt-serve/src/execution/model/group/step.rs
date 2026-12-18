use super::super::batch::{
    DecoderBatch, DecoderBatchResult, DecoderOutput, DecoderProfile, DecoderStepError,
};
use super::super::transfer::transfer_hidden_activation;
use crate::ServeError;
use crate::execution::model::decoder::StageInput;
use furiosa_opt_std::prelude::bf16;
use std::mem::size_of;
use std::num::NonZeroUsize;
use std::time::Instant;

use super::super::decoder::decoder_output_name;
use super::instance::DecoderGroupInstance;

impl DecoderGroupInstance {
    /// Run one frontend-planned batch and commit its leases after tracked completion.
    pub async fn run_step(
        &mut self,
        batch: DecoderBatch,
    ) -> Result<DecoderBatchResult, DecoderStepError> {
        if self.poisoned {
            return Err(DecoderStepError::CacheInvalidated(
                ServeError::ModelUnavailable(
                    "decoder group is poisoned after cache retirement or accepted-work failure"
                        .into(),
                ),
            ));
        }
        let started = Instant::now();
        let result = self.run_group_step(batch).await;
        if result.as_ref().is_err_and(DecoderStepError::retires_group) {
            self.poisoned = true;
        }
        let topology = self.profile.topology();
        let tensor_parallel = topology.tensor_parallel().to_string();
        let pipeline_parallel = topology.pipeline_parallel().to_string();
        let outcome = match &result {
            Ok(_) => "success",
            Err(DecoderStepError::Rejected { .. }) => "rejected",
            Err(DecoderStepError::CacheInvalidated(_)) => "cache_invalidated",
            Err(DecoderStepError::FailedAfterAccept(_)) => "failed_after_accept",
        };
        metrics::histogram!(
            "opt_engine_decoder_group_step_duration_seconds",
            "tensor_parallel" => tensor_parallel,
            "pipeline_parallel" => pipeline_parallel,
            "output" => decoder_output_name(self.profile.decoder().output()),
            "outcome" => outcome,
        )
        .record(started.elapsed().as_secs_f64());
        result
    }

    /// Commit request progress at group boundary, after the full group's output is validated.
    async fn run_group_step(
        &mut self,
        batch: DecoderBatch,
    ) -> Result<DecoderBatchResult, DecoderStepError> {
        let Some(first) = self.stages.first() else {
            return Err(DecoderStepError::Rejected {
                batch,
                cause: ServeError::Internal("decoder group has no pipeline stage".into()),
            });
        };
        if let Err(cause) =
            first
                .decoder
                .validate_group_batch(&batch, &self.cache, self.profile.decoder())
        {
            return Err(DecoderStepError::Rejected { batch, cause });
        }

        let transfer_limits = match self
            .stages
            .windows(2)
            .map(|pair| {
                pipeline_transfer_limit(pair[0].decoder.profile(), pair[1].decoder.profile())
            })
            .collect::<Result<Vec<_>, _>>()
        {
            Ok(limits) => limits,
            Err(cause) => return Err(DecoderStepError::Rejected { batch, cause }),
        };

        let mut batch = Some(batch);
        let mut activation = None;
        for index in 0..self.stages.len() {
            let is_final = index + 1 == self.stages.len();
            let topology = self.profile.topology();
            let tensor_parallel = topology.tensor_parallel().to_string();
            let pipeline_parallel = topology.pipeline_parallel().to_string();
            let stage = self.stages[index].placement.stage().to_string();
            let devices = self.stages[index]
                .placement
                .chips()
                .iter()
                .map(u8::to_string)
                .collect::<Vec<_>>()
                .join(",");
            let output = decoder_output_name(self.stages[index].decoder.profile().output());
            let input = activation
                .as_ref()
                .map_or(StageInput::Tokens, StageInput::Activations);
            let stage_started = Instant::now();
            let pending = {
                let stage = &mut self.stages[index];
                stage
                    .decoder
                    .run_step_uncommitted_with_input(
                        &mut stage.device,
                        batch.take().expect("each stage receives one batch"),
                        input,
                        !is_final,
                    )
                    .await
            };
            metrics::histogram!(
                "opt_engine_decoder_pipeline_stage_duration_seconds",
                "tensor_parallel" => tensor_parallel.clone(),
                "pipeline_parallel" => pipeline_parallel.clone(),
                "stage" => stage.clone(),
                "physical_devices" => devices.clone(),
                "output" => output,
                "outcome" => if pending.is_ok() { "success" } else { "failed" },
            )
            .record(stage_started.elapsed().as_secs_f64());
            let pending = match pending {
                Ok(pending) => pending,
                Err(error) if index > 0 => return Err(self.fail_after_stage(error)),
                Err(error) => return Err(error),
            };

            if is_final {
                let stage = &mut self.stages[index];
                return pending
                    .complete(&mut stage.device, self.profile.decoder())
                    .await;
            }

            let (next_batch, submission) = pending.into_stage_output();
            let transfer_started = Instant::now();
            let transfer = {
                let (completed, next) = self.stages.split_at_mut(index + 1);
                transfer_hidden_activation(
                    &mut completed[index].device,
                    &mut next[0].device,
                    submission,
                    transfer_limits[index],
                )
                .await
            };
            metrics::histogram!(
                "opt_engine_decoder_pipeline_transfer_duration_seconds",
                "tensor_parallel" => tensor_parallel,
                "pipeline_parallel" => pipeline_parallel,
                "from_stage" => stage.clone(),
                "from_devices" => devices.clone(),
                "to_devices" => self.stages[index + 1]
                    .placement
                    .chips()
                    .iter()
                    .map(u8::to_string)
                    .collect::<Vec<_>>()
                    .join(","),
                "outcome" => if transfer.is_ok() { "success" } else { "failed" },
            )
            .record(transfer_started.elapsed().as_secs_f64());
            activation = match transfer {
                Ok(activation) => Some(activation),
                Err(error) => {
                    return Err(self.fail_after_stage(DecoderStepError::FailedAfterAccept(
                        ServeError::Device(format!(
                            "pipeline activation transfer after stage {index} failed: {error}"
                        )),
                    )));
                }
            };
            batch = Some(next_batch);
        }

        unreachable!("a validated decoder group has at least one stage")
    }

    /// Retire every shared page after an accepted earlier stage makes later failure uncertain.
    fn fail_after_stage(&mut self, error: DecoderStepError) -> DecoderStepError {
        let cause = match error {
            DecoderStepError::Rejected { cause, .. }
            | DecoderStepError::CacheInvalidated(cause)
            | DecoderStepError::FailedAfterAccept(cause) => cause,
        };
        self.cache.retire();
        self.poisoned = true;
        DecoderStepError::FailedAfterAccept(cause)
    }
}

/// Bound one BF16 activation transfer by both adjacent stages' row and hidden limits.
fn pipeline_transfer_limit(
    producer: DecoderProfile,
    consumer: DecoderProfile,
) -> Result<NonZeroUsize, ServeError> {
    if producer.output() != DecoderOutput::Hidden {
        return Err(ServeError::Unsupported(
            "every non-final pipeline stage must return hidden rows".into(),
        ));
    }
    let produced_width = producer
        .output_width()
        .filter(|width| *width > 0)
        .ok_or_else(|| {
            ServeError::Unsupported(
                "pipeline stage does not declare its hidden output width".into(),
            )
        })?;
    let hidden = consumer
        .stage_input_width()
        .filter(|width| *width > 0)
        .ok_or_else(|| {
            ServeError::Unsupported(
                "every non-first pipeline stage must declare its hidden input width".into(),
            )
        })?;
    if produced_width != hidden {
        return Err(ServeError::Unsupported(format!(
            "pipeline stage hidden width {produced_width} does not match next stage width {hidden}"
        )));
    }
    let rows = producer.row_limit().min(consumer.row_limit());
    let bytes = rows
        .checked_mul(hidden)
        .and_then(|elements| elements.checked_mul(size_of::<bf16>()))
        .ok_or_else(|| ServeError::Config("pipeline activation bound overflows".into()))?;
    NonZeroUsize::new(bytes)
        .ok_or_else(|| ServeError::Config("pipeline activation bound is empty".into()))
}
