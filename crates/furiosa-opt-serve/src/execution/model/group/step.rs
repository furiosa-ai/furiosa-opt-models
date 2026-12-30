use super::super::batch::{DecoderBatch, DecoderBatchResult, DecoderStepError};
use crate::ServeError;
use std::time::Instant;

use super::super::decoder::decoder_output_name;
use super::instance::DecoderGroupInstance;

impl DecoderGroupInstance {
    /// Run one frontend-planned batch and commit its leases after tracked completion.
    pub async fn run_step(
        &mut self,
        batch: DecoderBatch,
    ) -> Result<DecoderBatchResult, DecoderStepError> {
        self.run_step_lookahead(batch, Vec::new()).await
    }
    pub(crate) async fn run_step_lookahead(
        &mut self,
        batch: DecoderBatch,
        hints: Vec<super::super::decoder::PrefillLookahead>,
    ) -> Result<DecoderBatchResult, DecoderStepError> {
        if self.poisoned {
            return Err(DecoderStepError::CacheInvalidated(
                ServeError::ModelUnavailable(
                    "decoder group is poisoned after accepted-work failure".into(),
                ),
            ));
        }
        let started = Instant::now();
        let result = self.run_group_step(batch, hints).await;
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

    /// Validate, execute, and commit a single-chip decoder batch.
    async fn run_group_step(
        &mut self,
        batch: DecoderBatch,
        hints: Vec<super::super::decoder::PrefillLookahead>,
    ) -> Result<DecoderBatchResult, DecoderStepError> {
        if self.stages.len() != 1 {
            return Err(DecoderStepError::Rejected {
                batch,
                cause: ServeError::Unsupported("decoder TP/PP execution is unsupported".into()),
            });
        }
        if let Err(cause) = self.stages[0].decoder.preflight(&batch) {
            return Err(DecoderStepError::Rejected { batch, cause });
        }
        if let Err(cause) = self.offload_for_batch(&batch).await {
            return Err(DecoderStepError::Rejected { batch, cause });
        }
        let stage = &mut self.stages[0];
        stage
            .decoder
            .run_step_lookahead(&mut stage.device, batch, hints)
            .await
    }
}
