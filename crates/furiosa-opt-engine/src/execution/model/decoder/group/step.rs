use super::super::batch::{DecoderBatch, DecoderBatchResult, DecoderStepError};
use crate::EngineError;
use std::time::Instant;

use super::super::decoder_output_name;
use super::instance::DecoderGroupInstance;

impl DecoderGroupInstance {
    /// Run one serving-engine-planned batch and commit its leases after tracked completion.
    pub(crate) async fn run_step(
        &mut self,
        batch: DecoderBatch,
        hints: Vec<super::super::PrefillLookahead>,
    ) -> Result<DecoderBatchResult, DecoderStepError> {
        if self.poisoned {
            return Err(DecoderStepError::CacheInvalidated(
                EngineError::ModelUnavailable(
                    "decoder group is poisoned after accepted-work failure".into(),
                ),
            ));
        }
        let started = Instant::now();
        let result = if let Err(cause) = self.decoder.preflight(&batch) {
            Err(DecoderStepError::Rejected { batch, cause })
        } else if let Err(cause) = self.offload_for_batch(&batch).await {
            Err(DecoderStepError::Rejected { batch, cause })
        } else {
            self.decoder.run_step(&mut self.device, batch, hints).await
        };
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
}
