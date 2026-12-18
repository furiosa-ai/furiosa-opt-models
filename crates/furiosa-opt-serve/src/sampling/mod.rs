//! Frontend sampling instrumentation around the shared Rust engine sampler.

use std::time::Instant;

use crate::ServeError;

pub(crate) use furiosa_opt_engine::sampling::{
    HostLogitsSampler, MAX_LOGPROB_COUNT, SamplerContext, TokenConstraint,
};
pub use furiosa_opt_engine::sampling::{LogitsSamplerConfig, RequestId, SampleResult};

pub(crate) fn sample(
    sampler: &mut HostLogitsSampler,
    logits: &[f32],
    context: SamplerContext<'_>,
) -> Result<SampleResult, ServeError> {
    let started = Instant::now();
    let result = sampler.sample(logits, context).map_err(ServeError::from);
    record_duration("completion", started, result.is_ok());
    result
}

pub(crate) fn score_token(
    logits: &[f32],
    token_id: u32,
    top_count: usize,
) -> Result<SampleResult, ServeError> {
    let started = Instant::now();
    let result =
        HostLogitsSampler::score_token(logits, token_id, top_count).map_err(ServeError::from);
    record_duration("prompt_logprob", started, result.is_ok());
    result
}

fn record_duration(operation: &'static str, started: Instant, succeeded: bool) {
    metrics::histogram!(
        "opt_engine_sampler_operation_duration_seconds",
        "backend" => "host_logits",
        "operation" => operation,
        "outcome" => if succeeded { "success" } else { "error" }
    )
    .record(started.elapsed().as_secs_f64());
}
