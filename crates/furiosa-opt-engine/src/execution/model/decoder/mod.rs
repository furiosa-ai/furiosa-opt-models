//! Native decoder loading, accepted steps, and decoder-group cache ownership.

mod batch;
mod cache_layout;
mod group;
mod load;
mod residency;
mod step;
pub(crate) use step::PrefillLookahead;

pub(crate) use batch::{
    CompletedSequence, DecoderBatch, DecoderCall, DecoderCallParts, DecoderOutput, DecoderRows,
    DecoderStepError,
};
pub(crate) use group::{
    CacheBudget, DecoderGroupInstance, DecoderGroupLoadPlan, DraftProposalError, draft_plan,
};
pub(crate) use load::DecoderForwardError;
pub(super) use load::DecoderRoot;
pub use load::{DecoderInstance, DecoderLoadPlan};

pub(super) fn decoder_output_name(output: DecoderOutput) -> &'static str {
    match output {
        DecoderOutput::Tokens => "tokens",
        DecoderOutput::Hidden => "hidden",
        DecoderOutput::Scores => "scores",
    }
}

pub(super) fn record_decoder_phase(
    name: &'static str,
    output: DecoderOutput,
    outcome: &'static str,
    elapsed: f64,
) {
    metrics::histogram!(
        name,
        "output" => decoder_output_name(output),
        "outcome" => outcome,
    )
    .record(elapsed);
}
