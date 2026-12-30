//! Loaded decoder facade. Preflight/load and accepted-step execution live in separate modules.

pub(super) mod load;
mod residency;
mod step;
pub(crate) use step::PrefillLookahead;

pub use load::{DecoderInstance, DecoderLoadPlan};

use super::batch::DecoderOutput;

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
