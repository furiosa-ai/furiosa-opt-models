//! Native model roots grouped by decoder, encoder, and diffusion-family execution.

pub(crate) mod decoder;
mod diffusion;
mod encoder;
mod inspection;
mod readback;

pub(crate) use decoder::{
    CacheBudget, CompletedSequence, DecoderBatch, DecoderCall, DecoderCallParts,
    DecoderGroupInstance, DecoderGroupLoadPlan, DecoderOutput, DecoderRows, DecoderStepError,
    DraftProposalError, draft_plan,
};
pub(crate) use diffusion::{
    H3LatentLayout, H3PipelineInstance, H3PipelineLoadPlan, H3VideoExecutor, TeaCacheState,
};
pub use inspection::ModelInfo;
pub(crate) use inspection::inspect_checkpoint_async;

pub(crate) use encoder::{
    LoadedEncoder, MediaEncoderExecutor, MediaEncoderLoadPlan, encode_processed_media_with_check,
};
pub(crate) use readback::{read_f32_values, read_i32};
