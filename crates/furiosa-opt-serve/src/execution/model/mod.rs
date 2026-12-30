//! Native model roots grouped by decoder, encoder, and diffusion execution.
//!
//! These modules load roots, translate operands, and retain device/cache ownership. Request
//! scheduling and media denoising policies remain in the frontend's execution and media modules.

pub(crate) mod decoder;
mod diffusion;
mod encoder;
mod inspection;
mod readback;

pub(crate) use crate::checkpoint::{CheckpointRevision, CheckpointSnapshot};
pub(crate) use decoder::{
    CacheBudget, CompletedSequence, DecoderBatch, DecoderCall, DecoderCallParts,
    DecoderGroupInstance, DecoderGroupLoadPlan, DecoderOutput, DecoderStepError, draft_plan,
};
pub(crate) use diffusion::{H3LatentLayout, H3PipelineInstance, H3PipelineLoadPlan, TeaCacheState};
pub use inspection::ModelInfo;
pub(crate) use inspection::{inspect_checkpoint, inspect_checkpoint_async};

pub(crate) use encoder::{
    EncodedPromptMediaRows, LoadedEncoder, MediaEncoderLoadPlan, encode_processed_media_with_check,
};
pub(crate) use readback::{read_f32_values, read_i32};
