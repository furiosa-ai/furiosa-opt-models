//! Device-side model execution owned by `furiosa-opt-serve`.
//!
//! This module loads decoder groups and submits model work; scheduling and request policy remain
//! in the frontend's scheduling and execution modules.

mod batch;
mod cache_layout;
pub(crate) mod decoder;
mod group;
mod h3;
mod inspection;
mod media_encoding;
mod readback;

pub(crate) use crate::checkpoint::{CheckpointRevision, CheckpointSnapshot};
pub(crate) use batch::{
    CompletedSequence, DecoderBatch, DecoderCall, DecoderCallParts, DecoderOutput, DecoderStepError,
};
pub(crate) use group::draft_plan;
pub(crate) use group::{CacheBudget, DecoderGroupInstance, DecoderGroupLoadPlan};
pub(crate) use h3::TeaCacheState;
pub(crate) use h3::{H3LatentLayout, VideoPipelineInstance, VideoPipelineLoadPlan};
pub use inspection::EngineModelInfo;
pub(crate) use inspection::{inspect_checkpoint, inspect_checkpoint_async};

pub(crate) use media_encoding::{
    EncodedPromptMediaRows, LoadedEncoder, MediaEncoderLoadPlan, encode_processed_media_with_check,
};
pub(crate) use readback::{read_f32_values, read_i32};
