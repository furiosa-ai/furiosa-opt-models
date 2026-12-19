//! Device-side model execution owned by `furiosa-opt-serve`.
//!
//! This module loads decoder groups and submits model work; scheduling and request policy remain
//! in the frontend's scheduling and execution modules.

mod batch;
mod cache_layout;
mod decoder;
mod group;
mod h3;
mod inspection;
pub(crate) mod readback;
mod upload;

pub(crate) use crate::checkpoint::{CheckpointRevision, CheckpointSnapshot};
pub(crate) use batch::{
    CompletedSequence, DecoderBatch, DecoderCall, DecoderCallParts, DecoderOutput, DecoderStepError,
};
pub(crate) use group::{
    CacheBudget, DecoderGroupInstance, DecoderGroupLoadPlan, LoadedEncoder, MediaEncoderLoadPlan,
};
pub(crate) use h3::{VideoPipelineInstance, VideoPipelineLoadPlan};
pub use inspection::EngineModelInfo;
pub(crate) use inspection::{inspect_checkpoint, inspect_checkpoint_async};

pub(crate) mod media_encoding;

pub(crate) mod h3_layout;
