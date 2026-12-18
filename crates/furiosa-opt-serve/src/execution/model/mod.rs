//! Device-side model execution owned by `furiosa-opt-serve`.
//!
//! This module loads decoder groups and submits model work; scheduling and request policy remain
//! in the frontend's scheduling and execution modules.

mod batch;
mod cache_layout;
mod checkpoint;
mod decoder;
mod group;
mod inspection;
pub(crate) mod readback;
mod video;

pub(crate) use batch::{
    CompletedSequence, DecoderBatch, DecoderCall, DecoderCallParts, DecoderOutput, DecoderStepError,
};
pub(crate) use checkpoint::{CheckpointRevision, CheckpointSnapshot};
pub(crate) use group::{
    CacheBudget, DecoderGroupInstance, DecoderGroupLoadPlan, MediaEncoderLoadPlan,
};
pub use inspection::EngineModelInfo;
pub(crate) use inspection::{inspect_checkpoint, inspect_checkpoint_async};
pub(crate) use video::{VideoPipelineInstance, VideoPipelineLoadPlan};
