//! Admission, continuous batching, and routing contracts for serving workers.

mod admission;
mod ids;
mod router;
mod scheduler;

pub(crate) use admission::{
    preflight_classification, preflight_embedding, preflight_encode, preflight_encode_input,
    preflight_generate, preflight_generation, preflight_rerank, preflight_texts,
    preflight_video_generation,
};
pub(crate) use ids::{GroupId, SequenceId};
pub(crate) use router::{
    DpRouter, GroupRouteState, RouteLease, round_robin_healthy, workers_ready,
};
pub use scheduler::{DecodeProfile, SchedulerConfig};
pub(crate) use scheduler::{Scheduler, SequenceReadiness, StepPlan, WorkKind};
