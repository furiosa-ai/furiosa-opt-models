//! Engine-owned diffusion pipelines with one shared request lifecycle.
//!
//! Each model module retains its own conditioning, solver, and decoder state while
//! `execution` drives their admitted requests through the same step/decode contract.

pub mod execution;
mod runtime;

pub use minimax_h3::{
    GenerationInput as H3Input, Sampling as H3Sampling, SchedulePolicy, Solver, TeaCache, TextInput,
};
pub use runtime::{
    AudioOutput, GenerationOutput, GenerationRequest, H3Profile, Model, Pipeline, Profile,
    Trajectory, WanInput, WanProfile,
};
pub use wan::Frames as WanFrames;

#[cfg(feature = "python-bindings")]
#[doc(hidden)]
pub mod bindings {
    pub use super::minimax_h3::*;
}

pub(crate) mod minimax_h3;
pub(crate) mod wan;

/// All diffusion families use the same architecture/implementation registry selection.
pub(crate) fn check_entry<P: crate::registry::Pipeline>(
    checkpoint: &furiosa_opt_models::load::Checkpoint,
) -> Result<&'static crate::registry::Implementation, furiosa_opt_models::load::LoadError> {
    let (name, implementations) = crate::load::resolve_architecture(checkpoint, None)?;
    crate::registry::Implementation::choose_pipeline::<P>(name, implementations, checkpoint)
}
