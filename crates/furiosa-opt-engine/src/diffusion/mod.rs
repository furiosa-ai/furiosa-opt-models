//! Engine-owned diffusion pipelines with one shared request lifecycle.
//!
//! Each model module retains its own conditioning, solver, and decoder state while
//! `execution` drives their admitted requests through the same step/decode contract.

pub mod execution;
mod model;
mod pipeline;
mod session;
pub use session::Session;

pub use minimax_h3::Profile as H3Profile;
pub use minimax_h3::{
    ExternalInput as H3ExternalInput, GenerationInput as H3Input, Latents as H3Latents,
    Prediction as H3Prediction, Sampling as H3Sampling, SchedulePolicy, Solver,
    StepInput as H3StepInput, TeaCache, TextInput,
};
pub use model::{GenerationRequest, Model, Profile};
pub use pipeline::{AudioOutput, GenerationOutput, Pipeline, Trajectory};
pub use wan::Profile as WanProfile;
pub use wan::{Frames as WanFrames, GenerationInput as WanInput};

pub(crate) mod minimax_h3;
pub(crate) mod wan;

/// All diffusion families use the same architecture/implementation registry selection.
pub(crate) fn check_entry<P: crate::registry::Pipeline>(
    checkpoint: &furiosa_opt_models::load::Checkpoint,
) -> Result<&'static crate::registry::Implementation, furiosa_opt_models::load::LoadError> {
    let (name, implementations) = crate::load::resolve_architecture(checkpoint, None)?;
    crate::registry::Implementation::choose_pipeline::<P>(name, implementations, checkpoint)
}
