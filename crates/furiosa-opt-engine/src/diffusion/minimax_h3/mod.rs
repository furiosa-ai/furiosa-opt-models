//! H3 execution on the pipeline's original four-chip device context.

use crate::load;
use crate::registry::{Implementation, Pipeline as RegistryPipeline};
use furiosa_opt_models::load::{Checkpoint, LoadError};
use furiosa_opt_models::models::diffusion::minimax_h3::Inputs;
use furiosa_opt_models::models::{Class, Implements};
use furiosa_opt_std::Placement;

mod audio;
mod cache;
mod condition;
mod denoiser;
mod flight;
mod generation;
mod kernel;
mod layout;
mod memory;
pub mod metadata;
mod pipeline;
mod request;
mod runtime;
pub(crate) mod text;
mod video;
mod weights;

pub use generation::{
    GenerationInput, GenerationOutput, GenerationRequest, Sampling, SchedulePolicy, Solver,
    TeaCache, TextInput,
};
pub use metadata::{FrameworkMetadata, NormalizedMetadata, VideoLayout};
pub use runtime::{
    AudioOutput, Decoded, Encoded, HostOutput, Input, Output, Pipeline, Prepared, PreparedAudio,
    PreparedStep, PreparedText, PreparedVideo, VideoDecoding,
};

impl Implements for Pipeline {
    const SIZE: &'static str = "FL2VA";
    const CLASS: Class = Pipeline::CLASS;

    fn scope(source: &Checkpoint) -> Result<&'static str, LoadError> {
        if source.config()["_class_name"].as_str() != Some("MiniMaxH3Pipeline") {
            return Err(LoadError::InvalidData {
                name: "config.json:_class_name".into(),
                reason: "expected MiniMaxH3Pipeline".into(),
            });
        }
        Ok("")
    }
}

impl Pipeline {
    /// Validate registry selection and component documents without reading weights or opening a
    /// device.
    pub fn check(checkpoint: &Checkpoint) -> Result<(), LoadError> {
        let chosen = Self::check_entry(checkpoint)?;
        chosen.check(checkpoint)
    }

    fn check_entry(checkpoint: &Checkpoint) -> Result<&'static Implementation, LoadError> {
        let (name, implementations) = load::resolve_architecture(checkpoint, None)?;
        Implementation::choose_pipeline::<Self>(name, implementations, checkpoint)
    }
}

impl Prepared {
    /// Check registry selection and `placement`, validate component documents, and load host
    /// weights for placement onto a shared four-chip device.
    pub fn load(checkpoint: &Checkpoint, placement: &Placement) -> Result<Self, LoadError> {
        Pipeline::check_entry(checkpoint)?;
        <Pipeline as RegistryPipeline>::check_placement(placement)?;
        let inputs = <Pipeline as RegistryPipeline>::inputs(checkpoint)?;
        <Pipeline as RegistryPipeline>::prepare(checkpoint, inputs)
    }
}

impl RegistryPipeline for Pipeline {
    const CHIPS: usize = Pipeline::CHIPS;
    type Inputs = Inputs;
    type Prepared = Prepared;

    fn inputs(source: &Checkpoint) -> Result<Inputs, LoadError> {
        Inputs::read(source)
    }

    fn prepare(source: &Checkpoint, inputs: Inputs) -> Result<Prepared, LoadError> {
        Prepared::from_inputs(source, inputs)
    }

    fn check_placement(placement: &Placement) -> Result<(), LoadError> {
        if placement.chips.len() != Pipeline::CHIPS || placement.pes != (0..8) {
            return Err(LoadError::Unsupported {
                name: "placement".into(),
                reason: "H3 requires four chips with all eight PEs per chip".into(),
            });
        }
        Ok(())
    }
}
