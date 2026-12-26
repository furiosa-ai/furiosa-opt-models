//! H3 execution on the pipeline's original four-chip device context.

pub(crate) use crate::checkpoint::config::minimax_h3::Inputs;
use crate::checkpoint::{Checkpoint, LoadError};
use crate::registry::{Class, Pipeline as RegistryPipeline};
use furiosa_opt_std::Placement;

mod audio;
mod cache;
mod condition;
mod denoiser;
mod flight;
mod kernel;
mod layout;
mod memory;
pub(crate) mod metadata;
mod pipeline;
mod request;
pub(crate) mod runtime;
pub(crate) mod text;
mod video;
pub(crate) mod weights;

pub(crate) use runtime::{Pipeline, Prepared};

impl RegistryPipeline for Pipeline {
    const SIZE: &'static str = "FL2VA";
    const CLASS: Class = Pipeline::CLASS;
    const CHIPS: usize = Pipeline::CHIPS;
    type Inputs = Inputs;
    type Prepared = Prepared;

    fn scope(source: &Checkpoint) -> Result<&'static str, LoadError> {
        if source.config()["_class_name"].as_str() != Some("MiniMaxH3Pipeline") {
            return Err(LoadError::InvalidData {
                name: "config.json:_class_name".into(),
                reason: "expected MiniMaxH3Pipeline".into(),
            });
        }
        Ok("")
    }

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

fn load_error_to_io(error: LoadError) -> std::io::Error {
    match error {
        LoadError::InvalidData { .. } => {
            std::io::Error::new(std::io::ErrorKind::InvalidData, error)
        }
        LoadError::Unsupported { .. } => {
            std::io::Error::new(std::io::ErrorKind::Unsupported, error)
        }
        other => std::io::Error::other(other),
    }
}
