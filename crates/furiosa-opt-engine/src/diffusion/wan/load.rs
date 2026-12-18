//! Register the Wan text-to-video family on the caller's placement.

use super::{Pipeline, experts::Model};
use crate::load;
use crate::registry::{Implementation, Pipeline as RegistryPipeline};
use furiosa_opt_models::load::{Checkpoint, Context, LoadError};
use furiosa_opt_models::models::diffusion::wan::{Chips, Inputs};
use furiosa_opt_models::models::{Class, Implements};
use furiosa_opt_std::prelude::{Device, M, Placement};

impl Pipeline {
    pub const CLASS: Class = Class {
        family: "wan",
        name: "Pipeline",
    };
    pub const CHIPS: usize = Chips::SIZE;

    /// Validate the selected family and its component documents without opening a device.
    pub fn check(checkpoint: &Checkpoint) -> Result<(), LoadError> {
        Self::check_entry(checkpoint)?.check(checkpoint)
    }

    fn check_entry(checkpoint: &Checkpoint) -> Result<&'static Implementation, LoadError> {
        let (name, implementations) = load::resolve_architecture(checkpoint, None)?;
        Implementation::choose_pipeline::<Self>(name, implementations, checkpoint)
    }

    /// Check the four-chip placement before reading the component documents or weights.
    pub fn load(source: &Checkpoint, device: &mut Device) -> Result<Self, LoadError> {
        Self::check_entry(source)?;
        Self::check_placement(device.placement())?;
        let prepared = <Self as RegistryPipeline>::prepare(source, Self::inputs(source)?)?;
        let weights = prepared.load(&mut Context::new(&mut *device))?;
        Ok(Self {
            experts: Model::new(weights.experts)?,
            text: weights.text,
            decoder: weights.decoder,
            placement: device.placement().clone(),
        })
    }
}

impl Implements for Pipeline {
    const SIZE: &'static str = "14B";
    const CLASS: Class = Pipeline::CLASS;

    fn scope(source: &Checkpoint) -> Result<&'static str, LoadError> {
        if source.config()["_class_name"].as_str() != Some("WanPipeline") {
            return Err(LoadError::InvalidData {
                name: "model_index.json:_class_name".into(),
                reason: "expected WanPipeline".into(),
            });
        }
        if source.quantization().is_some() {
            return Err(unsupported("quantization", "Wan reads unquantized weights"));
        }
        Ok("")
    }
}

impl RegistryPipeline for Pipeline {
    const CHIPS: usize = Pipeline::CHIPS;
    type Inputs = Inputs;
    type Prepared = Inputs;

    fn inputs(source: &Checkpoint) -> Result<Inputs, LoadError> {
        Inputs::read(source)
    }

    fn prepare(_: &Checkpoint, inputs: Inputs) -> Result<Inputs, LoadError> {
        Ok(inputs)
    }

    fn check_placement(placement: &Placement) -> Result<(), LoadError> {
        if placement.chips.len() != Self::CHIPS || placement.pes != (0..8) {
            return Err(unsupported(
                "placement",
                "Wan requires four chips with all eight PEs per chip",
            ));
        }
        Ok(())
    }
}

fn unsupported(name: &str, reason: &str) -> LoadError {
    LoadError::Unsupported {
        name: name.into(),
        reason: reason.into(),
    }
}
