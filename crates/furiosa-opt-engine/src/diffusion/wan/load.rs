//! Register the Wan text-to-video family on the caller's placement.

use super::{Pipeline, experts::Model};
use crate::{LoadOptions, Quantization};
use furiosa_opt_models::load::{Checkpoint, Context, LoadError, Part};
use furiosa_opt_models::models::diffusion::wan::{Chips, Inputs};
use furiosa_opt_models::models::{Class, Implements};
use furiosa_opt_models::ops::attention::full::paged::Tiling;
use furiosa_opt_std::prelude::{Device, M, Placement};
use safetensors::Dtype;

impl Pipeline {
    pub const CLASS: Class = Class {
        family: "wan",
        name: "Pipeline",
    };
    pub const CHIPS: usize = Chips::SIZE;

    /// Load all three components on the original four-chip device. Placement and
    /// checkpoint options are checked before loading the first tensor.
    pub fn load(
        options: &LoadOptions,
        source: &Checkpoint,
        device: &mut Device,
    ) -> Result<Self, LoadError> {
        let prepared = options.prepare_pipeline::<Self>(source, device.placement())?;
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
        // LoadOptions applies online quantization to the checkpoint before selection.
        // This also covers a caller passing a preconfigured checkpoint.
        if source.quantization().is_some() {
            return Err(unsupported("quantization", "Wan reads unquantized weights"));
        }
        Ok("")
    }
}

impl crate::registry::Pipeline for Pipeline {
    const CHIPS: usize = Pipeline::CHIPS;
    type Inputs = Inputs;
    type Prepared = Inputs;

    fn reads(part: Part) -> Result<(), LoadError> {
        match part {
            Part::Whole => Ok(()),
            Part::Encoder => Err(unsupported("encoder", "Wan loads as one complete pipeline")),
        }
    }

    fn options(
        chips: Option<usize>,
        kv_cache: Option<Dtype>,
        _: Option<Quantization>,
        tiling: Tiling,
    ) -> Result<(), LoadError> {
        if chips.is_some_and(|chips| chips != Self::CHIPS) {
            return Err(unsupported("chips", "Wan runs on four chips"));
        }
        if kv_cache.is_some() {
            return Err(unsupported("kv_cache", "Wan has no decoder KV cache"));
        }
        if tiling == Tiling::Fixed {
            return Err(unsupported(
                "batch_invariant",
                "Wan selects its own attention tiling",
            ));
        }
        Ok(())
    }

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
