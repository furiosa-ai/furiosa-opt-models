//! Resident Wan model state; generation owns one accepted request's numerical execution.

use super::{Frames, experts};
use crate::registry::{Implementation, Pipeline as RegistryPipeline};
use furiosa_opt_models::load::{Checkpoint, Context, LoadError};
use furiosa_opt_models::models::diffusion::wan::{Chips, Inputs};
use furiosa_opt_models::models::diffusion::wan::{
    sampling::{Profile as SamplingProfile, Steps},
    text::UMT5EncoderModel,
    video as vae,
};
use furiosa_opt_models::models::{Class, Implements};
use furiosa_opt_std::prelude::Placement;
use furiosa_opt_std::prelude::{Device, M};
use std::io;

#[derive(Clone, Debug)]
pub struct Profile {
    pub chips: usize,
    pub frames: [usize; 2],
    pub output_size: [usize; 2],
    pub max_steps: usize,
    pub steps: usize,
    pub flow_shift: f64,
    pub guidance: f32,
    pub guidance_2: Option<f32>,
    pub boundary_ratio: Option<f64>,
}

/// Loaded weights retained across accepted requests.
pub(crate) struct State {
    pub(super) experts: experts::Model,
    pub(super) text: UMT5EncoderModel,
    pub(super) decoder: vae::Decoder,
    pub(super) placement: Placement,
}

impl State {
    pub const FRAMES: [usize; 2] = Frames::SUPPORTED;
    pub const OUTPUT_SIZE: [usize; 2] = [vae::WIDTH, vae::HEIGHT];
    pub fn profile(&self) -> SamplingProfile {
        self.experts.profile()
    }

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
        crate::diffusion::check_entry::<Self>(checkpoint)
    }

    /// Check the four-chip placement before reading the component documents or weights.
    pub fn load(source: &Checkpoint, device: &mut Device) -> Result<Self, LoadError> {
        State::check_entry(source)?;
        State::check_placement(device.placement())?;
        let prepared = <State as RegistryPipeline>::prepare(source, State::inputs(source)?)?;
        let weights = prepared.load(&mut Context::new(&mut *device))?;
        Ok(Self {
            experts: experts::Model::new(weights.experts)?,
            text: weights.text,
            decoder: weights.decoder,
            placement: device.placement().clone(),
        })
    }
}

impl Profile {
    pub(in crate::diffusion) fn new(policy: SamplingProfile) -> Self {
        Self {
            chips: State::CHIPS,
            frames: State::FRAMES,
            output_size: State::OUTPUT_SIZE,
            max_steps: Steps::MAX,
            steps: policy.default_steps(),
            flow_shift: policy.flow_shift(),
            guidance: policy.guidance(),
            guidance_2: policy.guidance_2(),
            boundary_ratio: policy.boundary_ratio(),
        }
    }

    pub fn noise_shape(&self, frames: usize) -> io::Result<[usize; 4]> {
        Ok(Frames::try_from(frames)?.noise_shape())
    }
}

impl Implements for State {
    const SIZE: &'static str = "14B";
    const CLASS: Class = State::CLASS;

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

impl RegistryPipeline for State {
    const CHIPS: usize = State::CHIPS;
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
