//! Loaded Wan owner and typed whole-request entry point over the common device context.

use super::{Frames, GenerationInput, GenerationOutput, runtime::Model};
use crate::diffusion::execution::{self, Control, Progress};
use crate::residency::{SharedDevice, block_on};
use furiosa_opt_models::load::Checkpoint;
use furiosa_opt_models::models::diffusion::wan::sampling::Profile;
use std::io;

pub struct Pipeline {
    pub(super) model: Model,
    device: SharedDevice,
}

impl Pipeline {
    pub const FRAMES: [usize; 2] = Model::FRAMES;
    pub const OUTPUT_SIZE: [usize; 2] = super::runtime::Model::OUTPUT_SIZE;

    pub fn load(source: &Checkpoint, device: SharedDevice) -> io::Result<Self> {
        Self::check(source).map_err(|error| io::Error::new(io::ErrorKind::InvalidData, error))?;
        let model =
            device.with_device(|device| Model::load(source, device).map_err(io::Error::other))?;
        Ok(Self { model, device })
    }

    pub fn device(&self) -> &SharedDevice {
        &self.device
    }
    pub fn profile(&self) -> Profile {
        self.model.profile()
    }

    pub async fn generate<'a, C: Control>(
        &'a self,
        input: GenerationInput<'a>,
        control: &mut C,
    ) -> io::Result<GenerationOutput> {
        execution::Pipeline::generate(self, input, control).await
    }
}

impl<'a> execution::Pipeline for &'a Pipeline {
    type Model = Pipeline;
    type Input = GenerationInput<'a>;
    type Output = GenerationOutput;

    fn device(&self) -> &SharedDevice {
        &self.device
    }

    async fn execute<C: Control>(
        self,
        input: GenerationInput<'a>,
        control: &mut C,
    ) -> io::Result<GenerationOutput> {
        control.checkpoint(Progress {
            completed: 0,
            total: self.profile().schedule(input.steps).len(),
        })?;
        self.device.with_device(|device| {
            block_on(async {
                match input.frames {
                    Frames::Short => {
                        execution::run(
                            self.model
                                .prepare::<9>(
                                    device,
                                    input.prompt,
                                    input.negative_prompt,
                                    input.noise,
                                    input.steps,
                                )
                                .await?,
                            control,
                        )
                        .await
                    }
                    Frames::Full => {
                        execution::run(
                            self.model
                                .prepare::<81>(
                                    device,
                                    input.prompt,
                                    input.negative_prompt,
                                    input.noise,
                                    input.steps,
                                )
                                .await?,
                            control,
                        )
                        .await
                    }
                }
            })
        })
    }
}
