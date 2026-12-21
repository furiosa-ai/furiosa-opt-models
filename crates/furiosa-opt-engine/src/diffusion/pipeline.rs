//! One shared diffusion pipeline: checkpoint validation, device ownership and request lifecycle.

use super::{GenerationRequest, Model, Profile, Session, execution, model::LoadedModel};
use crate::residency::SharedDevice;
use furiosa_opt_models::load::{Checkpoint, LoadError};
use std::io;

/// Audio samples with inseparable shape and sampling metadata.
pub struct AudioOutput {
    pub samples: Vec<f32>,
    pub shape: [usize; 3],
    pub sample_rate: usize,
}

/// Latent snapshots with inseparable shape and model timesteps.
pub struct Trajectory {
    pub latents: Vec<Vec<f32>>,
    pub shape: [usize; 6],
    pub timesteps: Vec<f32>,
}

/// Canonical BCTHW RGB in [0,1], plus optional complete model payloads.
pub struct GenerationOutput {
    pub video: Vec<f32>,
    pub video_shape: [usize; 5],
    pub audio: Option<AudioOutput>,
    pub fps: Option<usize>,
    pub trajectory: Option<Trajectory>,
}

/// The sole loaded facade; model registration and numerical state stay behind dispatch.
pub struct Pipeline {
    loaded: LoadedModel,
    device: SharedDevice,
}

impl Pipeline {
    pub fn check(source: &Checkpoint) -> Result<(), LoadError> {
        Model::checked(source).map(|_| ())
    }
    pub fn inspect(source: &Checkpoint) -> Result<Profile, LoadError> {
        Ok(Model::checked(source)?.profile())
    }
    pub async fn load(source: &Checkpoint, device: SharedDevice) -> io::Result<Self> {
        let model = Model::checked(source)
            .map_err(|error| io::Error::new(io::ErrorKind::InvalidData, error))?;
        model
            .check_placement(device.placement())
            .map_err(|error| io::Error::new(io::ErrorKind::InvalidInput, error))?;
        let _placement = device.acquire_request().await?;
        let loaded = LoadedModel::load(model, source, &device).await?;
        Ok(Self { loaded, device })
    }
    pub fn model(&self) -> Model {
        self.loaded.model()
    }
    pub fn profile(&self) -> Profile {
        self.model().profile()
    }
    pub fn accepts(&self, input: &GenerationRequest) -> bool {
        self.model().accepts(input)
    }
    pub fn device(&self) -> &SharedDevice {
        &self.device
    }
    /// Begin one exclusively owned request; frameworks retain request scheduling.
    pub async fn begin<C: execution::Control>(
        &self,
        input: GenerationRequest,
        control: &mut C,
    ) -> io::Result<Session> {
        if !self.accepts(&input) {
            return Err(invalid(
                "diffusion request model does not match the loaded checkpoint",
            ));
        }
        let lease = self.device.acquire_request().await?;
        let request = self.loaded.prepare(input, &self.device, control).await?;
        Ok(Session::new(request, lease))
    }
    /// Drain the same stepped lifecycle for a request with an Engine-owned schedule.
    pub async fn generate<C: execution::Control>(
        &self,
        input: GenerationRequest,
        control: &mut C,
    ) -> io::Result<GenerationOutput> {
        if input.requires_external_steps() {
            return Err(invalid(
                "external execution requires a caller-driven session",
            ));
        }
        execution::run(self.begin(input, control).await?, control).await
    }
}
fn invalid(message: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, message)
}
