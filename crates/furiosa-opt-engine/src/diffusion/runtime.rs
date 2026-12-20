//! One loaded diffusion runtime: typed model state behind shared device and request ownership.

use super::{H3ExternalInput, H3Input, Session, WanInput, execution, minimax_h3, wan};
use crate::registry::Pipeline as RegistryPipeline;
use crate::residency::SharedDevice;
use furiosa_opt_models::load::{Checkpoint, LoadError};
use furiosa_opt_models::models::diffusion::wan::sampling::{Profile as WanPolicy, Steps};
use furiosa_opt_std::prelude::AxisName;
use std::{io, sync::Arc};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Model {
    H3,
    Wan21,
    Wan22,
}

#[derive(Clone, Debug)]
pub struct H3Profile {
    pub chips: usize,
    pub revision: &'static str,
    pub names: [&'static str; 4],
    pub noise_shapes: ([usize; 5], [usize; 3]),
    pub row_shapes: ([usize; 2], [usize; 2]),
    pub output_shape: [usize; 5],
    pub rates: [usize; 2],
    pub steps: usize,
    pub max_text_tokens: usize,
}

#[derive(Clone, Debug)]
pub struct WanProfile {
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

#[derive(Clone, Debug)]
pub enum Profile {
    H3(H3Profile),
    Wan(WanProfile),
}

/// Exactly one model's valid inputs. Request state is created only after matching the loaded model.
pub enum GenerationRequest {
    H3(H3Input),
    H3External(H3ExternalInput),
    Wan(WanInput),
}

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

enum State {
    H3(Arc<minimax_h3::State>),
    Wan(Arc<wan::State>),
}

/// The sole public loaded pipeline. Device, admission and execution policy belong here.
pub struct Pipeline {
    state: State,
    device: SharedDevice,
    model: Model,
}

impl Default for H3Profile {
    fn default() -> Self {
        Self {
            chips: minimax_h3::State::CHIPS,
            // Release metadata is compiled with the fixed H3 implementation, independent of input.
            revision: crate::inventory::revision("MiniMaxAI/MiniMax-H3")
                .expect("the compiled inventory contains the registered H3 revision"),
            names: ["transformer", "text_encoder", "video_vae", "audio_vae"],
            noise_shapes: (
                minimax_h3::State::VIDEO_NOISE_SHAPE,
                minimax_h3::State::AUDIO_NOISE_SHAPE,
            ),
            row_shapes: (
                [
                    furiosa_opt_models::models::diffusion::minimax_h3::packing::VIDEO_TOKENS,
                    furiosa_opt_models::models::diffusion::minimax_h3::embeddings::Patch::SIZE,
                ],
                [
                    furiosa_opt_models::models::diffusion::minimax_h3::packing::AUDIO_TOKENS,
                    furiosa_opt_models::models::diffusion::minimax_h3::embeddings::Latent::SIZE,
                ],
            ),
            output_shape: minimax_h3::State::OUTPUT_SHAPE,
            rates: [minimax_h3::State::FPS, minimax_h3::State::AUDIO_SAMPLE_RATE],
            steps: minimax_h3::Sampling::default().steps,
            max_text_tokens: minimax_h3::State::MAX_TEXT_TOKENS,
        }
    }
}

impl Model {
    pub fn wan(boundary_ratio: Option<f64>) -> io::Result<Self> {
        match boundary_ratio {
            None => Ok(Self::Wan21),
            Some(value) if Some(value) == WanPolicy::Wan22.boundary_ratio() => Ok(Self::Wan22),
            _ => Err(invalid("Wan 2.2 requires boundary_ratio=0.875")),
        }
    }

    pub fn profile(self) -> Profile {
        match self {
            Self::H3 => Profile::H3(H3Profile::default()),
            Self::Wan21 | Self::Wan22 => {
                let policy = if self == Self::Wan21 {
                    WanPolicy::Wan21
                } else {
                    WanPolicy::Wan22
                };
                Profile::Wan(WanProfile {
                    chips: wan::State::CHIPS,
                    frames: wan::State::FRAMES,
                    output_size: wan::State::OUTPUT_SIZE,
                    max_steps: Steps::MAX,
                    steps: policy.default_steps(),
                    flow_shift: policy.flow_shift(),
                    guidance: policy.guidance(),
                    guidance_2: policy.guidance_2(),
                    boundary_ratio: policy.boundary_ratio(),
                })
            }
        }
    }

    pub fn check_placement(self, placement: &furiosa_opt_std::Placement) -> Result<(), LoadError> {
        match self {
            Self::H3 => minimax_h3::State::check_placement(placement),
            Self::Wan21 | Self::Wan22 => wan::State::check_placement(placement),
        }
    }

    fn accepts(self, input: &GenerationRequest) -> bool {
        matches!(
            (self, input),
            (
                Self::H3,
                GenerationRequest::H3(_) | GenerationRequest::H3External(_)
            ) | (Self::Wan21 | Self::Wan22, GenerationRequest::Wan(_))
        )
    }

    fn checked(source: &Checkpoint) -> Result<Self, LoadError> {
        let (name, _) = crate::load::resolve_architecture(source, None)?;
        match name {
            "MiniMaxH3Pipeline" => {
                minimax_h3::State::check(source)?;
                Ok(Self::H3)
            }
            "WanPipeline" => {
                wan::State::check(source)?;
                Ok(match wan::State::inputs(source)?.profile() {
                    WanPolicy::Wan21 => Self::Wan21,
                    WanPolicy::Wan22 => Self::Wan22,
                })
            }
            _ => Err(LoadError::Unsupported {
                name: "pipeline".into(),
                reason: format!("no diffusion implementation for {name}"),
            }),
        }
    }
}

impl WanProfile {
    pub fn noise_shape(&self, frames: usize) -> io::Result<[usize; 4]> {
        Ok(wan::Frames::try_from(frames)?.noise_shape())
    }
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
        let state = match model {
            Model::H3 => {
                let prepared = minimax_h3::Prepared::load(source, device.placement())
                    .map_err(io::Error::other)?;
                State::H3(prepared.place(device.clone()).await?)
            }
            Model::Wan21 | Model::Wan22 => State::Wan(device.with_device(|device| {
                wan::State::load(source, device)
                    .map(Arc::new)
                    .map_err(io::Error::other)
            })?),
        };
        Ok(Self {
            state,
            device,
            model,
        })
    }

    pub fn model(&self) -> Model {
        self.model
    }
    pub fn profile(&self) -> Profile {
        self.model.profile()
    }
    pub fn accepts(&self, input: &GenerationRequest) -> bool {
        self.model.accepts(input)
    }

    pub fn device(&self) -> &SharedDevice {
        &self.device
    }

    /// Begin one exclusively owned request; no framework scheduler is moved into the Engine.
    pub async fn begin<C: execution::Control>(
        &self,
        input: GenerationRequest,
        control: &mut C,
    ) -> io::Result<Session> {
        if !self.model.accepts(&input) {
            return Err(invalid(
                "diffusion request model does not match the loaded checkpoint",
            ));
        }
        let lease = self.device.acquire_request().await?;
        let request = match (&self.state, input) {
            (State::H3(model), GenerationRequest::H3(input)) => {
                super::session::State::H3(model.prepare(input, control).await?)
            }
            (State::H3(model), GenerationRequest::H3External(input)) => {
                control.checkpoint(execution::Progress {
                    completed: 0,
                    total: input.steps,
                })?;
                super::session::State::H3External(model.prepare_external(input).await?)
            }
            (State::Wan(model), GenerationRequest::Wan(input)) => super::session::State::Wan(
                wan::Execution::prepare(model, self.device.clone(), input, control)?,
            ),
            _ => {
                return Err(invalid(
                    "loaded diffusion state does not match the request family",
                ));
            }
        };
        Ok(Session::new(request, lease))
    }

    /// One-shot execution drains the same public managed session to completion.
    pub async fn generate<C: execution::Control>(
        &self,
        input: GenerationRequest,
        control: &mut C,
    ) -> io::Result<GenerationOutput> {
        if matches!(input, GenerationRequest::H3External(_)) {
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn request_tags_match_only_their_model_family_before_preparation() {
        let h3 = GenerationRequest::H3(H3Input {
            text: super::super::TextInput::Tokens(vec![1]),
            video_noise: Vec::new(),
            audio_noise: Vec::new(),
            sampling: super::super::H3Sampling::default(),
        });
        let wan = GenerationRequest::Wan(WanInput {
            prompt: vec![1],
            negative_prompt: vec![1],
            noise: Vec::new(),
            frames: wan::Frames::Short,
            steps: None,
        });
        assert!(Model::H3.accepts(&h3));
        assert!(!Model::H3.accepts(&wan));
        for model in [Model::Wan21, Model::Wan22] {
            assert!(model.accepts(&wan));
            assert!(!model.accepts(&h3));
        }
    }
}
