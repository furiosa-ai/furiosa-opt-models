//! One loaded diffusion runtime: typed model state behind shared device and request ownership.

use super::{H3ExternalInput, H3Input, Session, execution, minimax_h3, wan};
use crate::registry::Pipeline as RegistryPipeline;
use crate::residency::{SharedDevice, block_on};
use furiosa_opt_models::load::{Checkpoint, LoadError};
use furiosa_opt_models::models::diffusion::wan::{
    sampling::{Profile as WanPolicy, Steps},
    video as wan_video,
};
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

#[derive(Clone)]
pub struct WanInput {
    pub prompt: Vec<u32>,
    pub negative_prompt: Vec<u32>,
    pub noise: Vec<f32>,
    pub frames: wan::Frames,
    pub steps: Option<usize>,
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
            Self::H3 => Profile::H3(H3Profile {
                chips: minimax_h3::State::CHIPS,
                revision: crate::inventory::revision("MiniMaxAI/MiniMax-H3")
                    .expect("pinned H3 revision"),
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
            }),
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
        let depth = match frames {
            9 => wan_video::LocalPatches::<9>::DEPTH,
            81 => wan_video::LocalPatches::<81>::DEPTH,
            _ => return Err(invalid("Wan accepts 9 or 81 frames")),
        };
        Ok([
            wan_video::LATENT_CHANNELS,
            depth,
            wan_video::LATENT_HEIGHT,
            wan_video::LATENT_WIDTH,
        ])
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
            (State::Wan(model), GenerationRequest::Wan(input)) => {
                let steps = Steps::try_from(
                    input
                        .steps
                        .unwrap_or_else(|| model.profile().default_steps()),
                )?;
                control.checkpoint(execution::Progress {
                    completed: 0,
                    total: model.profile().schedule(steps).len(),
                })?;
                self.device.with_device(|device| {
                    block_on(async {
                        Ok(match input.frames {
                            wan::Frames::Short => super::session::State::Wan9(
                                model
                                    .prepare::<9>(
                                        self.device.clone(),
                                        device,
                                        &input.prompt,
                                        &input.negative_prompt,
                                        &input.noise,
                                        steps,
                                    )
                                    .await?,
                            ),
                            wan::Frames::Full => super::session::State::Wan81(
                                model
                                    .prepare::<81>(
                                        self.device.clone(),
                                        device,
                                        &input.prompt,
                                        &input.negative_prompt,
                                        &input.noise,
                                        steps,
                                    )
                                    .await?,
                            ),
                        })
                    })
                })?
            }
            _ => unreachable!("request family checked above"),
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

pub(super) fn canonical_h3(output: minimax_h3::GenerationOutput) -> GenerationOutput {
    let shape = if output.trajectory.is_empty() {
        None
    } else {
        let [b, c, t, h, w] = minimax_h3::State::VIDEO_NOISE_SHAPE;
        Some([output.trajectory.len(), b, c, t, h, w])
    };
    GenerationOutput {
        video: output.video,
        video_shape: output.video_shape,
        audio: Some(AudioOutput {
            samples: output.audio,
            shape: output.audio_shape,
            sample_rate: output.audio_sample_rate,
        }),
        fps: Some(output.fps),
        trajectory: shape.map(|shape| Trajectory {
            latents: output.trajectory,
            shape,
            timesteps: output.trajectory_timesteps,
        }),
    }
}

pub(super) fn canonical_wan(output: wan::GenerationOutput) -> GenerationOutput {
    let [frames, height, width, channels] = output.shape;
    let plane = frames * height * width;
    let mut video = vec![0.0; output.video.len()];
    for (pixel, row) in output.video.chunks_exact(channels).enumerate() {
        for (channel, &value) in row.iter().enumerate() {
            video[channel * plane + pixel] = (f32::from(value) + 1.0) / 2.0;
        }
    }
    GenerationOutput {
        video,
        video_shape: [1, channels, frames, height, width],
        audio: None,
        fps: None,
        trajectory: None,
    }
}

fn invalid(message: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, message)
}

#[cfg(test)]
mod tests {
    use super::*;
    use furiosa_opt_std::prelude::bf16;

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

    #[test]
    fn shared_output_preserves_wan_pixel_order_and_normalizes_once() {
        let raw = [
            -1.0, 0.0, 1.0, 0.5, -0.5, 0.25, -0.25, 0.75, -0.75, 0.125, -0.125, 0.0,
        ];
        let output = canonical_wan(wan::GenerationOutput {
            video: raw.into_iter().map(bf16::from_f32).collect(),
            shape: [2, 1, 2, 3],
        });
        assert_eq!(output.video_shape, [1, 3, 2, 1, 2]);
        assert_eq!(
            output.video,
            [
                0.0, 0.75, 0.375, 0.5625, 0.5, 0.25, 0.875, 0.4375, 1.0, 0.625, 0.125, 0.5
            ]
        );
        assert!(output.audio.is_none() && output.fps.is_none());
    }
}
