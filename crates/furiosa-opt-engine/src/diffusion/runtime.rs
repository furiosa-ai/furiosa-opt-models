//! One loaded diffusion runtime: typed model state behind shared device and request ownership.

use super::{H3Input, execution, minimax_h3, wan};
use crate::registry::Pipeline as RegistryPipeline;
use crate::residency::{SharedDevice, block_on};
use furiosa_opt_models::load::{Checkpoint, LoadError};
use furiosa_opt_models::models::diffusion::wan::{
    sampling::{Profile as WanPolicy, Steps},
    video as wan_video,
};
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
                chips: minimax_h3::Pipeline::CHIPS,
                revision: crate::inventory::revision("MiniMaxAI/MiniMax-H3")
                    .expect("pinned H3 revision"),
                names: ["transformer", "text_encoder", "video_vae", "audio_vae"],
                noise_shapes: (
                    minimax_h3::Pipeline::VIDEO_NOISE_SHAPE,
                    minimax_h3::Pipeline::AUDIO_NOISE_SHAPE,
                ),
                output_shape: minimax_h3::Pipeline::OUTPUT_SHAPE,
                rates: [
                    minimax_h3::Pipeline::FPS,
                    minimax_h3::Pipeline::AUDIO_SAMPLE_RATE,
                ],
                steps: minimax_h3::Sampling::default().steps,
                max_text_tokens: minimax_h3::Pipeline::MAX_TEXT_TOKENS,
            }),
            Self::Wan21 | Self::Wan22 => {
                let policy = if self == Self::Wan21 {
                    WanPolicy::Wan21
                } else {
                    WanPolicy::Wan22
                };
                Profile::Wan(WanProfile {
                    chips: wan::Pipeline::CHIPS,
                    frames: wan::Pipeline::FRAMES,
                    output_size: wan::Pipeline::OUTPUT_SIZE,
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
            Self::H3 => minimax_h3::Pipeline::check_placement(placement),
            Self::Wan21 | Self::Wan22 => wan::Pipeline::check_placement(placement),
        }
    }

    fn accepts(self, input: &GenerationRequest) -> bool {
        matches!(
            (self, input),
            (Self::H3, GenerationRequest::H3(_))
                | (Self::Wan21 | Self::Wan22, GenerationRequest::Wan(_))
        )
    }

    fn checked(source: &Checkpoint) -> Result<Self, LoadError> {
        let (name, _) = crate::load::resolve_architecture(source, None)?;
        match name {
            "MiniMaxH3Pipeline" => {
                minimax_h3::Pipeline::check(source)?;
                Ok(Self::H3)
            }
            "WanPipeline" => {
                wan::Pipeline::check(source)?;
                Ok(if source.config()["boundary_ratio"].as_f64().is_some() {
                    Self::Wan22
                } else {
                    Self::Wan21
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

#[derive(Clone)]
pub struct WanInput {
    pub prompt: Vec<u32>,
    pub negative_prompt: Vec<u32>,
    pub noise: Vec<f32>,
    pub frames: wan::Frames,
    pub steps: Option<usize>,
}

/// Exactly one model's valid inputs. Request state is created only after matching the loaded model.
#[derive(Clone)]
pub enum GenerationRequest {
    H3(H3Input),
    Wan(WanInput),
}

/// Canonical BCTHW RGB in [0,1], plus optional stereo audio and model-owned latent history.
pub struct GenerationOutput {
    pub video: Vec<f32>,
    pub video_shape: [usize; 5],
    pub audio: Option<Vec<f32>>,
    pub audio_shape: Option<[usize; 3]>,
    pub audio_sample_rate: Option<usize>,
    pub fps: Option<usize>,
    pub trajectory: Vec<Vec<f32>>,
    pub trajectory_shape: Option<[usize; 6]>,
    pub trajectory_timesteps: Vec<f32>,
}

enum State {
    H3(Arc<minimax_h3::Pipeline>),
    Wan(wan::Pipeline),
}

/// The sole public loaded pipeline. Device, admission and execution policy belong here.
pub struct Pipeline {
    state: State,
    device: SharedDevice,
    model: Model,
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
        let state = match model {
            Model::H3 => {
                let prepared = minimax_h3::Prepared::load(source, device.placement())
                    .map_err(io::Error::other)?;
                State::H3(prepared.place(device.clone()).await?)
            }
            Model::Wan21 | Model::Wan22 => State::Wan(device.with_device(|device| {
                wan::Pipeline::load(source, device).map_err(io::Error::other)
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
    pub fn device(&self) -> &SharedDevice {
        &self.device
    }

    pub async fn generate<C: execution::Control>(
        &self,
        input: GenerationRequest,
        control: &mut C,
    ) -> io::Result<GenerationOutput> {
        if !self.model.accepts(&input) {
            return Err(invalid(
                "diffusion request model does not match the loaded checkpoint",
            ));
        }
        let _admission = self.device.admit_request()?;
        match (&self.state, input) {
            (State::H3(model), GenerationRequest::H3(input)) => {
                let output =
                    execution::Pipeline::execute(Arc::clone(model), input, control).await?;
                let shape = if output.trajectory.is_empty() {
                    None
                } else {
                    let [b, c, t, h, w] = minimax_h3::Pipeline::VIDEO_NOISE_SHAPE;
                    Some([output.trajectory.len(), b, c, t, h, w])
                };
                Ok(GenerationOutput {
                    video: output.video,
                    video_shape: output.video_shape,
                    audio: Some(output.audio),
                    audio_shape: Some(output.audio_shape),
                    audio_sample_rate: Some(output.audio_sample_rate),
                    fps: Some(output.fps),
                    trajectory: output.trajectory,
                    trajectory_shape: shape,
                    trajectory_timesteps: output.trajectory_timesteps,
                })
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
                let output = self.device.with_device(|device| {
                    block_on(async {
                        match input.frames {
                            wan::Frames::Short => {
                                execution::run(
                                    model
                                        .prepare::<9>(
                                            device,
                                            &input.prompt,
                                            &input.negative_prompt,
                                            &input.noise,
                                            steps,
                                        )
                                        .await?,
                                    control,
                                )
                                .await
                            }
                            wan::Frames::Full => {
                                execution::run(
                                    model
                                        .prepare::<81>(
                                            device,
                                            &input.prompt,
                                            &input.negative_prompt,
                                            &input.noise,
                                            steps,
                                        )
                                        .await?,
                                    control,
                                )
                                .await
                            }
                        }
                    })
                })?;
                Ok(canonical_wan(output))
            }
            _ => unreachable!("matched request above"),
        }
    }

    #[cfg(feature = "python-bindings")]
    #[doc(hidden)]
    pub fn h3_components(&self) -> io::Result<Arc<minimax_h3::Pipeline>> {
        match &self.state {
            State::H3(model) => Ok(Arc::clone(model)),
            _ => Err(invalid("H3 component harness requires an H3 checkpoint")),
        }
    }
}

fn canonical_wan(output: wan::GenerationOutput) -> GenerationOutput {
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
        audio_shape: None,
        audio_sample_rate: None,
        fps: None,
        trajectory: Vec::new(),
        trajectory_shape: None,
        trajectory_timesteps: Vec::new(),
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
