//! Model identity, checked registration and dispatch to private numerical implementations.

use super::{
    H3ExternalInput, H3Input, H3Profile, WanInput, WanProfile, execution, minimax_h3, wan,
};
use crate::registry::Pipeline as RegistryPipeline;
use crate::residency::SharedDevice;
use furiosa_opt_models::load::{Checkpoint, LoadError};
use furiosa_opt_models::models::diffusion::wan::sampling::Profile as WanPolicy;
use std::{io, sync::Arc};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Model {
    H3,
    Wan21,
    Wan22,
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

impl GenerationRequest {
    pub(super) fn requires_external_steps(&self) -> bool {
        matches!(self, Self::H3External(_))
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
                Profile::Wan(WanProfile::new(policy))
            }
        }
    }

    pub fn check_placement(self, placement: &furiosa_opt_std::Placement) -> Result<(), LoadError> {
        match self {
            Self::H3 => minimax_h3::State::check_placement(placement),
            Self::Wan21 | Self::Wan22 => wan::State::check_placement(placement),
        }
    }

    pub(super) fn accepts(self, input: &GenerationRequest) -> bool {
        matches!(
            (self, input),
            (
                Self::H3,
                GenerationRequest::H3(_) | GenerationRequest::H3External(_)
            ) | (Self::Wan21 | Self::Wan22, GenerationRequest::Wan(_))
        )
    }

    pub(super) fn checked(source: &Checkpoint) -> Result<Self, LoadError> {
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

pub(super) enum LoadedModel {
    H3(Arc<minimax_h3::State>),
    Wan(Arc<wan::State>),
}

impl LoadedModel {
    pub(super) async fn load(
        model: Model,
        source: &Checkpoint,
        device: &SharedDevice,
    ) -> io::Result<Self> {
        let state = match model {
            Model::H3 => {
                let prepared = minimax_h3::Prepared::load(source, device.placement())
                    .map_err(io::Error::other)?;
                Self::H3(prepared.place(device.clone()).await?)
            }
            Model::Wan21 | Model::Wan22 => Self::Wan(device.with_device(|device| {
                wan::State::load(source, device)
                    .map(Arc::new)
                    .map_err(io::Error::other)
            })?),
        };
        Ok(state)
    }
    pub(super) fn model(&self) -> Model {
        match self {
            Self::H3(_) => Model::H3,
            Self::Wan(state) => match state.profile() {
                WanPolicy::Wan21 => Model::Wan21,
                WanPolicy::Wan22 => Model::Wan22,
            },
        }
    }
    pub(super) async fn prepare<C: execution::Control>(
        &self,
        input: GenerationRequest,
        device: &SharedDevice,
        control: &mut C,
    ) -> io::Result<super::session::Execution> {
        let request = match (self, input) {
            (Self::H3(model), GenerationRequest::H3(input)) => super::session::Execution::H3(
                minimax_h3::GenerationRequest::prepare(model, input, control).await?,
            ),
            (Self::H3(model), GenerationRequest::H3External(input)) => {
                control.checkpoint(execution::Progress {
                    completed: 0,
                    total: input.steps,
                })?;
                super::session::Execution::H3External(
                    minimax_h3::External::prepare(model, input).await?,
                )
            }
            (Self::Wan(model), GenerationRequest::Wan(input)) => super::session::Execution::Wan(
                wan::Execution::prepare(model, device.clone(), input, control)?,
            ),
            _ => {
                return Err(invalid(
                    "loaded diffusion state does not match the request family",
                ));
            }
        };
        Ok(request)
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
