//! Model-typed H3 inputs, predictions and final media values.

use super::{Sampling, invalid};
use furiosa_opt_models::models::diffusion::minimax_h3::embeddings::Condition;
use furiosa_opt_std::prelude::{AxisName, bf16};
use std::io;

/// Text conditioning for the compiled text modulation stream (role tag 1 only).
#[derive(Clone)]
pub enum TextInput {
    Tokens(Vec<i32>),
    Encoded {
        hidden_states: Vec<bf16>,
        shape: [usize; 2],
        token_tags: Vec<i64>,
    },
}

impl TextInput {
    pub fn count(&self) -> io::Result<usize> {
        match self {
            Self::Tokens(tokens) => Ok(tokens.len()),
            Self::Encoded {
                hidden_states,
                shape,
                token_tags,
            } => {
                if *shape != [token_tags.len(), Condition::SIZE]
                    || token_tags.len().checked_mul(Condition::SIZE) != Some(hidden_states.len())
                    || token_tags.iter().any(|&tag| tag != 1)
                {
                    return Err(invalid(
                        "H3 encoded text requires BF16 [tokens,5120] rows with matching text-role token tags (all 1); video-role tag 0 is unsupported",
                    ));
                }
                Ok(token_tags.len())
            }
        }
    }
}

/// Native formatted or precomputed text and independently seeded FP32 video/audio noise.
#[derive(Clone)]
pub struct GenerationInput {
    pub text: TextInput,
    /// Channel-first noise with the compiled video latent shape.
    pub video_noise: Vec<f32>,
    /// Channel-major audio token noise, [2,207,32].
    pub audio_noise: Vec<f32>,
    pub sampling: Sampling,
}

/// Completed channel-first unit-range RGB and stereo 32 kHz waveform.
pub struct GenerationOutput {
    pub video: Vec<f32>,
    pub video_shape: [usize; 5],
    pub audio: Vec<f32>,
    pub audio_shape: [usize; 3],
    pub audio_sample_rate: usize,
    pub fps: usize,
    pub trajectory: Vec<Vec<f32>>,
    pub trajectory_timesteps: Vec<f32>,
}

/// Caller-owned numerical step on the fixed T2VA modality rows.
pub struct ExternalInput {
    pub text: TextInput,
    pub steps: usize,
}

pub struct StepInput {
    pub video_rows: Vec<f32>,
    pub audio_rows: Vec<f32>,
    /// Video time, then audio time; values use the native H3 FP32 convention.
    pub times: [f32; 2],
}

pub struct Prediction {
    pub video_velocity: Vec<f32>,
    pub audio_velocity: Vec<f32>,
}

/// Normalized final latent rows; the Engine applies checkpoint statistics and decoding.
pub struct Latents {
    pub video_rows: Vec<f32>,
    pub audio_rows: Vec<f32>,
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn encoded_text_keeps_one_validated_hidden_row_and_tag_per_token() {
        let input = TextInput::Encoded {
            hidden_states: vec![bf16::from_bits(0x3f80); 2 * Condition::SIZE],
            shape: [2, Condition::SIZE],
            token_tags: vec![1, 1],
        };
        assert_eq!(input.count().unwrap(), 2);
        for (shape, tags) in [
            ([2, Condition::SIZE], vec![1]),
            ([2, Condition::SIZE], vec![1, 2]),
            ([2, Condition::SIZE], vec![1, 0]),
            ([2, 1], vec![1, 1]),
        ] {
            let input = TextInput::Encoded {
                hidden_states: vec![bf16::from_bits(0x3f80); 2 * Condition::SIZE],
                shape,
                token_tags: tags,
            };
            assert!(input.count().is_err());
        }
    }

    #[test]
    fn encoded_video_role_is_rejected_instead_of_using_text_modulation() {
        let input = TextInput::Encoded {
            hidden_states: vec![bf16::from_bits(0x3f80); Condition::SIZE],
            shape: [1, Condition::SIZE],
            token_tags: vec![0],
        };
        let error = input.count().unwrap_err();
        assert_eq!(error.kind(), io::ErrorKind::InvalidInput);
        assert!(
            error
                .to_string()
                .contains("video-role tag 0 is unsupported")
        );
    }
}
