//! Typed Wan request and compiled frame geometry.

use furiosa_opt_models::models::diffusion::wan::video as vae;
use furiosa_opt_std::prelude::bf16;
use std::io;

#[derive(Clone)]
pub struct GenerationInput {
    pub prompt: Vec<u32>,
    pub negative_prompt: Vec<u32>,
    pub noise: Vec<f32>,
    pub frames: Frames,
    pub steps: Option<usize>,
}

/// Completed RGB video in frame, height, width, channel order.
pub struct GenerationOutput {
    pub video: Vec<bf16>,
    pub shape: [usize; 4],
}

/// Only compiled video profiles can enter the shared execution interface.
#[derive(Clone, Copy, Debug)]
pub enum Frames {
    Short,
    Full,
}

impl Frames {
    pub(super) const SHORT: usize = 9;
    pub(super) const FULL: usize = 81;
    pub(crate) const SUPPORTED: [usize; 2] = [Self::SHORT, Self::FULL];

    pub fn noise_shape(self) -> [usize; 4] {
        let depth = match self {
            Self::Short => vae::LocalPatches::<{ Self::SHORT }>::DEPTH,
            Self::Full => vae::LocalPatches::<{ Self::FULL }>::DEPTH,
        };
        [
            vae::LATENT_CHANNELS,
            depth,
            vae::LATENT_HEIGHT,
            vae::LATENT_WIDTH,
        ]
    }
}

impl TryFrom<usize> for Frames {
    type Error = io::Error;
    fn try_from(frames: usize) -> io::Result<Self> {
        match frames {
            Self::SHORT => Ok(Self::Short),
            Self::FULL => Ok(Self::Full),
            _ => Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "Wan accepts {} or {} frames, got {frames}",
                    Self::SHORT,
                    Self::FULL
                ),
            )),
        }
    }
}
