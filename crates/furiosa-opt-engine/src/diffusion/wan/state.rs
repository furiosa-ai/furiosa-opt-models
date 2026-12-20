//! Resident Wan model state; generation owns one accepted request's numerical execution.

use super::{Frames, experts};
use furiosa_opt_models::models::diffusion::wan::{
    sampling::Profile, text::UMT5EncoderModel, video as vae,
};
use furiosa_opt_std::prelude::Placement;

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
    pub fn profile(&self) -> Profile {
        self.experts.profile()
    }
}
