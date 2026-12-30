//! H3 execution on the pipeline's original four-chip device context.

pub(crate) use crate::checkpoint::config::minimax_h3::Inputs;

use furiosa_opt_kernels::models::diffusion::minimax_h3::embeddings::Chips;
use furiosa_opt_kernels::tensor::live::Rows;
use furiosa_opt_std::prelude::*;
use packing::DEFAULT_GATHER_ROWS;

mod audio;
mod components;
mod condition;
mod denoiser;
mod joint;
mod layout;
pub(crate) mod model;
mod packing;
mod parameters;
mod positions;
mod prepared;
mod request;
mod text;
pub(crate) mod video;

pub(crate) use model::Model;
pub(crate) use parameters::HostParameters;
pub(crate) use request::{Prompt, Request};

/// Joined text, audio and video rows of one chip.
type JointRows = Rows<{ DEFAULT_GATHER_ROWS }>;
type TextRows = Rows<512>;
type AudioRows = Rows<128>;
type VideoRows = Rows<9344>;

/// Bytes a chip of `device` gives up for one allocation of each of `sizes`, which count every chip.
fn occupied(device: &Device, sizes: impl IntoIterator<Item = usize>) -> usize {
    let alignment = device.memory().alignment();
    let chip = |size: usize| (size / Chips::SIZE).next_multiple_of(alignment);
    sizes.into_iter().map(chip).sum()
}

/// `host` once for each chip.
fn replicate<D: MaterializableScalar, E: M>(
    host: HostTensor<D, E>,
) -> HostTensor<D, m![{ Chips }, { E }]> {
    HostTensor::from_vec(host.into_vec().repeat(Chips::SIZE))
}
