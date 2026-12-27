//! H3 execution on the pipeline's original four-chip device context.

pub(crate) use crate::checkpoint::config::kinds::minimax_h3::Inputs;

mod audio;
mod cache;
mod components;
mod condition;
mod denoiser;
mod flight;
mod layout;
mod memory;
pub(crate) mod model;
mod request;
mod text;
mod video;
mod weights;

pub(crate) use model::Model;
pub(crate) use weights::{Placeable, Prepared};
