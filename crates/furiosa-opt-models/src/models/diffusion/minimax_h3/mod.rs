//! MiniMax H3 FL2VA configuration, component weight trees and request metadata.
//!
//! Checked inputs describe the supported geometry. Input projections and final heads compose
//! public numerical leaves; packing and positions describe runtime work. The engine sequences
//! the component calls on one four-chip pipeline with separately owned request state. Latent
//! statistics are retained without changing the normalization boundary or folding them into
//! decoder parameters.

use crate::tensor::parallel::Parallel;

pub use config::{Config, Shifts, Statistics};
pub use inputs::{Component, Inputs, Layout};

pub mod audio;
pub mod config;
pub mod denoiser;
pub mod embeddings;
pub mod host;
mod inputs;
pub mod joint;
pub mod packing;
pub mod positions;
pub mod request;
pub mod text;
pub mod transformer;
pub mod video;

/// Placement of the served H3 pipeline.
pub type Placement = Parallel<4>;
