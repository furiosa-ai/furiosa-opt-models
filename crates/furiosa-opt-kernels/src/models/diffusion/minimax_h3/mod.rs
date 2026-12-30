//! MiniMax H3 FL2VA configuration, component weight trees and device programs.
//!
//! Checked inputs describe the supported geometry. Input projections and final heads compose
//! public numerical leaves. The engine packs a request's rows and positions, and sequences the
//! component calls on one four-chip pipeline with separately owned request state. Latent
//! statistics are retained without changing the normalization boundary or folding them into
//! decoder parameters.

#[doc(inline)]
pub use crate::functional::attention::packed::{RowInputs, RowLayout, Span};
#[doc(inline)]
pub use crate::functional::rotary::Rotation;

pub mod audio;
pub mod block;
pub mod denoiser;
pub mod embeddings;
pub mod geometry;
mod schedule;
pub mod split;
pub mod text;
pub mod transformer;
pub mod video;
