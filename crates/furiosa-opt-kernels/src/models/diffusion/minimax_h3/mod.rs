//! MiniMax H3 FL2VA configuration, component weight trees and device programs.
//!
//! Checked inputs describe the supported geometry. Input projections and final heads compose
//! public numerical leaves. The engine packs a request's rows and positions, and sequences the
//! component calls on one four-chip pipeline with separately owned request state. Latent
//! statistics are retained without changing the normalization boundary or folding them into
//! decoder parameters.

#[doc(inline)]
pub use crate::functional::rotary::Rotation;
#[doc(inline)]
pub use crate::functional::shape::packed::{RowInputs, RowLayout, Span};

pub mod audio;
pub mod block;
pub mod denoiser;
pub mod embeddings;
mod final_norm;
pub mod geometry;
pub mod modulation;
mod schedule;
pub mod split;
pub mod text;
pub mod transformer;
pub mod video;
