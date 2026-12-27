//! MiniMax H3 FL2VA configuration, component weight trees and request metadata.
//!
//! Checked inputs describe the supported geometry. Input projections and final heads compose
//! public numerical leaves; packing and positions describe runtime work. The engine sequences
//! the component calls on one four-chip pipeline with separately owned request state. Latent
//! statistics are retained without changing the normalization boundary or folding them into
//! decoder parameters.

#[doc(inline)]
pub use crate::ops::functional::attention::packed::{RowInputs, RowPlan, Span};
#[doc(inline)]
pub use crate::ops::functional::rotary::Rotation;
use crate::tensor::parallel::Parallel;

pub mod audio;
pub mod denoiser;
pub mod embeddings;
pub mod host;
pub mod joint;
pub mod joint_v2;
pub mod packing;
pub mod positions;
pub mod request;
pub mod text;
pub mod transformer;
pub mod video;

/// Placement of the served H3 pipeline.
pub type Placement = Parallel<4>;
