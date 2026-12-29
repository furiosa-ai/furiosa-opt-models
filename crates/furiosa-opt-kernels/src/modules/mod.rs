#![deny(clippy::all)]
//! Reusable model structures composed from ops: attention, feed-forward, layers and heads. They own
//! their weights and take every size as a type parameter.

#![deny(clippy::arbitrary_source_item_ordering)]

pub mod attention;
pub mod audio;
pub mod contrastive;
pub mod convolution;
pub mod diffusion;
pub mod feedforward;
pub mod gaussian;
pub mod language;
pub mod lora;
pub mod multimodal;
pub mod parallel;
pub mod recurrent;
pub mod residual;
pub mod transformer;
pub mod vision;
