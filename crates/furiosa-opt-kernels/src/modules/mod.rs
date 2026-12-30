#![deny(clippy::all)]
//! Reusable model structures composed from ops: attention, feed-forward, layers and heads. They own
//! their weights and take every size as a type parameter.

#![deny(clippy::arbitrary_source_item_ordering)]

pub mod activation;
pub mod attention;
pub mod collective;
pub mod convolution;
pub mod diffusion;
pub mod elementwise;
pub mod feedforward;
pub mod identity;
pub mod image;
pub mod indexing;
pub mod language;
pub mod linear;
pub mod lora;
pub mod multimodal;
pub mod normalization;
pub mod recurrent;
pub mod residual;
pub mod rotary;
pub mod sequence;
pub mod shape;
pub mod transformer;
pub mod vision;
