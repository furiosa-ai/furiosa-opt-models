//! How a model's functions run over the [`primitives`](super::primitives), one module a function of
//! `torch.nn.functional`: their tiles, the registers they hold and what moves them.

#![deny(clippy::arbitrary_source_item_ordering)]

pub mod activation;
pub mod attention;
pub mod collective;
pub mod convolution;
pub mod embedding;
pub mod linear;
pub mod normalization;
pub mod quantization;
pub mod rotary;
pub mod routing;
pub(crate) mod scalar;
pub mod shape;
