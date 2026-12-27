//! Functions of a model over the [`primitives`](super::primitives).

#![deny(clippy::arbitrary_source_item_ordering)]

// Elementwise functions.
pub mod pointwise;
pub(crate) mod scalar;
pub(crate) mod vector;

// Projection and normalization.
pub mod linear;
pub mod normalization;
pub mod routing;
pub mod swiglu;

// Attention and sequence mixing.
pub mod attention;
pub mod recurrent;
pub mod rotary;

// Indexing and communication.
pub mod collective;
/// Rows selected or stored by index, and words copied between device buffers.
pub mod index;
pub mod reduction;
pub mod transfer;

// Image and embedding functions.
pub mod convolution;
pub mod embedding;
pub mod gaussian;
pub mod image;
