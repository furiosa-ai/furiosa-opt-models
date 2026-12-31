//! Numerical operations and their device layouts; they own the hardware passes that every module and
//! model runs.

#![deny(clippy::arbitrary_source_item_ordering)]

pub use lanes::{Lanes, Tile};

// Rows in vector packets.
pub mod lanes;

// Elementwise functions.
pub mod pointwise;
pub(crate) mod vector;

// Projection and normalization.
pub mod linear;
pub mod normalization;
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

/// The weighted sums of a mixture of experts.
pub mod moe;

// Image and embedding functions.
pub mod convolution;
pub mod embedding;
pub mod image;
pub mod modulation;

/// A module's input taken up to its first boundary, where it returns its state; given back, the
/// state runs the next step, and the state types refuse any other order at compile time.
pub(crate) struct Begin<T>(pub(crate) T);

/// Slices of a cluster.
pub(crate) const SLICES: usize = 256;

/// Bytes of the vector register file a slice holds.
pub(crate) const VRF: usize = 8192;

/// Bytes of the tensor register file a slice holds.
pub(crate) const TRF: usize = 65_536;
