//! Numerical operations and their device layouts, in two layers.
//!
//! - [`primitives`] are single device commands, and the only place that names the vector engine's
//!   operators and a Tensor Unit's pipeline.
//! - [`functional`] composes them into the functions of a model, such as attention.

pub mod functional;
pub mod method;
pub mod primitives;

// The paths `furiosa-opt-models` imports.
pub use functional::{
    attention, collective, convolution, embedding, index, linear, normalization, pointwise,
    reduction, rotary, swiglu,
};

/// Slices of a cluster.
pub(crate) const SLICES: usize = 256;

/// Bytes of the vector register file a slice holds.
pub(crate) const VRF: usize = 8192;

/// Bytes of the tensor register file a slice holds.
pub(crate) const TRF: usize = 65_536;
