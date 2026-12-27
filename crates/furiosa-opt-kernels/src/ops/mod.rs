//! Numerical operations and their device layouts, in two layers.
//!
//! - [`primitives`] are single device commands, and the only place that names the vector engine's
//!   operators and a Tensor Unit's pipeline.
//! - [`functional`] composes them into the functions of a model, such as attention.

pub mod functional;
pub mod primitives;
