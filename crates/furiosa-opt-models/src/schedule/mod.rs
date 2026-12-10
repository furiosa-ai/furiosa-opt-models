//! Minimal two-concept execution scheduling over [`crate::Module`] leaves and plain Rust order.
//!
//! - [`algebra`]: five-level [`Mapping`] trait, [`Context`], [`Transfer`], [`Quantization`], and
//!   zero-sized [`Method`] `Env` carrier.
//! - [`generated`]: separated `@generated` plain-Rust schedules composing real [`crate::Module`]
//!   leaves over [`Mapping`] and [`Method`].
//! - [`decoder`]: attention-to-attention schedules for dense, FP8, and NVFP4 decoders.

pub use algebra::{Context, Mapping, Method, Quant, Quantization, Transfer};

pub mod algebra;
pub mod decoder;
pub mod diffusion;
pub mod encoder;
pub mod encoder_decoder;
pub mod generated;
