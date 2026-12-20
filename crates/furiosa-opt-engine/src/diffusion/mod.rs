//! Engine-owned diffusion pipelines with one shared request lifecycle.
//!
//! Each model module retains its own conditioning, solver, and decoder state while
//! `execution` drives their admitted requests through the same step/decode contract.

pub mod execution;
pub mod minimax_h3;
pub mod wan;
