//! Wan binding: pipeline conversion over the shared diffusion output and control.

mod generation;
mod pipeline;

pub(super) use pipeline::{Pipeline, register};
