//! MiniMax H3 worker, fixed-profile denoising schedule, and latent geometry.

mod artifact;
mod executor;
pub(crate) mod layout;
mod schedule;
pub(crate) use executor::H3VideoExecutor;
