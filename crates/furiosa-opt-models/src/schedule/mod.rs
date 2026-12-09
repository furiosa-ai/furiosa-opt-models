//! Execution schedules kept apart from the model trees whose leaves they order.
//!
//! - [`algebra`]: closed schedule vocabulary (`Mapping`, `Method`, `Transfer`) and schema export.
//! - [`bridge`]: zero-overhead [`crate::Module`] adapters (`Scheduled`, `TransferStep`).
//! - [`tagless`]: tagless-final `Schedule` algebra with `Eval` and `Trace` interpreters.
//! - [`generated`]: separated `@generated` tagless-final schedules across model families.
//! - [`Schedule`]: runs a model's leaves in scheduled order over its state and input.
//! - [`decoder`]: attention-to-attention schedules for dense, FP8, and NVFP4 decoders.

pub mod algebra;
pub mod bridge;
pub mod decoder;
pub mod generated;
pub mod tagless;
mod trace;

use furiosa_opt_std::prelude::Device;

/// An execution order for a model's leaves on a device, separate from its tree traversal.
pub trait Schedule<I, S> {
    /// Result produced once the scheduled leaves finish.
    type Output;

    /// Runs this model's leaves on `device` over `state` and `input` in scheduled order.
    fn run(&self, device: &mut Device, state: S, input: I) -> Self::Output;
}
