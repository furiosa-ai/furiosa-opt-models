//! Softmax primitives (`ShiftExp`, `ClearEmpty`) and internal LSE merge helpers.

pub(super) mod merge;
pub mod weight;

pub use weight::{ClearEmpty, ShiftExp};
