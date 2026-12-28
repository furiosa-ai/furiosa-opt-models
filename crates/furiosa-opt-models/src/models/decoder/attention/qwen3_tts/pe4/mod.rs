//! 4-PE half-chip (`#[device(chip = 1, pe = 4)]`, 1 cluster = 256 slices) Qwen3-TTS Talker,
//! Code Predictor, and Embedding kernels for 2x parallel OS-process serving on a single RNGD card.

#[macro_use]
mod common;
pub mod mimi;
pub mod ops;
pub mod predictor;
pub mod speaker;
pub mod talker;
