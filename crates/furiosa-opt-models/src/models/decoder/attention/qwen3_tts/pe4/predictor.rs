//! 4-PE Qwen3-TTS Code Predictor model declarations.
//!
//! Layer schedules, DM-resident hoisting, and on-device Top-K/Top-P sampling live in
//! [`crate::schedule::decoder::pe4::predictor`].

pub use crate::schedule::decoder::pe4::predictor::*;
