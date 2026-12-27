//! 4-PE half-chip (`#[device(chip = 1, pe = 4)]`, 1 cluster = 256 slices) decoder schedules
//! for the Qwen3-TTS 1.7B Talker and Code Predictor.

#[macro_use]
mod common;
pub mod predictor;
pub mod talker;
