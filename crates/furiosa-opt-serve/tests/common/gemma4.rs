//! Pinned Gemma4 repository identity and deterministic audio input for Gemma4 media tests.

use std::f32::consts::TAU;

pub(crate) const GEMMA4_REPOSITORY: &str = "unsloth/gemma-4-12b-it-NVFP4";
pub(crate) const GEMMA4_REVISION: &str = "b1f649734b34aa5575b03d186abd1b9be3d0d5c4";

pub(crate) fn short_wav() -> Vec<u8> {
    const SAMPLE_RATE: u32 = 16_000;
    const SAMPLES: u32 = 640;
    let data_bytes = SAMPLES * 2;
    let mut wav = Vec::with_capacity(44 + data_bytes as usize);
    wav.extend_from_slice(b"RIFF");
    wav.extend_from_slice(&(36 + data_bytes).to_le_bytes());
    wav.extend_from_slice(b"WAVEfmt ");
    wav.extend_from_slice(&16_u32.to_le_bytes());
    wav.extend_from_slice(&1_u16.to_le_bytes());
    wav.extend_from_slice(&1_u16.to_le_bytes());
    wav.extend_from_slice(&SAMPLE_RATE.to_le_bytes());
    wav.extend_from_slice(&(SAMPLE_RATE * 2).to_le_bytes());
    wav.extend_from_slice(&2_u16.to_le_bytes());
    wav.extend_from_slice(&16_u16.to_le_bytes());
    wav.extend_from_slice(b"data");
    wav.extend_from_slice(&data_bytes.to_le_bytes());
    for sample in 0..SAMPLES {
        let phase = TAU * 440.0 * sample as f32 / SAMPLE_RATE as f32;
        let value = (phase.sin() * i16::MAX as f32 * 0.25) as i16;
        wav.extend_from_slice(&value.to_le_bytes());
    }
    wav
}
