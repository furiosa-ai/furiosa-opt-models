//! The media encoders, one per size and modality, and the checkpoints each serves.

use super::Entry;
use crate::checkpoint::config::PREFIX;
use crate::checkpoint::config::encoder::gemma4_unified as config;
use crate::models::encoder::{AudioOps, VisionOps};
use furiosa_opt_kernels::Scheduled;
use furiosa_opt_kernels::models::vision_language::gemma4::Encoder;
use furiosa_opt_kernels::tensor::Chip;
use furiosa_opt_kernels::tensor::memory::Dram;
use furiosa_opt_std::prelude::*;

/// Every encoder of images.
pub(crate) static VISION_ENCODERS: &[Entry<VisionOps>] = &[Entry {
    architecture: GEMMA4,
    size: "12B",
    chips: Chip::SIZE,
    scope: PREFIX,
    check: config::check,
    quantizes: false,
    program: VisionOps::gemma4::<Scheduled<Encoder<Dram>>>(),
}];

/// Every encoder of audio.
pub(crate) static AUDIO_ENCODERS: &[Entry<AudioOps>] = &[Entry {
    architecture: GEMMA4,
    size: "12B",
    chips: Chip::SIZE,
    scope: PREFIX,
    check: config::check,
    quantizes: false,
    program: AudioOps::gemma4::<Encoder<Dram>>(),
}];

/// Gemma 4, whose one checkpoint stores the encoders of both modalities.
const GEMMA4: &str = "Gemma4UnifiedForConditionalGeneration";
