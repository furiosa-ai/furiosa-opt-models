//! The media encoders, one per size and modality, and the checkpoints each serves. Images run as
//! [`Scheduled`]; audio, which no schedule covers, as the walk of its tree.

use super::Candidate;
use crate::checkpoint::config::PREFIX;
use crate::checkpoint::config::encoder::gemma4_unified as config;
use crate::models::encoder::{AudioCalls, Options, VisionCalls};
use furiosa_opt_kernels::Scheduled;
use furiosa_opt_kernels::models::vision_language::gemma4_unified;
use furiosa_opt_kernels::tensor::Chip;
use furiosa_opt_kernels::tensor::memory::Dram;
use furiosa_opt_std::prelude::M;

/// Every encoder of images.
pub(crate) static VISION_ENCODERS: &[Candidate<Options, VisionCalls>] = &[Candidate {
    architecture: "Gemma4UnifiedForConditionalGeneration",
    size: "12B",
    chips: Chip::SIZE,
    scope: PREFIX,
    check: |source, _| config::check(source),
    calls: VisionCalls::new::<Scheduled<gemma4_unified::Encoder<Dram>>>(),
}];

/// Every encoder of audio.
pub(crate) static AUDIO_ENCODERS: &[Candidate<Options, AudioCalls>] = &[Candidate {
    architecture: "Gemma4UnifiedForConditionalGeneration",
    size: "12B",
    chips: Chip::SIZE,
    scope: PREFIX,
    check: |source, _| config::check(source),
    calls: AudioCalls::new::<gemma4_unified::Encoder<Dram>>(),
}];
