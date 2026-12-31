//! The media encoders, one per size and modality, and the checkpoints each serves. Images run as
//! [`Scheduled`]; audio, which no schedule covers, as the walk of its tree.

use super::Entry;
use crate::checkpoint::config::PREFIX;
use crate::checkpoint::config::encoder::gemma4_unified as config;
use crate::models::encoder::{AudioProgram, Options, VisionProgram};
use furiosa_opt_kernels::Scheduled;
use furiosa_opt_kernels::models::vision_language::gemma4_unified;
use furiosa_opt_kernels::tensor::memory::Dram;

/// Gemma 4, whose one checkpoint stores the encoders of both modalities.
const GEMMA4: &str = "Gemma4UnifiedForConditionalGeneration";

/// Every encoder of images.
pub(crate) static VISION_ENCODERS: &[Entry<Options, VisionProgram>] =
    &[
        Entry::vision::<Scheduled<gemma4_unified::Encoder<Dram>>>(GEMMA4, "12B", |source, _| {
            config::check(source)
        })
        .scoped(PREFIX),
    ];

/// Every encoder of audio.
pub(crate) static AUDIO_ENCODERS: &[Entry<Options, AudioProgram>] =
    &[
        Entry::audio::<gemma4_unified::Encoder<Dram>>(GEMMA4, "12B", |source, _| {
            config::check(source)
        })
        .scoped(PREFIX),
    ];
