//! The media encoders, one per size and modality, and the checkpoints each serves. Images run as
//! [`Scheduled`]; audio, which no schedule covers, as the walk of its tree.

use super::Candidate;
use crate::checkpoint::config::PREFIX;
use crate::checkpoint::config::encoder::gemma4_unified as config;
use crate::models::encoder::{Calls, Clip, Image, Media, Options};
use furiosa_opt_kernels::Scheduled;
use furiosa_opt_kernels::models::vision_language::gemma4_unified;
use furiosa_opt_kernels::tensor::memory::Dram;

/// Every encoder of images.
pub(crate) static VISION_ENCODERS: &[Candidate<Options, Calls<Image>>] =
    &[gemma4(Calls::<Image>::vision::<
        Scheduled<gemma4_unified::Encoder<Dram>>,
    >())];

/// Every encoder of audio.
pub(crate) static AUDIO_ENCODERS: &[Candidate<Options, Calls<Clip>>] = &[gemma4(
    Calls::<Clip>::audio::<gemma4_unified::Encoder<Dram>>(),
)];

/// One path of the Gemma 4 encoder, which runs by `calls`.
const fn gemma4<Input: Media>(calls: Calls<Input>) -> Candidate<Options, Calls<Input>> {
    Candidate {
        architecture: "Gemma4UnifiedForConditionalGeneration",
        size: "12B",
        chips: calls.chips,
        scope: PREFIX,
        check: |source, _| config::check(source),
        calls,
    }
}
