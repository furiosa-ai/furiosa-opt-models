//! The media encoders, one per size and modality, and the checkpoints each serves. Images run as
//! [`Scheduled`]; audio, which no schedule covers, as the walk of its tree.

use super::{Candidate, PREFIX};
use crate::Error;
use crate::checkpoint::View;
use crate::checkpoint::config::media;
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
        check: |source, _| check(source),
        calls,
    }
}

/// Checks the widths of a Gemma 4 checkpoint's media paths.
fn check(source: View<'_>) -> Result<(), Error> {
    media::gemma4_unified(source.config()).map_err(|refusal| refusal.at(source.config_name()))
}

#[cfg(test)]
mod tests {
    use super::check;
    use crate::Error;
    use crate::checkpoint::Checkpoint;
    use serde_json::json;

    /// The encoder serves a checkpoint of its widths, and refuses one of other widths.
    #[test]
    fn reads_a_config_of_its_widths() {
        let config = |hidden: usize| -> Checkpoint {
            Checkpoint {
                configs: [(
                    "config.json".into(),
                    json!({
                        "model_type": "gemma4_unified",
                        "text_config": {"hidden_size": hidden},
                        "vision_config": {
                            "mm_embed_dim": 3840, "mm_posemb_size": 1120, "patch_size": 16,
                            "pooling_kernel_size": 3, "rms_norm_eps": 1e-6,
                        },
                        "audio_config": {"audio_embed_dim": 640, "rms_norm_eps": 1e-6},
                    }),
                )]
                .into(),
                ..Default::default()
            }
        };
        check(config(3840).view()).unwrap();
        let other = check(config(2560).view());
        assert!(
            matches!(&other, Err(Error::Unsupported { name, .. }) if name == "config.json"),
            "{other:?}"
        );
    }
}
