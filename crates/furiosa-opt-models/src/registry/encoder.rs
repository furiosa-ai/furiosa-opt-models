//! The media encoders, one per size and modality, and the checkpoints each serves.

use super::{Candidate, PREFIX};
use crate::Error;
use crate::checkpoint::View;
use crate::checkpoint::config::media;
use crate::models::encoder::{self, CHIPS, Clip, Image, Serve};
use furiosa_opt_kernels::models::vision_language::gemma4_unified;
use furiosa_opt_kernels::tensor::memory::Dram;

/// Every encoder of images.
pub(crate) const VISION_ENCODERS: &[Candidate<Serve<Image>>] = &[Candidate {
    architecture: "Gemma4UnifiedForConditionalGeneration",
    size: "12B",
    chips: CHIPS,
    matches: gemma4_unified,
    serve: encoder::serve_vision::<gemma4_unified::Encoder<Dram>>,
}];

/// Every encoder of audio.
pub(crate) const AUDIO_ENCODERS: &[Candidate<Serve<Clip>>] = &[Candidate {
    architecture: "Gemma4UnifiedForConditionalGeneration",
    size: "12B",
    chips: CHIPS,
    matches: gemma4_unified,
    serve: encoder::serve_audio::<gemma4_unified::Encoder<Dram>>,
}];

fn gemma4_unified(source: View<'_>) -> Result<&'static str, Error> {
    media::gemma4_unified(source.config())
        .map(|()| PREFIX)
        .map_err(|refusal| refusal.at(source.config_name()))
}

#[cfg(test)]
mod tests {
    use super::gemma4_unified;
    use crate::Error;
    use crate::checkpoint::Checkpoint;
    use serde_json::json;

    /// The encoder reads a checkpoint of its widths under `model`, and refuses one of other widths.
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
        assert_eq!(gemma4_unified(config(3840).view()).unwrap(), "model");
        let other = gemma4_unified(config(2560).view());
        assert!(
            matches!(&other, Err(Error::Unsupported { name, .. }) if name == "config.json"),
            "{other:?}"
        );
    }
}
