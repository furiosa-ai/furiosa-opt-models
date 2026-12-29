//! The media encoder implementations, one per size, and the checkpoints each one serves.

use super::{Entry, ErasedEncoder, Implementation, Matcher, PREFIX};
use crate::Error;
use crate::checkpoint::config::{kinds, refusal_load};
use crate::checkpoint::{Checkpoint, View};
use crate::model::encoder::{self, Clip, Image};
use furiosa_opt_kernels::models::vision_language::gemma4_unified;
use furiosa_opt_kernels::tensor::memory::Dram;

pub(super) const GEMMA4_UNIFIED: &[Implementation] = &[Implementation::encoder(
    "12B",
    gemma4_encoder,
    Some(encoder::serve_vision::<gemma4_unified::Encoder<Dram>>),
    Some(encoder::serve_audio::<gemma4_unified::Encoder<Dram>>),
)];

impl Implementation {
    /// A media encoder implementation for the modalities `vision` and `audio` provide.
    const fn encoder(
        size: &'static str,
        match_checkpoint: Matcher,
        vision: Option<fn(Checkpoint, &'static str) -> Box<dyn ErasedEncoder<Image>>>,
        audio: Option<fn(Checkpoint, &'static str) -> Box<dyn ErasedEncoder<Clip>>>,
    ) -> Self {
        Self {
            size,
            match_checkpoint,
            entry: Entry::Encoder {
                chips: encoder::CHIPS,
                vision,
                audio,
            },
        }
    }

    /// Select the media encoder implementation among `implementations` that serves `source`.
    pub(crate) fn choose_encoder(
        name: &str,
        implementations: &'static [Self],
        source: View<'_>,
    ) -> Result<(&'static Self, &'static str), Error> {
        let encoders: Vec<&'static Self> = implementations
            .iter()
            .filter(|entry| matches!(entry.entry, Entry::Encoder { .. }))
            .collect();
        if encoders.is_empty() {
            return Err(Error::Unsupported {
                name: "encoder".into(),
                reason: "this architecture holds no media encoder that loads alone".into(),
            });
        }
        Self::choose_from(name, &encoders, source)
    }

    pub(crate) fn serve_vision(
        &self,
        checkpoint: Checkpoint,
        scope: &'static str,
    ) -> Option<Box<dyn ErasedEncoder<Image>>> {
        match self.entry {
            Entry::Encoder { vision, .. } => vision.map(|serve| serve(checkpoint, scope)),
            _ => unreachable!("choose_encoder selects an encoder implementation"),
        }
    }

    pub(crate) fn serve_audio(
        &self,
        checkpoint: Checkpoint,
        scope: &'static str,
    ) -> Option<Box<dyn ErasedEncoder<Clip>>> {
        match self.entry {
            Entry::Encoder { audio, .. } => audio.map(|serve| serve(checkpoint, scope)),
            _ => unreachable!("choose_encoder selects an encoder implementation"),
        }
    }
}

fn gemma4_encoder(source: View<'_>) -> Result<&'static str, Error> {
    if source.quantization().is_some() {
        return Err(Error::Unsupported {
            name: "quantization".into(),
            reason: "the media encoder's projections stay BF16".into(),
        });
    }
    kinds::vision_language::gemma4_unified::parse_config(source.config())
        .map(|()| PREFIX)
        .map_err(refusal_load)
}

#[cfg(test)]
mod tests {
    use super::gemma4_encoder;
    use crate::Error;
    use crate::checkpoint::{Checkpoint, Quantization};
    use serde_json::json;

    /// The encoder reads a checkpoint of its widths under `model`, and refuses one of other widths
    /// and a load that quantizes it.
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
        assert_eq!(gemma4_encoder(config(3840).view()).unwrap(), "model");
        let other = gemma4_encoder(config(2560).view());
        assert!(
            matches!(&other, Err(Error::Unsupported { name, .. }) if name == "config.json"),
            "{other:?}"
        );
        let served = config(3840);
        let quantized = served.view().quantized(Quantization::Fp8PerTensor);
        let quantized = gemma4_encoder(quantized.unwrap());
        assert!(
            matches!(&quantized, Err(Error::Unsupported { name, .. }) if name == "quantization"),
            "{quantized:?}"
        );
    }
}
