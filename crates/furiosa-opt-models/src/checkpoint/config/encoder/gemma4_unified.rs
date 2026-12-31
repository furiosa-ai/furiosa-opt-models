//! What the config of Gemma 4's unified media encoder must declare: the text width, the vision
//! embedding width, the position table, a merged patch of 3 x 16 x 16 pixels pooled 3 x 3, and the
//! audio frame.

use crate::Error;
use crate::checkpoint::View;
use crate::checkpoint::config::{fixed, parse};
use furiosa_opt_kernels::models::vision_language::gemma4_unified::{
    Embed, Positions, Samples, Text,
};
use furiosa_opt_std::prelude::AxisName;
use serde::Deserialize;

#[derive(Deserialize)]
struct Config {
    model_type: String,
    text_config: Language,
    vision_config: Vision,
    audio_config: Audio,
}

#[derive(Deserialize)]
struct Language {
    hidden_size: usize,
}

#[derive(Deserialize)]
struct Vision {
    mm_embed_dim: usize,
    mm_posemb_size: usize,
    patch_size: usize,
    pooling_kernel_size: usize,
    rms_norm_eps: f64,
}

#[derive(Deserialize)]
struct Audio {
    audio_embed_dim: usize,
    rms_norm_eps: f64,
}

/// Checks the widths of a Gemma 4 checkpoint's media paths.
pub(crate) fn check(source: View<'_>) -> Result<(), Error> {
    let fields = || {
        let Config {
            model_type,
            text_config: text,
            vision_config: vision,
            audio_config: audio,
        } = parse(source.config())?;
        fixed("model_type", model_type.as_str(), "gemma4_unified")?;
        for (field, found, compiled) in [
            ("text_config.hidden_size", text.hidden_size, Text::SIZE),
            (
                "vision_config.mm_embed_dim",
                vision.mm_embed_dim,
                Embed::SIZE,
            ),
            (
                "vision_config.mm_posemb_size",
                vision.mm_posemb_size,
                Positions::SIZE,
            ),
            ("vision_config.patch_size", vision.patch_size, 16),
            (
                "vision_config.pooling_kernel_size",
                vision.pooling_kernel_size,
                3,
            ),
            (
                "audio_config.audio_embed_dim",
                audio.audio_embed_dim,
                Samples::SIZE,
            ),
        ] {
            fixed(field, found, compiled)?;
        }
        fixed(
            "vision_config.rms_norm_eps",
            vision.rms_norm_eps as f32,
            1e-6,
        )?;
        fixed("audio_config.rms_norm_eps", audio.rms_norm_eps as f32, 1e-6)
    };
    fields().map_err(|refusal| refusal.at(source.config_name()))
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
