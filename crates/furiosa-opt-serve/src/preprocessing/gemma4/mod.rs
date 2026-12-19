//! Gemma4 Unified media preprocessing, placeholder framing, and checkpoint geometry.

use super::{
    ChatConversationMessage, ChatMessage, CheckpointSnapshot, ContentPart, EncodeInput, EncodeItem,
    GenerateInput, ImageDetail, InputLimits, MediaInput, Modality, PreparedMediaSegment,
    PreparedPrompt, ProcessedMedia, Processor, Prompt, ServeError, TokenizerBackend,
    check_prompt_length, decode_h264_mp4, preflight_encode_input, preflight_generate,
    special_token,
};
use serde_json::Value;
use std::{fs, path::Path};

mod audio_processing;
mod image_processing;
mod media_prompt;
use audio_processing::process_audio;
pub(super) use audio_processing::process_audio_bytes;
#[cfg(test)]
pub(super) use image_processing::resize_gemma4_rgb_bicubic;
use image_processing::{process_image, process_image_rgb};
pub(super) use media_prompt::prepare_generation;

pub(crate) struct Gemma4MediaProcessor {
    profile: Gemma4MediaProfile,
    tokens: Gemma4MediaTokens,
}

#[derive(Clone, Copy, Debug)]
pub(super) struct Gemma4MediaProfile {
    pub patch_size: usize,
    pub pooling_kernel: usize,
    pub image_tokens: usize,
    pub video_tokens: usize,
    pub audio_samples_per_token: usize,
    pub audio_sampling_rate: u32,
}

#[derive(Clone, Debug)]
struct Gemma4MediaTokens {
    boi: String,
    eoi: String,
    image: String,
    boa: String,
    eoa: String,
    audio: String,
    video: String,
}

#[derive(Clone, Copy, Debug)]
pub(super) struct MediaTokenIds {
    boi: u32,
    eoi: u32,
    image: u32,
    boa: u32,
    eoa: u32,
    audio: u32,
    video: u32,
}

struct PendingMediaMarker {
    sentinel: String,
    replacement: String,
    modality: Modality,
    opening_token_id: u32,
    feature_token_id: u32,
    closing_token_id: u32,
    expected_rows: usize,
    media: ProcessedMedia,
}

impl Gemma4MediaTokens {
    fn all(&self) -> [&str; 7] {
        [
            &self.boi,
            &self.eoi,
            &self.image,
            &self.boa,
            &self.eoa,
            &self.audio,
            &self.video,
        ]
    }
}

impl Gemma4MediaProcessor {
    /// Load only the supported native media processor for this checkpoint.
    pub fn load(snapshot: &CheckpointSnapshot) -> Result<Self, ServeError> {
        Self::load_optional(snapshot)?.ok_or_else(|| {
            ServeError::Unsupported("checkpoint has no native media processor profile".into())
        })
    }

    pub(super) fn load_optional(snapshot: &CheckpointSnapshot) -> Result<Option<Self>, ServeError> {
        let Some(profile) = load_gemma4_media_profile(snapshot.path())? else {
            return Ok(None);
        };
        let config: Value =
            serde_json::from_str(&fs::read_to_string(snapshot.path().join("config.json"))?)?;
        let is_gemma4 = config["model_type"].as_str() == Some("gemma4")
            || config["architectures"].as_array().is_some_and(|names| {
                names
                    .iter()
                    .any(|name| name.as_str().is_some_and(|name| name.starts_with("Gemma4")))
            });
        if !is_gemma4 {
            return Err(ServeError::Unsupported(
                "native media preprocessing supports Gemma4 checkpoints only".into(),
            ));
        }
        let tokens = load_gemma4_media_tokens(snapshot.path())?;
        Ok(Some(Self { profile, tokens }))
    }

    pub(super) fn token_ids(
        &self,
        tokenizer: &TokenizerBackend,
    ) -> Result<MediaTokenIds, ServeError> {
        let token_id = |name: &str, token: &str| {
            tokenizer.token_id(token).ok_or_else(|| {
                ServeError::Config(format!(
                    "Gemma4 Unified tokenizer does not register {name} token {token:?}"
                ))
            })
        };
        for (name, token) in [
            ("boi", self.tokens.boi.as_str()),
            ("eoi", self.tokens.eoi.as_str()),
            ("image", self.tokens.image.as_str()),
            ("boa", self.tokens.boa.as_str()),
            ("eoa", self.tokens.eoa.as_str()),
            ("audio", self.tokens.audio.as_str()),
            ("video", self.tokens.video.as_str()),
        ] {
            let _ = token_id(name, token)?;
        }
        let ids = MediaTokenIds {
            boi: token_id("boi", &self.tokens.boi)?,
            eoi: token_id("eoi", &self.tokens.eoi)?,
            image: token_id("image", &self.tokens.image)?,
            boa: token_id("boa", &self.tokens.boa)?,
            eoa: token_id("eoa", &self.tokens.eoa)?,
            audio: token_id("audio", &self.tokens.audio)?,
            video: token_id("video", &self.tokens.video)?,
        };
        if ids.image == ids.audio || ids.image == ids.video || ids.audio == ids.video {
            return Err(ServeError::Config(
                "Gemma4 image, audio, and video placeholder tokens must have distinct IDs".into(),
            ));
        }
        Ok(ids)
    }

    /// Validate and preprocess a complete media request under checkpoint-native rules.
    pub fn process(
        &self,
        request: EncodeInput,
        limits: &InputLimits,
    ) -> Result<Vec<ProcessedMedia>, ServeError> {
        preflight_encode_input(&request, limits)?;
        preprocess_encode_request(self.profile, request, limits)
    }
}

fn load_gemma4_media_profile(checkpoint: &Path) -> Result<Option<Gemma4MediaProfile>, ServeError> {
    let path = checkpoint.join("processor_config.json");
    if !path.exists() {
        return Ok(None);
    }
    let config = serde_json::from_slice::<Value>(&fs::read(&path)?)?;
    let Some(processor) = config.get("processor_class").and_then(Value::as_str) else {
        return Ok(None);
    };
    if processor != "Gemma4UnifiedProcessor" {
        return Ok(None);
    }
    let integer = |object: &Value, key: &str| {
        object
            .get(key)
            .and_then(Value::as_u64)
            .and_then(|value| usize::try_from(value).ok())
    };
    let image = config.get("image_processor").ok_or_else(|| {
        ServeError::Config("Gemma4 Unified processor has no image_processor section".into())
    })?;
    let video = config.get("video_processor").ok_or_else(|| {
        ServeError::Config("Gemma4 Unified processor has no video_processor section".into())
    })?;
    let audio = config.get("feature_extractor").ok_or_else(|| {
        ServeError::Config("Gemma4 Unified processor has no feature_extractor section".into())
    })?;
    let profile = Gemma4MediaProfile {
        patch_size: integer(image, "patch_size").unwrap_or(0),
        pooling_kernel: integer(image, "pooling_kernel_size").unwrap_or(0),
        image_tokens: integer(image, "max_soft_tokens").unwrap_or(0),
        video_tokens: integer(video, "max_soft_tokens").unwrap_or(0),
        audio_samples_per_token: integer(audio, "audio_samples_per_token").unwrap_or(0),
        audio_sampling_rate: audio
            .get("sampling_rate")
            .and_then(Value::as_u64)
            .and_then(|value| u32::try_from(value).ok())
            .unwrap_or(0),
    };
    if profile.patch_size != 16
        || profile.pooling_kernel != 3
        || !matches!(profile.image_tokens, 70 | 140 | 280 | 560 | 1120)
        || !matches!(profile.video_tokens, 70 | 140 | 280 | 560 | 1120)
        || profile.audio_samples_per_token != 640
        || profile.audio_sampling_rate != 16_000
    {
        return Err(ServeError::Unsupported(format!(
            "Gemma4 Unified processor geometry is unsupported: {profile:?}"
        )));
    }
    Ok(Some(profile))
}

fn load_gemma4_media_tokens(checkpoint: &Path) -> Result<Gemma4MediaTokens, ServeError> {
    let path = checkpoint.join("tokenizer_config.json");
    let config = serde_json::from_slice::<Value>(&fs::read(&path)?)?;
    let token = |name: &str| {
        special_token(&config, name)
            .or_else(|| {
                config
                    .get("model_specific_special_tokens")
                    .and_then(|tokens| special_token(tokens, name))
            })
            .ok_or_else(|| {
                ServeError::Config(format!(
                    "Gemma4 Unified tokenizer config has no {name} token"
                ))
            })
    };
    let video = special_token(&config, "video_token").or_else(|| {
        config
            .get("extra_special_tokens")
            .and_then(Value::as_array)
            .and_then(|tokens| tokens.iter().find_map(Value::as_str))
            .filter(|token| *token == "<|video|>")
            .map(str::to_owned)
    });
    let video = video.ok_or_else(|| {
        ServeError::Config("Gemma4 Unified tokenizer config has no <|video|> special token".into())
    })?;
    Ok(Gemma4MediaTokens {
        boi: token("boi_token")?,
        eoi: token("eoi_token")?,
        image: token("image_token")?,
        boa: token("boa_token")?,
        eoa: token("eoa_token")?,
        audio: token("audio_token")?,
        video,
    })
}

fn preprocess_encode_request(
    profile: Gemma4MediaProfile,
    request: EncodeInput,
    limits: &InputLimits,
) -> Result<Vec<ProcessedMedia>, ServeError> {
    let mut output = Vec::new();
    for item in request.into_items() {
        match item {
            EncodeItem::Image { input } => {
                output.push(process_image(
                    &input,
                    profile,
                    profile.image_tokens,
                    limits.max_media_pixels,
                    None,
                )?);
            }
            EncodeItem::Audio { input } => {
                let values = process_audio(&input, profile, limits)?;
                let frame = profile.audio_samples_per_token;
                output.push(ProcessedMedia::Audio {
                    shape: [values.len() / frame, frame],
                    values,
                });
            }
            EncodeItem::Video { frames } => {
                for frame in frames {
                    output.push(process_image(
                        &frame.image,
                        profile,
                        profile.video_tokens,
                        limits.max_media_pixels,
                        Some(frame.timestamp),
                    )?);
                }
            }
        }
    }
    Ok(output)
}
