//! Gemma4 Unified media preprocessing, checkpoint geometry.

use super::{
    CheckpointSnapshot, EncodeInput, EncodeItem, InputLimits, ProcessedMedia, ServeError,
    preflight_encode_input,
};
use crate::request::MediaInput;
use serde_json::Value;
use std::{fs, path::Path};

mod audio_processing;
mod image_processing;
use audio_processing::process_audio;
#[cfg(test)]
pub(super) use audio_processing::process_audio_bytes;
use image_processing::process_image;
#[cfg(test)]
pub(super) use image_processing::resize_gemma4_rgb_bicubic;

pub(crate) struct Gemma4MediaProcessor {
    profile: Gemma4MediaProfile,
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
        let checkpoint_config = snapshot.config("config.json")?;
        let config = &checkpoint_config;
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
        Ok(Some(Self { profile }))
    }

    /// Validate and preprocess a complete media request under checkpoint-native rules.
    pub fn process(
        &self,
        request: EncodeInput,
        limits: &InputLimits,
    ) -> Result<Vec<ProcessedMedia>, ServeError> {
        self.process_with_check(request, limits, || Ok(()))
    }

    pub fn process_with_check<F>(
        &self,
        request: EncodeInput,
        limits: &InputLimits,
        mut check: F,
    ) -> Result<Vec<ProcessedMedia>, ServeError>
    where
        F: FnMut() -> Result<(), ServeError>,
    {
        preflight_encode_input(&request, limits)?;
        check()?;
        preprocess_encode_request(self.profile, request, limits, &mut check)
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

fn preprocess_encode_request(
    profile: Gemma4MediaProfile,
    request: EncodeInput,
    limits: &InputLimits,
    check: &mut impl FnMut() -> Result<(), ServeError>,
) -> Result<Vec<ProcessedMedia>, ServeError> {
    let mut output = Vec::new();
    for item in request.into_items() {
        check()?;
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
                check()?;
                let frame = profile.audio_samples_per_token;
                output.push(ProcessedMedia::Audio {
                    shape: [values.len() / frame, frame],
                    values,
                });
            }
            EncodeItem::Video { frames } => {
                for frame in frames {
                    check()?;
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
