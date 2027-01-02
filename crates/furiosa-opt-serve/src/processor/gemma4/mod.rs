//! Gemma4 Unified input processing: model-specific resizing, resampling, and patch layout.

use crate::{MediaInput, ProcessingInputLimits, codec::EncodeItem};
use furiosa_opt_engine::{
    CheckpointSnapshot, EngineError, ProcessedMedia,
    lifecycle::{check_lifecycle, spawn_blocking},
};
use serde_json::Value;
use tokio_util::sync::CancellationToken;

mod audio;
mod image;

#[cfg(test)]
mod tests;
use audio::process_audio;
use image::process_image_with_check;
#[cfg(test)]
pub(super) use image::resize_gemma4_rgb_bicubic;

#[derive(Clone, Copy)]
pub(crate) struct Gemma4Processor {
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

impl Gemma4Processor {
    #[cfg(test)]
    pub(super) fn test_default() -> Self {
        Self {
            profile: Gemma4MediaProfile {
                patch_size: 16,
                pooling_kernel: 3,
                image_tokens: 70,
                video_tokens: 70,
                audio_samples_per_token: 640,
                audio_sampling_rate: 16_000,
            },
        }
    }

    /// Load the supported media processor selected by this checkpoint's metadata.
    pub(super) fn load(snapshot: &CheckpointSnapshot) -> Result<Self, EngineError> {
        Self::load_optional(snapshot)?.ok_or_else(|| {
            EngineError::Unsupported("checkpoint has no native media processor profile".into())
        })
    }

    pub(super) fn load_optional(
        snapshot: &CheckpointSnapshot,
    ) -> Result<Option<Self>, EngineError> {
        let processor_config = snapshot.config("processor_config.json")?;
        let Some(profile) = load_gemma4_media_profile(&processor_config)? else {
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
            return Err(EngineError::Unsupported(
                "native media processing supports Gemma4 checkpoints only".into(),
            ));
        }
        Ok(Some(Self { profile }))
    }

    /// Validate and process a complete media request under checkpoint-native rules.
    fn process_with_check<F>(
        &self,
        items: Vec<EncodeItem>,
        limits: &ProcessingInputLimits,
        mut check: F,
    ) -> Result<Vec<ProcessedMedia>, EngineError>
    where
        F: FnMut() -> Result<(), EngineError>,
    {
        crate::codec::validate_batch(&items, limits)?;
        check()?;
        validate_feature_pixel_budget(self.profile, &items, limits, &mut check)?;
        process_encode_items(self.profile, items, limits, &mut check)
    }

    pub(super) async fn process(
        &self,
        items: Vec<EncodeItem>,
        limits: &ProcessingInputLimits,
        cancel: CancellationToken,
    ) -> Result<Vec<ProcessedMedia>, EngineError> {
        let processor = *self;
        let limits = limits.clone();
        let deadline = None;
        let worker_cancel = cancel.clone();
        spawn_blocking(
            &cancel,
            deadline,
            "Gemma4 input processor task",
            move || {
                processor.process_with_check(items, &limits, || {
                    check_lifecycle(&worker_cancel, deadline)
                })
            },
        )
        .await
    }
}

fn load_gemma4_media_profile(config: &Value) -> Result<Option<Gemma4MediaProfile>, EngineError> {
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
        EngineError::Config("Gemma4 Unified processor has no image_processor section".into())
    })?;
    let video = config.get("video_processor").ok_or_else(|| {
        EngineError::Config("Gemma4 Unified processor has no video_processor section".into())
    })?;
    let audio = config.get("feature_extractor").ok_or_else(|| {
        EngineError::Config("Gemma4 Unified processor has no feature_extractor section".into())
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
        return Err(EngineError::Unsupported(format!(
            "Gemma4 Unified processor geometry is unsupported: {profile:?}"
        )));
    }
    Ok(Some(profile))
}

fn process_encode_items(
    profile: Gemma4MediaProfile,
    items: Vec<EncodeItem>,
    limits: &ProcessingInputLimits,
    check: &mut impl FnMut() -> Result<(), EngineError>,
) -> Result<Vec<ProcessedMedia>, EngineError> {
    let mut output = Vec::new();
    let mut decoded_audio_bytes_remaining = limits.max_decoded_audio_bytes;
    for item in items {
        check()?;
        match item {
            EncodeItem::Image { input } => {
                output.push(process_image_with_check(
                    &input,
                    profile,
                    profile.image_tokens,
                    limits.max_media_pixels,
                    None,
                    check,
                )?);
            }
            EncodeItem::Audio { input } => {
                let values = process_audio(
                    input,
                    profile,
                    limits,
                    &mut decoded_audio_bytes_remaining,
                    check,
                )?;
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
                    output.push(process_image_with_check(
                        &frame.image,
                        profile,
                        profile.video_tokens,
                        limits.max_media_pixels,
                        Some(frame.timestamp),
                        check,
                    )?);
                }
            }
        }
    }
    Ok(output)
}

fn validate_feature_pixel_budget(
    profile: Gemma4MediaProfile,
    items: &[EncodeItem],
    limits: &ProcessingInputLimits,
    check: &mut impl FnMut() -> Result<(), EngineError>,
) -> Result<(), EngineError> {
    let patch_edge = profile
        .patch_size
        .checked_mul(profile.pooling_kernel)
        .ok_or_else(|| EngineError::Config("media patch geometry overflows".into()))?;
    let pixels_per_row = patch_edge
        .checked_mul(patch_edge)
        .ok_or_else(|| EngineError::Config("media patch area overflows".into()))?;
    let mut rows = 0usize;
    for item in items {
        check()?;
        let item_rows = match item {
            EncodeItem::Image { .. } => profile.image_tokens,
            EncodeItem::Audio { .. } => 0,
            EncodeItem::Video { frames } => profile
                .video_tokens
                .checked_mul(frames.len())
                .ok_or_else(|| {
                    EngineError::RequestTooLarge("video feature row count overflows".into())
                })?,
        };
        rows = rows.checked_add(item_rows).ok_or_else(|| {
            EngineError::RequestTooLarge("processed media feature row count overflows".into())
        })?;
    }
    let pixels = rows.checked_mul(pixels_per_row).ok_or_else(|| {
        EngineError::RequestTooLarge("processed media feature pixel count overflows".into())
    })?;
    if pixels > limits.max_media_pixels {
        return Err(EngineError::RequestTooLarge(format!(
            "processed media may contain {pixels} patch pixels; configured media pixel limit is {}",
            limits.max_media_pixels
        )));
    }
    Ok(())
}
