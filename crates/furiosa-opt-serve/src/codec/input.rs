use std::time::Duration;

use serde::{Deserialize, Serialize};

use crate::EngineError;

/// Compressed media bytes accepted by the serving codec.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MediaInput {
    pub bytes: Vec<u8>,
    pub mime_type: String,
}

impl MediaInput {
    pub(crate) fn validate(&self) -> Result<(), EngineError> {
        if self.bytes.is_empty() {
            return Err(EngineError::InvalidRequest(
                "media payload must not be empty".into(),
            ));
        }
        if self.mime_type.trim().is_empty() {
            return Err(EngineError::InvalidRequest(
                "media MIME type must not be empty".into(),
            ));
        }
        Ok(())
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct VideoFrame {
    pub timestamp: Duration,
    pub image: MediaInput,
}

/// Raw media items for the native model-encoder task; the codec decodes their payloads before
/// model-specific processing.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
pub enum EncodeItem {
    Image { input: MediaInput },
    Audio { input: MediaInput },
    Video { frames: Vec<VideoFrame> },
}

impl EncodeItem {
    pub(crate) fn validate(
        &self,
        limits: &crate::ProcessingInputLimits,
    ) -> Result<(), EngineError> {
        match self {
            Self::Image { input } | Self::Audio { input } => validate_media(input, limits),
            Self::Video { frames } => {
                if frames.is_empty() {
                    return Err(EngineError::InvalidRequest(
                        "video encode item must contain at least one frame".into(),
                    ));
                }
                if frames.len() > limits.max_video_frames {
                    return Err(EngineError::InvalidRequest(format!(
                        "video frame count exceeds configured limit {}",
                        limits.max_video_frames
                    )));
                }
                let mut previous = None;
                for frame in frames {
                    if previous.is_some_and(|timestamp| frame.timestamp <= timestamp) {
                        return Err(EngineError::InvalidRequest(
                            "video frame timestamps must be strictly increasing".into(),
                        ));
                    }
                    if frame.timestamp > Duration::from_secs(u64::from(limits.max_video_seconds)) {
                        return Err(EngineError::InvalidRequest(format!(
                            "video timestamp exceeds configured limit {} seconds",
                            limits.max_video_seconds
                        )));
                    }
                    previous = Some(frame.timestamp);
                    validate_media(&frame.image, limits)?;
                }
                Ok(())
            }
        }
    }
}

fn validate_media(
    input: &MediaInput,
    limits: &crate::ProcessingInputLimits,
) -> Result<(), EngineError> {
    input.validate()?;
    if input.bytes.len() > limits.max_media_bytes {
        return Err(EngineError::RequestTooLarge(format!(
            "media item exceeds configured byte limit {}",
            limits.max_media_bytes
        )));
    }
    Ok(())
}

pub(crate) fn validate_batch(
    items: &[EncodeItem],
    limits: &crate::ProcessingInputLimits,
) -> Result<(), EngineError> {
    if items.is_empty() {
        return Err(EngineError::InvalidRequest(
            "encode request must contain at least one media item".into(),
        ));
    }
    let mut bytes = 0usize;
    for item in items {
        item.validate(limits)?;
        let count = match item {
            EncodeItem::Image { input } | EncodeItem::Audio { input } => input.bytes.len(),
            EncodeItem::Video { frames } => frames
                .iter()
                .try_fold(0usize, |total, frame| {
                    total.checked_add(frame.image.bytes.len())
                })
                .ok_or_else(|| {
                    EngineError::RequestTooLarge("video media byte count overflow".into())
                })?,
        };
        bytes = bytes.checked_add(count).ok_or_else(|| {
            EngineError::RequestTooLarge("total media byte count overflow".into())
        })?;
        if bytes > limits.max_media_bytes {
            return Err(EngineError::RequestTooLarge(format!(
                "total media bytes exceed configured limit {}",
                limits.max_media_bytes
            )));
        }
    }
    Ok(())
}
