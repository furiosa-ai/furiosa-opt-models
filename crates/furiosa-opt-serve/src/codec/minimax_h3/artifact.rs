//! Validate H3 latent geometry before generic MP4 packaging.
use crate::{
    EngineError,
    codec::{H3_VIDEO_PROFILE, encode_video},
};
use std::time::Instant;
use tokio_util::sync::CancellationToken;

pub(crate) fn encode(
    video: Vec<f32>,
    audio: Vec<f32>,
    cancel: &CancellationToken,
    deadline: Option<Instant>,
) -> Result<Vec<u8>, EngineError> {
    let video_values = H3_VIDEO_PROFILE
        .frames
        .checked_mul(H3_VIDEO_PROFILE.height)
        .and_then(|value| value.checked_mul(H3_VIDEO_PROFILE.width))
        .and_then(|value| value.checked_mul(3));
    if video_values != Some(video.len()) || audio.len() != 2 * 165_600 {
        return Err(EngineError::Device(
            "H3 returned an unexpected video/audio profile".into(),
        ));
    }
    encode_video(&video, &audio, H3_VIDEO_PROFILE, cancel, deadline)
}
