//! Validate decoded H3 tensors before generic MP4 packaging.
use crate::{
    ServeError,
    media::{H3_VIDEO_PROFILE, encode_video},
};
use furiosa_opt_models::{Dtype, Tensor, host};
use std::time::Instant;
use tokio_util::sync::CancellationToken;

pub(super) fn encode(
    video: Tensor<host::Dram>,
    audio: Tensor<host::Dram>,
    cancel: &CancellationToken,
    deadline: Option<Instant>,
) -> Result<Vec<u8>, ServeError> {
    if video.shape()
        != [
            1,
            3,
            H3_VIDEO_PROFILE.frames,
            H3_VIDEO_PROFILE.height,
            H3_VIDEO_PROFILE.width,
        ]
        || audio.shape() != [2, 1, 165_600]
        || video.dtype() != Dtype::F32
        || audio.dtype() != Dtype::F32
    {
        return Err(ServeError::Device(
            "H3 returned an unexpected video/audio profile".into(),
        ));
    }
    let video_bytes = video.bytes()?;
    let audio_bytes = audio.bytes()?;
    encode_video(video_bytes, audio_bytes, H3_VIDEO_PROFILE, cancel, deadline)
}
