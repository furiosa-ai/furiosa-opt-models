//! Media codecs for decoding compressed inputs and encoding generated outputs.

pub(crate) mod audio;
pub(crate) mod image;
mod input;
mod minimax_h3;
mod video;

pub(crate) use input::validate_batch;
pub use input::{EncodeItem, MediaInput, VideoFrame};
pub(crate) use video::{VideoProfile, encode as encode_video};

pub(crate) const H3_VIDEO_PROFILE: VideoProfile = VideoProfile {
    width: 1344,
    height: 768,
    frames: 124,
    fps: 24,
    seconds: 5,
};

/// Encode the H3 pipeline's raw FL2VA latents as fixed-profile MP4 output.
pub fn encode_h3_video(
    video: Vec<f32>,
    audio: Vec<f32>,
    cancel: &tokio_util::sync::CancellationToken,
    deadline: Option<std::time::Instant>,
) -> Result<Vec<u8>, furiosa_opt_engine::EngineError> {
    minimax_h3::encode_artifact(video, audio, cancel, deadline)
}
