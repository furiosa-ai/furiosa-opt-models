//! Standalone media workers, output packaging.

mod executor;
mod minimax_h3;
mod video;

pub(crate) use executor::MediaEncoderExecutor;
pub(crate) use minimax_h3::H3VideoExecutor;
pub(crate) use video::{VideoProfile, encode as encode_video};

pub(crate) const H3_VIDEO_PROFILE: VideoProfile = VideoProfile {
    width: 1344,
    height: 768,
    frames: 124,
    fps: 24,
    seconds: 5,
};
