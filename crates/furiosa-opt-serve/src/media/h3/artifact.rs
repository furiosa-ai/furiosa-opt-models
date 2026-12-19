//! Validate MiniMax H3's decoded fixed profile before generic MP4 packaging.

use crate::{
    ServeError,
    media::{VideoProfile, encode_video},
};
use furiosa_opt_engine::diffusion::minimax_h3::Decoded;

pub(super) fn encode(video: Decoded<5>, audio: Decoded<3>) -> Result<Vec<u8>, ServeError> {
    if video.shape != [1, 3, 124, 768, 1344]
        || audio.shape != [2, 1, 165_600]
        || audio.values.len() != 331_200
    {
        return Err(ServeError::Device(
            "MiniMax H3 returned an unexpected video or audio profile".into(),
        ));
    }
    encode_video(
        &video.values,
        &audio.values,
        VideoProfile {
            width: 1344,
            height: 768,
            frames: 124,
            fps: 24,
        },
    )
}
