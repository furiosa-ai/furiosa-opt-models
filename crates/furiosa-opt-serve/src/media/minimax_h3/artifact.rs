//! Validate decoded H3 tensors before generic MP4 packaging.
use crate::{
    ServeError,
    media::{VideoProfile, encode_video},
};
use furiosa_opt_models::{Dtype, Tensor, host};

pub(super) fn encode(
    video: Tensor<host::Dram>,
    audio: Tensor<host::Dram>,
) -> Result<Vec<u8>, ServeError> {
    if video.shape() != [1, 3, 124, 768, 1344]
        || audio.shape() != [2, 1, 165_600]
        || video.dtype() != Dtype::F32
        || audio.dtype() != Dtype::F32
    {
        return Err(ServeError::Device(
            "H3 returned an unexpected video/audio profile".into(),
        ));
    }
    let values = |tensor: &Tensor<host::Dram>| -> Result<Vec<f32>, ServeError> {
        Ok(tensor
            .bytes()?
            .chunks_exact(4)
            .map(|word| f32::from_le_bytes(word.try_into().expect("four-byte element")))
            .collect())
    };
    encode_video(
        &values(&video)?,
        &values(&audio)?,
        VideoProfile {
            width: 1344,
            height: 768,
            frames: 124,
            fps: 24,
        },
    )
}
