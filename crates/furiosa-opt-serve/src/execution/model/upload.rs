//! Upload processed frontend media through the engine's existing HBM constructors.

use std::io;

use furiosa_opt_engine::encoder::{Audio, Image};
use furiosa_opt_std::prelude::{Device, HbmBuffer, HostBufferSlice, bf16};

pub(super) async fn upload_image_patches(
    device: &mut Device,
    values: &[f32],
    positions: Vec<[i32; 2]>,
) -> io::Result<Image> {
    if positions.is_empty() || values.len() % positions.len() != 0 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "image patches need non-empty positions and an equal-width row for each position",
        ));
    }
    let patches = upload_bf16(device, values).await?;
    Image::new(patches, positions)
}

pub(super) async fn upload_audio_frames(device: &mut Device, values: &[f32]) -> io::Result<Audio> {
    const SAMPLES_PER_FRAME: usize = 640;
    if values.is_empty() || !values.len().is_multiple_of(SAMPLES_PER_FRAME) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "audio input must contain non-empty 640-sample frames",
        ));
    }
    let frames = upload_bf16(device, values).await?;
    Ok(Audio::new(frames, values.len() / SAMPLES_PER_FRAME))
}

async fn upload_bf16(device: &mut Device, values: &[f32]) -> io::Result<HbmBuffer> {
    if values.is_empty() || values.iter().any(|value| !value.is_finite()) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "media input values must be finite and non-empty",
        ));
    }
    let byte_len = values
        .len()
        .checked_mul(std::mem::size_of::<bf16>())
        .ok_or_else(|| io::Error::other("media input size overflows"))?;
    let mut bytes = Vec::with_capacity(byte_len);
    for &value in values {
        bytes.extend_from_slice(&bf16::from_f32(value).to_bits().to_le_bytes());
    }
    let mut buffer = HbmBuffer::alloc(device, byte_len).map_err(io::Error::other)?;
    let destination = buffer.slice_mut(.., ..).map_err(io::Error::other)?;
    device
        .pdma
        .to_hbm([(HostBufferSlice::from(&bytes[..]), destination)])
        .await
        .map_err(io::Error::other)?;
    Ok(buffer)
}
