//! Upload processed media through the public model tensor API.
use furiosa_opt_models::{
    Dtype, Tensor,
    encoder::{Clip, Image},
    host,
};
use furiosa_opt_std::prelude::{Device, bf16};
use std::io;

pub(super) async fn upload_image_patches(
    device: &mut Device,
    values: &[f32],
    positions: Vec<[i32; 2]>,
) -> io::Result<Image> {
    if positions.is_empty() || !values.len().is_multiple_of(positions.len()) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "image patches need nonempty equal-width rows",
        ));
    }
    let shape = vec![positions.len(), values.len() / positions.len()];
    Image::new(upload_bf16(device, values, shape).await?, positions).map_err(io::Error::other)
}

pub(super) async fn upload_audio_frames(device: &mut Device, values: &[f32]) -> io::Result<Clip> {
    const WIDTH: usize = 640;
    if values.is_empty() || !values.len().is_multiple_of(WIDTH) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "audio input requires nonempty 640-sample frames",
        ));
    }
    Clip::new(upload_bf16(device, values, vec![values.len() / WIDTH, WIDTH]).await?)
        .map_err(io::Error::other)
}

async fn upload_bf16(device: &mut Device, values: &[f32], shape: Vec<usize>) -> io::Result<Tensor> {
    if values.is_empty() || values.iter().any(|value| !value.is_finite()) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "media input must be finite and nonempty",
        ));
    }
    let bytes = values
        .iter()
        .flat_map(|&value| bf16::from_f32(value).to_bits().to_le_bytes())
        .collect();
    let host =
        Tensor::<host::Storage>::from_bytes(bytes, shape, Dtype::Bf16).map_err(io::Error::other)?;
    host.to_device(device).await.map_err(io::Error::other)
}
