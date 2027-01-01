//! Upload processed media through the public model tensor API.
use furiosa_opt_models::{
    Dtype, Tensor,
    encoder::{Clip, Image},
    host,
};
use furiosa_opt_std::prelude::{Device, bf16};
use std::io;

use super::AUDIO_FRAME_SAMPLES;

pub(super) async fn upload_image_patches(
    device: &mut Device,
    values: Vec<f32>,
    positions: Vec<[i32; 2]>,
    cancel: &tokio_util::sync::CancellationToken,
    deadline: Option<std::time::Instant>,
) -> io::Result<Image> {
    if positions.is_empty() || !values.len().is_multiple_of(positions.len()) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "image patches need nonempty equal-width rows",
        ));
    }
    let shape = vec![positions.len(), values.len() / positions.len()];
    Image::new(
        upload_bf16(device, values, shape, cancel, deadline).await?,
        positions,
    )
    .map_err(io::Error::other)
}

pub(super) async fn upload_audio_frames(
    device: &mut Device,
    values: Vec<f32>,
    cancel: &tokio_util::sync::CancellationToken,
    deadline: Option<std::time::Instant>,
) -> io::Result<Clip> {
    if values.is_empty() || !values.len().is_multiple_of(AUDIO_FRAME_SAMPLES) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("audio input requires nonempty {AUDIO_FRAME_SAMPLES}-sample frames"),
        ));
    }
    let shape = vec![values.len() / AUDIO_FRAME_SAMPLES, AUDIO_FRAME_SAMPLES];
    Clip::new(upload_bf16(device, values, shape, cancel, deadline).await?).map_err(io::Error::other)
}

async fn upload_bf16(
    device: &mut Device,
    values: Vec<f32>,
    shape: Vec<usize>,
    cancel: &tokio_util::sync::CancellationToken,
    deadline: Option<std::time::Instant>,
) -> io::Result<Tensor> {
    let conversion_cancel = cancel.clone();
    let bytes =
        crate::lifecycle::spawn_blocking(cancel, deadline, "media BF16 conversion", move || {
            if values.is_empty() {
                return Err(crate::EngineError::InvalidRequest(
                    "media input must be finite and nonempty".into(),
                ));
            }
            let mut bytes = Vec::new();
            bytes
                .try_reserve_exact(values.len().saturating_mul(2))
                .map_err(|error| {
                    crate::EngineError::Capacity(format!("media BF16 allocation failed: {error}"))
                })?;
            for (index, value) in values.into_iter().enumerate() {
                if index % 16_384 == 0 {
                    crate::lifecycle::check_lifecycle(&conversion_cancel, deadline)?;
                }
                if !value.is_finite() {
                    return Err(crate::EngineError::InvalidRequest(
                        "media input must be finite and nonempty".into(),
                    ));
                }
                bytes.extend_from_slice(&bf16::from_f32(value).to_bits().to_le_bytes());
            }
            Ok(bytes)
        })
        .await
        .map_err(io::Error::other)?;
    let host =
        Tensor::<host::Storage>::from_bytes(bytes, shape, Dtype::Bf16).map_err(io::Error::other)?;
    host.to_device(device).await.map_err(io::Error::other)
}
