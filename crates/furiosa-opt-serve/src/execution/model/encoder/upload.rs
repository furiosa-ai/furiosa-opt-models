//! Upload processed media through the public model tensor API.
use furiosa_opt_models::{
    Dtype, Tensor,
    encoder::{Clip, Image},
    host,
};
use furiosa_opt_std::prelude::{Device, bf16};
use std::{io, sync::Arc};

use crate::cpu::CpuWorkLimiter;

pub(super) async fn upload_image_patches(
    device: &mut Device,
    values: Vec<f32>,
    positions: Vec<[i32; 2]>,
    cpu_workers: CpuWorkLimiter,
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
        upload_bf16(device, values, shape, cpu_workers, cancel, deadline).await?,
        positions,
    )
    .map_err(io::Error::other)
}

pub(super) async fn upload_audio_frames(
    device: &mut Device,
    values: Vec<f32>,
    cpu_workers: CpuWorkLimiter,
    cancel: &tokio_util::sync::CancellationToken,
    deadline: Option<std::time::Instant>,
) -> io::Result<Clip> {
    const WIDTH: usize = 640;
    if values.is_empty() || !values.len().is_multiple_of(WIDTH) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "audio input requires nonempty 640-sample frames",
        ));
    }
    Clip::new(
        upload_bf16(
            device,
            values,
            vec![values.len() / WIDTH, WIDTH],
            cpu_workers,
            cancel,
            deadline,
        )
        .await?,
    )
    .map_err(io::Error::other)
}

async fn upload_bf16(
    device: &mut Device,
    values: Vec<f32>,
    shape: Vec<usize>,
    cpu_workers: CpuWorkLimiter,
    cancel: &tokio_util::sync::CancellationToken,
    deadline: Option<std::time::Instant>,
) -> io::Result<Tensor> {
    let conversion_cancel = cancel.clone();
    let bytes = cpu_workers
        .spawn_blocking(cancel, deadline, "media BF16 conversion", move || {
            if values.is_empty() {
                return Err(crate::ServeError::InvalidRequest(
                    "media input must be finite and nonempty".into(),
                ));
            }
            let mut bytes = Vec::new();
            bytes
                .try_reserve_exact(values.len().saturating_mul(2))
                .map_err(|error| {
                    crate::ServeError::Capacity(format!("media BF16 allocation failed: {error}"))
                })?;
            for (index, value) in values.into_iter().enumerate() {
                if index % 16_384 == 0 {
                    crate::lifecycle::check_lifecycle(&conversion_cancel, deadline)?;
                }
                if !value.is_finite() {
                    return Err(crate::ServeError::InvalidRequest(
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
