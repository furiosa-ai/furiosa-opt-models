//! Native encoder loading and processed-media operand translation.

mod load;
mod upload;

use std::sync::Arc;

pub(crate) use load::{LoadedEncoder, MediaEncoderLoadPlan};

use furiosa_opt_models::Tensor;
use furiosa_opt_std::prelude::Device;

use crate::{
    ServeError,
    cpu::CpuWorkLimiter,
    preprocessing::ProcessedMedia,
    request::{EncodedMedia, Modality},
};

const AUDIO_FRAME_SAMPLES: usize = 640;

/// Encode one processed input, checking caller lifecycle around native upload and execution.
pub(crate) async fn encode_processed_media_with_check<F>(
    device: &mut Device,
    encoder: &LoadedEncoder,
    media: ProcessedMedia,
    cpu_workers: CpuWorkLimiter,
    cancel: &tokio_util::sync::CancellationToken,
    deadline: Option<std::time::Instant>,
    mut check: F,
) -> Result<EncodedMedia, ServeError>
where
    F: FnMut() -> Result<(), ServeError>,
{
    check()?;
    let (modality, timestamp, rows, outputs) = match media {
        ProcessedMedia::Image {
            values,
            shape,
            positions,
            timestamp,
        } => {
            if shape[0] == 0
                || shape[1] == 0
                || shape[0] != positions.len()
                || shape[0].checked_mul(shape[1]) != Some(values.len())
            {
                return Err(ServeError::InvalidRequest(
                    "processed image patch shape does not match its positions and values".into(),
                ));
            }
            check()?;
            let image = upload::upload_image_patches(
                device,
                values,
                positions,
                cpu_workers.clone(),
                cancel,
                deadline,
            )
            .await
            .map_err(|error| ServeError::Device(format!("upload image patches: {error}")))?;
            check()?;
            let outputs = encoder
                .vision(device, std::slice::from_ref(&image))
                .await
                .map_err(|error| ServeError::Device(format!("submit image encoding: {error}")))?;
            check()?;
            (
                if timestamp.is_some() {
                    Modality::Video
                } else {
                    Modality::Image
                },
                timestamp,
                shape[0],
                outputs,
            )
        }
        ProcessedMedia::Audio { values, shape } => {
            if shape[0] == 0
                || shape[1] != AUDIO_FRAME_SAMPLES
                || shape[0].checked_mul(shape[1]) != Some(values.len())
            {
                return Err(ServeError::InvalidRequest(
                    "processed audio shape must contain complete 640-sample frames".into(),
                ));
            }
            check()?;
            let audio =
                upload::upload_audio_frames(device, values, cpu_workers.clone(), cancel, deadline)
                    .await
                    .map_err(|error| {
                        ServeError::Device(format!("upload audio sample frames: {error}"))
                    })?;
            check()?;
            let outputs = encoder
                .audio(device, std::slice::from_ref(&audio))
                .await
                .map_err(|error| ServeError::Device(format!("submit audio encoding: {error}")))?;
            check()?;
            (Modality::Audio, None, shape[0], outputs)
        }
    };
    // Native encoders own splitting at their compiled limits and return one tensor per input.
    let name = if modality == Modality::Audio {
        "audio"
    } else {
        "image"
    };
    let tensor = take_single_output(outputs, name)?;
    let width = validate_output_shape(&tensor, rows, name)?;
    rows.checked_mul(width)
        .ok_or_else(|| ServeError::Device("encoded media size overflows".into()))?;
    check()?;
    let values = super::read_f32_values(&tensor, device, cpu_workers)
        .await
        .map_err(|error| ServeError::Device(format!("read media features: {error}")))?;
    Ok(EncodedMedia {
        modality,
        timestamp,
        shape: vec![rows, width],
        dtype: tensor.dtype().to_string(),
        values,
    })
}

fn take_single_output(mut outputs: Vec<Tensor>, modality: &str) -> Result<Tensor, ServeError> {
    if outputs.len() != 1 {
        return Err(ServeError::Device(format!(
            "{modality} encoder returned {} outputs; expected exactly one",
            outputs.len(),
        )));
    }
    Ok(outputs.remove(0))
}

fn validate_output_shape(
    tensor: &Tensor,
    rows: usize,
    modality: &str,
) -> Result<usize, ServeError> {
    if tensor.shape().len() != 2 || tensor.shape()[0] != rows || tensor.shape()[1] == 0 {
        return Err(ServeError::Device(format!(
            "{modality} encoder returned unexpected shape {:?}",
            tensor.shape(),
        )));
    }
    Ok(tensor.shape()[1])
}
