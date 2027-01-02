//! Native encoder loading and processed-media operand translation.

mod executor;
mod load;
mod upload;

pub(crate) use executor::MediaEncoderExecutor;

pub(crate) use load::{LoadedEncoder, MediaEncoderLoadPlan};

use furiosa_opt_models::Tensor;
use furiosa_opt_std::prelude::Device;
use std::time::Duration;

use crate::{
    EngineError,
    request::{EncodedFeatures, Modality, ProcessedMedia},
};

const AUDIO_FRAME_SAMPLES: usize = 640;

/// Encode one processed input, checking caller lifecycle around native upload and execution.
pub(crate) async fn encode_processed_media_with_check<F>(
    device: &mut Device,
    encoder: &LoadedEncoder,
    media: ProcessedMedia,
    cancel: &tokio_util::sync::CancellationToken,
    deadline: Option<std::time::Instant>,
    mut check: F,
) -> Result<EncodedFeatures, EngineError>
where
    F: FnMut() -> Result<(), EngineError>,
{
    check()?;
    let (modality, timestamp, rows, outputs) = match media {
        ProcessedMedia::Image {
            values,
            shape,
            positions,
        } => {
            encode_vision_item(
                device,
                encoder,
                values,
                shape,
                positions,
                Modality::Image,
                None,
                cancel,
                deadline,
                &mut check,
            )
            .await?
        }
        ProcessedMedia::VideoFrame {
            values,
            shape,
            positions,
            timestamp,
        } => {
            encode_vision_item(
                device,
                encoder,
                values,
                shape,
                positions,
                Modality::Video,
                Some(timestamp),
                cancel,
                deadline,
                &mut check,
            )
            .await?
        }
        ProcessedMedia::Audio { values, shape } => {
            encode_audio_item(device, encoder, values, shape, cancel, deadline, &mut check).await?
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
        .ok_or_else(|| EngineError::Device("encoded feature size overflows".into()))?;
    check()?;
    let values = super::read_f32_values(&tensor, device)
        .await
        .map_err(|error| EngineError::Device(format!("read media features: {error}")))?;
    EncodedFeatures::new(
        modality,
        timestamp,
        vec![rows, width],
        tensor.dtype().to_string(),
        values,
    )
}

async fn encode_vision_item<F>(
    device: &mut Device,
    encoder: &LoadedEncoder,
    values: Vec<f32>,
    shape: [usize; 2],
    positions: Vec<[i32; 2]>,
    modality: Modality,
    timestamp: Option<Duration>,
    cancel: &tokio_util::sync::CancellationToken,
    deadline: Option<std::time::Instant>,
    check: &mut F,
) -> Result<(Modality, Option<Duration>, usize, Vec<Tensor>), EngineError>
where
    F: FnMut() -> Result<(), EngineError>,
{
    if shape[0] == 0
        || shape[1] == 0
        || shape[0] != positions.len()
        || shape[0].checked_mul(shape[1]) != Some(values.len())
    {
        return Err(EngineError::InvalidRequest(
            "processed image patch shape does not match its positions and values".into(),
        ));
    }
    check()?;
    let image = upload::upload_image_patches(device, values, positions, cancel, deadline)
        .await
        .map_err(|error| EngineError::Device(format!("upload image patches: {error}")))?;
    check()?;
    let outputs = encoder
        .vision(device, std::slice::from_ref(&image))
        .await
        .map_err(|error| EngineError::Device(format!("submit image encoding: {error}")))?;
    check()?;
    Ok((modality, timestamp, shape[0], outputs))
}

async fn encode_audio_item<F>(
    device: &mut Device,
    encoder: &LoadedEncoder,
    values: Vec<f32>,
    shape: [usize; 2],
    cancel: &tokio_util::sync::CancellationToken,
    deadline: Option<std::time::Instant>,
    check: &mut F,
) -> Result<(Modality, Option<Duration>, usize, Vec<Tensor>), EngineError>
where
    F: FnMut() -> Result<(), EngineError>,
{
    if shape[0] == 0
        || shape[1] != AUDIO_FRAME_SAMPLES
        || shape[0].checked_mul(shape[1]) != Some(values.len())
    {
        return Err(EngineError::InvalidRequest(format!(
            "processed audio shape must contain complete {AUDIO_FRAME_SAMPLES}-sample frames"
        )));
    }
    check()?;
    let audio = upload::upload_audio_frames(device, values, cancel, deadline)
        .await
        .map_err(|error| EngineError::Device(format!("upload audio sample frames: {error}")))?;
    check()?;
    let outputs = encoder
        .audio(device, std::slice::from_ref(&audio))
        .await
        .map_err(|error| EngineError::Device(format!("submit audio encoding: {error}")))?;
    check()?;
    Ok((Modality::Audio, None, shape[0], outputs))
}

fn take_single_output(mut outputs: Vec<Tensor>, modality: &str) -> Result<Tensor, EngineError> {
    if outputs.len() != 1 {
        return Err(EngineError::Device(format!(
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
) -> Result<usize, EngineError> {
    if tensor.shape().len() != 2 || tensor.shape()[0] != rows || tensor.shape()[1] == 0 {
        return Err(EngineError::Device(format!(
            "{modality} encoder returned unexpected shape {:?}",
            tensor.shape(),
        )));
    }
    Ok(tensor.shape()[1])
}
