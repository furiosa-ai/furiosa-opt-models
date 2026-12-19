mod load;
mod upload;

pub(crate) use load::{LoadedEncoder, MediaEncoderLoadPlan};

use std::ops::Range;
use std::time::Duration;
use std::{fmt, fmt::Formatter};

use furiosa_opt_engine::decoder::HbmTensor;
use furiosa_opt_std::prelude::Device;
use load::LoadedEncoder as Encoder;

use crate::{
    ServeError,
    preprocessing::{PreparedMediaSegment, ProcessedMedia},
    request::{EncodedMedia, Modality},
};

const AUDIO_FRAME_SAMPLES: usize = 640;

/// Completion-safe feature rows returned by one native media-encoder input.
pub(crate) struct EncodedMediaRows {
    modality: Modality,
    timestamp: Option<Duration>,
    row_count: usize,
    width: usize,
    dtype: String,
    chunks: Vec<HbmTensor>,
}

impl fmt::Debug for EncodedMediaRows {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("EncodedMediaRows")
            .field("modality", &self.modality)
            .field("timestamp", &self.timestamp)
            .field("shape", &self.shape())
            .field("dtype", &self.dtype)
            .field("chunk_count", &self.chunks.len())
            .finish()
    }
}

/// Encoded media rows paired with the exact prompt spans their features replace.
pub(crate) struct EncodedPromptMediaRows {
    atomic_token_span: Range<usize>,
    feature_token_span: Range<usize>,
    rows: EncodedMediaRows,
}

impl fmt::Debug for EncodedPromptMediaRows {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("EncodedPromptMediaRows")
            .field("atomic_token_span", &self.atomic_token_span)
            .field("feature_token_span", &self.feature_token_span)
            .field("rows", &self.rows)
            .finish()
    }
}

impl EncodedPromptMediaRows {
    /// Return the full marker and feature span that prefill must keep atomic.
    pub(crate) fn atomic_token_span(&self) -> Range<usize> {
        self.atomic_token_span.clone()
    }

    /// Return the placeholder rows replaced by these encoded features.
    pub(crate) fn feature_token_span(&self) -> Range<usize> {
        self.feature_token_span.clone()
    }

    /// Return encoded features in completion-safe HBM chunks.
    pub(crate) const fn rows(&self) -> &EncodedMediaRows {
        &self.rows
    }
}

impl EncodedMediaRows {
    /// Return the image, video-frame, or audio modality represented by these rows.
    pub(super) const fn modality(&self) -> Modality {
        self.modality
    }

    /// Return the combined feature matrix shape across all retained HBM chunks.
    pub(crate) const fn shape(&self) -> [usize; 2] {
        [self.row_count, self.width]
    }

    /// Return the output dtype name shared by every chunk.
    pub(crate) fn dtype(&self) -> &str {
        &self.dtype
    }

    /// Return ordered HBM chunks; callers must retain them through every consuming device call.
    pub(crate) fn chunks(&self) -> &[HbmTensor] {
        &self.chunks
    }
}

/// Encode processed media and check caller-owned cancellation or deadline between encoder chunks.
pub(super) async fn encode_processed_media_rows_with_check<F>(
    device: &mut Device,
    encoder: &Encoder,
    media: &ProcessedMedia,
    mut check: F,
) -> Result<EncodedMediaRows, ServeError>
where
    F: FnMut() -> Result<(), ServeError>,
{
    let max_rows = encoder.max_rows();
    if max_rows == 0 {
        return Err(ServeError::Internal(
            "media encoder declares a zero row limit".into(),
        ));
    }
    check()?;
    match media {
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
            let mut chunks = Vec::new();
            let mut row_count = 0usize;
            let mut width = None;
            let mut dtype = None;
            for (chunk_index, patch_positions) in positions.chunks(max_rows).enumerate() {
                check()?;
                let start = chunk_index.checked_mul(max_rows).ok_or_else(|| {
                    ServeError::InvalidRequest("image row offset overflows".into())
                })?;
                let end = start + patch_positions.len();
                let values_start = start.checked_mul(shape[1]).ok_or_else(|| {
                    ServeError::InvalidRequest("image feature offset overflows".into())
                })?;
                let values_end = end.checked_mul(shape[1]).ok_or_else(|| {
                    ServeError::InvalidRequest("image feature extent overflows".into())
                })?;
                let image = upload::upload_image_patches(
                    device,
                    &values[values_start..values_end],
                    patch_positions.to_vec(),
                )
                .await
                .map_err(|error| ServeError::Device(format!("upload image patches: {error}")))?;
                let submission = encoder
                    .vision_tracked(device, std::slice::from_ref(&image))
                    .await
                    .map_err(|error| {
                        ServeError::Device(format!("submit image encoding: {error}"))
                    })?;
                submission.completion.ended().await.map_err(|error| {
                    ServeError::Device(format!("image encoding completion: {error}"))
                })?;
                check()?;
                let tensor = take_single_output(submission.output, "image")?;
                let chunk_width = validate_output_shape(&tensor, patch_positions.len(), "image")?;
                record_chunk_metadata(&tensor, chunk_width, &mut width, &mut dtype, "image")?;
                row_count = row_count.checked_add(tensor.shape[0]).ok_or_else(|| {
                    ServeError::Device("image feature row count overflows".into())
                })?;
                chunks.push(tensor);
            }
            Ok(EncodedMediaRows {
                modality: if timestamp.is_some() {
                    Modality::Video
                } else {
                    Modality::Image
                },
                timestamp: *timestamp,
                row_count,
                width: width.ok_or_else(|| {
                    ServeError::InvalidRequest("image produced no patch rows".into())
                })?,
                dtype: dtype.expect("image output dtype is set with output width"),
                chunks,
            })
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
            let max_samples = max_rows
                .checked_mul(AUDIO_FRAME_SAMPLES)
                .ok_or_else(|| ServeError::Config("audio encoder chunk size overflows".into()))?;
            let mut chunks = Vec::new();
            let mut row_count = 0usize;
            let mut width = None;
            let mut dtype = None;
            for samples in values.chunks(max_samples) {
                check()?;
                let input_rows = samples.len() / AUDIO_FRAME_SAMPLES;
                let audio =
                    upload::upload_audio_frames(device, samples)
                        .await
                        .map_err(|error| {
                            ServeError::Device(format!("upload audio sample frames: {error}"))
                        })?;
                let submission = encoder
                    .audio_tracked(device, std::slice::from_ref(&audio))
                    .await
                    .map_err(|error| {
                        ServeError::Device(format!("submit audio encoding: {error}"))
                    })?;
                submission.completion.ended().await.map_err(|error| {
                    ServeError::Device(format!("audio encoding completion: {error}"))
                })?;
                check()?;
                let tensor = take_single_output(submission.output, "audio")?;
                let chunk_width = validate_output_shape(&tensor, input_rows, "audio")?;
                record_chunk_metadata(&tensor, chunk_width, &mut width, &mut dtype, "audio")?;
                row_count = row_count.checked_add(tensor.shape[0]).ok_or_else(|| {
                    ServeError::Device("audio feature row count overflows".into())
                })?;
                chunks.push(tensor);
            }
            Ok(EncodedMediaRows {
                modality: Modality::Audio,
                timestamp: None,
                row_count,
                width: width.ok_or_else(|| {
                    ServeError::InvalidRequest("audio produced no sample frames".into())
                })?,
                dtype: dtype.expect("audio output dtype is set with output width"),
                chunks,
            })
        }
    }
}

/// Encode processed media for a host response while checking caller lifecycle between chunks.
pub(crate) async fn encode_processed_media_with_check<F>(
    device: &mut Device,
    encoder: &Encoder,
    media: &ProcessedMedia,
    check: F,
) -> Result<EncodedMedia, ServeError>
where
    F: FnMut() -> Result<(), ServeError>,
{
    let mut check = check;
    let features =
        encode_processed_media_rows_with_check(device, encoder, media, &mut check).await?;
    let mut values = Vec::with_capacity(
        features
            .row_count
            .checked_mul(features.width)
            .ok_or_else(|| ServeError::Device("encoded media size overflows".into()))?,
    );
    for chunk in &features.chunks {
        check()?;
        values.extend(
            crate::execution::model::readback::read_f32_values(chunk, device, 0)
                .await
                .map_err(|error| ServeError::Device(format!("read media features: {error}")))?,
        );
    }
    Ok(EncodedMedia {
        modality: features.modality,
        timestamp: features.timestamp,
        shape: vec![features.row_count, features.width],
        dtype: features.dtype,
        values,
    })
}

fn take_single_output(
    mut outputs: Vec<HbmTensor>,
    modality: &str,
) -> Result<HbmTensor, ServeError> {
    if outputs.len() != 1 {
        return Err(ServeError::Device(format!(
            "{modality} encoder returned {} outputs; expected exactly one",
            outputs.len()
        )));
    }
    Ok(outputs.remove(0))
}

fn validate_output_shape(
    tensor: &HbmTensor,
    rows: usize,
    modality: &str,
) -> Result<usize, ServeError> {
    if tensor.shape.len() != 2 || tensor.shape[0] != rows || tensor.shape[1] == 0 {
        return Err(ServeError::Device(format!(
            "{modality} encoder returned unexpected shape {:?}",
            tensor.shape
        )));
    }
    Ok(tensor.shape[1])
}

fn record_chunk_metadata(
    tensor: &HbmTensor,
    width: usize,
    previous_width: &mut Option<usize>,
    previous_dtype: &mut Option<String>,
    modality: &str,
) -> Result<(), ServeError> {
    match previous_width {
        Some(previous) if *previous != width => {
            return Err(ServeError::Device(format!(
                "{modality} encoder changed feature width between chunks"
            )));
        }
        None => *previous_width = Some(width),
        _ => {}
    }
    let dtype = format!("{:?}", tensor.dtype);
    if previous_dtype
        .as_ref()
        .is_some_and(|previous| previous != &dtype)
    {
        return Err(ServeError::Device(format!(
            "{modality} encoder changed feature dtype between chunks"
        )));
    }
    *previous_dtype = Some(dtype);
    Ok(())
}

/// Encode one prepared prompt segment and retain its prompt-to-feature row mapping.
pub(crate) async fn encode_prepared_media_segment_rows_with_check<F>(
    device: &mut Device,
    encoder: &Encoder,
    segment: &PreparedMediaSegment,
    mut check: F,
) -> Result<EncodedPromptMediaRows, ServeError>
where
    F: FnMut() -> Result<(), ServeError>,
{
    let atomic = segment.atomic_token_span();
    let features = segment.feature_token_span();
    if atomic.start >= features.start
        || features.start >= features.end
        || features.end >= atomic.end
    {
        return Err(ServeError::Internal(
            "prepared media token spans do not enclose a non-empty feature span".into(),
        ));
    }
    let rows = encode_processed_media_rows_with_check(device, encoder, segment.media(), &mut check)
        .await?;
    if rows.modality() != segment.modality() || rows.shape()[0] != features.len() {
        return Err(ServeError::Internal(format!(
            "prepared {:?} span has {} feature tokens but encoder returned {:?} rows with shape {:?}",
            segment.modality(),
            features.len(),
            rows.modality(),
            rows.shape()
        )));
    }
    check()?;
    Ok(EncodedPromptMediaRows {
        atomic_token_span: atomic,
        feature_token_span: features,
        rows,
    })
}
