//! Serve a vision-language model's media encoder: a call turns images, video frames or audio into
//! rows of the language model's width, which a framework places at the media's placeholder tokens.
//!
//! - An [`Image`] is merged patches in HBM, one row each, with each patch's (x, y) position in its
//!   frame; the frames of a video are one image each, or one image of all their patches.
//! - [`Audio`] is frames of samples in HBM, one row each.
//! - A framework serves every media encoder as an [`Encoder`], one object whatever its model: a call
//!   packs its items into launches of a few compiled row counts and returns each item's rows in
//!   order, a view of its launch's rows, once the device accepted the launches.

mod gemma4_unified;

use crate::Submission;
use crate::decoder::{HbmTensor, Rows};
use furiosa_opt_std::prelude::{Device, HbmBuffer, HostBufferSlice, M, bf16};
use std::io;
use std::pin::Pin;

/// An image or a video's frames as a processor gives them: merged patches in HBM, one row each,
/// and each patch's (x, y) position in its frame.
pub struct Image {
    patches: HbmBuffer,
    positions: Vec<[i32; 2]>,
}

impl Image {
    /// Upload finite row-major RGB patch values, one row per position, as BF16 HBM input.
    pub async fn from_patch_values(
        device: &mut Device,
        values: &[f32],
        positions: Vec<[i32; 2]>,
    ) -> io::Result<Self> {
        if positions.is_empty() || values.len() % positions.len() != 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "image patches need non-empty positions and an equal-width row for each position",
            ));
        }
        let patches = upload_bf16(device, values).await?;
        Self::new(patches, positions)
    }

    /// The patches stored from the start of `patches`, one for each of `positions`; refuses a
    /// negative position, as a processor's padding patches are not an image's.
    pub fn new(patches: HbmBuffer, positions: Vec<[i32; 2]>) -> io::Result<Self> {
        if positions.iter().flatten().any(|&coordinate| coordinate < 0) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "a patch position is negative: pass the image's valid patches only",
            ));
        }
        Ok(Self { patches, positions })
    }

    /// The image's patches, of the width `Row` maps.
    fn patches<Row: M>(&self) -> io::Result<Rows<bf16, Row>> {
        rows(&self.patches, self.positions.len())
    }
}

/// Audio as a processor gives it: frames of samples in HBM, one row each.
pub struct Audio {
    frames: HbmBuffer,
    count: usize,
}

impl Audio {
    /// Upload finite 640-sample waveform frames as BF16 HBM input.
    pub async fn from_sample_frames(device: &mut Device, values: &[f32]) -> io::Result<Self> {
        const SAMPLES_PER_FRAME: usize = 640;
        if values.is_empty() || !values.len().is_multiple_of(SAMPLES_PER_FRAME) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "audio input must contain non-empty 640-sample frames",
            ));
        }
        let frames = upload_bf16(device, values).await?;
        Ok(Self::new(frames, values.len() / SAMPLES_PER_FRAME))
    }

    /// The first `count` frames stored from the start of `frames`.
    pub fn new(frames: HbmBuffer, count: usize) -> Self {
        Self { frames, count }
    }

    /// The clip's frames, of the width `Row` maps.
    fn frames<Row: M>(&self) -> io::Result<Rows<bf16, Row>> {
        rows(&self.frames, self.count)
    }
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

/// The first `count` rows of `buffer`, refused unless the buffer holds exactly them.
fn rows<Row: M>(buffer: &HbmBuffer, count: usize) -> io::Result<Rows<bf16, Row>> {
    if buffer.size() != count * Rows::<bf16, Row>::bytes() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!(
                "{} bytes do not hold {count} rows of {} BF16 values",
                buffer.size(),
                Row::SIZE
            ),
        ));
    }
    Rows::new(buffer, 0..count)
}

/// A vision-language model's media encoder as a framework serves it, one object whatever its
/// model: each item's rows of the language model's input, `[rows, width]` BF16.
pub trait Encoder: Send + Sync {
    /// Maximum number of patch or audio-frame rows accepted by one encoder call.
    fn max_rows(&self) -> usize;

    /// Submit each of `images`' rows, one a patch, in order. Keep the returned completion alive
    /// through `ended()`; it retains input and output buffers until device work ends.
    fn vision_tracked<'a>(
        &'a self,
        device: &'a mut Device,
        images: &'a [Image],
    ) -> Pin<Box<dyn Future<Output = io::Result<Submission<Vec<HbmTensor>>>> + Send + 'a>>;

    /// Each of `images`' rows, one a patch, in order; waits for device completion before return.
    fn vision<'a>(
        &'a self,
        device: &'a mut Device,
        images: &'a [Image],
    ) -> Pin<Box<dyn Future<Output = io::Result<Vec<HbmTensor>>> + Send + 'a>> {
        Box::pin(async move {
            let submission = self.vision_tracked(device, images).await?;
            submission
                .completion
                .ended()
                .await
                .map_err(io::Error::other)?;
            Ok(submission.output)
        })
    }

    /// Submit each of `clips`' rows, one a frame, in order. Keep the returned completion alive
    /// through `ended()`; it retains input and output buffers until device work ends.
    fn audio_tracked<'a>(
        &'a self,
        device: &'a mut Device,
        clips: &'a [Audio],
    ) -> Pin<Box<dyn Future<Output = io::Result<Submission<Vec<HbmTensor>>>> + Send + 'a>>;

    /// Each of `clips`' rows, one a frame, in order; waits for device completion before return.
    fn audio<'a>(
        &'a self,
        device: &'a mut Device,
        clips: &'a [Audio],
    ) -> Pin<Box<dyn Future<Output = io::Result<Vec<HbmTensor>>> + Send + 'a>> {
        Box::pin(async move {
            let submission = self.audio_tracked(device, clips).await?;
            submission
                .completion
                .ended()
                .await
                .map_err(io::Error::other)?;
            Ok(submission.output)
        })
    }
}

/// The launches of a call of items of `rows` rows each, in order: consecutive items whose rows fit
/// in `limit`, refusing an item larger than that.
fn launches(rows: impl IntoIterator<Item = usize>, limit: usize) -> io::Result<Vec<Vec<usize>>> {
    let packed = rows.into_iter().enumerate().try_fold(
        Vec::<(usize, Vec<usize>)>::new(),
        |mut launches, (item, count)| {
            if count > limit {
                return Err(io::Error::new(
                    io::ErrorKind::Unsupported,
                    format!("item {item} holds {count} rows; a launch takes at most {limit}"),
                ));
            }
            match launches.last_mut() {
                Some((filled, items)) if *filled + count <= limit => {
                    *filled += count;
                    items.push(item);
                }
                _ => launches.push((count, vec![item])),
            }
            Ok(launches)
        },
    )?;
    Ok(packed.into_iter().map(|(_, items)| items).collect())
}
