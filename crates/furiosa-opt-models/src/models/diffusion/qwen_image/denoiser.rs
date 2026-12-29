//! A request on the device: the prompt embedded once, then the transformer over the image's rows
//! at every noise level.
//!
//! Each call launches the image projection, the sixty blocks one after another and the velocity
//! head. The modulations of a step are evaluated on host before the first step
//! ([`super::host::Modulation::schedule`]) and uploaded with it.

use super::block::{
    Context, Half, Image, Joint, Modulation, Rows, Shift, Spans, Stream, TEXT_ROWS, Text,
    dual_stream, embed_image, embed_text, readout,
};
use super::host::{self, Grid, Positions};
use super::weights::{Host, Weights};
use super::{BLOCKS, CHIPS, Caption, Chips, EPSILON, HEAD, Hidden, Latent, Velocity};
use crate::ops::attention::flash::{Head, KeyCount, Span};
use crate::ops::rotary::Rotation;
use crate::tensor::memory::{Hbm, alias};
use furiosa_opt_std::prelude::*;
use furiosa_opt_std::runtime::{HbmBuffer, HostBufferSlice, launch};
use std::io;

/// A prompt's rows and the tensors every block reads with them, text padded to `N` rows.
pub struct Prompt<const N: usize> {
    context: Context,
    text: Stream<Text<N>>,
}

impl<const N: usize> Prompt<N> {
    /// Embeds `rows`, the text encoder's features of each token, for an image of `grid`.
    pub async fn new(
        device: &mut Device,
        weights: &Weights<Hbm, Host>,
        grid: Grid,
        rows: &[f32],
    ) -> io::Result<Self> {
        let invalid = |reason: String| io::Error::new(io::ErrorKind::InvalidInput, reason);
        let tokens = rows.len() / Caption::SIZE;
        if grid.rows() != Image::SIZE {
            return Err(invalid(format!(
                "{grid:?} holds {} rows, the transformer takes {}",
                grid.rows(),
                Image::SIZE
            )));
        }
        if tokens == 0 || tokens > N || rows.len() != tokens * Caption::SIZE {
            return Err(invalid(format!(
                "{} features are no 1 to {N} tokens of {}",
                rows.len(),
                Caption::SIZE
            )));
        }
        let context = context(device, grid, tokens).await?;
        let mut padded: Vec<bf16> = rows.iter().copied().map(bf16::from_f32).collect();
        padded.resize(N * Caption::SIZE, bf16::from_f32(0.0));
        let rows: Rows<bf16, Half<Text<N>>, Caption> = share(device, padded).await?;
        let text = launch(
            embed_text,
            (&mut *device, &weights.caption, &weights.text, &rows),
        )
        .await
        .map_err(io::Error::other)?;
        Ok(Self { context, text })
    }

    /// The velocity of the packed `latents` at the step `modulations` belong to.
    pub async fn velocity(
        &self,
        device: &mut Device,
        weights: &Weights<Hbm, Host>,
        modulations: &Modulations,
        latents: &[f32],
    ) -> io::Result<Vec<f32>> {
        if latents.len() != Image::SIZE * Latent::SIZE {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "{} values are no {} patches of {}",
                    latents.len(),
                    Image::SIZE,
                    Latent::SIZE
                ),
            ));
        }
        let latents: Vec<bf16> = latents.iter().copied().map(bf16::from_f32).collect();
        let latents: Rows<bf16, Half<Image>, Latent> = share(device, latents).await?;
        let mut image: Stream<Image> =
            launch(embed_image, (&mut *device, &weights.image, &latents))
                .await
                .map_err(io::Error::other)?;
        let mut text = None;
        for (layer, modulation) in weights.layers.iter().zip(&modulations.blocks) {
            let (next_image, next_text) = launch(
                dual_stream,
                (
                    &mut *device,
                    &layer.block,
                    &self.context,
                    modulation,
                    &image,
                    text.as_ref().unwrap_or(&self.text),
                ),
            )
            .await
            .map_err(io::Error::other)?;
            image = next_image;
            text = Some(next_text);
        }
        let velocity: Rows<f32, Half<Image>, Velocity> = launch(
            readout,
            (
                &mut *device,
                &weights.velocity,
                &modulations.readout,
                &self.context.epsilon,
                &image,
            ),
        )
        .await
        .map_err(io::Error::other)?;
        let velocity = velocity
            .to_host::<m![{ Chips }, { Symbol<Half<Image>> }, Velocity]>(&mut device.pdma)
            .await
            .map_err(io::Error::other)?;
        let velocity = velocity.into_vec();
        let rows = velocity.chunks_exact(Velocity::SIZE);
        Ok(rows.flat_map(|row| &row[..Latent::SIZE]).copied().collect())
    }
}

/// One step's modulations on the device.
pub struct Modulations {
    pub blocks: Vec<(Modulation, Modulation)>,
    pub readout: Shift,
}

impl Modulations {
    /// Uploads both tables whole; every vector is a view of its row.
    pub async fn upload(device: &mut Device, host: &host::Modulation) -> io::Result<Self> {
        let norms = table(device, bf16::to_buf(&host.norms)).await?;
        let gates = table(device, f32::to_buf(&host.gates)).await?;
        let shift = |row: usize| -> io::Result<Shift> {
            let bytes = Hidden::SIZE * size_of::<bf16>();
            let vector = |row: usize| alias(&norms, row * bytes..(row + 1) * bytes);
            Ok(Shift {
                shift: vector(2 * row)?,
                scale: vector(2 * row + 1)?,
            })
        };
        let gate = |row: usize| {
            let bytes = Hidden::SIZE * size_of::<f32>();
            alias(&gates, row * bytes..(row + 1) * bytes)
        };
        let stream = |stream: usize| -> io::Result<Modulation> {
            Ok(Modulation {
                attention: shift(2 * stream)?,
                attention_gate: gate(2 * stream)?,
                forward: shift(2 * stream + 1)?,
                forward_gate: gate(2 * stream + 1)?,
            })
        };
        Ok(Self {
            blocks: (0..BLOCKS)
                .map(|block| Ok((stream(2 * block)?, stream(2 * block + 1)?)))
                .collect::<io::Result<_>>()?,
            readout: shift(4 * BLOCKS)?,
        })
    }
}

/// What every block reads beside its weights, for `tokens` prompt tokens over an image of `grid`.
pub async fn context(device: &mut Device, grid: Grid, tokens: usize) -> io::Result<Context> {
    let positions = Positions::new(grid, tokens, TEXT_ROWS);
    debug_assert_eq!(positions.low.len(), Joint::SIZE * HEAD);
    let keys = Image::SIZE + tokens;
    let visible: Vec<bf16> = (0..Spans::SIZE * Span::SIZE)
        .map(|key| bf16::from_f32(if key < keys { 1.0 } else { 0.0 }))
        .collect();
    Ok(Context {
        rotation: Rotation {
            low: replicate::<_, m![Joint, Head]>(device, &positions.low).await?,
            high: replicate::<_, m![Joint, Head]>(device, &positions.high).await?,
        },
        visible: replicate(device, &visible).await?,
        keys: KeyCount::upload(device, keys).await?,
        epsilon: replicate(device, &[f32::from_bits(EPSILON as u32)]).await?,
    })
}

/// `values` on every chip.
pub async fn replicate<D: MaterializableScalar, S: M + 'static>(
    device: &mut Device,
    values: &[D],
) -> io::Result<HbmTensor<D, Chips, S>> {
    HostTensor::<D, S>::from_vec(values.to_vec())
        .to_hbm::<Chips, S>(&mut device.pdma)
        .await
        .map_err(io::Error::other)
}

/// `values` split over the chips, an equal run on each, in chip order.
pub async fn share<D: MaterializableScalar, S: M + 'static>(
    device: &mut Device,
    values: Vec<D>,
) -> io::Result<HbmTensor<D, Chips, S>> {
    HostTensor::<D, m![{ Chips }, { S }]>::from_vec(values)
        .to_hbm::<Chips, S>(&mut device.pdma)
        .await
        .map_err(io::Error::other)
}

/// `bytes` on every chip.
async fn table(device: &mut Device, bytes: Vec<u8>) -> io::Result<HbmBuffer> {
    let mut buffer = HbmBuffer::alloc(device, bytes.len()).map_err(io::Error::other)?;
    let bytes = bytes.repeat(CHIPS);
    let target = buffer.slice_mut(.., ..).map_err(io::Error::other)?;
    device
        .pdma
        .to_hbm([(HostBufferSlice::from(&bytes[..]), target)])
        .await
        .map_err(io::Error::other)?;
    Ok(buffer)
}
