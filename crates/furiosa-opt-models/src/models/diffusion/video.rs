//! Video decoding on the pipeline's four-chip device.
//!
//! One four-chip launch decodes each tile group. Across the 49 groups, submit the next
//! group before downloading and stitching its predecessor.

mod stitch;
pub(super) mod tiling;

use super::{occupied, replicate};
use crate::checkpoint::tree::{borrow, download, overwrite, replace};
use crate::models::forward;
use crate::tensor::block_on;
use crate::{Error, host};
use furiosa_opt_kernels::models::diffusion::minimax_h3::video_vae::{
    HeadWidth, Patch as PixelChannels, Rotation, Rows as TileRows, Span,
};
use furiosa_opt_kernels::models::diffusion::minimax_h3::{transformer::Chips, video_vae};
use furiosa_opt_kernels::tensor::memory::Dram;
use furiosa_opt_std::prelude::*;
use half::f16;
use std::array;
use std::sync::Arc;
use stitch::{Stitch, Tiling};
use tiling::{GroupIndex, Latents};

type DecoderState = [video_vae::LayerState; video_vae::DEPTH];

/// Internal component view; an exposed view additionally retains the complete pipeline owner.
pub(super) struct Decoder {
    model: video_vae::Decoder<Chips, Dram>,
    context: Arc<video_vae::Context>,
}

impl Decoder {
    /// Primes the four-chip video decoder entry and uploads tile rotation metadata on `device`.
    pub(super) fn new(
        model: video_vae::Decoder<Chips, Dram>,
        device: &mut Device,
    ) -> Result<Self, Error> {
        Loadable::<(
            &mut Device,
            &&video_vae::Decoder<Chips, &Dram>,
            (
                &video_vae::Latent,
                &video_vae::LayerContext<'_>,
                &mut DecoderState,
            ),
        )>::load(forward, device)?;
        let context = Arc::new(Self::context(device)?);
        Ok(Self { model, context })
    }

    /// Decode every tile group through two reusable slots and stitch the checked frames. Each
    /// group is submitted before its predecessor is downloaded, so the device stays busy. Returns
    /// the frames' FP32 values as bytes.
    pub(super) async fn decode(
        &self,
        device: &mut Device,
        latents: &Latents,
    ) -> Result<HostBuffer, Error> {
        let model = borrow::<video_vae::Decoder>(&self.model);
        let context = self.context.layer();
        let mut inputs = [
            video_vae::Latent::<Chips>::alloc(device)?,
            video_vae::Latent::<Chips>::alloc(device)?,
        ];
        let mut pixels = [
            video_vae::Pixels::<Chips>::alloc(device)?,
            video_vae::Pixels::<Chips>::alloc(device)?,
        ];
        let mut stitch = Stitch::new(Tiling::VIDEO)?;
        // Reuse one host pixel-group target for the complete decode.
        let mut host = HostBuffer::zero(video_vae::Pixels::<Chips>::size());
        let mut previous = None;
        for index in 0..tiling::GROUPS {
            let group = GroupIndex::try_from(index)?;
            let slot = index % 2;
            let source = latents.pack(group).into_buffer();
            source
                .to_hbm(&mut device.pdma)
                .output(&mut inputs[slot])
                .await?;
            let mut state: DecoderState = [video_vae::LayerState::default(); video_vae::DEPTH];
            let args = (&inputs[slot], &context, &mut state);
            let work = launch(forward, (&mut *device, &&model, args))
                .output(&mut pixels[slot])
                .submit()
                .accepted()?;
            if let Some((group, work)) = previous.replace((group, work)) {
                work.await?;
                Self::absorb(device, group, &pixels[1 - slot], &mut host, &mut stitch).await?;
            }
        }
        let (group, work) = previous.expect("the fixed profile contains groups");
        work.await?;
        let pixels = &pixels[group.index() % 2];
        Self::absorb(device, group, pixels, &mut host, &mut stitch).await?;
        stitch.finish()
    }

    /// Downloads the decoder's parameters into host memory.
    pub(super) fn to_host(
        &self,
        device: &mut Device,
    ) -> Result<video_vae::Decoder<Chips, host::Dram>, Error> {
        download::<video_vae::Decoder>(&self.model, device)
    }

    pub(super) fn replace(
        &self,
        delta: &video_vae::Decoder<Chips, host::Storage>,
        device: &mut Device,
    ) -> Result<Self, Error> {
        Ok(Self {
            model: replace::<video_vae::Decoder>(&self.model, delta, device)?,
            context: Arc::clone(&self.context),
        })
    }

    pub(super) fn overwrite(
        &mut self,
        delta: &video_vae::Decoder<Chips, host::Storage>,
        device: &mut Device,
    ) -> Result<(), Error> {
        overwrite::<video_vae::Decoder>(&mut self.model, delta, device)
    }

    /// Bytes a chip gives up for one call, or for its part of the frames if that takes more.
    pub(super) fn workspace_bytes(device: &Device) -> usize {
        let (input, pixels) = (
            video_vae::Latent::<Chips>::size(),
            video_vae::Pixels::<Chips>::size(),
        );
        let frames = tiling::OUTPUT_SHAPE.into_iter().product::<usize>() * size_of::<f32>();
        occupied(device, [input, input, pixels, pixels]).max(occupied(device, [frames]))
    }

    /// Stitches the rows every chip decoded for `group`, read through `host`.
    async fn absorb(
        device: &mut Device,
        group: GroupIndex,
        pixels: &video_vae::Pixels,
        host: &mut HostBuffer,
        stitch: &mut Stitch,
    ) -> Result<(), Error> {
        HbmBufferSlice::from(pixels)
            .to_host(&mut device.pdma)
            .output(&mut *host)
            .await?;
        let values = bytemuck::try_cast_slice::<u8, f32>(host)
            .map_err(|error| Error::Internal(format!("pinned video pixels: {error:?}")))?;
        stitch.accept(group, values)
    }

    /// Inverse frequencies `1 / ROPE_THETA^(j / 8)`, the power rounding to FP32 before the reciprocal.
    fn inverse_frequencies() -> [f32; FREQUENCIES] {
        array::from_fn(|j| 1.0 / ROPE_THETA.powf(j as f64 / FREQUENCIES as f64) as f32)
    }

    /// The rotation of every token of a tile and which rows hold one, a copy a chip.
    fn context(device: &mut Device) -> Result<video_vae::Context, Error> {
        const {
            assert!(TileRows::SIZE == Span::SIZE && TileRows::SIZE == 2048);
        }
        let axis = |size: usize| -> Vec<f16> {
            (0..size)
                .map(|index| {
                    let center = f16::from_f32(index as f32 + 0.5);
                    let fraction = f16::from_f32(center.to_f32() / size as f32);
                    let doubled = f16::from_f32(2.0 * fraction.to_f32());
                    f16::from_f32(doubled.to_f32() - 1.0)
                })
                .collect()
        };
        let (time, height, width) = (axis(TIME), axis(HEIGHT), axis(WIDTH));
        let inverse = Self::inverse_frequencies();
        let head = video_vae::HeadWidth::SIZE;
        let half = head / 2;
        let mut low = vec![bf16::from_f32(0.0); TileRows::SIZE * head];
        let mut high = vec![bf16::from_f32(0.0); TileRows::SIZE * head];
        for row in 0..TileRows::SIZE {
            low[row * head..][..half].fill(bf16::from_f32(1.0));
            high[row * head + half..][..half].fill(bf16::from_f32(1.0));
            if row >= video_vae::LIVE {
                continue;
            }
            let ids = if row < video_vae::TOKENS {
                [
                    time[row / (HEIGHT * WIDTH)],
                    height[row / WIDTH % HEIGHT],
                    width[row % WIDTH],
                ]
            } else {
                [f16::from_f32(0.0); 3]
            };
            for (axis, id) in ids.iter().enumerate() {
                let scaled = f16::from_f32(id.to_f32() * core::f32::consts::TAU).to_f32();
                for (j, inverse) in inverse.iter().enumerate() {
                    let angle = scaled * inverse;
                    let pair = axis * FREQUENCIES + j;
                    let (cos, sin) = (angle.cos(), angle.sin());
                    low[row * head + pair] = bf16::from_f32(cos);
                    low[row * head + half + pair] = bf16::from_f32(sin);
                    high[row * head + pair] = bf16::from_f32(-sin);
                    high[row * head + half + pair] = bf16::from_f32(cos);
                }
            }
        }
        let table =
            |values: Vec<bf16>| HostTensor::<bf16, m![TileRows, HeadWidth]>::from_vec(values);
        let visible = (0..Span::SIZE).map(|row| bf16::from_f32(f32::from(row < video_vae::LIVE)));
        let visible = replicate(HostTensor::<bf16, m![Span]>::from_vec(visible));
        let low = replicate(table(low));
        let low = block_on(low.to_hbm(&mut device.pdma).into_future())?;
        let high = replicate(table(high));
        let high = block_on(high.to_hbm(&mut device.pdma).into_future())?;
        let visible = block_on(visible.to_hbm(&mut device.pdma).into_future())?;
        Ok(video_vae::Context {
            rotation: Rotation { low, high },
            visible,
        })
    }
}

/// The rotary base every checked video decoder declares.
const ROPE_THETA: f64 = 100.0;

/// Rotated pairs of each position axis.
const FREQUENCIES: usize = 8;

/// Latent frames, rows and columns of one tile.
const TIME: usize = video_vae::TOKENS / (HEIGHT * WIDTH);
const HEIGHT: usize = 16;
const WIDTH: usize = 16;

#[cfg(test)]
mod tests {
    use super::*;

    /// Rounding the power and then its reciprocal gives the reference FP32 bits.
    #[test]
    fn derives_the_reference_frequencies() {
        let bits = [
            0x3f80_0000,
            0x3f0f_f59a,
            0x3ea1_e89b,
            0x3e36_1887,
            0x3dcc_cccd,
            0x3d66_55c2,
            0x3d01_86e3,
            0x3c91_ad39,
        ];
        assert_eq!(Decoder::inverse_frequencies().map(f32::to_bits), bits);
    }
}
