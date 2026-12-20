//! Bring the sampler's FP32 patch rows to the VAE without a host latent transfer.
//!
//! One whole TDMA gather joins the video in chip order. Each frame then uses a per-band
//! address table to read its live pixels directly from the joined patches.

use super::super::{Chips, PATCH, denoiser::readout::PatchValues, sampling::Latent as PatchLatent};
use super::geometry::{CHIP_COUNT, Geometry, LATENT_HEIGHT, LATENT_WIDTH, Latent};
use super::input::Input;
use super::{LATENT_CHANNELS, LatentChannels as Channels};
use crate::Op;
use crate::ops::collective::{AllGather, Pieces};
use crate::tensor::memory::alias;
use crate::tensor::parallel::Parallel;
use furiosa_opt_std::prelude::*;
use std::{io, mem::size_of};

/// One latent frame's byte offsets into the corresponding sampler output.
#[derive(DeviceSend)]
pub struct FrameOffsets<const F: usize>(HbmTensor<i32, Chips, m![Latent]>);

impl<const F: usize> FrameOffsets<F> {
    /// Upload the whole table once and lend each frame its contiguous band on every chip.
    pub async fn upload(device: &mut Device) -> io::Result<Vec<Self>> {
        const {
            assert!(LocalPatches::<F>::SIZE <= i32::MAX as usize / PATCH_BYTES / CHIP_COUNT);
            assert!(PATCH[0] == 1 && PATCH_HEIGHT == 2 && PATCH_WIDTH == 2);
            assert!(LATENT_HEIGHT.is_multiple_of(PATCH_HEIGHT));
            assert!(LATENT_WIDTH.is_multiple_of(PATCH_WIDTH));
            assert!(LATENT_CHANNELS == 16 && PatchValues::SIZE == PATCH_PIXELS * LATENT_CHANNELS);
        }

        let depth = LocalPatches::<F>::DEPTH;
        let zero = (JoinedRows::<F>::SIZE - 1) * PATCH_BYTES;
        let mut offsets = Vec::with_capacity(CHIP_COUNT * depth * Latent::SIZE);
        for chip in 0..CHIP_COUNT {
            for frame in 0..depth {
                for row in 0..Latent::SIZE {
                    let offset = if row < Latent::LIVE {
                        let pixel = chip * Latent::LIVE + row;
                        let y = pixel / LATENT_WIDTH;
                        let x = pixel % LATENT_WIDTH;
                        let patch = frame * PATCHES_PER_FRAME
                            + y / PATCH_HEIGHT * PATCHES_ACROSS
                            + x / PATCH_WIDTH;
                        let within = y % PATCH_HEIGHT * PATCH_WIDTH + x % PATCH_WIDTH;
                        patch * PATCH_BYTES + within * PIXEL_BYTES
                    } else {
                        zero
                    };
                    // The offset plan checked the entire joined byte extent.
                    offsets.push(offset as i32);
                }
            }
        }
        let table: HbmTensor<i32, Chips, m![{ Symbol<Depth<F>> }, Latent]> =
            HostTensor::<i32, m![{ Chips }, { Symbol<Depth<F>> }, Latent]>::from_vec(offsets)
                .to_hbm(&mut device.pdma)
                .await
                .map_err(io::Error::other)?;
        let table = table.into_buffer();
        let stride = Latent::SIZE * size_of::<i32>();
        (0..depth)
            .map(|frame| {
                let start = frame * stride;
                alias(&table, start..start + stride).map(Self)
            })
            .collect()
    }
}

/// Gather the final sampler latent in chip order and initialize its padding source.
#[derive(DeviceSend)]
pub struct JoinPatches;

impl<const F: usize> Op<&PatchLatent<LocalPatches<F>>> for JoinPatches {
    type Output = Joined<F>;

    fn forward(&self, device: &mut Device, patches: &PatchLatent<LocalPatches<F>>) -> Self::Output {
        let mut joined = AllGather::<Parallel<CHIP_COUNT>>::default().forward(device, patches);
        let mut zero = DmTensor::<f32, Chips, m![1 # 2], m![1 # 256], m![PatchValues]>::new();
        zero.view_mut().memset(0.0, &mut device.sub);
        zero.view().to_hbm_view(
            &mut device.tdma,
            joined.view_mut().tile::<JoinedAxis<F>, 1, m![
                { JoinedAxis<F> } = 1 #{!} ({ JoinedAxis<F> }), PatchValues
            ]>(JoinedRows::<F>::SIZE - 1),
        );
        joined
    }
}

/// Gather one frame's pixels into the caller's reusable input buffer.
#[derive(DeviceSend)]
pub struct UnpackFrame;

impl<const F: usize> crate::Module<&Joined<F>, &FrameOffsets<F>, &mut Input> for UnpackFrame {
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        offsets: &FrameOffsets<F>,
        target: &mut Input,
        joined: &Joined<F>,
    ) {
        const {
            assert!(Latent::SIZE.is_multiple_of(8) && Latent::SIZE / 8 <= 256);
        }
        // SAFETY: splitting the patch's [dy, dx, channel] into four consecutive pixels changes
        // neither their addresses nor the chip placement.
        let pixels = unsafe {
            joined
                .view()
                .reshape::<Chips, m![{ Symbol<PatchPixels<F>> }, Channels]>()
        };

        // Stage eight contiguous destination pixels per slice, a 512-byte HBM write.
        let band: DmTensor<f32, Chips, m![1 # 2], m![Latent / 8 # 256], m![Latent % 8, Channels]> =
            pixels
                .gather::<m![{ Symbol<PatchPixels<F>> }], m![Channels]>()
                .by_byte_offsets::<m![Latent]>(&offsets.0)
                .to_dm(&mut device.tdma);
        band.view().to_hbm_view(&mut device.tdma, target.view_mut());
    }
}

const PATCH_HEIGHT: usize = PATCH[1];
const PATCH_WIDTH: usize = PATCH[2];
const PATCHES_ACROSS: usize = LATENT_WIDTH / PATCH_WIDTH;
const PATCHES_PER_FRAME: usize = LATENT_HEIGHT / PATCH_HEIGHT * PATCHES_ACROSS;
const PATCH_PIXELS: usize = PATCH_HEIGHT * PATCH_WIDTH;
const PATCH_BYTES: usize = PatchValues::SIZE * size_of::<f32>();
const PIXEL_BYTES: usize = LATENT_CHANNELS * size_of::<f32>();

type JoinedRows<const F: usize> = Pieces<LocalPatches<F>, CHIP_COUNT>;
type JoinedAxis<const F: usize> = Symbol<JoinedRows<F>>;
type Joined<const F: usize> = HbmTensor<f32, Chips, m![{ JoinedAxis<F> }, PatchValues]>;

/// Each chip owns consecutive video patches, rounded up to the row projection tile.
#[derive(Clone, Debug)]
pub struct LocalPatches<const FRAMES: usize>;

impl<const F: usize> LocalPatches<F> {
    /// Number of frames in the causally downsampled latent.
    pub const DEPTH: usize = {
        assert!(F == 9 || F == 81);
        1 + (F - 1) / 4
    };
}

impl<const F: usize> AxisName for LocalPatches<F> {
    const NAME: Ident = Ident::new("WanLocal");
    const SIZE: usize = {
        let rows = local_rows(Self::DEPTH);
        // JoinPatches reserves the last padded patch as the source of zeros.
        assert!(rows * CHIP_COUNT > Self::DEPTH * PATCHES_PER_FRAME);
        rows
    };
}

/// The full joined patch allocation viewed as a table of contiguous channel vectors.
#[derive(Clone, Debug)]
struct PatchPixels<const F: usize>;

impl<const F: usize> AxisName for PatchPixels<F> {
    const NAME: Ident = Ident::new("PatchPixels");
    const SIZE: usize = JoinedRows::<F>::SIZE * PATCH_PIXELS;
}

#[derive(Clone, Debug)]
struct Depth<const F: usize>;

impl<const F: usize> AxisName for Depth<F> {
    const NAME: Ident = Ident::new("LatentFrames");
    const SIZE: usize = LocalPatches::<F>::DEPTH;
}

const fn local_rows(depth: usize) -> usize {
    const ROW_TILE: usize = 256;
    (depth * PATCHES_PER_FRAME).div_ceil(CHIP_COUNT * ROW_TILE) * ROW_TILE
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::diffusion::wan::denoiser::stages::PatchGrid;
    use crate::tests::{DEVICE, four};

    #[tokio::test(flavor = "current_thread")]
    async fn unpacks_sampler_patches_into_ordered_zero_padded_bands() {
        let _lease = DEVICE.lock().await;
        let mut device = crate::tests::open(Topology { chips: 4, pes: 8 });
        check::<9>(&mut device).await;
        check::<81>(&mut device).await;
    }

    async fn check<const F: usize>(device: &mut Device) {
        let depth = (F - 1) / 4 + 1;
        const PIXELS: usize = LATENT_HEIGHT * LATENT_WIDTH;
        const BAND: usize = PIXELS / CHIP_COUNT;

        // One-based [channel, frame, y, x] indices are distinct and exact in FP32.
        let latent: Vec<_> = (1..=LATENT_CHANNELS * depth * PIXELS)
            .map(|i| i as f32)
            .collect();
        let grid = PatchGrid::<LocalPatches<F>>::new([depth, LATENT_HEIGHT, LATENT_WIDTH]).unwrap();
        let mut packed = grid.pack(&latent).unwrap().into_vec();
        packed[latent.len()..].fill(f32::NAN);
        let host =
            HostTensor::<f32, m![{ Chips }, { Symbol<LocalPatches<F>> }, PatchValues]>::from_vec(
                packed,
            );
        let patches: PatchLatent<LocalPatches<F>> = host.to_hbm(&mut device.pdma).await.unwrap();
        let offsets = FrameOffsets::<F>::upload(device).await.unwrap();
        assert_eq!(offsets.len(), depth);
        let joined = device
            .launch(four, (&JoinPatches, (), &mut (), &patches))
            .await
            .unwrap();
        let mut input = Input::alloc(device).unwrap();
        for (frame, table) in offsets.into_iter().enumerate() {
            device
                .launch(four, (&UnpackFrame, &table, &mut input, &joined))
                .await
                .unwrap();
            let values = input
                .to_host::<m![{ Chips }, Latent, Channels]>(&mut device.pdma)
                .await
                .unwrap()
                .into_vec();
            let bands = values.chunks_exact(Latent::SIZE * LATENT_CHANNELS);
            for (chip, band) in bands.enumerate() {
                let (live, padding) = band.split_at(BAND * LATENT_CHANNELS);
                for (i, &got) in live.iter().enumerate() {
                    let channel = i % LATENT_CHANNELS;
                    let pixel = chip * BAND + i / LATENT_CHANNELS;
                    let expected = latent[(channel * depth + frame) * PIXELS + pixel];
                    assert_eq!(
                        got, expected,
                        "frame {frame}, pixel {pixel}, channel {channel}"
                    );
                }
                assert!(
                    padding.iter().all(|&x| x == 0.0),
                    "frame {frame}, chip {chip}"
                );
            }
        }
    }
}
