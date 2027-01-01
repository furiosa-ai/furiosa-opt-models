//! Video decoding on the pipeline's four-chip device.
//!
//! One four-chip launch decodes each tile group. Across the 49 groups, submit the next
//! group before unpatchifying and stitching its predecessor on HBM.

mod stitch;
pub(crate) mod tiling;

use super::{occupied, replicate};
use crate::Error;
use crate::checkpoint::config::minimax_h3::Statistics;
use crate::checkpoint::transfer::{borrow, download, load_device, overwrite, replace};
use crate::checkpoint::{Delta, Host};
use crate::models::forward;
use crate::tensor::{Dtype, Tensor, device};
use furiosa_opt_kernels::Module;
use furiosa_opt_kernels::models::diffusion::minimax_h3::video::{
    HeadWidth, Parts, Patch as PixelChannels,
};
use furiosa_opt_kernels::models::diffusion::minimax_h3::{
    embeddings::{Chips, Patch as LatentPatch},
    packing::VIDEO_TOKENS,
    video,
};
use furiosa_opt_kernels::ops::attention::{flash::Span, single};
use furiosa_opt_kernels::ops::linear::split::Sides;
use furiosa_opt_kernels::ops::{
    index::gather::Gather,
    pointwise::{add::Add, multiply::Multiply},
};
use furiosa_opt_kernels::tensor::memory::Dram;
use furiosa_opt_std::prelude::*;
use furiosa_opt_std::runtime::launch;
use furiosa_opt_std::runtime::{Launched, Submitted};
use half::f16;
use std::array;
use std::sync::Arc;
use tiling::GroupIndex;
use tracing::instrument::Instrumented;
use video::Rows as DecoderRows;

type DecoderState = [video::LayerState; video::DEPTH];
type TileRows = video::Rows;
type DecoderSides = Sides<PaddedChannels>;
type DecodeWork = Submitted<Instrumented<Launched<()>>>;

axes![
    ScalarAxis = 1,
    LatentValues = 3580416,
    PackedValues = 3580416,
    PixelValues = 5505024,
    Channels = 24,
    LiveTokens = 1792,
    LiveScalars = 43008,
    TileValues = 5505024,
    Two = 2,
    PaddedChannels = 32
];

#[device(chip = 4)]
fn gather_video_latents(
    device: &mut Device,
    source: &HbmTensor<f32, Chips, m![LatentValues, ScalarAxis]>,
    offsets: &HbmTensor<i32, Chips, m![LiveScalars]>,
) -> HbmTensor<f32, Chips, m![LiveScalars, ScalarAxis]> {
    Gather.forward(device, (source, offsets))
}

#[device(chip = 4)]
fn gather_video_pixels(
    device: &mut Device,
    source: &HbmTensor<f32, Chips, m![PixelValues, ScalarAxis]>,
    offsets: &HbmTensor<i32, Chips, m![TileValues]>,
) -> HbmTensor<f32, Chips, m![TileValues, ScalarAxis]> {
    Gather.forward(device, (source, offsets))
}

/// Expand channel statistics into patchified `[token, channel, y, x]` order.
fn latent_statistics(statistics: &Statistics<{ Channels::SIZE }>) -> (Vec<f32>, Vec<f32>) {
    let mut std = Vec::with_capacity(PackedValues::SIZE);
    let mut mean = Vec::with_capacity(PackedValues::SIZE);
    for _ in 0..VIDEO_TOKENS {
        for channel in 0..Channels::SIZE {
            for _ in 0..LatentPatch::SIZE / Channels::SIZE {
                std.push(statistics.std[channel] as f32);
                mean.push(statistics.mean[channel] as f32);
            }
        }
    }
    (std, mean)
}

/// Internal component view; an exposed view additionally retains the complete pipeline owner.
pub(super) struct Decoder {
    model: video::Decoder<Chips, Dram>,
    context: Arc<video::Context>,
    stitch: Arc<stitch::Plan>,
    pack_offsets: Arc<Vec<HbmTensor<i32, Chips, m![LiveScalars]>>>,
    packed_offsets: Arc<Vec<HbmTensor<i32, Chips, m![LiveScalars]>>>,
    unpack_offsets: Arc<HbmTensor<i32, Chips, m![TileValues]>>,
    latent_std: Arc<HbmTensor<f32, Chips, m![PackedValues]>>,
    latent_mean: Arc<HbmTensor<f32, Chips, m![PackedValues]>>,
}

impl Decoder {
    /// Primes the four-chip decoder and uploads its fixed HBM packing and stitch plans.
    pub(super) fn new(
        model: video::Decoder<Chips, Dram>,
        statistics: &Statistics<24>,
        device: &mut Device,
    ) -> Result<Self, Error> {
        Loadable::<(
            &mut Device,
            &&video::Decoder<Chips, &Dram>,
            (&video::Latent, &video::LayerContext<'_>, &mut DecoderState),
        )>::load(forward, device)?;
        Loadable::<(
            &mut Device,
            &HbmTensor<f32, Chips, m![LatentValues, ScalarAxis]>,
            &HbmTensor<i32, Chips, m![LiveScalars]>,
        )>::load(gather_video_latents, device)?;
        Loadable::<(
            &mut Device,
            &HbmTensor<f32, Chips, m![PixelValues, ScalarAxis]>,
            &HbmTensor<i32, Chips, m![TileValues]>,
        )>::load(gather_video_pixels, device)?;
        let context = Arc::new(load_context(device)?);
        let pack_offsets = (0..tiling::GROUPS)
            .map(|index| {
                let group = GroupIndex::try_from(index)?;
                let values = HostTensor::<i32, m![{ Chips }, LiveScalars]>::from_vec(
                    tiling::pack_offsets(group),
                );
                load_device(&values, device)
            })
            .collect::<Result<Vec<_>, _>>()?;
        let packed_offsets = (0..tiling::GROUPS)
            .map(|index| {
                let group = GroupIndex::try_from(index)?;
                let values = HostTensor::<i32, m![{ Chips }, LiveScalars]>::from_vec(
                    tiling::packed_offsets(group),
                );
                load_device(&values, device)
            })
            .collect::<Result<Vec<_>, _>>()?;
        let unpack_offsets = replicate(HostTensor::<i32, m![TileValues]>::from_vec(
            tiling::unpack_offsets(),
        ));
        let unpack_offsets = load_device(&unpack_offsets, device)?;
        let (latent_std, latent_mean) = latent_statistics(statistics);
        let latent_std = load_device(
            &replicate(HostTensor::<f32, m![PackedValues]>::from_vec(latent_std)),
            device,
        )?;
        let latent_mean = load_device(
            &replicate(HostTensor::<f32, m![PackedValues]>::from_vec(latent_mean)),
            device,
        )?;
        let stitch = Arc::new(stitch::Plan::new(device)?);
        Ok(Self {
            model,
            context,
            stitch,
            pack_offsets: Arc::new(pack_offsets),
            packed_offsets: Arc::new(packed_offsets),
            unpack_offsets: Arc::new(unpack_offsets),
            latent_std: Arc::new(latent_std),
            latent_mean: Arc::new(latent_mean),
        })
    }

    /// Apply the pinned vLLM wrapper's `latent * std + mean` before the H3 VAE, entirely on HBM.
    pub(super) fn decoder_latent(
        &self,
        device: &mut Device,
        latent: &Tensor<device::Dram>,
    ) -> Result<Tensor<device::Dram>, Error> {
        if !latent.is_replicated()
            || latent.dtype() != Dtype::F32
            || latent.shape() != [VIDEO_TOKENS, LatentPatch::SIZE]
        {
            return Err(Error::InvalidInput(
                "video latent normalization requires replicated float32 [tokens,96]".into(),
            ));
        }
        let source: HbmTensor<f32, Chips, m![PackedValues]> =
            crate::tensor::alias(latent.buffer(), ..).map_err(Error::from)?;
        let scaled = Multiply.forward(device, (&source, &*self.latent_std));
        let shifted = Add.forward(device, (&scaled, &*self.latent_mean));
        Tensor::<device::Dram>::new(
            device,
            shifted.into_buffer(),
            vec![VIDEO_TOKENS, LatentPatch::SIZE],
            Dtype::F32,
        )
    }

    /// Decode each tile group through two reusable slots and stitch the output on HBM.
    pub(super) async fn decode(
        &self,
        device: &mut Device,
        latents: &Tensor<device::Dram>,
    ) -> Result<stitch::Output, Error> {
        if !latents.is_replicated()
            || latents.dtype() != Dtype::F32
            || latents.shape() != tiling::LATENT_SHAPE
        {
            return Err(Error::InvalidInput(
                "video decoding requires replicated float32 [1,24,37,48,84] latents".into(),
            ));
        }
        self.decode_tiles(device, latents, &self.pack_offsets).await
    }

    /// Decode canonical packed latent rows `[VIDEO_TOKENS,96]` without a host layout conversion.
    pub(super) async fn decode_packed(
        &self,
        device: &mut Device,
        latents: &Tensor<device::Dram>,
    ) -> Result<stitch::Output, Error> {
        if !latents.is_replicated()
            || latents.dtype() != Dtype::F32
            || latents.shape() != [VIDEO_TOKENS, LatentPatch::SIZE]
        {
            return Err(Error::InvalidInput(
                "video decoding requires replicated float32 [tokens,96] latents".into(),
            ));
        }
        self.decode_tiles(device, latents, &self.packed_offsets)
            .await
    }

    async fn decode_tiles(
        &self,
        device: &mut Device,
        latents: &Tensor<device::Dram>,
        offsets: &[HbmTensor<i32, Chips, m![LiveScalars]>],
    ) -> Result<stitch::Output, Error> {
        let model = borrow::<video::Decoder>(&self.model);
        let context = self.context.layer();
        let mut packing = [
            PackingBuffers::new(device).await?,
            PackingBuffers::new(device).await?,
        ];
        let mut pixels = [
            video::Pixels::<Chips>::alloc(device)?,
            video::Pixels::<Chips>::alloc(device)?,
        ];
        let mut stitch = stitch::Stitcher::new(device, Arc::clone(&self.stitch)).await?;
        let mut previous = None;
        for index in 0..tiling::GROUPS {
            let group = GroupIndex::try_from(index)?;
            let slot = index % 2;
            if let Err(error) =
                pack_latents(device, latents, &offsets[group.index()], &mut packing[slot]).await
            {
                return Err(settle_decode_after(device, previous.take(), error).await);
            }
            let mut state: DecoderState = [video::LayerState::default(); video::DEPTH];
            let args = (&packing[slot].latent, &context, &mut state);
            let work = launch(forward, (&mut *device, &&model, args))
                .output(&mut pixels[slot])
                .submit()
                .accepted();
            let work = match work {
                Ok(work) => work,
                Err(error) => {
                    return Err(
                        settle_decode_after(device, previous.take(), Error::from(error)).await,
                    );
                }
            };
            if let Some((previous_group, work)) = previous.replace((group, work)) {
                if let Err(error) = work.await {
                    return Err(
                        settle_decode_after(device, previous.take(), Error::from(error)).await,
                    );
                }
                let tile = unpatchify(device, &pixels[1 - slot], &self.unpack_offsets).await?;
                if let Err(error) = stitch.accept(device, previous_group, &tile).await {
                    return Err(settle_decode_after(device, previous.take(), error).await);
                }
            }
        }
        let (group, work) = previous.ok_or_else(|| {
            Error::Internal("the fixed H3 video profile produced no decoder groups".into())
        })?;
        if let Err(error) = work.await {
            return Err(settle_decode_after(device, None, Error::from(error)).await);
        }
        let pixels = &pixels[group.index() % 2];
        let tile = unpatchify(device, pixels, &self.unpack_offsets).await?;
        if let Err(error) = stitch.accept(device, group, &tile).await {
            return Err(settle_decode_after(device, None, error).await);
        }
        match stitch.finish() {
            Ok(output) => Ok(output),
            Err(error) => Err(settle_decode_after(device, None, error).await),
        }
    }

    /// Downloads the decoder's weights into host memory.
    pub(super) fn to_host(
        &self,
        device: &mut Device,
    ) -> Result<video::Decoder<Chips, Host>, Error> {
        download::<video::Decoder>(&self.model, device)
    }

    pub(super) fn replace(
        &self,
        delta: &video::Decoder<Chips, Delta>,
        device: &mut Device,
    ) -> Result<Self, Error> {
        Ok(Self {
            model: replace::<video::Decoder>(&self.model, delta, device)?,
            context: Arc::clone(&self.context),
            stitch: Arc::clone(&self.stitch),
            pack_offsets: Arc::clone(&self.pack_offsets),
            packed_offsets: Arc::clone(&self.packed_offsets),
            unpack_offsets: Arc::clone(&self.unpack_offsets),
            latent_std: Arc::clone(&self.latent_std),
            latent_mean: Arc::clone(&self.latent_mean),
        })
    }

    pub(super) fn overwrite(
        &mut self,
        delta: &video::Decoder<Chips, Delta>,
        device: &mut Device,
    ) -> Result<(), Error> {
        overwrite::<video::Decoder>(&mut self.model, delta, device)
    }

    /// Bytes a chip gives up for one call, or for its part of the frames if that takes more.
    pub(super) fn workspace_bytes(device: &Device) -> usize {
        let (input, pixels) = (
            video::Latent::<Chips>::size(),
            video::Pixels::<Chips>::size(),
        );
        let packed_rows = HbmTensor::<f32, Chips, m![DecoderRows, PaddedChannels]>::size();
        let frames = tiling::OUTPUT_SHAPE.into_iter().product::<usize>() * size_of::<f32>();
        occupied(
            device,
            [
                input,
                input,
                packed_rows,
                packed_rows,
                pixels,
                pixels,
                stitch::Stitcher::workspace_bytes(),
            ],
        )
        .max(occupied(device, [frames]))
    }
}

async fn settle_decode_after(
    device: &Device,
    pending: Option<(GroupIndex, DecodeWork)>,
    primary: Error,
) -> Error {
    let primary = if let Some((_, work)) = pending {
        match work.await {
            Ok(()) => primary,
            Err(drain) => Error::Internal(format!(
                "H3 video decode failed ({primary}); accepted decoder work also failed while settling ({})",
                Error::from(drain)
            )),
        }
    } else {
        primary
    };
    super::settle_device_after(device, primary).await
}

/// Two reusable decoder-input slots; each slot is safe to repack after its prior launch completes.
struct PackingBuffers {
    rows: HbmTensor<f32, Chips, m![DecoderRows, PaddedChannels]>,
    latent: video::Latent<Chips>,
}

impl PackingBuffers {
    async fn new(device: &mut Device) -> Result<Self, Error> {
        Ok(Self {
            rows: super::zeros::<f32, m![DecoderRows, PaddedChannels]>(device).await?,
            latent: unsafe {
                super::zeros::<bf16, m![DecoderRows, Parts]>(device)
                    .await?
                    .reshape()
            },
        })
    }
}

/// Gather one request's latent tile from the replicated `[1,24,37,48,84]` tensor, then split
/// each FP32 value into its exact BF16 high and residual parts on device. Padding stays zero in
/// the two pre-zeroed packing slots reused across the 49 decoder launches.
async fn pack_latents(
    device: &mut Device,
    latents: &Tensor<device::Dram>,
    offsets: &HbmTensor<i32, Chips, m![LiveScalars]>,
    buffers: &mut PackingBuffers,
) -> Result<(), Error> {
    let source: HbmTensor<f32, Chips, m![LatentValues, ScalarAxis]> =
        crate::tensor::alias(latents.buffer(), ..).map_err(Error::from)?;
    let selected = launch(gather_video_latents, (&mut *device, &source, offsets)).await?;
    let selected: HbmTensor<f32, Chips, m![LiveTokens, Channels]> = unsafe { selected.reshape() };
    let target = buffers
        .rows
        .view_mut()
        .tile::<m![PaddedChannels], { Channels::SIZE }, m![
            DecoderRows,
            PaddedChannels = { Channels::SIZE } # PaddedChannels
        ]>(0)
        .tile::<m![DecoderRows], { video::TOKENS }, m![
            DecoderRows = { video::TOKENS } # DecoderRows,
            PaddedChannels = { Channels::SIZE } # PaddedChannels
        ]>(0);
    selected.view().to_hbm_view(&mut device.tdma, target);

    let sides: HbmTensor<bf16, Chips, m![DecoderRows, DecoderSides]> =
        Sides::<PaddedChannels>::new().forward(device, &buffers.rows);
    let sides: HbmTensor<bf16, Chips, m![DecoderRows, Two, PaddedChannels]> =
        unsafe { sides.reshape() };
    for (side, destination) in [(0, 0), (1, 1), (0, 2)] {
        let source = sides
            .view()
            .tile::<m![Two], 1, m![DecoderRows, Two = 1, PaddedChannels]>(side);
        let source: HbmTensorView<'_, bf16, Chips, m![DecoderRows, PaddedChannels]> =
            unsafe { source.reshape() };
        let source = source.tile::<m![PaddedChannels], { Channels::SIZE }, m![
            DecoderRows,
            PaddedChannels = { Channels::SIZE } # PaddedChannels
        ]>(0);
        source.to_hbm_view(
            &mut device.tdma,
            buffers
                .latent
                .view_mut()
                .tile::<m![Parts], { Channels::SIZE }, m![
                    DecoderRows,
                    Parts = { Channels::SIZE } # Parts
                ]>(destination * Channels::SIZE),
        );
    }
    Ok(())
}

/// Unpatchify decoder rows into a channel-first tile through a cached HBM gather table.
async fn unpatchify(
    device: &mut Device,
    pixels: &video::Pixels<Chips>,
    offsets: &HbmTensor<i32, Chips, m![TileValues]>,
) -> Result<HbmTensor<f32, Chips, m![TileValues]>, Error> {
    let source: HbmTensor<f32, Chips, m![PixelValues, ScalarAxis]> =
        unsafe { pixels.view().alias() };
    let pixels = launch(gather_video_pixels, (&mut *device, &source, offsets)).await?;
    Ok(unsafe { pixels.reshape() })
}

/// The rotary base every checked video decoder declares.
const ROPE_THETA: f64 = 100.0;

/// Rotated pairs of each position axis.
const FREQUENCIES: usize = 8;

/// Latent frames, rows and columns of one tile.
const TIME: usize = video::TOKENS / (HEIGHT * WIDTH);
const HEIGHT: usize = 16;
const WIDTH: usize = 16;

/// Inverse frequencies `1 / ROPE_THETA^(j / 8)`, the power rounding to FP32 before the reciprocal.
fn inverse_frequencies() -> [f32; FREQUENCIES] {
    array::from_fn(|j| 1.0 / ROPE_THETA.powf(j as f64 / FREQUENCIES as f64) as f32)
}

fn load_context(device: &mut Device) -> Result<video::Context, Error> {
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
    let inverse = inverse_frequencies();
    let head = video::HeadWidth::SIZE;
    let half = head / 2;
    let mut low = vec![bf16::from_f32(0.0); TileRows::SIZE * head];
    let mut high = vec![bf16::from_f32(0.0); TileRows::SIZE * head];
    for row in 0..TileRows::SIZE {
        low[row * head..][..half].fill(bf16::from_f32(1.0));
        high[row * head + half..][..half].fill(bf16::from_f32(1.0));
        if row >= video::LIVE {
            continue;
        }
        let ids = if row < video::TOKENS {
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
    let table = |values: Vec<bf16>| HostTensor::<bf16, m![TileRows, HeadWidth]>::from_vec(values);
    let visible = (0..Span::SIZE).map(|row| bf16::from_f32(f32::from(row < video::LIVE)));
    let visible = replicate(HostTensor::<bf16, m![Span]>::from_vec(visible));
    let low = load_device(&replicate(table(low)), device)?;
    let high = load_device(&replicate(table(high)), device)?;
    let visible = load_device(&visible, device)?;
    Ok(video::Context {
        rotation: single::Rotation { low, high },
        visible,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::checkpoint::config::minimax_h3::Statistics;
    use furiosa_opt_std::prelude::bf16;

    /// The wrapper's per-channel FP32 statistics follow the `[channel, y, x]` packed patch order.
    #[test]
    fn expands_latent_statistics_in_patch_order() {
        let statistics = Statistics {
            mean: std::array::from_fn(|channel| channel as f64 + 0.25),
            std: std::array::from_fn(|channel| channel as f64 + 1.5),
        };
        let (std, mean) = latent_statistics(&statistics);
        for channel in 0..Channels::SIZE {
            for patch in 0..LatentPatch::SIZE / Channels::SIZE {
                let index = channel * (LatentPatch::SIZE / Channels::SIZE) + patch;
                assert_eq!(std[index], (channel as f64 + 1.5) as f32);
                assert_eq!(mean[index], (channel as f64 + 0.25) as f32);
            }
        }
        assert_eq!(std.len(), VIDEO_TOKENS * LatentPatch::SIZE);
        assert_eq!(mean.len(), std.len());
    }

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
        assert_eq!(inverse_frequencies().map(f32::to_bits), bits);
    }

    /// Production packing selects tile 19 from HBM and preserves high/residual lanes and padding.
    #[tokio::test(flavor = "current_thread")]
    async fn production_pack_latents_matches_tile_19_coordinate_oracle() {
        let mut device = furiosa_opt_kernels::tests::open(Topology { chips: 4, pes: 8 });
        let values: Vec<f32> = (0..LatentValues::SIZE).map(|index| index as f32).collect();
        let input = replicate(HostTensor::<f32, m![LatentValues, ScalarAxis]>::from_vec(
            values,
        ));
        let input: HbmTensor<f32, Chips, m![LatentValues, ScalarAxis]> =
            input.to_hbm(&mut device.pdma).await.unwrap();
        let input = Tensor::<device::Dram>::new(
            &device,
            input.into_buffer(),
            tiling::LATENT_SHAPE.to_vec(),
            Dtype::F32,
        )
        .unwrap();
        let group = GroupIndex::try_from(4).unwrap();
        let offsets =
            HostTensor::<i32, m![{ Chips }, LiveScalars]>::from_vec(tiling::pack_offsets(group))
                .to_hbm(&mut device.pdma)
                .await
                .unwrap();
        let mut buffers = PackingBuffers::new(&mut device).await.unwrap();

        pack_latents(&mut device, &input, &offsets, &mut buffers)
            .await
            .unwrap();
        let rows = buffers
            .rows
            .to_host::<m![{ Chips }, DecoderRows, PaddedChannels]>(&mut device.pdma)
            .await
            .unwrap()
            .into_vec();
        let latent = buffers
            .latent
            .to_host::<m![{ Chips }, DecoderRows, Parts]>(&mut device.pdma)
            .await
            .unwrap()
            .into_vec();
        assert_eq!(
            rows.len(),
            Chips::SIZE * DecoderRows::SIZE * PaddedChannels::SIZE
        );
        assert_eq!(latent.len(), Chips::SIZE * DecoderRows::SIZE * Parts::SIZE);

        // Tile 19 is chip 3 of spatial group 4: latent origin (32, 68), clip 0.
        for chip in 0..Chips::SIZE {
            let tile = 16 + chip;
            let tile_row = tile / 7;
            let tile_column = tile % 7;
            let top = [0, 10, 21, 32][tile_row];
            let left = [0, 11, 22, 33, 44, 56, 68][tile_column];
            for token in 0..DecoderRows::SIZE {
                let row_base = (chip * DecoderRows::SIZE + token) * PaddedChannels::SIZE;
                for channel in 0..PaddedChannels::SIZE {
                    let value = rows[row_base + channel];
                    let expected = if token < video::TOKENS && channel < Channels::SIZE {
                        let source_time = token / 256;
                        let source_y = top + token / 16 % 16;
                        let source_x = left + token % 16;
                        (((channel * tiling::LATENT_SHAPE[2] + source_time)
                            * tiling::LATENT_SHAPE[3]
                            + source_y)
                            * tiling::LATENT_SHAPE[4]
                            + source_x) as f32
                    } else {
                        0.0
                    };
                    assert_eq!(
                        value.to_bits(),
                        expected.to_bits(),
                        "chip {chip}, token {token}, channel {channel}"
                    );
                }
                for lane in 0..Parts::SIZE {
                    let actual = latent[(chip * DecoderRows::SIZE + token) * Parts::SIZE + lane];
                    let channel_lane = lane % Channels::SIZE;
                    let side = lane / Channels::SIZE;
                    let value = rows[row_base + channel_lane];
                    let high = bf16::from_f32(value);
                    let expected = match (token < video::TOKENS, side) {
                        (true, 0 | 2) => bf16::from_f32(value),
                        (true, 1) => bf16::from_f32(value - high.to_f32()),
                        _ => bf16::from_f32(0.0),
                    };
                    assert_eq!(actual, expected, "chip {chip}, token {token}, lane {lane}");
                }
            }
        }
    }
}
