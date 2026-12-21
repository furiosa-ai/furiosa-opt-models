//! Borrowed decoder modules and request-local causal history.

use super::super::Chips;
use super::attention::{self, Attend, Attention, Mask};
use super::convolution::{CausalHistory, History, Kernel, Projection, causal, spatial, temporal};
use super::geometry::{Apron, Geometry, Latent, Neighborhood, Output, Tile, Up1, Up2};
use super::input::{Denormalize, Input};
use super::normalization::Activated;
use super::residual::{Bridge, Cache, Same, Work};
use super::{C16, C96, C192, C384, C768, Channels, Frame, Pixel, RgbFrame, Rgbx};
use crate::Op;
use crate::load::{Context, Load, LoadError};
use crate::ops::pointwise::clamp::Clamp;
use crate::tensor::scalar::F32;
use furiosa_opt_std::prelude::*;

/// The decoder and its input projection share the VAE checkpoint prefix.
#[derive(Load)]
pub(super) struct Weights {
    post_quant_conv: Projection<C16, C16>,
    decoder: Decoder,
}

#[derive(Load)]
struct Decoder {
    conv_in: Kernel<C16, C384, 32>,
    #[load(rename = "mid_block.resnets")]
    mid: [Same<C384>; 2],
    #[load(rename = "mid_block.attentions.0")]
    mid_attention: Attention,
    #[load(rename = "up_blocks.0.resnets")]
    up0: [Same<C384>; 3],
    #[load(rename = "up_blocks.0.upsamplers.0")]
    first: Upsample,
    #[load(rename = "up_blocks.1.resnets.0")]
    up1_bridge: Bridge,
    #[load(rename = "up_blocks.1.resnets.1")]
    up1_first: Same<C384>,
    #[load(rename = "up_blocks.1.resnets.2")]
    up1_second: Same<C384>,
    #[load(rename = "up_blocks.1.upsamplers.0")]
    second: Upsample,
    #[load(rename = "up_blocks.2.resnets")]
    up2: [Same<C192>; 3],
    #[load(rename = "up_blocks.2.upsamplers.0.resample.1")]
    spatial2: Kernel<C192, C96, 16>,
    #[load(rename = "up_blocks.3.resnets")]
    up3: [Same<C96>; 3],
    norm_out: Activated<C96>,
    conv_out: Kernel<C96, Pixel, 32>,
}

/// The first two upsamplers double both time and space.
#[derive(Load)]
struct Upsample {
    time_conv: Kernel<C384, C768, 4>,
    #[load(rename = "resample.1")]
    spatial: Kernel<C384, C192, 16>,
}

pub(super) struct GeometryTables {
    latent: Neighborhood<Latent, Latent, C16>,
    mid: Neighborhood<Latent, Latent, C384>,
    attention: Mask,
    spatial0: Neighborhood<Up1, Latent, C384>,
    up1_input: Neighborhood<Up1, Up1, C192>,
    up1: Neighborhood<Up1, Up1, C384>,
    spatial1: Neighborhood<Up2, Up1, C384>,
    up2: Neighborhood<Up2, Up2, C192>,
    spatial2: Neighborhood<Output, Up2, C192>,
    output: Neighborhood<Output, Output, C96>,
}

impl GeometryTables {
    pub(super) fn load(cx: &mut Context<'_>) -> Result<Self, LoadError> {
        Ok(Self {
            latent: Neighborhood::load(cx, 1)?,
            mid: Neighborhood::load(cx, 1)?,
            attention: attention::load_mask(cx)?,
            spatial0: Neighborhood::load(cx, 2)?,
            up1_input: Neighborhood::load(cx, 1)?,
            up1: Neighborhood::load(cx, 1)?,
            spatial1: Neighborhood::load(cx, 2)?,
            up2: Neighborhood::load(cx, 1)?,
            spatial2: Neighborhood::load(cx, 2)?,
            output: Neighborhood::load(cx, 1)?,
        })
    }
}

/// Two-frame causal histories and reusable apron storage for a single decoder request.
#[derive(DeviceSend)]
pub struct State {
    pub entry: CausalHistory<Latent, C16>,
    pub mid_first: Cache<Latent, C384, C384>,
    pub mid_second: Cache<Latent, C384, C384>,
    pub up0: [Cache<Latent, C384, C384>; 3],
    pub time0: History<Latent, C384>,
    pub up1_bridge: Cache<Up1, C192, C384>,
    pub up1: [Cache<Up1, C384, C384>; 2],
    pub time1: History<Up1, C384>,
    pub up2: [Cache<Up2, C192, C192>; 3],
    pub up3: [Cache<Output, C96, C96>; 3],
    pub head: CausalHistory<Output, C96>,
    // Retired history owners rotate into these stage-local workspaces. Spatial-only
    // convolutions borrow an idle apron of the appropriate input shape.
    pub entry_work: Apron<Latent, C16>,
    pub latent_work: Work<Latent, C384, C384>,
    pub bridge_work: Work<Up1, C192, C384>,
    pub up1_work: Work<Up1, C384, C384>,
    pub up2_work: Work<Up2, C192, C192>,
    pub output_work: Work<Output, C96, C96>,
}

impl State {
    /// Allocate distinct histories and workspace for the decoder stages.
    pub fn alloc(device: &Device) -> Result<Self, furiosa_opt_std::Error> {
        Ok(Self {
            entry: CausalHistory::alloc(device)?,
            mid_first: Cache::alloc(device)?,
            mid_second: Cache::alloc(device)?,
            up0: [
                Cache::alloc(device)?,
                Cache::alloc(device)?,
                Cache::alloc(device)?,
            ],
            time0: History::alloc(device)?,
            up1_bridge: Cache::alloc(device)?,
            up1: [Cache::alloc(device)?, Cache::alloc(device)?],
            time1: History::alloc(device)?,
            up2: [
                Cache::alloc(device)?,
                Cache::alloc(device)?,
                Cache::alloc(device)?,
            ],
            up3: [
                Cache::alloc(device)?,
                Cache::alloc(device)?,
                Cache::alloc(device)?,
            ],
            head: CausalHistory::alloc(device)?,
            entry_work: Apron::alloc(device)?,
            latent_work: Work::alloc(device)?,
            bridge_work: Work::alloc(device)?,
            up1_work: Work::alloc(device)?,
            up2_work: Work::alloc(device)?,
            output_work: Work::alloc(device)?,
        })
    }
}

/// Latent-resolution decoder features, between the early and middle stages.
pub type EarlyFrame = Frame<Latent, C384>;
/// Spatially upsampled features, between the middle and late stages.
pub type MiddleFrame = Frame<Up1, C384>;

/// The borrowed stage modules of a single loaded decoder, in traversal order.
pub struct Stages<'a> {
    pub entry: Entry<'a>,
    pub mid_first: ResidualStage<'a, Latent, C384>,
    pub mid_attention: Attend<'a>,
    pub mid_second: ResidualStage<'a, Latent, C384>,
    pub up0: [ResidualStage<'a, Latent, C384>; 3],
    pub time0: Temporal<'a>,
    pub spatial0: Spatial<'a, Up1, Latent, C384, C192>,
    pub up1_bridge: BridgeStage<'a>,
    pub up1: [ResidualStage<'a, Up1, C384>; 2],
    pub time1: Temporal<'a>,
    pub spatial1: Spatial<'a, Up2, Up1, C384, C192>,
    pub up2: [ResidualStage<'a, Up2, C192>; 3],
    pub spatial2: Spatial<'a, Output, Up2, C192, C96>,
    pub up3: [ResidualStage<'a, Output, C96>; 3],
    pub head: Head<'a>,
}

impl<'a> Stages<'a> {
    pub(super) fn new(
        weights: &'a Weights,
        geometry: &'a GeometryTables,
        scale: &'a Denormalize,
    ) -> Self {
        let Weights {
            post_quant_conv,
            decoder,
        } = weights;
        Self {
            entry: Entry {
                scale,
                post_quant: post_quant_conv,
                weights: &decoder.conv_in,
                locations: &geometry.latent,
            },
            mid_first: ResidualStage(&decoder.mid[0], &geometry.mid),
            mid_attention: Attend(&decoder.mid_attention, &geometry.attention),
            mid_second: ResidualStage(&decoder.mid[1], &geometry.mid),
            up0: std::array::from_fn(|layer| ResidualStage(&decoder.up0[layer], &geometry.mid)),
            time0: Temporal(&decoder.first.time_conv),
            spatial0: Spatial(&decoder.first.spatial, &geometry.spatial0),
            up1_bridge: BridgeStage(&decoder.up1_bridge, &geometry.up1_input, &geometry.up1),
            up1: [&decoder.up1_first, &decoder.up1_second]
                .map(|block| ResidualStage(block, &geometry.up1)),
            time1: Temporal(&decoder.second.time_conv),
            spatial1: Spatial(&decoder.second.spatial, &geometry.spatial1),
            up2: std::array::from_fn(|layer| ResidualStage(&decoder.up2[layer], &geometry.up2)),
            spatial2: Spatial(&decoder.spatial2, &geometry.spatial2),
            up3: std::array::from_fn(|layer| ResidualStage(&decoder.up3[layer], &geometry.output)),
            head: Head(&decoder.norm_out, &decoder.conv_out, &geometry.output),
        }
    }
}

/// Clear all causal histories before decoding the first chunk.
#[derive(DeviceSend)]
pub struct Initialize;

impl<E> crate::Module<(), E, &mut State> for Initialize {
    type Output = ();

    fn forward(&self, device: &mut Device, _: E, cache: &mut State, _: ()) {
        cache.entry.clear(device);
        cache.mid_first.clear(device);
        cache.mid_second.clear(device);
        cache.time0.clear(device);
        cache.up1_bridge.clear(device);
        cache.time1.clear(device);
        cache.head.clear(device);
        #[unroll]
        for i in 0..3 {
            cache.up0[i].clear(device);
            cache.up2[i].clear(device);
            cache.up3[i].clear(device);
        }
        cache.up1[0].clear(device);
        cache.up1[1].clear(device);
    }
}

/// Denormalize the latent, then run the two input projections.
#[derive(DeviceSend)]
pub struct Entry<'a> {
    scale: &'a Denormalize,
    post_quant: &'a Projection<C16, C16>,
    weights: &'a Kernel<C16, C384, 32>,
    locations: &'a Neighborhood<Latent, Latent, C16>,
}

impl crate::Module<&Input, &CausalHistory<Latent, C16>, &mut Apron<Latent, C16>> for Entry<'_> {
    type Output = EarlyFrame;

    fn forward(
        &self,
        device: &mut Device,
        cache: &CausalHistory<Latent, C16>,
        work: &mut Apron<Latent, C16>,
        input: &Input,
    ) -> Self::Output {
        let scaled = Op::forward(self.scale, device, input);
        let quantized = Op::forward(self.post_quant, device, &scaled);
        causal(
            device,
            self.weights,
            self.locations,
            cache,
            work,
            &quantized,
        )
    }
}

/// A residual block that keeps the same feature width and spatial band.
#[derive(DeviceSend)]
pub struct ResidualStage<'a, R: Geometry, C: Channels>(&'a Same<C>, &'a Neighborhood<R, R, C>);

impl<R: Geometry, C: Channels> crate::Module<&Frame<R, C>, &Cache<R, C, C>, &mut Work<R, C, C>>
    for ResidualStage<'_, R, C>
{
    type Output = Frame<R, C>;

    fn forward(
        &self,
        device: &mut Device,
        cache: &Cache<R, C, C>,
        work: &mut Work<R, C, C>,
        input: &Frame<R, C>,
    ) -> Self::Output {
        self.0.run(device, input, cache, work, (self.1, self.1))
    }
}

/// Spatial upsampling over the output grid's neighborhood table.
#[derive(DeviceSend)]
pub struct Spatial<'a, R: Geometry, S: Geometry, I: Channels, O: Channels>(
    &'a Kernel<I, O, 16>,
    &'a Neighborhood<R, S, I>,
);

impl<R: Geometry, S: Geometry, I: Channels, O: Channels>
    crate::Module<&Frame<S, I>, (), &mut Apron<S, I>> for Spatial<'_, R, S, I, O>
{
    type Output = Frame<R, O>;

    fn forward(
        &self,
        device: &mut Device,
        _: (),
        work: &mut Apron<S, I>,
        input: &Frame<S, I>,
    ) -> Self::Output {
        spatial(device, self.0, self.1, work, input)
    }
}

/// The first upsampled residual block changes channel width.
#[derive(DeviceSend)]
pub struct BridgeStage<'a>(
    &'a Bridge,
    &'a Neighborhood<Up1, Up1, C192>,
    &'a Neighborhood<Up1, Up1, C384>,
);

impl crate::Module<&Frame<Up1, C192>, &Cache<Up1, C192, C384>, &mut Work<Up1, C192, C384>>
    for BridgeStage<'_>
{
    type Output = MiddleFrame;

    fn forward(
        &self,
        device: &mut Device,
        cache: &Cache<Up1, C192, C384>,
        work: &mut Work<Up1, C192, C384>,
        input: &Frame<Up1, C192>,
    ) -> Self::Output {
        self.0.run(device, input, cache, work, (self.1, self.2))
    }
}

/// Temporal upsampling returns the two frames in phase order.
#[derive(DeviceSend)]
pub struct Temporal<'a>(&'a Kernel<C384, C768, 4>);

impl<R: Geometry> crate::Module<&Frame<R, C384>, (), &mut History<R, C384>> for Temporal<'_> {
    type Output = (Frame<R, C384>, Frame<R, C384>);

    fn forward(
        &self,
        device: &mut Device,
        _: (),
        cache: &mut History<R, C384>,
        input: &Frame<R, C384>,
    ) -> Self::Output {
        let phases = temporal(device, self.0, cache, input);
        split_phases(device, &phases)
    }
}

/// Normalize, project to RGB and clamp the output.
#[derive(DeviceSend)]
pub struct Head<'a>(
    &'a Activated<C96>,
    &'a Kernel<C96, Pixel, 32>,
    &'a Neighborhood<Output, Output, C96>,
);

impl crate::Module<&Frame<Output, C96>, &CausalHistory<Output, C96>, &mut Apron<Output, C96>>
    for Head<'_>
{
    type Output = RgbFrame;

    fn forward(
        &self,
        device: &mut Device,
        cache: &CausalHistory<Output, C96>,
        work: &mut Apron<Output, C96>,
        input: &Frame<Output, C96>,
    ) -> Self::Output {
        let hidden = self.0.forward(device, (), &mut Default::default(), input);
        let rgb = causal(device, self.1, self.2, cache, work, &hidden);
        rgbx(device, &rgb)
    }
}

axes![Phases = 2, ColorGroups = 32];

fn split_phases<R: Geometry>(
    device: &mut Device,
    input: &Frame<R, C768>,
) -> (Frame<R, C384>, Frame<R, C384>) {
    // SAFETY: output channels are two consecutive 384-channel frames at each pixel.
    let input = unsafe { input.view().reshape::<Chips, m![R, Phases, C384]>() };
    let mut even = Frame::<R, C384>::new();
    let mut odd = Frame::<R, C384>::new();
    input
        .tile::<m![Phases], 1, m![R, Phases = 1 # Phases, C384]>(0)
        .to_hbm_view(&mut device.tdma, even.view_mut());
    input
        .tile::<m![Phases], 1, m![R, Phases = 1 # Phases, C384]>(1)
        .to_hbm_view(&mut device.tdma, odd.view_mut());
    (even, odd)
}

fn rgbx(device: &mut Device, input: &Frame<Output, Pixel>) -> RgbFrame {
    // One slice packs 32 pixels for a contiguous 256-byte RGBX write.
    // Align the final window to the end of the band. Any overlap writes the same pixels.
    const ROWS: usize = 32 * Tile::SIZE;
    type Window = crate::tensor::axis::Rows<ROWS>;
    type Strips = m![Window / 32];
    type Strip<C> = DmTensor<bf16, Chips, m![1 # 2], Strips, m![Window % 32, { C }]>;
    const { assert!(Output::SIZE >= ROWS) };
    let mut rgb = RgbFrame::new();
    for window in 0..Output::SIZE.div_ceil(ROWS) {
        let first = (window * ROWS).min(Output::SIZE - ROWS);
        // SAFETY: contiguous full rows, with the pixel axis split into groups of four channels.
        let source = unsafe {
            input
                .view()
                .tile::<m![Output], ROWS, m![Output = { ROWS } # Output, Pixel]>(first)
                .reshape::<Chips, m![Window # Output, ColorGroups, Rgbx]>()
        };
        let rows: Strip<m![ColorGroups, Rgbx]> = source.to_dm(&mut device.tdma);
        let mut colors = Strip::<m![Rgbx]>::new();
        rows.view()
            .tile::<m![ColorGroups], 1, m![Window % 32, ColorGroups = 1 # ColorGroups, Rgbx]>(0)
            .to_dm_view(&mut device.tdma, colors.view_mut());
        // SAFETY: write the same contiguous window of 32 RGBX values per slice.
        let destination = unsafe {
            rgb.view_mut()
                .tile::<m![Output], ROWS, m![Output = { ROWS } #{!} Output, Rgbx]>(first)
                .reshape::<Chips, m![Window #{!} Output, Rgbx]>()
        };
        colors.view().to_hbm_view(&mut device.tdma, destination);
    }
    Clamp::<F32<{ (-1.0_f32).to_bits() as usize }>, F32<{ 1.0_f32.to_bits() as usize }>>::default()
        .forward(device, &rgb)
}
