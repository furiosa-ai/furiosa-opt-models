//! Padded causal and spatial convolutions using TDMA patch reads and RNGD row contractions.

use super::super::Chips;
use super::checkpoint;
use super::geometry::{
    Apron, Batch, Geometry, Neighborhood, Pixels, PlanePixels, SpatialTaps, Tile, TileWrite, clear,
    pixels, tile_mut, zero_pixels,
};
use super::{Channels, Frame};
use crate::Op;
use crate::load::{Checkpoint, Context, Load, LoadError};
use crate::ops::linear::{self, rows::grouped::Output};
use furiosa_opt_std::prelude::*;
use std::marker::PhantomData;

#[derive(Clone, Debug)]
pub(super) struct Taps<const N: usize>;

impl<const N: usize> AxisName for Taps<N> {
    const NAME: Ident = Ident::new("VideoTaps");
    const SIZE: usize = N;
}

#[derive(Clone, Debug)]
pub(super) struct Patch<C, const N: usize>(PhantomData<C>);

impl<C: AxisName, const N: usize> AxisName for Patch<C, N> {
    const NAME: Ident = Ident::new("VideoPatch");
    const SIZE: usize = N * C::SIZE;
}

// Pointwise convolutions can have equal input and output widths. Their axes
// still describe independent coordinates of the coefficient matrix.
type WeightLayout<I, O> = m![{ Symbol<linear::Outputs<O>> }, I];
type BiasLayout<O> = m![{ Symbol<linear::Outputs<O>> }];

#[derive(DeviceSend)]
pub(super) struct Projection<I: AxisName, O: Channels> {
    weight: HbmTensor<bf16, Chips, WeightLayout<I, O>>,
    bias: HbmTensor<f32, Chips, BiasLayout<O>>,
}

impl<I: AxisName, O: Channels> Projection<I, O> {
    fn from_coefficients(
        cx: &mut Context<'_>,
        source: &Checkpoint,
        weight_dims: &[usize],
        coefficient: impl Fn(usize, usize) -> Option<usize>,
    ) -> Result<Self, LoadError> {
        cx.checkpoint(source, |cx| {
            let values = checkpoint::floats(cx, source, "weight", weight_dims)?;
            let matrix = (0..O::SIZE * I::SIZE).map(|index| {
                let out = index / I::SIZE;
                let input = index % I::SIZE;
                bf16::from_f32(if out < O::LIVE {
                    coefficient(out, input).map_or(0.0, |at| values[at])
                } else {
                    0.0
                })
            });
            let bias = checkpoint::floats(cx, source, "bias", &[O::LIVE])?;
            let bias = (0..O::SIZE).map(|out| {
                if out < O::LIVE {
                    bf16::from_f32(bias[out]).to_f32()
                } else {
                    0.0
                }
            });
            let weight = cx.field("weight", "weight", |cx| {
                HbmTensor::load(cx, HostTensor::<bf16, WeightLayout<I, O>>::from_vec(matrix))
            })?;
            let bias = cx.field("bias", "bias", |cx| {
                HbmTensor::load(cx, HostTensor::<f32, BiasLayout<O>>::from_vec(bias))
            })?;
            Ok(Self { weight, bias })
        })
    }
}

/// Project the packed patch in BF16 and add the bias before rounding the result.
impl<I: AxisName, O: Channels, R: AxisName> Op<&Frame<R, I>> for Projection<I, O> {
    type Output = Frame<R, O>;

    fn forward(&self, device: &mut Device, input: &Frame<R, I>) -> Self::Output {
        let mut output = HbmTensor::new();
        linear::Projection::<I, linear::Outputs<O>, R, Chips, _>::new(&self.weight, &self.bias)
            .forward(device, (input, &mut Output(&mut output)));
        // SAFETY: Outputs<O> and O index the same output channels in order.
        unsafe { output.reshape() }
    }
}

/// A padded tap-major kernel ordered from the oldest temporal plane to the newest.
#[derive(DeviceSend)]
pub(super) struct Kernel<I: Channels, O: Channels, const SLOTS: usize> {
    projection: Projection<Patch<I, SLOTS>, O>,
}

/// 3 × 3 × 3 causal taps in the first 27 slots.
impl<I: Channels, O: Channels> Load<&Checkpoint> for Kernel<I, O, 32> {
    fn load(cx: &mut Context<'_>, source: &Checkpoint) -> Result<Self, LoadError> {
        Self::from_taps(cx, source, &[O::LIVE, I::LIVE, 3, 3, 3])
    }
}

/// 3 × 3 spatial taps for the upsampler.
impl<I: Channels, O: Channels> Load<&Checkpoint> for Kernel<I, O, 16> {
    fn load(cx: &mut Context<'_>, source: &Checkpoint) -> Result<Self, LoadError> {
        Self::from_taps(cx, source, &[O::LIVE, I::LIVE, 3, 3])
    }
}

/// Three temporal taps at a single spatial position.
impl<I: Channels, O: Channels> Load<&Checkpoint> for Kernel<I, O, 4> {
    fn load(cx: &mut Context<'_>, source: &Checkpoint) -> Result<Self, LoadError> {
        Self::from_taps(cx, source, &[O::LIVE, I::LIVE, 3, 1, 1])
    }
}

impl<I: Channels, O: Channels, const SLOTS: usize> Kernel<I, O, SLOTS> {
    fn from_taps(
        cx: &mut Context<'_>,
        source: &Checkpoint,
        shape: &[usize],
    ) -> Result<Self, LoadError> {
        let taps = shape[2..].iter().product::<usize>();
        Ok(Self {
            projection: Projection::from_coefficients(cx, source, shape, |out, column| {
                let tap = column / I::SIZE;
                let input = column % I::SIZE;
                (tap < taps && input < I::LIVE).then_some((out * I::LIVE + input) * taps + tap)
            })?,
        })
    }

    fn project<R: Geometry>(
        &self,
        device: &mut Device,
        patch: &PatchTile<I, SLOTS>,
        output: &mut Frame<R, O>,
        block: usize,
    ) {
        let projected = self.projection.forward(device, patch);
        projected
            .view()
            .to_hbm_view(&mut device.tdma, tile_mut(output, block));
    }
}

type PatchTile<I, const N: usize> = Frame<Tile, Patch<I, N>>;

/// The whole local patch matrix in physical (row, tap, channel) order.
type BandPatch<R, I, const N: usize> = Frame<R, Patch<I, N>>;

type TapAxis<const N: usize> = Symbol<Taps<N>>;
type TapSpan<I, const N: usize, const COUNT: usize> = m![{ TapAxis<N> } = { COUNT }, I];

/// A causal convolution retains two completed aprons. The active stage writes a third
/// apron, which enters the layer's history only after a successful launch.
#[derive(DeviceSend)]
pub struct CausalHistory<R: Geometry, C: Channels> {
    older: Apron<R, C>,
    previous: Apron<R, C>,
}

impl<R: Geometry, C: Channels> CausalHistory<R, C> {
    pub(super) fn alloc(device: &Device) -> Result<Self, furiosa_opt_std::Error> {
        Ok(Self {
            older: Apron::alloc(device)?,
            previous: Apron::alloc(device)?,
        })
    }

    pub(super) fn clear(&mut self, device: &mut Device) {
        self.older.clear(device);
        self.previous.clear(device);
    }

    /// Rotate owners after a successful launch. The oldest apron becomes the next workspace.
    pub fn advance(&mut self, current: &mut Apron<R, C>) {
        std::mem::swap(current, &mut self.older);
        std::mem::swap(&mut self.older, &mut self.previous);
    }
}

/// Local history of a temporal-only convolution, which reads no neighboring band.
#[derive(DeviceSend)]
pub struct History<R: Geometry, C: Channels> {
    older: Frame<R, C>,
    previous: Frame<R, C>,
}

impl<R: Geometry, C: Channels> History<R, C> {
    pub(super) fn alloc(device: &Device) -> Result<Self, furiosa_opt_std::Error> {
        Ok(Self {
            older: Frame::<R, C>::alloc(device)?,
            previous: Frame::<R, C>::alloc(device)?,
        })
    }

    pub(super) fn clear(&mut self, device: &mut Device) {
        clear(device, &mut self.older);
        clear(device, &mut self.previous);
    }

    fn push(&mut self, device: &mut Device, current: &Frame<R, C>) {
        self.previous
            .view()
            .to_hbm_view(&mut device.tdma, self.older.view_mut());
        current
            .view()
            .to_hbm_view(&mut device.tdma, self.previous.view_mut());
    }
}

/// Pointwise video projections retain the checkpoint's singleton time axis.
impl<I: Channels, O: Channels> Load<&Checkpoint> for Projection<I, O> {
    fn load(cx: &mut Context<'_>, source: &Checkpoint) -> Result<Self, LoadError> {
        point(cx, source, &[O::LIVE, I::LIVE, 1, 1, 1])
    }
}

/// Spatial attention stores its pointwise projections as 2D filters.
pub(super) fn spatial_point<I: Channels, O: Channels>(
    source: &Checkpoint,
    cx: &mut Context<'_>,
) -> Result<Projection<I, O>, LoadError> {
    point(cx, source, &[O::LIVE, I::LIVE, 1, 1])
}

fn point<I: Channels, O: Channels>(
    cx: &mut Context<'_>,
    source: &Checkpoint,
    shape: &[usize],
) -> Result<Projection<I, O>, LoadError> {
    Projection::from_coefficients(cx, source, shape, |o, i| {
        (i < I::LIVE).then_some(o * I::LIVE + i)
    })
}

fn write_tap<I: Channels, const N: usize>(
    device: &mut Device,
    patch: &mut PatchTile<I, N>,
    tap: usize,
    pixels: &Pixels<I>,
) {
    // SAFETY: restore the (tap, channel) axes of each contiguous patch row.
    let taps = unsafe {
        patch
            .view_mut()
            .reshape::<Chips, m![Tile, { TapAxis<N> }, I]>()
    };
    pixels.view().to_hbm_view(
        &mut device.tdma,
        taps.tile::<TapAxis<N>, 1, m![
            Tile, { TapAxis<N> } = 1 #{!} ({ TapAxis<N> }), I
        ]>(tap),
    );
}

fn write_band_taps<R: Geometry, I: Channels, const N: usize, const COUNT: usize>(
    device: &mut Device,
    patch: &mut BandPatch<R, I, N>,
    block: usize,
    first: usize,
    values: DmTensorView<'_, bf16, Chips, m![1 # 2], m![Tile], TapSpan<I, N, COUNT>>,
) {
    // SAFETY: each block splits consecutive rows, and each row's columns are the
    // contiguous (tap, channel) runs consumed by the projection.
    let blocked = unsafe {
        patch
            .view_mut()
            .reshape::<Chips, m![{ Batch<R> }, Tile, { TapAxis<N> }, I]>()
    };
    let tile = blocked.tile::<Batch<R>, 1, m![{ TileWrite<R> }, { TapAxis<N> }, I]>(block);
    values.to_hbm_view(
        &mut device.tdma,
        tile.tile::<TapAxis<N>, COUNT, m![
            { TileWrite<R> }, { TapAxis<N> } = { COUNT } #{!} ({ TapAxis<N> }), I
        ]>(first),
    );
}

fn write_band_plane<R: Geometry, I: Channels, const N: usize>(
    device: &mut Device,
    patch: &mut BandPatch<R, I, N>,
    block: usize,
    plane: usize,
    pixels: PlanePixels<I>,
) {
    // SAFETY: the gather already orders the plane's nine taps within each pixel.
    // Relabel the tap axis to match this window of the destination row.
    let values = unsafe {
        pixels
            .view()
            .reshape::<Chips, m![1 # 2], m![Tile], TapSpan<I, N, { SpatialTaps::SIZE }>>()
    };
    write_band_taps::<R, I, N, { SpatialTaps::SIZE }>(
        device,
        patch,
        block,
        plane * SpatialTaps::SIZE,
        values,
    );
}

fn padded_band_patch<R: Geometry, I: Channels, const N: usize, const PADDING: usize>(
    device: &mut Device,
) -> BandPatch<R, I, N> {
    const {
        assert!(R::SIZE > 0 && R::SIZE.is_multiple_of(Tile::SIZE));
        assert!((I::SIZE * size_of::<bf16>()).is_multiple_of(256));
        assert!(PADDING > 0 && PADDING < N);
    }
    let mut patch = BandPatch::new();
    let mut zeros: DmTensor<bf16, Chips, m![1 # 2], m![Tile], TapSpan<I, N, PADDING>> =
        DmTensor::new();
    zeros
        .view_mut()
        .memset(const { bf16::from_f32(0.0) }, &mut device.sub);
    for block in 0..R::SIZE / Tile::SIZE {
        write_band_taps::<R, I, N, PADDING>(device, &mut patch, block, N - PADDING, zeros.view());
    }
    // No zero tile or indirect-gather tile has to stay live across the projection.
    patch
}

fn patch_tile<I: Channels, const N: usize>(device: &mut Device, live: usize) -> PatchTile<I, N> {
    let mut patch = PatchTile::<I, N>::new();
    let zero = zero_pixels::<I>(device);
    // The projection only reads the tile. Every iteration overwrites its live taps,
    // so the padding transfers run once per convolution rather than once per tile.
    for tap in live..N {
        write_tap(device, &mut patch, tap, &zero);
    }
    patch
}

pub(super) fn causal<R: Geometry, I: Channels, O: Channels>(
    device: &mut Device,
    kernel: &Kernel<I, O, 32>,
    locations: &Neighborhood<R, R, I>,
    history: &CausalHistory<R, I>,
    apron: &mut Apron<R, I>,
    current: &Frame<R, I>,
) -> Frame<R, O> {
    const PADDING: usize = 32 - 3 * SpatialTaps::SIZE;
    Geometry::capture(device, current, apron);
    let mut patch = padded_band_patch::<R, I, 32, PADDING>(device);
    for block in 0..R::SIZE / Tile::SIZE {
        let offsets = locations.offsets(block);
        let older = history.older.read(device, &offsets);
        write_band_plane(device, &mut patch, block, 0, older);
        let previous = history.previous.read(device, &offsets);
        write_band_plane(device, &mut patch, block, 1, previous);
        let current = apron.read(device, &offsets);
        write_band_plane(device, &mut patch, block, 2, current);
    }
    kernel.projection.forward(device, &patch)
}

pub(super) fn spatial<R: Geometry, S: Geometry, I: Channels, O: Channels>(
    device: &mut Device,
    kernel: &Kernel<I, O, 16>,
    locations: &Neighborhood<R, S, I>,
    apron: &mut Apron<S, I>,
    current: &Frame<S, I>,
) -> Frame<R, O> {
    const PADDING: usize = 16 - SpatialTaps::SIZE;
    Geometry::capture(device, current, apron);
    let mut patch = padded_band_patch::<R, I, 16, PADDING>(device);
    for block in 0..R::SIZE / Tile::SIZE {
        let offsets = locations.offsets(block);
        let plane = apron.read(device, &offsets);
        write_band_plane(device, &mut patch, block, 0, plane);
    }
    kernel.projection.forward(device, &patch)
}

pub(super) fn temporal<R: Geometry, I: Channels, O: Channels>(
    device: &mut Device,
    kernel: &Kernel<I, O, 4>,
    history: &mut History<R, I>,
    current: &Frame<R, I>,
) -> Frame<R, O> {
    let mut output = Frame::<R, O>::new();
    let mut patch = patch_tile::<I, 4>(device, 3);
    for block in 0..R::SIZE / Tile::SIZE {
        let values = pixels(device, &history.older, block);
        write_tap(device, &mut patch, 0, &values);
        let values = pixels(device, &history.previous, block);
        write_tap(device, &mut patch, 1, &values);
        let values = pixels(device, current, block);
        write_tap(device, &mut patch, 2, &values);
        kernel.project(device, &patch, &mut output, block);
    }
    history.push(device, current);
    output
}
