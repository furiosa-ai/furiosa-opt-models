//! FLUX.1-dev's VAE decoder (diffusers `AutoencoderKL`, decoder only) on one chip in BF16: 16
//! latent channels at 128² to an RGB image at 1024².
//!
//! - An activation is held as bands of [`Pixels`] pixels, `[band rows, width, channels]`, each
//!   band a launch: 128, 64, 32 and 16 image rows at widths 128, 256, 512 and 1024.
//! - A 3x3 convolution is a row projection of the band's columns: the band and one image row of
//!   each neighbour are copied into a zero-bordered buffer, kept across launches so its border
//!   stays zero; nine copies of its shifted windows make the columns `[pixels, tap, channels]`,
//!   and the coefficients, reordered to `[out, tap, in]`, project them.
//!
//! Source: https://github.com/huggingface/diffusers/blob/v0.35.0/src/diffusers/models/autoencoders/vae.py

use super::transformer::read;
use crate::Op;
use crate::load::{Checkpoint, Context, Load, LoadError};
use crate::ops::linear::{Affine, rows};
use crate::ops::normalization::Softmax;
use crate::ops::pointwise::activation::InverseRoot;
use crate::ops::pointwise::add::Add;
use crate::ops::pointwise::multiply::Multiply;
use crate::ops::pointwise::subtract::Subtract;
use furiosa_opt_std::prelude::*;
use std::marker::PhantomData;

axis!(
    /// Pixels of a band: every level's bands hold as many.
    Pixels = 16384
);
axis!(
    /// The nine taps of a 3x3 window, row-major.
    Tap = 9
);
axis!(
    /// Latent channels, padded from 16 to the fewest whose taps a projection tiles.
    Latent = 64
);
axis!(
    /// Channels of the 128² and 256² levels.
    Wide = 512
);
axis!(
    /// The 128² level's one band.
    Bands1 = 1
);
axis!(
    /// Image rows of a 128² band: the whole image.
    Rows128 = 128
);
axis!(
    /// Image columns at 128².
    Cols128 = 128
);
axis!(
    /// A 128² band's rows with a row of each neighbour.
    Bordered128 = 130
);
axis!(
    /// Image columns at 128² with a zero column on each side.
    Padded128 = 130
);

axis!(
    /// Channels of the 512² level's last blocks and the 1024² level's up-sampling.
    Half = 256
);
axis!(
    /// Channels of the 1024² level.
    Narrow = 128
);
axis!(
    /// The image's three colors, padded to the fewest outputs a projection writes.
    Colors = 128
);
axis!(
    /// The 256² level's bands.
    Bands4 = 4
);
axis!(
    /// The 512² level's bands.
    Bands16 = 16
);
axis!(
    /// The 1024² level's bands.
    Bands64 = 64
);
axis!(
    /// Image rows of a 256² band.
    Rows64 = 64
);
axis!(
    /// Image columns at 256².
    Cols256 = 256
);
axis!(
    /// A 256² band's rows with a row of each neighbour.
    Bordered66 = 66
);
axis!(
    /// Image columns at 256² with a zero column on each side.
    Padded258 = 258
);
axis!(
    /// Image rows of a 512² band.
    Rows32 = 32
);
axis!(
    /// Image columns at 512².
    Cols512 = 512
);
axis!(
    /// A 512² band's rows with a row of each neighbour.
    Bordered34 = 34
);
axis!(
    /// Image columns at 512² with a zero column on each side.
    Padded514 = 514
);
axis!(
    /// Image rows of a 1024² band.
    Rows16 = 16
);
axis!(
    /// Image columns at 1024².
    Cols1024 = 1024
);
axis!(
    /// A 1024² band's rows with a row of each neighbour.
    Bordered18 = 18
);
axis!(
    /// Image columns at 1024² with a zero column on each side.
    Padded1026 = 1026
);
axis!(
    /// A quarter of a 128² band's rows: one 256² band's source rows.
    Quarter32 = 32
);
axis!(
    /// A quarter of a 256² band's rows.
    Quarter16 = 16
);
axis!(
    /// A quarter of a 512² band's rows.
    Quarter8 = 8
);

/// The taps of every input channel: a convolution's projection inputs.
#[derive(Clone, Debug)]
pub struct Taps<I>(PhantomData<I>);

impl<I: AxisName> AxisName for Taps<I> {
    const NAME: Ident = Ident::new("FluxTaps");
    const SIZE: usize = 9 * I::SIZE;
}

/// A band of `C` channels: `[band rows, width, channels]`.
pub type Band<R, W, C> = HbmTensor<bf16, m![1], m![R, W, C]>;
/// A band's pixels as projection rows.
pub type Flat<C> = HbmTensor<bf16, m![1], m![Pixels, C]>;
/// A band with a neighbour row above and below and a zero column on each side.
pub type Bordered<B, P, C> = HbmTensor<bf16, m![1], m![B, P, C]>;

/// A 3x3 convolution of padding 1: `[out, tap, in]` coefficients and an FP32 bias.
#[derive(DeviceSend)]
pub struct Conv<I: AxisName, O: AxisName> {
    pub weight: HbmTensor<bf16, m![1], m![O, { Symbol<Taps<I>> }]>,
    pub bias: HbmTensor<f32, m![1], m![O]>,
}

axis!(
    /// The image's red, green and blue channels.
    Rgb = 3
);

/// Selects a convolution's three color rows of a band, before the bias, as its output.
#[derive(Clone, Copy, Debug, DeviceSend)]
pub struct Colored;

/// A band's three color rows, each one's pixels in order.
pub type ColorRows = HbmTensor<bf16, m![1], m![Rgb, Pixels]>;

/// A band's channels, each one's pixels in order.
pub type ChannelMajor<C> = HbmTensor<bf16, m![1], m![C, Pixels]>;

/// A level's band geometry: its band rows, its columns, and both with their borders.
pub trait Level {
    type Rows: AxisName;
    type Cols: AxisName;
    type Bordered: AxisName;
    type Padded: AxisName;

    /// `conv` of `this` band, its neighbours' adjacent rows read from `above` and `below`,
    /// through `border`, whose outer rows and columns this writes none of.
    fn convolve<I: AxisName, O: AxisName>(
        conv: &Conv<I, O>,
        device: &mut Device,
        border: &mut Bordered<Self::Bordered, Self::Padded, I>,
        bands: (&Flat<I>, &Flat<I>, &Flat<I>),
    ) -> Flat<O> {
        let channels = Self::channels(conv, &mut *device, border, bands);
        pixel_rows(device, &channels, &conv.bias)
    }

    /// [`Self::convolve`] before its bias, every output channel's pixels in order.
    fn channels<I: AxisName, O: AxisName>(
        conv: &Conv<I, O>,
        device: &mut Device,
        border: &mut Bordered<Self::Bordered, Self::Padded, I>,
        bands: (&Flat<I>, &Flat<I>, &Flat<I>),
    ) -> ChannelMajor<O>;
}

impl<I: AxisName, O: AxisName> Conv<I, O> {
    /// The convolution of `this` band at level `L`; see [`Level::convolve`].
    pub fn forward<L: Level>(
        &self,
        device: &mut Device,
        border: &mut Bordered<L::Bordered, L::Padded, I>,
        bands: (&Flat<I>, &Flat<I>, &Flat<I>),
    ) -> Flat<O> {
        L::convolve(self, device, border, bands)
    }
}

/// A level of the concrete axes: a tile's length is a constant of concrete axes.
macro_rules! level {
    ($(#[$doc:meta])* $level:ident, $r:ty, $w:ty, $b:ty, $p:ty) => {
        $(#[$doc])*
        #[derive(Clone, Copy, DeviceSend)]
        pub struct $level;

        impl Level for $level {
            type Rows = $r;
            type Cols = $w;
            type Bordered = $b;
            type Padded = $p;

            fn channels<I: AxisName, O: AxisName>(
                conv: &Conv<I, O>,
                device: &mut Device,
                border: &mut Bordered<$b, $p, I>,
                (above, this, below): (&Flat<I>, &Flat<I>, &Flat<I>),
            ) -> ChannelMajor<O> {
                type R = $r;
                type W = $w;
                type B = $b;
                type P = $p;
                const {
                    assert!(B::SIZE == R::SIZE + 2 && P::SIZE == W::SIZE + 2);
                    assert!(R::SIZE * W::SIZE == Pixels::SIZE);
                }
                {
                    let interior = border
                        .view_mut()
                        .tile::<m![B], { R::SIZE }, m![B = R #{!} B, P, I]>(1)
                        .tile::<m![P], { W::SIZE }, m![B = R #{!} B, P = W #{!} P, I]>(1);
                    // SAFETY: the tile is the band's rows and columns of the border.
                    let interior = unsafe { interior.reshape::<m![1], m![R #{!} B, W #{!} P, I]>() };
                    // SAFETY: a band's pixels are its rows' columns in order.
                    let this = unsafe { this.view().reshape::<m![1], m![R, W, I]>() };
                    this.to_hbm_view(&mut device.tdma, interior);
                }
                let halo = |device: &mut Device,
                            border: &mut Bordered<B, P, I>,
                            row: usize,
                            source: &Flat<I>,
                            at: usize| {
                    let target = border
                        .view_mut()
                        .tile::<m![B], 1, m![B = 1 #{!} B, P, I]>(row)
                        .tile::<m![P], { W::SIZE }, m![B = 1 #{!} B, P = W #{!} P, I]>(1);
                    // SAFETY: the tile is one row's columns of the border.
                    let target = unsafe { target.reshape::<m![1], m![1 #{!} B, W #{!} P, I]>() };
                    // SAFETY: a band's pixels are its rows' columns in order.
                    let source = unsafe { source.view().reshape::<m![1], m![R, W, I]>() };
                    let source = source.tile::<m![R], 1, m![R = 1 # R, W, I]>(at);
                    // SAFETY: the tile is one row of the band.
                    let source = unsafe { source.reshape::<m![1], m![1 # R, W, I]>() };
                    source.to_hbm_view(&mut device.tdma, target);
                };
                halo(&mut *device, &mut *border, 0, above, R::SIZE - 1);
                halo(&mut *device, &mut *border, B::SIZE - 1, below, 0);
                let mut columns: HbmTensor<bf16, m![1], m![R, W, Tap, I]> = HbmTensor::new();
                for tap in 0..Tap::SIZE {
                    let (dy, dx) = (tap / 3, tap % 3);
                    let window = border
                        .view()
                        .tile::<m![B], { R::SIZE }, m![B = R # B, P, I]>(dy)
                        .tile::<m![P], { W::SIZE }, m![B = R # B, P = W # P, I]>(dx);
                    // SAFETY: the tile is the band's pixels shifted by the tap.
                    let window = unsafe { window.reshape::<m![1], m![R # B, W # P, I]>() };
                    let target = columns
                        .view_mut()
                        .tile::<m![Tap], 1, m![R, W, Tap = 1 #{!} Tap, I]>(tap);
                    // SAFETY: the tile is every pixel's columns of the tap.
                    let target = unsafe { target.reshape::<m![1], m![R, W, 1 #{!} Tap, I]>() };
                    window.to_hbm_view(&mut device.tdma, target);
                }
                // SAFETY: the columns are every pixel's taps in order; only the axes are regrouped.
                let columns: Flat<Taps<I>> = unsafe { columns.reshape() };
                // The channels as rows and the pixels as outputs: a row block's fixed cost is paid
                // per output channel block rather than per 256 pixels.
                let mut channels: ChannelMajor<O> = HbmTensor::new();
                rows::Projection::new(&columns, &()).forward(device, (&conv.weight, &mut channels));
                channels
            }
        }

        /// The image's three color rows of a band, before the bias: the first channels of
        /// [`Level::channels`], for the host to read alone.
        impl<'b>
            crate::Module<
                (&'b Flat<Narrow>, &'b Flat<Narrow>, &'b Flat<Narrow>),
                Colored,
                &mut Bordered<$b, $p, Narrow>,
            > for Conv<Narrow, Colors>
        {
            type Output = ColorRows;

            fn forward(
                &self,
                device: &mut Device,
                _: Colored,
                border: &mut Bordered<$b, $p, Narrow>,
                bands: (&'b Flat<Narrow>, &'b Flat<Narrow>, &'b Flat<Narrow>),
            ) -> ColorRows {
                let channels = $level::channels(self, &mut *device, border, bands);
                let source = channels
                    .view()
                    .tile::<m![Colors], { Rgb::SIZE }, m![Colors = Rgb # Colors, Pixels]>(0);
                // SAFETY: the tile is the first three channels' rows; only the axis is renamed.
                let source = unsafe { source.reshape::<m![1], m![Rgb # Colors, Pixels]>() };
                let mut colors: ColorRows = HbmTensor::new();
                source.to_hbm_view(&mut device.tdma, colors.view_mut());
                colors
            }
        }

        /// The convolution of a band and its neighbours.
        impl<'b, I: AxisName, O: AxisName>
            crate::Module<
                (&'b Flat<I>, &'b Flat<I>, &'b Flat<I>),
                (),
                &mut Bordered<$b, $p, I>,
            > for Conv<I, O>
        {
            type Output = Flat<O>;

            fn forward(
                &self,
                device: &mut Device,
                _: (),
                border: &mut Bordered<$b, $p, I>,
                bands: (&'b Flat<I>, &'b Flat<I>, &'b Flat<I>),
            ) -> Flat<O> {
                $level::convolve(self, device, border, bands)
            }
        }

        /// The convolution of a band and its neighbours added to the residual band.
        impl<'b, C: AxisName>
            crate::Module<
                (
                    &'b Flat<C>,
                    &'b Flat<C>,
                    &'b Flat<C>,
                    &'b Flat<C>,
                ),
                (),
                &mut Bordered<$b, $p, C>,
            > for Conv<C, C>
        {
            type Output = Flat<C>;

            fn forward(
                &self,
                device: &mut Device,
                _: (),
                border: &mut Bordered<$b, $p, C>,
                (above, this, below, residual): (
                    &'b Flat<C>,
                    &'b Flat<C>,
                    &'b Flat<C>,
                    &'b Flat<C>,
                ),
            ) -> Flat<C> {
                let convolved = $level::convolve(self, &mut *device, border, (above, this, below));
                Op::forward(&Add, device, (residual, &convolved))
            }
        }
    };
}

level!(
    /// The 128² level: one band.
    Level128, Rows128, Cols128, Bordered128, Padded128
);
level!(
    /// The 256² level: four bands.
    Level256, Rows64, Cols256, Bordered66, Padded258
);
level!(
    /// The 512² level: 16 bands.
    Level512, Rows32, Cols512, Bordered34, Padded514
);
level!(
    /// The 1024² level: 64 bands.
    Level1024, Rows16, Cols1024, Bordered18, Padded1026
);

impl<'a, I: AxisName, O: AxisName> Load<&'a Checkpoint> for Conv<I, O> {
    fn load(context: &mut Context<'_>, from: &'a Checkpoint) -> Result<Self, LoadError> {
        context.checkpoint(from, |cx| {
            load_conv(from, cx, (stored::<O>(), stored::<I>()))
        })
    }
}

/// The decoder's input convolution: `conv_in`, latents to 512 channels at 128².
pub type ConvIn = Conv<Latent, Wide>;

impl ConvIn {
    /// `conv_in` of the whole 128² latent, its border zero above and below.
    pub fn input(
        &self,
        device: &mut Device,
        border: &mut Bordered<Bordered128, Padded128, Latent>,
        (zeros, latents): (&Flat<Latent>, &Flat<Latent>),
    ) -> Flat<Wide> {
        Level128::convolve(self, device, border, (zeros, latents, zeros))
    }
}

// # Group norm

/// Groups of every group norm: `norm_num_groups`.
pub const GROUPS: usize = 32;
/// The group norms' epsilon.
pub const EPSILON: f32 = 1e-6;

axis!(
    /// Rows of the operand of ones that sums a band's pixels: the fewest at which the sums of
    /// 128 channels have a row tile.
    Ones = 256
);

/// Every band's partial sums of every channel: a group norm's statistics inputs.
#[derive(Clone, Debug)]
pub struct Partials<B, C>(PhantomData<(B, C)>);

impl<B: AxisName, C: AxisName> AxisName for Partials<B, C> {
    const NAME: Ident = Ident::new("FluxPartials");
    const SIZE: usize = B::SIZE * C::SIZE;
}

/// The channels as the rows of a band's transpose.
#[derive(Clone, Debug)]
pub struct Transposed<C>(PhantomData<C>);

impl<C: AxisName> AxisName for Transposed<C> {
    const NAME: Ident = Ident::new("FluxTransposed");
    const SIZE: usize = C::SIZE;
}

/// A band's sums of every channel, on every row of ones.
pub type Sums<C> = HbmTensor<bf16, m![1], m![Ones, C]>;
/// One FP32 value per channel, on every row of ones.
pub type PerChannel<C> = HbmTensor<f32, m![1], m![Ones, C]>;

/// A group norm over `B` bands of `C` channels: its statistics as projections, its affine
/// coefficients as rows.
///
/// - A band's transpose is the identity projected by its pixels; the ones projected by the
///   transpose, and by its square, are the band's sums of every channel.
/// - The group mean of every channel is every band's sums projected by `1/N` where two channels
///   share a group; its mean square likewise, plus epsilon as the bias.
#[derive(DeviceSend)]
pub struct GroupNorm<B: AxisName, C: AxisName> {
    pub identity: HbmTensor<bf16, m![1], m![{ Symbol<Transposed<C>> }, C]>,
    pub ones: HbmTensor<bf16, m![1], m![Ones, Pixels]>,
    pub groups: HbmTensor<bf16, m![1], m![C, { Symbol<Partials<B, C>> }]>,
    pub epsilon: HbmTensor<f32, m![1], m![C]>,
    pub weight: PerChannel<C>,
    pub bias: PerChannel<C>,
}

impl<B: AxisName, C: AxisName> GroupNorm<B, C> {
    /// A band's sums of every channel and of its square.
    pub fn sums(&self, device: &mut Device, band: &Flat<C>) -> (Sums<C>, Sums<C>) {
        let mut transposed: HbmTensor<bf16, m![1], m![{ Symbol<Transposed<C>> }, Pixels]> =
            HbmTensor::new();
        rows::Projection::<C, Pixels, Transposed<C>, m![1], ()>::new(band, &())
            .forward(&mut *device, (&self.identity, &mut transposed));
        let squared = Multiply.forward(&mut *device, (&transposed, &transposed));
        // SAFETY: only the channel axis is renamed.
        let (transposed, squared): (
            HbmTensor<bf16, m![1], m![C, Pixels]>,
            HbmTensor<bf16, m![1], m![C, Pixels]>,
        ) = unsafe { (transposed.reshape(), squared.reshape()) };
        let (mut sums, mut squares) = (HbmTensor::new(), HbmTensor::new());
        rows::Projection::<Pixels, C, Ones, m![1], ()>::new(&transposed, &())
            .forward(&mut *device, (&self.ones, &mut sums));
        rows::Projection::<Pixels, C, Ones, m![1], ()>::new(&squared, &())
            .forward(&mut *device, (&self.ones, &mut squares));
        (sums, squares)
    }

    /// Every channel's scale and shift from every band's sums.
    pub fn coefficients<const BANDS: usize>(
        &self,
        device: &mut Device,
        sums: &[Sums<C>; BANDS],
        squares: &[Sums<C>; BANDS],
    ) -> (HbmTensor<f32, m![1], m![C]>, HbmTensor<f32, m![1], m![C]>) {
        const { assert!(BANDS == B::SIZE) };
        let gather = |device: &mut Device, parts: &[Sums<C>; BANDS]| {
            let mut all: HbmTensor<bf16, m![1], m![Ones, B, C]> = HbmTensor::new();
            for band in 0..BANDS {
                let target = all
                    .view_mut()
                    .tile::<m![B], 1, m![Ones, B = 1 #{!} B, C]>(band);
                parts[band].view().to_hbm_view(&mut device.tdma, target);
            }
            // SAFETY: every row's partials are its bands' channels in order.
            let all: HbmTensor<bf16, m![1], m![Ones, { Symbol<Partials<B, C>> }]> =
                unsafe { all.reshape() };
            all
        };
        let (sums, squares) = (gather(&mut *device, sums), gather(&mut *device, squares));
        let (mut mean, mut square): (PerChannel<C>, PerChannel<C>) =
            (HbmTensor::new(), HbmTensor::new());
        rows::Projection::<Partials<B, C>, C, Ones, m![1], (), f32>::new(&self.groups, &())
            .forward(&mut *device, (&sums, &mut mean));
        rows::Projection::<Partials<B, C>, C, Ones, m![1], _, f32>::new(
            &self.groups,
            &self.epsilon,
        )
        .forward(&mut *device, (&squares, &mut square));
        let squared = Multiply.forward(&mut *device, (&mean, &mean));
        let variance = Subtract.forward(&mut *device, (&square, &squared));
        let inverse = InverseRoot.forward(&mut *device, &variance);
        let scale = Multiply.forward(&mut *device, (&inverse, &self.weight));
        let offset = Multiply.forward(&mut *device, (&mean, &scale));
        let shift = Subtract.forward(&mut *device, (&self.bias, &offset));
        let first = |device: &mut Device, rows: &PerChannel<C>| {
            let mut row: HbmTensor<f32, m![1], m![C]> = HbmTensor::new();
            let source = rows.view().tile::<m![Ones], 1, m![Ones = 1 # Ones, C]>(0);
            source.to_hbm_view(&mut device.tdma, row.view_mut());
            row
        };
        (first(&mut *device, &scale), first(device, &shift))
    }

    /// A band normalized by the coefficients, then through SiLU when `ACTIVE`.
    pub fn apply<const ACTIVE: bool>(
        device: &mut Device,
        (scale, shift): (&HbmTensor<f32, m![1], m![C]>, &HbmTensor<f32, m![1], m![C]>),
        band: &Flat<C>,
    ) -> Flat<C> {
        normalized::<C, ACTIVE>(device, (scale, shift), band)
    }
}

/// The group norm under `weight` and `bias` with its constant operands.
impl<'a, B: AxisName, C: AxisName> Load<&'a Checkpoint> for GroupNorm<B, C> {
    fn load(context: &mut Context<'_>, from: &'a Checkpoint) -> Result<Self, LoadError> {
        let channels = C::SIZE;
        let group = channels / GROUPS;
        context.checkpoint(from, |cx| {
            let weight = cx.field("weight", "weight", |cx| read(from, cx, &[channels]))?;
            let bias = cx.field("bias", "bias", |cx| read(from, cx, &[channels]))?;
            let rows = |values: Vec<f32>| values.repeat(Ones::SIZE);
            let weight = cx.field("weight", "", |cx| {
                Load::load(cx, HostTensor::<f32, m![Ones, C]>::from_vec(rows(weight)))
            })?;
            let bias = cx.field("bias", "", |cx| {
                Load::load(cx, HostTensor::<f32, m![Ones, C]>::from_vec(rows(bias)))
            })?;
            let one = bf16::from_f32(1.0);
            let zero = bf16::from_f32(0.0);
            let identity: Vec<bf16> = (0..channels * channels)
                .map(|at| {
                    if at / channels == at % channels {
                        one
                    } else {
                        zero
                    }
                })
                .collect();
            let identity = cx.field("identity", "", |cx| {
                Load::load(
                    cx,
                    HostTensor::<bf16, m![{ Symbol<Transposed<C>> }, C]>::from_vec(identity),
                )
            })?;
            let ones = cx.field("ones", "", |cx| {
                Load::load(
                    cx,
                    HostTensor::<bf16, m![Ones, Pixels]>::from_vec(vec![
                        one;
                        Ones::SIZE * Pixels::SIZE
                    ]),
                )
            })?;
            // A power of two: the group's pixels of every band times its channels.
            let share = bf16::from_f32(1.0 / (B::SIZE * Pixels::SIZE * group) as f32);
            let partials = B::SIZE * channels;
            let groups: Vec<bf16> = (0..channels * partials)
                .map(|at| {
                    let (channel, partial) = (at / partials, at % partials);
                    if channel / group == partial % channels / group {
                        share
                    } else {
                        zero
                    }
                })
                .collect();
            let groups = cx.field("groups", "", |cx| {
                Load::load(
                    cx,
                    HostTensor::<bf16, m![C, { Symbol<Partials<B, C>> }]>::from_vec(groups),
                )
            })?;
            let epsilon = cx.field("epsilon", "", |cx| {
                Load::load(
                    cx,
                    HostTensor::<f32, m![C]>::from_vec(vec![EPSILON; channels]),
                )
            })?;
            Ok(Self {
                identity,
                ones,
                groups,
                epsilon,
                weight,
                bias,
            })
        })
    }
}

// # Blocks

/// A 1x1 convolution: a projection of every pixel, `weight` `[out, in, 1, 1]` as stored.
#[derive(DeviceSend)]
pub struct Pointwise<I: AxisName, O: AxisName>(
    pub Affine<HbmTensor<bf16, m![1], m![O, I]>, HbmTensor<f32, m![1], m![O]>>,
);

impl<I: AxisName, O: AxisName> Pointwise<I, O> {
    /// The projection of every pixel of `band`, the channels as rows as in [`Conv`].
    pub fn project(&self, device: &mut Device, band: &Flat<I>) -> Flat<O> {
        let mut channels: ChannelMajor<O> = HbmTensor::new();
        rows::Projection::new(band, &()).forward(&mut *device, (&self.0.weight, &mut channels));
        pixel_rows(device, &channels, &self.0.bias)
    }
}

impl<'a, I: AxisName, O: AxisName> Load<&'a Checkpoint> for Pointwise<I, O> {
    fn load(context: &mut Context<'_>, from: &'a Checkpoint) -> Result<Self, LoadError> {
        context.checkpoint(from, |cx| {
            let w = cx.field("weight", "weight", |cx| {
                read(from, cx, &[O::SIZE, I::SIZE, 1, 1])
            })?;
            let b = cx.field("bias", "bias", |cx| read(from, cx, &[O::SIZE]))?;
            let w: Vec<bf16> = w.into_iter().map(bf16::from_f32).collect();
            let weight = cx.field("weight", "", |cx| {
                Load::load(cx, HostTensor::<bf16, m![O, I]>::from_vec(w))
            })?;
            let bias = cx.field("bias", "", |cx| {
                Load::load(cx, HostTensor::<f32, m![O]>::from_vec(b))
            })?;
            Ok(Self(Affine::new(weight, bias)))
        })
    }
}

/// A residual block of `I` channels into `O` over `B` bands: `norm1`, SiLU, `conv1`, `norm2`,
/// SiLU, `conv2`, added to the input, through `conv_shortcut` where the channels change.
#[derive(DeviceSend)]
pub struct Resnet<B: AxisName, I: AxisName, O: AxisName, S> {
    pub norm1: GroupNorm<B, I>,
    pub conv1: Conv<I, O>,
    pub norm2: GroupNorm<B, O>,
    pub conv2: Conv<O, O>,
    pub conv_shortcut: S,
}

impl<'a, B: AxisName, I: AxisName, O: AxisName, S: Load<&'a Checkpoint>> Load<&'a Checkpoint>
    for Resnet<B, I, O, S>
{
    fn load(context: &mut Context<'_>, from: &'a Checkpoint) -> Result<Self, LoadError> {
        context.checkpoint(from, |cx| {
            Ok(Self {
                norm1: cx.field("norm1", "norm1", |cx| Load::load(cx, from))?,
                conv1: cx.field("conv1", "conv1", |cx| Load::load(cx, from))?,
                norm2: cx.field("norm2", "norm2", |cx| Load::load(cx, from))?,
                conv2: cx.field("conv2", "conv2", |cx| Load::load(cx, from))?,
                conv_shortcut: cx
                    .field("conv_shortcut", "conv_shortcut", |cx| Load::load(cx, from))?,
            })
        })
    }
}

/// A band's residual: the input itself, or its pointwise projection.
pub trait Shortcut<I: AxisName, O: AxisName> {
    fn shortcut(&self, device: &mut Device, band: &Flat<I>) -> Option<Flat<O>>;
}

/// Same channels: the input is the residual.
#[derive(DeviceSend)]
pub struct Same;

impl<'a> Load<&'a Checkpoint> for Same {
    fn load(context: &mut Context<'_>, from: &'a Checkpoint) -> Result<Self, LoadError> {
        context.checkpoint(from, |_| Ok(Same))
    }
}

impl<C: AxisName> Shortcut<C, C> for Same {
    fn shortcut(&self, _: &mut Device, _: &Flat<C>) -> Option<Flat<C>> {
        None
    }
}

impl<I: AxisName, O: AxisName> Shortcut<I, O> for Pointwise<I, O> {
    fn shortcut(&self, device: &mut Device, band: &Flat<I>) -> Option<Flat<O>> {
        Some(self.project(device, band))
    }
}

// # Launches

impl<B: AxisName, C: AxisName, X> !Op<X> for GroupNorm<B, C> {}
impl<I: AxisName, O: AxisName, X> !Op<X> for Conv<I, O> {}
impl<I: AxisName, O: AxisName, X> !Op<X> for Pointwise<I, O> {}

/// The env of a group norm's apply that also takes SiLU.
#[derive(Clone, Copy, DeviceSend)]
pub struct Activated;

/// A band's FP32 coefficient vector.
pub type Coefficient<C> = HbmTensor<f32, m![1], m![C]>;

impl<B: AxisName, C: AxisName> crate::Module<&Flat<C>, (), &mut ()> for GroupNorm<B, C> {
    type Output = (Sums<C>, Sums<C>);

    fn forward(&self, device: &mut Device, _: (), _: &mut (), band: &Flat<C>) -> Self::Output {
        self.sums(device, band)
    }
}

impl<'s, B: AxisName, C: AxisName, const BANDS: usize>
    crate::Module<(&'s [Sums<C>; BANDS], &'s [Sums<C>; BANDS]), (), &mut ()> for GroupNorm<B, C>
{
    type Output = (Coefficient<C>, Coefficient<C>);

    fn forward(
        &self,
        device: &mut Device,
        _: (),
        _: &mut (),
        (sums, squares): (&'s [Sums<C>; BANDS], &'s [Sums<C>; BANDS]),
    ) -> Self::Output {
        self.coefficients(device, sums, squares)
    }
}

impl<'c, B: AxisName, C: AxisName>
    crate::Module<(&'c Coefficient<C>, &'c Coefficient<C>, &'c Flat<C>), (), &mut ()>
    for GroupNorm<B, C>
{
    type Output = Flat<C>;

    fn forward(
        &self,
        device: &mut Device,
        _: (),
        _: &mut (),
        (scale, shift, band): (&'c Coefficient<C>, &'c Coefficient<C>, &'c Flat<C>),
    ) -> Flat<C> {
        Self::apply::<false>(device, (scale, shift), band)
    }
}

impl<'c, B: AxisName, C: AxisName>
    crate::Module<(&'c Coefficient<C>, &'c Coefficient<C>, &'c Flat<C>), Activated, &mut ()>
    for GroupNorm<B, C>
{
    type Output = Flat<C>;

    fn forward(
        &self,
        device: &mut Device,
        _: Activated,
        _: &mut (),
        (scale, shift, band): (&'c Coefficient<C>, &'c Coefficient<C>, &'c Flat<C>),
    ) -> Flat<C> {
        Self::apply::<true>(device, (scale, shift), band)
    }
}

/// The pointwise shortcut of the input added to a block's last convolution.
impl<'b, I: AxisName, O: AxisName> crate::Module<(&'b Flat<I>, &'b Flat<O>), (), &mut ()>
    for Pointwise<I, O>
{
    type Output = Flat<O>;

    fn forward(
        &self,
        device: &mut Device,
        _: (),
        _: &mut (),
        (input, convolved): (&'b Flat<I>, &'b Flat<O>),
    ) -> Flat<O> {
        let residual = self.project(&mut *device, input);
        Op::forward(&Add, device, (&residual, convolved))
    }
}

// # Up-sampling

axis!(
    /// The two image rows a row up-samples into.
    Up = 2
);
axis!(
    /// The two image columns a column up-samples into.
    Across = 2
);

/// Nearest up-sampling: a band into the four bands of twice its rows and columns.
#[derive(DeviceSend)]
pub struct Upsample;

impl<X> !Op<X> for Upsample {}

/// Up-sampling from one level's bands into the next's: a quarter of a band's rows a band.
macro_rules! upsample {
    ($from:ty, $lo_r:ty, $lo_w:ty, $quarter:ty, $hi_r:ty, $hi_w:ty) => {
        /// Up-sampling from the level its env names.
        impl<'b, C: AxisName> crate::Module<&'b Flat<C>, $from, &mut ()> for Upsample {
            type Output = (Flat<C>, Flat<C>, Flat<C>, Flat<C>);

            fn forward(
                &self,
                device: &mut Device,
                _: $from,
                _: &mut (),
                band: &'b Flat<C>,
            ) -> Self::Output {
                type Lr = $lo_r;
                type Lw = $lo_w;
                type Q = $quarter;
                const {
                    assert!(4 * Q::SIZE == Lr::SIZE);
                    assert!(2 * Q::SIZE == <$hi_r>::SIZE && 2 * Lw::SIZE == <$hi_w>::SIZE);
                }
                let quarter = |device: &mut Device, at: usize| -> Flat<C> {
                    let mut wide: HbmTensor<bf16, m![1], m![Q, Up, Lw, Across, C]> =
                        HbmTensor::new();
                    for up in 0..Up::SIZE {
                        for across in 0..Across::SIZE {
                            // SAFETY: a band's pixels are its rows' columns in order.
                            let source = unsafe { band.view().reshape::<m![1], m![Lr, Lw, C]>() }
                                .tile::<m![Lr], { Q::SIZE }, m![Lr = Q # Lr, Lw, C]>(at * Q::SIZE);
                            // SAFETY: the tile is the quarter's rows.
                            let source = unsafe { source.reshape::<m![1], m![Q # Lr, Lw, C]>() };
                            let target = wide
                                .view_mut()
                                .tile::<m![Up], 1, m![Q, Up = 1 #{!} Up, Lw, Across, C]>(up)
                                .tile::<m![Across], 1, m![
                                    Q,
                                    Up = 1 #{!} Up,
                                    Lw,
                                    Across = 1 #{!} Across,
                                    C
                                ]>(across);
                            source.to_hbm_view(&mut device.tdma, target);
                        }
                    }
                    // SAFETY: each row's copies are its two rows, each column's its two columns.
                    unsafe { wide.reshape() }
                };
                (
                    quarter(&mut *device, 0),
                    quarter(&mut *device, 1),
                    quarter(&mut *device, 2),
                    quarter(&mut *device, 3),
                )
            }
        }
    };
}

// # Attention

axis!(
    /// Features of the mid block's one head.
    Attended = 512
);
axis!(
    /// The 128² latent's pixels as keys.
    Keys = 16384
);
axis!(
    /// Query rows of a chunk of the attention.
    Queries = 1024
);
axis!(
    /// Chunks of the queries.
    Chunks = 16
);

/// The mid block's single-head attention over the 128² pixels: `group_norm`, `to_q` (scaled),
/// `to_k`, `to_v` as rows, `to_out.0` with the value bias, added to the input.
#[derive(DeviceSend)]
pub struct Attention {
    pub group_norm: GroupNorm<Bands1, Wide>,
    pub q: Dense<Wide, Attended>,
    pub k: Dense<Wide, Attended>,
    pub v: HbmTensor<bf16, m![1], m![Attended, Wide]>,
    pub o: Dense<Attended, Wide>,
}

/// A biased projection.
pub type Dense<I, O> = Affine<HbmTensor<bf16, m![1], m![O, I]>, HbmTensor<f32, m![1], m![O]>>;

impl<X> !Op<X> for Attention {}

impl Attention {
    /// The input plus `o` of softmax(q kᵀ / sqrt(512)) v of the normed pixels, a chunk of the
    /// queries at a time.
    pub fn forward(
        &self,
        device: &mut Device,
        (scale, shift): (&Coefficient<Wide>, &Coefficient<Wide>),
        x: &Flat<Wide>,
    ) -> Flat<Wide> {
        let normed = GroupNorm::<Bands1, Wide>::apply::<false>(&mut *device, (scale, shift), x);
        let query: Flat<Attended> = self.q.forward(&mut *device, &normed);
        let key: Flat<Attended> = self.k.forward(&mut *device, &normed);
        // SAFETY: the keys are the pixels; only the axis is renamed.
        let key: HbmTensor<bf16, m![1], m![Keys, Attended]> = unsafe { key.reshape() };
        // SAFETY: the rows are read, not written, while the alias lives; only the axis is renamed.
        let pixels: HbmTensor<bf16, m![1], m![Keys, Wide]> =
            unsafe { normed.view().alias::<m![1], m![Keys, Wide]>() };
        let mut transposed: HbmTensor<bf16, m![1], m![Attended, Keys]> = HbmTensor::new();
        rows::Projection::<Wide, Keys, Attended, m![1], ()>::new(&pixels, &())
            .forward(&mut *device, (&self.v, &mut transposed));
        // SAFETY: the query rows in chunks, in order.
        let query: HbmTensor<bf16, m![1], m![Chunks, Queries, Attended]> =
            unsafe { query.reshape() };
        let mut attended: HbmTensor<bf16, m![1], m![Chunks, Queries, Attended]> = HbmTensor::new();
        for chunk in 0..Chunks::SIZE {
            // SAFETY: a chunk's rows are contiguous and only read.
            let rows: HbmTensor<bf16, m![1], m![Queries, Attended]> = unsafe {
                query
                    .view()
                    .tile::<m![Chunks], 1, m![Chunks = 1 # Chunks, Queries, Attended]>(chunk)
                    .alias::<m![1], m![Queries, Attended]>()
            };
            let mut scores: HbmTensor<f32, m![1], m![Queries, Keys]> = HbmTensor::new();
            rows::Projection::<Attended, Keys, Queries, m![1], (), f32>::new(&key, &())
                .forward(&mut *device, (&rows, &mut scores));
            let weights = Softmax.forward(&mut *device, &scores);
            let mut weighted: HbmTensor<bf16, m![1], m![Queries, Attended]> = HbmTensor::new();
            rows::Projection::<Keys, Attended, Queries, m![1], ()>::new(&transposed, &())
                .forward(&mut *device, (&weights, &mut weighted));
            let target = attended
                .view_mut()
                .tile::<m![Chunks], 1, m![Chunks = 1 #{!} Chunks, Queries, Attended]>(chunk);
            weighted.view().to_hbm_view(&mut device.tdma, target);
        }
        // SAFETY: the chunks are the pixels in order.
        let attended: Flat<Attended> = unsafe { attended.reshape() };
        let out: Flat<Wide> = self.o.forward(&mut *device, &attended);
        Add.forward(device, (x, &out))
    }
}

impl<'c> crate::Module<(&'c Coefficient<Wide>, &'c Coefficient<Wide>, &'c Flat<Wide>), (), &mut ()>
    for Attention
{
    type Output = Flat<Wide>;

    fn forward(
        &self,
        device: &mut Device,
        _: (),
        _: &mut (),
        (scale, shift, x): (&'c Coefficient<Wide>, &'c Coefficient<Wide>, &'c Flat<Wide>),
    ) -> Flat<Wide> {
        Attention::forward(self, device, (scale, shift), x)
    }
}

/// `group_norm`, `to_q`, `to_k`, `to_v`, `to_out.0`: the query scaled, the value bias moved into
/// the output bias.
impl<'a> Load<&'a Checkpoint> for Attention {
    fn load(context: &mut Context<'_>, from: &'a Checkpoint) -> Result<Self, LoadError> {
        let width = Wide::SIZE;
        let scale = 1.0 / (width as f32).sqrt();
        context.checkpoint(from, |cx| {
            let group_norm = cx.field("group_norm", "group_norm", |cx| Load::load(cx, from))?;
            let mut parts = Vec::new();
            for name in ["to_q", "to_k", "to_v", "to_out.0"] {
                parts.push(cx.field(name, name, |cx| {
                    let w = cx.field("weight", "weight", |cx| read(from, cx, &[width, width]))?;
                    let b = cx.field("bias", "bias", |cx| read(from, cx, &[width]))?;
                    Ok::<_, LoadError>((w, b))
                })?);
            }
            let [(qw, qb), (kw, kb), (vw, vb), (ow, ob)]: [_; 4] = parts.try_into().unwrap();
            let bias: Vec<f32> = (0..width)
                .map(|out| {
                    let row = &ow[out * width..][..width];
                    ob[out] + row.iter().zip(&vb).map(|(w, b)| w * b).sum::<f32>()
                })
                .collect();
            let bf = |values: Vec<f32>| -> Vec<bf16> {
                values.into_iter().map(bf16::from_f32).collect()
            };
            let scaled =
                |values: Vec<f32>| -> Vec<f32> { values.into_iter().map(|v| v * scale).collect() };
            let into = |cx: &mut Context<'_>, name: &str, w: Vec<bf16>, b: Vec<f32>| {
                cx.field(name, "", |cx| {
                    let weight = cx.field("weight", "", |cx| {
                        Load::load(cx, HostTensor::<bf16, m![Attended, Wide]>::from_vec(w))
                    })?;
                    let bias = cx.field("bias", "", |cx| {
                        Load::load(cx, HostTensor::<f32, m![Attended]>::from_vec(b))
                    })?;
                    Ok::<_, LoadError>(Affine::new(weight, bias))
                })
            };
            let q = into(cx, "q", bf(scaled(qw)), scaled(qb))?;
            let k = into(cx, "k", bf(kw), kb)?;
            let v = cx.field("v", "", |cx| {
                Load::load(cx, HostTensor::<bf16, m![Attended, Wide]>::from_vec(bf(vw)))
            })?;
            let o = cx.field("o", "", |cx| {
                let weight = cx.field("weight", "", |cx| {
                    Load::load(cx, HostTensor::<bf16, m![Wide, Attended]>::from_vec(bf(ow)))
                })?;
                let bias = cx.field("bias", "", |cx| {
                    Load::load(cx, HostTensor::<f32, m![Wide]>::from_vec(bias))
                })?;
                Ok::<_, LoadError>(Affine::new(weight, bias))
            })?;
            Ok(Self {
                group_norm,
                q,
                k,
                v,
                o,
            })
        })
    }
}

upsample!(Level128, Rows128, Cols128, Quarter32, Rows64, Cols256);
upsample!(Level256, Rows64, Cols256, Quarter16, Rows32, Cols512);
upsample!(Level512, Rows32, Cols512, Quarter8, Rows16, Cols1024);

// # Decoder

/// The decoder: `conv_in`, the mid block, four up blocks, `conv_norm_out`, SiLU and `conv_out`.
#[derive(DeviceSend)]
pub struct Decoder {
    pub conv_in: Conv<Latent, Wide>,
    pub mid: [Resnet<Bands1, Wide, Wide, Same>; 2],
    pub attention: Attention,
    pub up0: [Resnet<Bands1, Wide, Wide, Same>; 3],
    pub upsample0: Conv<Wide, Wide>,
    pub up1: [Resnet<Bands4, Wide, Wide, Same>; 3],
    pub upsample1: Conv<Wide, Wide>,
    pub narrow2: Resnet<Bands16, Wide, Half, Pointwise<Wide, Half>>,
    pub up2: [Resnet<Bands16, Half, Half, Same>; 2],
    pub upsample2: Conv<Half, Half>,
    pub narrow3: Resnet<Bands64, Half, Narrow, Pointwise<Half, Narrow>>,
    pub up3: [Resnet<Bands64, Narrow, Narrow, Same>; 2],
    pub norm_out: GroupNorm<Bands64, Narrow>,
    pub conv_out: Conv<Narrow, Colors>,
}

/// The decoder under its diffusers names, `decoder.` stripped.
impl<'a> Load<&'a Checkpoint> for Decoder {
    fn load(context: &mut Context<'_>, from: &'a Checkpoint) -> Result<Self, LoadError> {
        context.checkpoint(from, |cx| {
            macro_rules! at {
                ($name:expr) => {
                    cx.field($name, $name, |cx| Load::load(cx, from))?
                };
            }
            macro_rules! blocks {
                ($block:literal, $($index:literal),+) => {
                    [$(at!(concat!("up_blocks.", $block, ".resnets.", $index))),+]
                };
            }
            Ok(Self {
                conv_in: at!("conv_in"),
                mid: [at!("mid_block.resnets.0"), at!("mid_block.resnets.1")],
                attention: at!("mid_block.attentions.0"),
                up0: blocks!(0, 0, 1, 2),
                upsample0: at!("up_blocks.0.upsamplers.0.conv"),
                up1: blocks!(1, 0, 1, 2),
                upsample1: at!("up_blocks.1.upsamplers.0.conv"),
                narrow2: at!("up_blocks.2.resnets.0"),
                up2: blocks!(2, 1, 2),
                upsample2: at!("up_blocks.2.upsamplers.0.conv"),
                narrow3: at!("up_blocks.3.resnets.0"),
                up3: blocks!(3, 1, 2),
                norm_out: at!("conv_norm_out"),
                conv_out: at!("conv_out"),
            })
        })
    }
}

/// The coefficients under `weight`, `[out, in, 3, 3]` as stored, of `outputs` and `inputs`
/// zero-padded to `O` and `I`, reordered to `[out, tap, in]`; the bias under `bias`, zero-padded.
pub fn load_conv<I: AxisName, O: AxisName>(
    from: &Checkpoint,
    context: &mut Context<'_>,
    (outputs, inputs): (usize, usize),
) -> Result<Conv<I, O>, LoadError> {
    let (width, height) = (I::SIZE, O::SIZE);
    let w = context.field("weight", "weight", |cx| {
        read(from, cx, &[outputs, inputs, 3, 3])
    })?;
    let mut b = context.field("bias", "bias", |cx| read(from, cx, &[outputs]))?;
    b.resize(height, 0.0);
    let mut weight = vec![bf16::from_f32(0.0); height * 9 * width];
    for o in 0..outputs {
        for i in 0..inputs {
            for tap in 0..9 {
                weight[(o * 9 + tap) * width + i] = bf16::from_f32(w[(o * inputs + i) * 9 + tap]);
            }
        }
    }
    let weight = context.field("weight", "", |cx| {
        Load::load(
            cx,
            HostTensor::<bf16, m![O, { Symbol<Taps<I>> }]>::from_vec(weight),
        )
    })?;
    let bias = context.field("bias", "", |cx| {
        Load::load(cx, HostTensor::<f32, m![O]>::from_vec(b))
    })?;
    Ok(Conv { weight, bias })
}

/// The channels a checkpoint stores of an axis: the latents' 16 and the image's three, padded.
fn stored<C: AxisName>() -> usize {
    match C::NAME.as_str() {
        "FluxLatent" => 16,
        "FluxColors" => 3,
        _ => C::SIZE,
    }
}

/// A zero-bordered buffer of `C` channels for bands of `B - 2` rows and `P - 2` columns.
pub fn border<B: AxisName, P: AxisName, C: AxisName>() -> HostTensor<bf16, m![B, P, C]> {
    HostTensor::from_vec(vec![bf16::from_f32(0.0); B::SIZE * P::SIZE * C::SIZE])
}

/// Every pixel of `band` as `x * scale + shift`, then through SiLU when `ACTIVE`, FP32 inside.
///
/// - Each slice holds 32 whole pixels and both vectors, so one pass reads and writes the band once.
fn normalized<C: AxisName, const ACTIVE: bool>(
    device: &mut Device,
    (scale, shift): (&HbmTensor<f32, m![1], m![C]>, &HbmTensor<f32, m![1], m![C]>),
    band: &Flat<C>,
) -> Flat<C> {
    type Vector<C> = DmTensor<f32, m![1], m![Pixels / 8192], m![Pixels % 8192 / 32], m![C]>;
    type Rows<C> =
        DmTensor<bf16, m![1], m![Pixels / 8192], m![Pixels % 8192 / 32], m![Pixels % 32, C]>;
    let vrf = |device: &mut Device, vector: &HbmTensor<f32, m![1], m![C]>| {
        let in_dm: Vector<C> = vector.view().to_dm(&mut device.tdma);
        device
            .sub
            .begin(in_dm.view())
            .fetch::<m![C / 8], m![C % 8]>()
            .collect::<m![C / 8], m![C % 8]>()
            .to_vrf::<m![C]>()
    };
    let (scale, shift) = (vrf(device, scale), vrf(device, shift));
    let in_dm: Rows<C> = band.to_dm(&mut device.tdma);
    let mut out_dm: Rows<C> = DmTensor::new();
    let stream = device
        .main
        .begin(in_dm.view())
        .fetch::<m![Pixels % 32, C / 8], m![C % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![Pixels % 32, C / 8], m![C % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Pixels % 32, C / 8, C % 8 / 4 % 2], m![C % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &scale)
        .vector_fp_binary(FpBinaryOp::AddF, &shift);
    if ACTIVE {
        stream
            .vector_stash()
            .vector_fp_unary(FpUnaryOp::Sigmoid)
            .vector_fp_binary_with_mode(
                FpBinaryOp::MulF(FpMulAlu::Mul1),
                BinaryArgMode::Mode10,
                Stash,
            )
            .vector_widen_concat::<m![Pixels % 32, C / 8], m![C % 8]>()
            .vector_final()
            .cast::<bf16, m![C % 8 # 16]>()
            .commit_trim::<m![C % 8]>()
            .commit_view(out_dm.view_mut());
    } else {
        stream
            .vector_widen_concat::<m![Pixels % 32, C / 8], m![C % 8]>()
            .vector_final()
            .cast::<bf16, m![C % 8 # 16]>()
            .commit_trim::<m![C % 8]>()
            .commit_view(out_dm.view_mut());
    }
    out_dm.to_hbm(&mut device.tdma)
}

/// `channels` as pixel rows with `bias` added to every channel's values, FP32 inside.
///
/// - Each slice transposes 32 consecutive pixels of every channel, four channels by eight pixels a
///   transpose-engine block.
pub fn pixel_rows<C: AxisName>(
    device: &mut Device,
    channels: &ChannelMajor<C>,
    bias: &HbmTensor<f32, m![1], m![C]>,
) -> Flat<C> {
    let bias_dm: DmTensor<f32, m![1], m![Pixels / 8192], m![Pixels % 8192 / 32], m![C]> =
        bias.view().to_dm(&mut device.tdma);
    let bias = device
        .sub
        .begin(bias_dm.view())
        .fetch::<m![C / 8], m![C % 8]>()
        .collect::<m![C / 8], m![C % 8]>()
        .to_vrf::<m![C]>();
    let in_dm: DmTensor<
        bf16,
        m![1],
        m![Pixels / 8192],
        m![Pixels % 8192 / 32],
        m![C, Pixels % 32],
    > = channels.to_dm(&mut device.tdma);
    let mut out_dm: DmTensor<
        bf16,
        m![1],
        m![Pixels / 8192],
        m![Pixels % 8192 / 32],
        m![Pixels % 32, C],
    > = DmTensor::new();
    device
        .main
        .begin(in_dm.view())
        .fetch::<m![Pixels % 32 / 8, C], m![Pixels % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![Pixels % 32 / 8, C], m![Pixels % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_clip(ClipBinaryOpF32::Add, &bias)
        .vector_final()
        .cast::<bf16, m![Pixels % 8 # 16]>()
        .transpose::<m![Pixels % 32 / 8, C / 4, Pixels % 8], m![C % 4 # 16]>()
        .commit_trim::<m![C % 4]>()
        .commit_view(out_dm.view_mut());
    out_dm.to_hbm(&mut device.tdma)
}
