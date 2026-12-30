//! SnakeBeta over the fixed-point copy of an up-sampled signal: `u + sin^2(alpha u) / beta`, with
//! the sine argument reduced to one period exactly in fixed point.
use crate::Module;
use crate::functional::convolution::frames::{
    Blocked, Blocks, Doubled, Frames, Pads, Phase, Row, Scaled, Stereo, Upsampled, Window,
};
use crate::functional::convolution::transpose::{INTEGER, UpBand};
use crate::functional::convolution::{DownBand, frames};
use crate::modules::convolution::{Convolution, ConvolutionTranspose};
use crate::primitives::hardware::ve::{Packets, cos_first};
use crate::primitives::zip_with::Interleave;
use crate::primitives::{Transport, ZipWith, contramap, zip_with};
use crate::tensor::Chip;
use crate::tensor::memory::Transfer;
use core::borrow::Borrow;
use core::f32::consts::TAU;
use core::marker::PhantomData;
use furiosa_opt_std::prelude::*;

/// Per-channel SnakeBeta parameters in the fixed-point forms its activation reads, each held as
/// `I` or `F`, owned or borrowed.
#[derive(DeviceSend, Transfer)]
#[transfer(manual)]
pub struct Snake<
    C: AxisName,
    X: M = Chip,
    I = HbmTensor<i32, X, m![C]>,
    F = HbmTensor<f32, X, m![C]>,
> {
    /// `alpha / pi` in Q1.30.
    pub periods: I,
    /// `1 / (2 (beta + 1e-9))` in Q10.21.
    pub offset: I,
    /// `-1 / (2 (beta + 1e-9))`.
    pub weight: F,
    pub shape: PhantomData<fn() -> (C, X)>,
}

/// `u + sin^2(alpha u) / (beta + 1e-9)` as `u + (1 - cos(2 pi frac(alpha u / pi))) / (2 beta)`,
/// a shift pair dropping the fixed-point period count's integer bits.
impl<'x, C: AxisName, S: Window, X: M, I, F> Module<&'x Upsampled<i32, C, S, X>>
    for Snake<C, X, I, F>
where
    I: Borrow<HbmTensor<i32, X, m![C]>>,
    F: Borrow<HbmTensor<f32, X, m![C]>>,
{
    type Output = Upsampled<bf16, C, S, X>;

    fn forward(&self, device: &mut Device, fixed: &'x Upsampled<i32, C, S, X>) -> Self::Output {
        type Parameter<D, S, C, X> = DmTensor<D, X, m![Stereo], Blocks<S>, m![C]>;
        type Operand<D, S, C, X> = VrfTensor<D, X, m![Stereo], Blocks<S>, m![C]>;
        let periods: &HbmTensor<i32, X, m![C]> = self.periods.borrow();
        let offset: &HbmTensor<i32, X, m![C]> = self.offset.borrow();
        let weight: &HbmTensor<f32, X, m![C]> = self.weight.borrow();
        type Order<C> = Packets<m![C / 8], m![C % 8]>;
        let periods =
            contramap::<Parameter<i32, S, C, X>, { Transport::Tdma }, (), _>(device, periods);
        let periods = contramap::<Operand<i32, S, C, X>, { Transport::Direct(Tu::Sub) }, Order<C>, _>(
            &mut *device,
            periods.view(),
        );
        let offset =
            contramap::<Parameter<i32, S, C, X>, { Transport::Tdma }, (), _>(device, offset);
        let offset = contramap::<Operand<i32, S, C, X>, { Transport::Direct(Tu::Sub) }, Order<C>, _>(
            &mut *device,
            offset.view(),
        );
        let weight =
            contramap::<Parameter<f32, S, C, X>, { Transport::Tdma }, (), _>(device, weight);
        let weight = contramap::<Operand<f32, S, C, X>, { Transport::Direct(Tu::Sub) }, Order<C>, _>(
            &mut *device,
            weight.view(),
        );
        zip_with(
            device,
            ZipWith::<Self::Output, Interleave<m![{ Row<S> }, Phase, C / 8]>>::words(
                |copies, ()| {
                    let turns = copies
                        .mul_fixed(&periods, ())
                        .shl1(12, ())
                        .shr1(11, ())
                        .add((), &offset)
                        .from_fixed(INTEGER)
                        .narrow()
                        .mul(TAU, ());
                    cos_first(turns).mul1(&weight, ()).zip_add().widen()
                },
            ),
            (fixed.view(), fixed.view(), ()),
        )
    }
}

/// `down(snake(up(x)))` by two from checkpoint `upsample.filter`, `downsample.lowpass.filter` and
/// `act`: `input` repeats its edge samples over its padding rows, the result's are zero.
#[derive(DeviceSend, Transfer)]
#[transfer(manual)]
pub struct AntiAliased<
    C: AxisName,
    X: M = Chip,
    U = UpBand<X>,
    D = DownBand<X>,
    I = HbmTensor<i32, X, m![C]>,
    F = HbmTensor<f32, X, m![C]>,
> {
    pub up: ConvolutionTranspose<U, (), 2>,
    pub snake: Snake<C, X, I, F>,
    pub down: Convolution<D, (), 2>,
}

impl<
    'x,
    D: MaterializableScalar + FetchCast<bf16>,
    C: AxisName,
    S: Scaled<Doubled>,
    X: M,
    U,
    B,
    I,
    F,
> Module<&'x Frames<D, C, S, X>> for AntiAliased<C, X, U, B, I, F>
where
    U: Borrow<UpBand<X>>,
    B: Borrow<DownBand<X>>,
    I: Borrow<HbmTensor<i32, X, m![C]>>,
    F: Borrow<HbmTensor<f32, X, m![C]>>,
{
    type Output = Frames<bf16, C, S, X>;

    fn forward(&self, device: &mut Device, input: &'x Frames<D, C, S, X>) -> Self::Output {
        const {
            assert!(
                S::Output::SIZE == 2 * S::SIZE
                    && S::Output::BLOCK == 2 * S::BLOCK
                    && S::Output::SAMPLES == 2 * S::SAMPLES
            )
        };
        let fixed = self.up.forward(&mut *device, input);
        let activated = self.snake.forward(&mut *device, &fixed);
        // SAFETY: two phases of a block's rows are the doubled span's rows of that block.
        let activated: Blocked<bf16, C, S::Output, X> = unsafe { activated.reshape() };
        let mut upsampled = Frames::<bf16, C, S::Output, X>::new();
        frames::store::<_, _, S::Output, _>(&mut *device, &activated, &mut upsampled);
        frames::Edge::fill(&mut *device, &mut upsampled, 2 * S::SAMPLES);
        let filtered = self
            .down
            .forward(&mut *device, (&upsampled, PhantomData::<S>));
        let mut output = Frames::<bf16, C, S, X>::new();
        frames::store::<_, _, S, _>(&mut *device, &filtered, &mut output);
        frames::Zero::fill(&mut *device, &mut output, S::SAMPLES);
        output
    }
}

/// Residual branches receive a reference to their input, which may already borrow its frame.
impl<
    'x,
    'a,
    D: MaterializableScalar + FetchCast<bf16>,
    C: AxisName,
    S: Scaled<Doubled>,
    X: M,
    U,
    B,
    I,
    F,
> Module<&'x &'a Frames<D, C, S, X>> for AntiAliased<C, X, U, B, I, F>
where
    U: Borrow<UpBand<X>>,
    B: Borrow<DownBand<X>>,
    I: Borrow<HbmTensor<i32, X, m![C]>>,
    F: Borrow<HbmTensor<f32, X, m![C]>>,
{
    type Output = Frames<bf16, C, S, X>;

    fn forward(&self, device: &mut Device, input: &'x &'a Frames<D, C, S, X>) -> Self::Output {
        self.forward(device, *input)
    }
}
