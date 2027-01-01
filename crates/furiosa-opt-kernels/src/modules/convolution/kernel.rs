//! Convolutions over audio frames, sequences and images, and the reshapes around them.

use crate::Module;
use crate::functional::convolution::frames::{Blocked, Frames, LEAD, Span, Stereo};
use crate::functional::convolution::image::Image;
use crate::functional::convolution::{
    Band, Bias, Coefficients, Double, DownBand, Half, Lag, Lane, Produced, Spatial, Temporal, Term,
    conv1d, interpolate,
};
use crate::tensor::{memory::Transfer, prelude::*, scalar::Bf16In, view};
use core::borrow::Borrow;
use core::marker::PhantomData;

/// torch's convolution `y[o, t] = b[o] + sum_k sum_c w[o, c, k] x[c, STRIDE t + DILATION k - pad]`,
/// `W` in the mapping its contraction reads.
#[derive(DeviceSend, Transfer)]
#[transfer(manual)]
pub struct Convolution<W, B = (), const STRIDE: usize = 1, const DILATION: usize = 1> {
    pub weight: W,
    pub bias: B,
}

/// The same length, taps `DILATION` samples apart and symmetric padding, in FP32; `input` holds
/// zeros in its padding rows, and the result's repeat its edge samples.
impl<
    'x,
    D,
    In,
    Out,
    Tap,
    const DILATION: usize,
    const ROWS: usize,
    const BLOCK: usize,
    const LIVE: usize,
    X,
    T,
    B,
> Module<&'x Frames<D, In, Span<ROWS, BLOCK, LIVE>, X>>
    for Convolution<Coefficients<In, Out, Tap, X, T>, B, 1, DILATION>
where
    D: Bf16In,
    In: AxisName,
    Out: AxisName,
    Tap: AxisName,
    X: M,
    T: Borrow<HbmTensor<bf16, X, m![{ Symbol<Produced<Out>> }, Tap, In]>>,
    B: Borrow<Bias<Out, X>>,
{
    type Output = Frames<f32, Out, Span<ROWS, BLOCK, LIVE>, X>;

    fn forward(
        &self,
        device: &mut Device,
        input: &'x Frames<D, In, Span<ROWS, BLOCK, LIVE>, X>,
    ) -> Self::Output {
        const {
            assert!(Tap::SIZE % 2 == 1 && (Tap::SIZE - 1) * DILATION / 2 <= LEAD);
        };
        let output = conv1d(
            &mut *device,
            (input, DILATION, self.weight.tensor(), self.bias.borrow()),
        );
        let mut output: Frames<f32, Out, Span<ROWS, BLOCK, LIVE>, X> = view::relabel(output);
        Span::replicate(device, &mut output, LIVE);
        output
    }
}

impl<
    'x,
    C: AxisName,
    const ROWS: usize,
    const BLOCK: usize,
    const LIVE: usize,
    const WIDE_ROWS: usize,
    const WIDE_BLOCK: usize,
    const WIDE_LIVE: usize,
    X: M,
    W,
>
    Module<(
        &'x Frames<bf16, C, Span<WIDE_ROWS, WIDE_BLOCK, WIDE_LIVE>, X>,
        PhantomData<Span<ROWS, BLOCK, LIVE>>,
    )> for Convolution<W, (), 2>
where
    W: Borrow<DownBand<X>>,
{
    type Output = Blocked<bf16, C, Span<ROWS, BLOCK, LIVE>, X>;

    fn forward(
        &self,
        device: &mut Device,
        (input, _): (
            &'x Frames<bf16, C, Span<WIDE_ROWS, WIDE_BLOCK, WIDE_LIVE>, X>,
            PhantomData<Span<ROWS, BLOCK, LIVE>>,
        ),
    ) -> Self::Output {
        interpolate(device, (input, self.weight.borrow()))
    }
}

impl<'x, C: AxisName, const ROWS: usize, const BLOCK: usize, const LIVE: usize, X: M, T>
    Module<&'x Frames<bf16, C, Span<ROWS, BLOCK, LIVE>, X>> for Convolution<Band<C, X, T>>
where
    T: Borrow<HbmTensor<bf16, X, m![Lane, Term, Lag, C]>>,
{
    type Output = HbmTensor<f32, X, m![Stereo, { Symbol<Span<ROWS, BLOCK, LIVE>> }]>;

    fn forward(
        &self,
        device: &mut Device,
        input: &'x Frames<bf16, C, Span<ROWS, BLOCK, LIVE>, X>,
    ) -> Self::Output {
        conv1d(device, (input, self.weight.tensor()))
    }
}

/// Preserve temporal length with symmetric `Kernel::SIZE / 2` zero padding.
impl<I: AxisName, Out: AxisName, Tap: AxisName, T: AxisName>
    Module<&HbmTensor<f32, m![1], m![I, T]>>
    for Convolution<Temporal<I, Out, Tap>, Bias<Out, m![1]>>
{
    type Output = HbmTensor<f32, m![1], m![Out, T]>;

    fn forward(&self, _: &mut Device, _: &HbmTensor<f32, m![1], m![I, T]>) -> Self::Output {
        const { assert!(Tap::SIZE > 0 && Tap::SIZE % 2 == 1) };
        todo!("NPU stride-one temporal convolution with symmetric kernel/2 zero padding")
    }
}

/// Halve temporal length with a three-element kernel and one zero on each side.
impl<I: AxisName, Out: AxisName, Tap: AxisName, T: AxisName>
    Module<&HbmTensor<f32, m![1], m![I, T]>>
    for Convolution<Temporal<I, Out, Tap>, Bias<Out, m![1]>, 2>
{
    type Output = HbmTensor<f32, m![1], m![Out, { Symbol<Half<T>> }]>;

    fn forward(&self, _: &mut Device, _: &HbmTensor<f32, m![1], m![I, T]>) -> Self::Output {
        const { assert!(Tap::SIZE == 3 && T::SIZE % 2 == 0) };
        todo!("NPU stride-two temporal convolution with one zero on each side")
    }
}

/// Preserve image dimensions with symmetric `Kernel::SIZE / 2` zero padding.
impl<I: AxisName, Out: AxisName, Kernel: AxisName, H: AxisName, W: AxisName> Module<&Image<I, H, W>>
    for Convolution<Spatial<I, Out, Kernel>, Bias<Out, m![1]>>
{
    type Output = Image<Out, H, W>;

    fn forward(&self, _: &mut Device, _: &Image<I, H, W>) -> Self::Output {
        const { assert!(Kernel::SIZE > 0 && Kernel::SIZE % 2 == 1) };
        todo!("NPU stride-one convolution with symmetric kernel/2 zero padding")
    }
}

/// Halve both image dimensions with a three-by-three kernel and bottom/right zero padding.
impl<I: AxisName, Out: AxisName, Kernel: AxisName, H: AxisName, W: AxisName> Module<&Image<I, H, W>>
    for Convolution<Spatial<I, Out, Kernel>, Bias<Out, m![1]>, 2>
{
    type Output = Image<Out, Half<H>, Half<W>>;

    fn forward(&self, _: &mut Device, _: &Image<I, H, W>) -> Self::Output {
        const { assert!(Kernel::SIZE == 3 && H::SIZE % 2 == 0 && W::SIZE % 2 == 0) };
        todo!("NPU stride-two convolution with zero padding only at bottom and right")
    }
}

/// Double both image dimensions by nearest-neighbor resampling.
#[derive(Clone, Copy, Default, DeviceSend)]
pub struct Upsample;

impl<C: AxisName, H: AxisName, W: AxisName> Module<&Image<C, H, W>> for Upsample {
    type Output = Image<C, Double<H>, Double<W>>;

    fn forward(&self, _: &mut Device, _: &Image<C, H, W>) -> Self::Output {
        todo!("NPU nearest-neighbor spatial resampling by two")
    }
}
