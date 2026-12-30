//! Convolutions over audio frames, sequences and images, and the reshapes around them.

#![allow(private_interfaces, reason = "only this crate implements `Doubled`")]

use crate::Module;
use crate::functional::convolution;
use crate::functional::convolution::frames::{
    Blocked, Doubled, Frames, LEAD, Pads, Stereo, Window,
};
use crate::functional::convolution::image::Image;
use crate::functional::convolution::tiling::Strategy;
use crate::functional::convolution::{
    Band, Bias, Coefficients, Double, DownBand, Half, Lag, Lane, Pixels, Produced, Spatial,
    Temporal, Term, conv1d,
};
use crate::tensor::memory;
use crate::tensor::memory::Transfer;
use core::borrow::Borrow;
use core::marker::PhantomData;
use furiosa_opt_std::prelude::*;

/// torch's convolution `y[o, t] = b[o] + sum_k sum_c w[o, c, k] x[c, STRIDE t + DILATION k - pad]`,
/// `W` in its strategy's mapping; returned padding rows hold what `P` reads.
#[derive(DeviceSend, Transfer)]
#[transfer(manual)]
pub struct Convolution<W, B = (), const STRIDE: usize = 1, const DILATION: usize = 1, P = ()> {
    pub weight: W,
    pub bias: B,
    pub pads: PhantomData<P>,
}

/// The same length, taps `DILATION` samples apart and symmetric padding, in FP32; `input` holds
/// zeros in its padding rows.
impl<'x, D, In, Out, Tap, const DILATION: usize, P, S, X, T, B> Module<&'x Frames<D, In, S, X>>
    for Convolution<Coefficients<In, Out, Tap, X, T>, B, 1, DILATION, P>
where
    D: MaterializableScalar + FetchCast<bf16>,
    In: AxisName,
    Out: AxisName,
    Tap: AxisName,
    P: Pads,
    S: Window,
    X: M,
    T: Borrow<HbmTensor<bf16, X, m![{ Symbol<Produced<Out>> }, Tap, In]>>,
    B: Borrow<Bias<Out, X>>,
{
    type Output = Frames<f32, Out, S, X>;

    fn forward(&self, device: &mut Device, input: &'x Frames<D, In, S, X>) -> Self::Output {
        const {
            assert!(matches!(
                Strategy::of(1, Out::SIZE, Tap::SIZE, 1),
                Strategy::Dense
            ));
            assert!(Tap::SIZE % 2 == 1 && (Tap::SIZE - 1) * DILATION / 2 <= LEAD);
        };
        let output = conv1d(
            &mut *device,
            input,
            DILATION,
            self.weight.tensor(),
            self.bias.borrow(),
        );
        let mut output: Frames<f32, Out, S, X> = output.relabel();
        P::fill(device, &mut output, S::SAMPLES);
        output
    }
}

impl<'x, C: AxisName, S: Doubled, X: M, W>
    Module<(&'x Frames<bf16, C, S::Twice, X>, PhantomData<S>)> for Convolution<W, (), 2>
where
    W: Borrow<DownBand<X>>,
{
    type Output = Blocked<bf16, C, S, X>;

    fn forward(
        &self,
        device: &mut Device,
        (input, _): (&'x Frames<bf16, C, S::Twice, X>, PhantomData<S>),
    ) -> Self::Output {
        convolution::interpolate_down(device, input, self.weight.borrow())
    }
}

impl<'x, C: AxisName, S: Window, X: M, T> Module<&'x Frames<bf16, C, S, X>>
    for Convolution<Band<C, X, T>>
where
    T: Borrow<HbmTensor<bf16, X, m![Lane, Term, Lag, C]>>,
{
    type Output = HbmTensor<f32, X, m![Stereo, { Symbol<S> }]>;

    fn forward(&self, device: &mut Device, input: &'x Frames<bf16, C, S, X>) -> Self::Output {
        convolution::conv1d_banded(device, input, self.weight.tensor())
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

/// Convert channel-first temporal features into contiguous feature rows.
#[derive(Clone, Copy, Default, DeviceSend)]
pub struct Transpose;

/// Double both image dimensions by nearest-neighbor resampling.
#[derive(Clone, Copy, Default, DeviceSend)]
pub struct Upsample;

/// Convert CHW storage into spatial rows of channels, retaining the image-shape witness.
#[derive(Clone, Copy, Default, DeviceSend)]
pub struct Flatten;

/// Convert spatial rows of channels back into CHW storage using the image-shape witness.
#[derive(Clone, Copy, Default, DeviceSend)]
pub struct Restore;

impl<C: AxisName, T: AxisName> Module<&HbmTensor<f32, m![1], m![C, T]>> for Transpose {
    type Output = HbmTensor<f32, m![1], m![T, C]>;

    fn forward(&self, _: &mut Device, _: &HbmTensor<f32, m![1], m![C, T]>) -> Self::Output {
        todo!("NPU transpose from channel-first temporal features to contiguous feature rows")
    }
}

impl<C: AxisName, H: AxisName, W: AxisName> Module<&Image<C, H, W>> for Upsample {
    type Output = Image<C, Double<H>, Double<W>>;

    fn forward(&self, _: &mut Device, _: &Image<C, H, W>) -> Self::Output {
        todo!("NPU nearest-neighbor spatial resampling by two")
    }
}

impl<C: AxisName, H: AxisName, W: AxisName> Module<&Image<C, H, W>> for Flatten {
    type Output = (memory::Rows<f32, Pixels<H, W>, C>, PhantomData<(H, W)>);

    fn forward(&self, _: &mut Device, _: &Image<C, H, W>) -> Self::Output {
        todo!("NPU transpose from CHW to row-major spatial positions and channels")
    }
}

impl<C: AxisName, H: AxisName, W: AxisName>
    Module<(&memory::Rows<f32, Pixels<H, W>, C>, PhantomData<(H, W)>)> for Restore
{
    type Output = Image<C, H, W>;

    fn forward(
        &self,
        _: &mut Device,
        _: (&memory::Rows<f32, Pixels<H, W>, C>, PhantomData<(H, W)>),
    ) -> Self::Output {
        todo!("NPU transpose from row-major spatial positions and channels to CHW")
    }
}
