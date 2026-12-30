//! Transposed convolutions over audio frames.

use crate::Module;
use crate::functional::convolution::frames::{Factor, Frames, Pads, Scaled, Window};
use crate::functional::convolution::tiling::Strategy;
use crate::functional::convolution::transpose::{
    Bias, Coefficients, Phased, Three, UpBand, unfold,
};
use crate::functional::convolution::{conv1d, frames, transpose};
use crate::tensor::memory::Transfer;
use core::borrow::Borrow;
use core::marker::PhantomData;
use furiosa_opt_std::prelude::*;

/// torch's transposed convolution `y[o, t] = b[o] + sum_c sum_k w[c, o, k] x[c, (t + pad - k) /
/// STRIDE]` over `STRIDE`-divisible `t + pad - k`; padding rows hold what `P` reads.
#[derive(DeviceSend, Transfer)]
#[transfer(manual)]
pub struct ConvolutionTranspose<W, B, const STRIDE: usize, P = ()> {
    pub weight: W,
    pub bias: B,
    pub pads: PhantomData<P>,
}

/// The phased coefficients and the bias of every phase on every chip of `X`.
/// Three taps into every phase of every output channel in FP32, the phases then unfolded into
/// consecutive rows.
impl<'x, In, Out, const STRIDE: usize, S, U, P, X, T, B> Module<&'x Frames<f32, In, S, X>>
    for ConvolutionTranspose<Coefficients<In, Out, STRIDE, X, T>, B, STRIDE, P>
where
    In: AxisName,
    Out: AxisName,
    S: Scaled<Factor<STRIDE>, Output = U>,
    U: Window,
    P: Pads,
    X: M,
    T: Borrow<HbmTensor<bf16, X, m![{ Symbol<Phased<Out, STRIDE>> }, Three, In]>>,
    B: Borrow<Bias<Out, STRIDE, X>>,
{
    type Output = Frames<f32, Out, U, X>;

    fn forward(&self, device: &mut Device, input: &'x Frames<f32, In, S, X>) -> Self::Output {
        const {
            assert!(matches!(
                Strategy::of(1, STRIDE * Out::SIZE, Three::SIZE, 1),
                Strategy::Dense
            ));
            assert!(U::SIZE == STRIDE * S::SIZE);
        };
        let phased = conv1d(
            &mut *device,
            input,
            1,
            self.weight.tensor(),
            self.bias.borrow(),
        );
        let mut output = Frames::<f32, Out, U, X>::new();
        unfold(device, &phased, &mut output);
        P::fill(device, &mut output, S::SAMPLES);
        output
    }
}

impl<'x, D: MaterializableScalar + FetchCast<bf16>, C: AxisName, S: Window, X: M, U>
    Module<&'x Frames<D, C, S, X>> for ConvolutionTranspose<U, (), 2>
where
    U: Borrow<UpBand<X>>,
{
    type Output = frames::Upsampled<i32, C, S, X>;

    fn forward(&self, device: &mut Device, input: &'x Frames<D, C, S, X>) -> Self::Output {
        transpose::interpolate_up(device, input, self.weight.borrow())
    }
}
