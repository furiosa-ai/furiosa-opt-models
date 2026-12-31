//! SnakeBeta over the fixed-point copy of an up-sampled signal: `u + sin^2(alpha u) / beta`, with
//! the sine argument reduced to one period exactly in fixed point.
use crate::tensor::memory::Transfer;
use core::borrow::Borrow;
use core::f32::consts::TAU;
use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use super::Term;
use super::frames::{Blocks, Phase, Row, Stereo, Upsampled, Window};
use super::transpose::INTEGER;
use crate::Module;
use crate::tensor::Chip;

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
        let periods: Parameter<i32, S, C, X> = periods.to_dm(&mut device.tdma);
        let periods: Operand<i32, S, C, X> = device
            .sub
            .begin(periods.view())
            .fetch::<m![C / 8], m![C % 8]>()
            .collect::<m![C / 8], m![C % 8]>()
            .to_vrf();
        let offset: Parameter<i32, S, C, X> = offset.to_dm(&mut device.tdma);
        let offset: Operand<i32, S, C, X> = device
            .sub
            .begin(offset.view())
            .fetch::<m![C / 8], m![C % 8]>()
            .collect::<m![C / 8], m![C % 8]>()
            .to_vrf();
        let weight: Parameter<f32, S, C, X> = weight.to_dm(&mut device.tdma);
        let weight: Operand<f32, S, C, X> = device
            .sub
            .begin(weight.view())
            .fetch::<m![C / 8], m![C % 8]>()
            .collect::<m![C / 8], m![C % 8]>()
            .to_vrf();
        device
            .main
            .begin_interleaved::<Term, _, _, _, _, _>(fixed.view(), fixed.view())
            .fetch::<m![{ Row<S> }, Phase, C / 8, Term], m![C % 8]>()
            .collect::<m![{ Row<S> }, Phase, C / 8, Term], m![C % 8]>()
            .vector_init()
            .vector_intra_slice_unzip::<Term, m![{ Row<S> }, Phase, C / 8]>()
            .vector_fxp(FxpBinaryOp::MulFxp, &periods, ())
            .vector_fxp(FxpBinaryOp::LeftShift, 12, ())
            .vector_fxp(FxpBinaryOp::LogicRightShift, 11, ())
            .vector_fxp(FxpBinaryOp::AddFxp, (), &offset)
            .vector_fxp_to_fp(INTEGER)
            .vector_narrow_split::<m![{ Row<S> }, Phase, C / 4], m![C % 4]>()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), TAU, ())
            .vector_fp_unary(FpUnaryOp::Cos, true, false)
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), &weight, ())
            .vector_fp_zip(FpBinaryOp::AddF)
            .vector_widen_concat::<m![{ Row<S> }, Phase, C / 8], m![C % 8]>()
            .vector_final()
            .cast::<bf16, m![C % 8 # 16]>()
            .commit_trim::<m![C % 8]>()
            .commit()
    }
}
