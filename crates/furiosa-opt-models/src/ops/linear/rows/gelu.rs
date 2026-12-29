//! Rows projected and activated before they leave data memory.

use super::{B, Nr, Result, Rows, Sink};
use crate::ops::pointwise::add::Term;
use furiosa_opt_std::prelude::*;

/// `2 sqrt(2 / pi)`, the slope of the gate's argument at zero.
const SLOPE: f32 = 1.595_769_1;

/// The cubic coefficient of the approximate GELU.
const CUBIC: f32 = 0.044_715;

/// A block's eight rows a slice, eight features a packet.
type Time<I, O, R> = m![{ B<R> } % 8, O % ({ Nr<I, O, R> }) / 8];
type Narrow<I, O, R> = m![{ B<R> } % 8, O % ({ Nr<I, O, R> }) / 4];

/// Rows stored through the approximate GELU.
pub(super) struct Gelu<T>(pub(super) T);

/// `x / 2 * (1 + tanh(c (x + a x³)))` is `x * sigmoid(2 c x (1 + a x²))`: the sigmoid first, `x`
/// held in the stash, then its product with the sums.
impl<I: AxisName, O: AxisName, R: AxisName, Chips: M, T> Sink<f32, I, O, R, Chips> for Gelu<T>
where
    T: Sink<bf16, I, O, R, Chips, Order = Rows<I, O, R>>,
{
    type Envelope = R;
    type Order = Rows<I, O, R>;

    fn store(
        &mut self,
        device: &mut Device,
        sums: &Result<f32, I, O, R, Chips, Self::Order>,
        at: (usize, usize),
    ) {
        let gate: Result<f32, I, O, R, Chips, Rows<I, O, R>> = device
            .main
            .begin(sums.view())
            .fetch::<Time<I, O, R>, m![O % 8]>()
            .collect::<Time<I, O, R>, m![O % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<Narrow<I, O, R>, m![O % 4]>()
            .vector_stash()
            .vector_fp_binary_with_mode(
                FpBinaryOp::MulF(FpMulAlu::Mul0),
                BinaryArgMode::Mode00,
                0.0_f32,
            )
            .vector_fp_ternary(FpTernaryOp::FmaF, (SLOPE * CUBIC, SLOPE))
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), Stash)
            .vector_fp_unary(FpUnaryOp::Sigmoid)
            .vector_widen_concat::<Time<I, O, R>, m![O % 8]>()
            .vector_final()
            .commit_trim::<m![O % 8]>()
            .commit();
        let active: Result<bf16, I, O, R, Chips, Rows<I, O, R>> = device
            .main
            .begin_interleaved::<Term, _, _, _, _, _>(sums.view(), gate.view())
            .fetch::<m![{ Time<I, O, R> }, Term], m![O % 8]>()
            .collect::<m![{ Time<I, O, R> }, Term], m![O % 8]>()
            .vector_init()
            .vector_intra_slice_unzip::<Term, Time<I, O, R>>()
            .vector_narrow_split::<Narrow<I, O, R>, m![O % 4]>()
            .vector_fp_zip(FpBinaryOp::MulF(FpMulAlu::Mul0))
            .vector_widen_concat::<Time<I, O, R>, m![O % 8]>()
            .vector_final()
            .cast::<bf16, m![O % 8 # 16]>()
            .commit_trim::<m![O % 8]>()
            .commit();
        self.0.store(device, &active, at);
    }
}
