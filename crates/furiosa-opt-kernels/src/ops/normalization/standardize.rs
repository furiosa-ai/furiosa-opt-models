//! LayerNorm of rows in data memory: centered, scaled to unit variance, then gained and shifted.

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use super::{Root, SliceReduce};
use crate::Module;

/// A row's statistic in each slice that holds a part of the row.
type Statistic<R> = m![{ R }, 1 # 8];
type Lanes<W> = m![W % 8];
type Packets<W, R, P> = m![{ R }, W % ({ P }) / 8];
type Halves<W, R, P> = m![{ Packets<W, R, P> }, W % 8 / 4 % 2];

/// `bf16((x - mean) / sqrt(var + eps) * gain + shift)` over `Width`, FP32 inside and rounded once;
/// `EPS` holds epsilon's FP32 bits.
///
/// - Each slice holds a run of `Part` features of the same rows; statistics sum across the runs.
/// - The variance is that of the centered rows, read again from the BF16 tile.
#[derive(Clone, Copy, Debug, Default, DeviceSend)]
pub struct Standardize<Width, const EPS: usize>(PhantomData<fn() -> Width>);

impl<Width, const EPS: usize> Standardize<Width, EPS> {
    pub const fn new() -> Self {
        Self(PhantomData)
    }
}

impl<'x, 'g, 's, Width: AxisName, Part: Count + 'static, X: M, C: M, S, R: M, const EPS: usize>
    Module<(
        &'x DmTensor<bf16, X, C, S, Pair<R, Modulo<Symbol<Width>, Part>>>,
        &'g VrfTensor<f32, X, C, S, Modulo<Symbol<Width>, Part>>,
        &'s VrfTensor<f32, X, C, S, Modulo<Symbol<Width>, Part>>,
    )> for Standardize<Width, EPS>
where
    S: SliceReduce<Width, Part>,
{
    type Output = DmTensor<bf16, X, C, S, Pair<R, Modulo<Symbol<Width>, Part>>>;

    fn forward(
        &self,
        device: &mut Device,
        (rows, gain, shift): (
            &'x DmTensor<bf16, X, C, S, Pair<R, Modulo<Symbol<Width>, Part>>>,
            &'g VrfTensor<f32, X, C, S, Modulo<Symbol<Width>, Part>>,
            &'s VrfTensor<f32, X, C, S, Modulo<Symbol<Width>, Part>>,
        ),
    ) -> Self::Output {
        const {
            assert!(
                !S::CROSS_CLUSTER,
                "Standardize reduces within a cluster, so each holds whole rows"
            );
        }
        let mean: DmTensor<f32, X, C, S::Reduced, Statistic<R>> = device
            .main
            .begin(rows.view())
            .fetch::<Packets<Width, R, Part>, Lanes<Width>>()
            .fetch_cast::<f32>()
            .collect::<Packets<Width, R, Part>, Lanes<Width>>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<Halves<Width, R, Part>, m![Width % 4]>()
            .vector_intra_slice_reduce::<Width, R, m![1 # 4]>(IntraSliceReduceOpF32::Add)
            .vector_fp_div(const { Width::SIZE as f32 })
            .vector_widen_pad::<m![1 # 8]>()
            .vector_inter_slice_reduce::<S::Reduced, R>(InterSliceReduceOpF32::Add)
            .vector_final()
            .commit_trim::<m![1 # 8]>()
            .commit();
        // SAFETY: every slice of a row's run holds a copy of the row's mean.
        let mean: DmTensor<f32, X, C, S, Statistic<R>> = unsafe { mean.reshape() };
        let mean: VrfTensor<f32, X, C, S, Statistic<R>> = device
            .sub
            .begin(mean.view())
            .fetch::<R, m![1 # 8]>()
            .collect::<R, m![1 # 8]>()
            .to_vrf();
        let variance: DmTensor<f32, X, C, S::Reduced, Statistic<R>> = device
            .main
            .begin(rows.view())
            .fetch::<Packets<Width, R, Part>, Lanes<Width>>()
            .fetch_cast::<f32>()
            .collect::<Packets<Width, R, Part>, Lanes<Width>>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<Halves<Width, R, Part>, m![Width % 4]>()
            .vector_fp_binary(FpBinaryOp::SubF, &mean)
            .vector_stash()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), Stash)
            .vector_intra_slice_reduce::<Width, R, m![1 # 4]>(IntraSliceReduceOpF32::Add)
            .vector_fp_div(const { Width::SIZE as f32 })
            .vector_widen_pad::<m![1 # 8]>()
            .vector_inter_slice_reduce::<S::Reduced, R>(InterSliceReduceOpF32::Add)
            .vector_final()
            .commit_trim::<m![1 # 8]>()
            .commit();
        // SAFETY: every slice of a row's run holds a copy of the row's variance.
        let variance: DmTensor<f32, X, C, S, Statistic<R>> = unsafe { variance.reshape() };
        let inverse = Root::<R, m![1 # 8]>::of(&mut device.sub, variance.view(), |square| {
            square.vector_fp_binary(FpBinaryOp::AddF, const { f32::from_bits(EPS as u32) })
        })
        .to_vrf::<Statistic<R>>();
        device
            .main
            .begin(rows.view())
            .fetch::<Packets<Width, R, Part>, Lanes<Width>>()
            .fetch_cast::<f32>()
            .collect::<Packets<Width, R, Part>, Lanes<Width>>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<Halves<Width, R, Part>, m![Width % 4]>()
            .vector_fp_binary(FpBinaryOp::SubF, &mean)
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &inverse)
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), gain)
            .vector_widen_concat::<Packets<Width, R, Part>, Lanes<Width>>()
            .vector_clip(ClipBinaryOpF32::Add, shift)
            .vector_final()
            .cast::<bf16, m![Width % 8 # 16]>()
            .commit_trim::<Lanes<Width>>()
            .commit()
    }
}
