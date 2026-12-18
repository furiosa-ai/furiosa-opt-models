//! Centered LayerNorm for Wan's residual blocks and output head.
//!
//! Each slice holds a consecutive run of features for one or more rows.
//! The tile fixes which slices reduce together, so each pass uses the original SRAM layout.

use super::{Chips, EPSILON, Hidden};
use crate::ops::normalization::Root;
use furiosa_opt_std::prelude::*;

type Features<E> = m![Hidden % ({ Symbol<E> })];
type Packets<E> = m![{ Features<E> } / 8];
type Lanes = m![Hidden % 8];
pub(super) type RowPackets<R, E> = m![{ R }, { Packets<E> }];
type Quarters<R, E> = m![{ RowPackets<R, E> }, Hidden % 8 / 4 % 2];
type FeaturePackets<R, E> = m![{ Packets<E> }, { R }];
type FeatureQuarters<R, E> = m![{ FeaturePackets<R, E> }, Hidden % 8 / 4 % 2];
type Statistics<R> = m![{ R }, 1 # 8];
type Slices<G, E, const N: usize> = m![{ G }, Hidden / ({ Symbol<E> }) # { N }];
type Groups<G, const N: usize> = m![{ G }, { Broadcast<N> }];
type Operand<C, S, E> = VrfTensor<f32, Chips, C, S, Features<E>>;

/// The head stores one feature run per slice. Residual tiles also carry a row axis.
pub(super) trait Layout<E: AxisName>: M {
    type Rows: M;
}

impl<E: AxisName> Layout<E> for Features<E> {
    type Rows = m![1];
}

impl<R: M, E: AxisName> Layout<E> for m![{ R }, { Features<E> }] {
    type Rows = R;
}

/// Load a per-feature operand for the pass that reads it.
pub(super) fn register<D: MaterializableScalar + FetchCast<f32>, C: M, S: M, E: AxisName>(
    device: &mut Device,
    feature: &DmTensor<D, Chips, C, S, Features<E>>,
) -> Operand<C, S, E> {
    device
        .sub
        .begin(feature.view())
        .fetch::<Packets<E>, Lanes>()
        .fetch_cast::<f32>()
        .collect::<Packets<E>, Lanes>()
        .to_vrf()
}

/// Timestep scales are offsets from one. Keep the gain in FP32 through modulation.
pub(super) fn gain<D: MaterializableScalar + FetchCast<f32>, C: M, S: M, E: AxisName>(
    device: &mut Device,
    scale: &DmTensor<D, Chips, C, S, Features<E>>,
) -> Operand<C, S, E> {
    device
        .main
        .begin(scale.view())
        .fetch::<Packets<E>, Lanes>()
        .fetch_cast::<f32>()
        .collect::<Packets<E>, Lanes>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_clip(ClipBinaryOpF32::Add, 1.0_f32)
        .vector_final()
        .to_vrf(&mut device.sub)
}

/// Reduce over each complete hidden row in FP32, then apply gain and shift and round to BF16.
/// The N slices in each group cover the hidden width in runs of E features.
pub(super) fn apply<G: M, C: M, E: AxisName, T: Layout<E>, const N: usize>(
    device: &mut Device,
    tile: &DmTensor<bf16, Chips, C, Slices<G, E, N>, T>,
    shift: &Operand<C, Slices<G, E, N>, E>,
    gain: &Operand<C, Slices<G, E, N>, E>,
    normalized: &mut DmTensor<bf16, Chips, C, Slices<G, E, N>, T>,
) {
    const {
        assert!(E::SIZE * N == Hidden::SIZE);
    }
    let mean: DmTensor<f32, Chips, C, Groups<G, N>, Statistics<T::Rows>> = device
        .main
        .begin(tile.view())
        .fetch::<RowPackets<T::Rows, E>, Lanes>()
        .fetch_cast::<f32>()
        .collect::<RowPackets<T::Rows, E>, Lanes>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<Quarters<T::Rows, E>, m![Hidden % 4]>()
        .vector_intra_slice_reduce::<Hidden, T::Rows, m![1 # 4]>(IntraSliceReduceOpF32::Add)
        .vector_fp_div(const { Hidden::SIZE as f32 })
        .vector_widen_pad::<m![1 # 8]>()
        .vector_inter_slice_reduce::<Groups<G, N>, T::Rows>(InterSliceReduceOpF32::Add)
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();
    // SAFETY: each row's reduced mean is replicated to its feature slices.
    let mean: DmTensor<f32, Chips, C, Slices<G, E, N>, Statistics<T::Rows>> =
        unsafe { mean.reshape() };
    let mean = device
        .sub
        .begin(mean.view())
        .fetch::<T::Rows, m![1 # 8]>()
        .collect::<T::Rows, m![1 # 8]>()
        .to_vrf::<Statistics<T::Rows>>();
    // Center twice from the same BF16 tile to avoid storing an FP32 tile between passes.
    let variance: DmTensor<f32, Chips, C, Groups<G, N>, Statistics<T::Rows>> = device
        .main
        .begin(tile.view())
        .fetch::<RowPackets<T::Rows, E>, Lanes>()
        .fetch_cast::<f32>()
        .collect::<RowPackets<T::Rows, E>, Lanes>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<Quarters<T::Rows, E>, m![Hidden % 4]>()
        .vector_fp_binary(FpBinaryOp::SubF, &mean)
        .vector_stash()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), Stash)
        .vector_intra_slice_reduce::<Hidden, T::Rows, m![1 # 4]>(IntraSliceReduceOpF32::Add)
        .vector_fp_div(const { Hidden::SIZE as f32 })
        .vector_widen_pad::<m![1 # 8]>()
        .vector_inter_slice_reduce::<Groups<G, N>, T::Rows>(InterSliceReduceOpF32::Add)
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();
    // SAFETY: each row's reduced variance is replicated to its feature slices.
    let variance: DmTensor<f32, Chips, C, Slices<G, E, N>, Statistics<T::Rows>> =
        unsafe { variance.reshape() };
    let inverse = Root::<T::Rows, m![1 # 8]>::of(&mut device.sub, variance.view(), |square| {
        square.vector_fp_binary(FpBinaryOp::AddF, EPSILON)
    })
    .to_vrf::<Statistics<T::Rows>>();
    device
        .main
        .begin(tile.view())
        .fetch::<FeaturePackets<T::Rows, E>, Lanes>()
        .fetch_cast::<f32>()
        .collect::<FeaturePackets<T::Rows, E>, Lanes>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<FeatureQuarters<T::Rows, E>, m![Hidden % 4]>()
        .vector_fp_binary(FpBinaryOp::SubF, &mean)
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &inverse)
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), gain)
        .vector_widen_concat::<FeaturePackets<T::Rows, E>, Lanes>()
        .vector_clip(ClipBinaryOpF32::Add, shift)
        .vector_final()
        .cast::<bf16, m![Hidden % 8 # 16]>()
        .commit_trim::<Lanes>()
        .commit_view(normalized.view_mut());
}
