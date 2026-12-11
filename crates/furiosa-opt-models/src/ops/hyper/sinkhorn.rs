//! Doubly-stochastic Sinkhorn-Knopp projection over per-row `[Source, Target]` FP32 logits.

use super::{BalancePerSlice, BalanceSlices, EPSILON, MatrixHbm, SINKHORN_ITERS, decode_eps};
use crate::Op;
use crate::load::Load;
use crate::tensor::memory::residency::Residency;
use core::marker::PhantomData;
use furiosa_opt_std::prelude::*;

type LogitsDm<Chips, Cluster, Slice, LocalRows, Source, Target> =
    DmTensor<f32, Chips, Cluster, Slice, m![{ LocalRows }, Source, Target]>;
type RowScale<Chips, Cluster, Slice, LocalRows, Source> =
    VrfTensor<f32, Chips, Cluster, Slice, m![{ LocalRows }, Source, 1 # 8]>;
type ColScale<Chips, Cluster, Slice, LocalRows, Target> =
    VrfTensor<f32, Chips, Cluster, Slice, m![{ LocalRows }, Target # 8]>;
type BalanceCluster<Rows> =
    m![Rows / ({ Symbol<BalancePerSlice<Rows>> }) / ({ Symbol<BalanceSlices<Rows>> }) # 2];
type BalanceSlice<Rows> =
    m![Rows / ({ Symbol<BalancePerSlice<Rows>> }) % ({ Symbol<BalanceSlices<Rows>> }) # 256];
type BalanceLocal<Rows> = m![Rows % ({ Symbol<BalancePerSlice<Rows>> })];

/// Projects `[Rows, Source, Target]` FP32 logits onto doubly-stochastic matrices via Sinkhorn-Knopp.
///
/// Computes `M_0 = softmax_target(logits) + eps`, then runs `ITERS` scaling-vector normalizations
/// (an initial column normalization followed by `ITERS - 1` row/column pairs) with denominator
/// `sum + eps` in FP32, keeping `M_0` untouched and materializing `M_0 * u * v` once at the end.
#[derive(Clone, Copy, Debug, PartialEq, Eq, DeviceSend, Load, Residency)]
pub struct Sinkhorn<
    Streams,
    const ITERS: usize = SINKHORN_ITERS,
    const EPSILON: usize = { self::EPSILON },
>(PhantomData<Streams>);

impl<Streams, const ITERS: usize, const EPSILON: usize> Sinkhorn<Streams, ITERS, EPSILON> {
    /// Constructs a stateless Sinkhorn-Knopp projection leaf.
    pub const fn new() -> Self {
        Self(PhantomData)
    }

    /// Returns the decoded FP32 stabilization epsilon.
    pub const fn epsilon() -> f32 {
        decode_eps::<EPSILON>()
    }

    /// Balances a DM-resident `[LocalRows, Source, Target]` logit tensor directly into `into`.
    pub(crate) fn balance_dm<
        Chips: M,
        Cluster: M,
        Slice: M,
        LocalRows: M,
        Source: AxisName,
        Target: AxisName,
        OutE: M,
    >(
        device: &mut Device,
        logits: DmTensorView<'_, f32, Chips, Cluster, Slice, m![{ LocalRows }, Source, Target]>,
        into: DmTensorViewMut<'_, f32, Chips, Cluster, Slice, OutE>,
    ) where
        Streams: AxisName,
    {
        const {
            assert!(
                Streams::SIZE >= 1 && Streams::SIZE <= 4,
                "Sinkhorn Way4 vector path supports 1..=4 streams"
            );
            assert!(Source::SIZE == Streams::SIZE && Target::SIZE == Streams::SIZE);
        }

        let eps = const { decode_eps::<EPSILON>() };
        let eps_term = const { decode_eps::<EPSILON>() / Streams::SIZE as f32 };

        let top: RowScale<Chips, Cluster, Slice, LocalRows, Source> = device
            .main
            .begin(logits.clone())
            .fetch::<m![{ LocalRows }, Source], m![Target # 8]>()
            .fetch_cast::<f32>()
            .collect::<m![{ LocalRows }, Source], m![Target # 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_trim::<m![Target # 4]>()
            .vector_intra_slice_reduce::<Target, m![{ LocalRows }, Source], m![1 # 4]>(
                IntraSliceReduceOpF32::Max,
            )
            .vector_widen_pad::<m![1 # 8]>()
            .vector_final()
            .to_vrf(&mut device.sub);

        let total: RowScale<Chips, Cluster, Slice, LocalRows, Source> = device
            .main
            .begin(logits.clone())
            .fetch::<m![{ LocalRows }, Source], m![Target # 8]>()
            .fetch_cast::<f32>()
            .collect::<m![{ LocalRows }, Source], m![Target # 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_trim::<m![Target # 4]>()
            .vector_fp_binary(FpBinaryOp::SubF, &top)
            .vector_fp_unary(FpUnaryOp::Exp)
            .vector_intra_slice_reduce::<Target, m![{ LocalRows }, Source], m![1 # 4]>(
                IntraSliceReduceOpF32::Add,
            )
            .vector_widen_pad::<m![1 # 8]>()
            .vector_final()
            .to_vrf(&mut device.sub);

        let matrix: LogitsDm<Chips, Cluster, Slice, LocalRows, Source, Target> = device
            .main
            .begin(logits)
            .fetch::<m![{ LocalRows }, Source], m![Target # 8]>()
            .fetch_cast::<f32>()
            .collect::<m![{ LocalRows }, Source], m![Target # 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_trim::<m![Target # 4]>()
            .vector_fp_binary(FpBinaryOp::SubF, &top)
            .vector_fp_unary(FpUnaryOp::Exp)
            .vector_fp_div(&total)
            .vector_widen_pad::<m![Target # 8]>()
            .vector_clip(ClipBinaryOpF32::Add, eps)
            .vector_final()
            .commit_trim::<m![Target]>()
            .commit();

        if const { ITERS == 0 } {
            device
                .main
                .begin(matrix.view())
                .fetch::<m![{ LocalRows }, Source], m![Target # 8]>()
                .fetch_cast::<f32>()
                .collect::<m![{ LocalRows }, Source], m![Target # 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_final()
                .commit_trim::<m![Target]>()
                .commit_view(into);
            return;
        }

        let mut v: ColScale<Chips, Cluster, Slice, LocalRows, Target> = device
            .main
            .begin(matrix.view())
            .fetch::<m![{ LocalRows }, Source], m![Target # 8]>()
            .collect::<m![{ LocalRows }, Source], m![Target # 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_trim::<m![Target # 4]>()
            .vector_fp_binary(FpBinaryOp::AddF, eps_term)
            .vector_intra_slice_reduce::<Source, m![{ LocalRows }], m![Target # 4]>(
                IntraSliceReduceOpF32::Add,
            )
            .vector_fp_div_with_mode(BinaryArgMode::Mode10, 1.0f32)
            .vector_widen_pad::<m![Target # 8]>()
            .vector_final()
            .to_vrf(&mut device.sub);

        if const { ITERS == 1 } {
            device
                .main
                .begin(matrix.view())
                .fetch::<m![{ LocalRows }, Source], m![Target # 8]>()
                .collect::<m![{ LocalRows }, Source], m![Target # 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_trim::<m![Target # 4]>()
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), &v)
                .vector_widen_pad::<m![Target # 8]>()
                .vector_final()
                .commit_trim::<m![Target]>()
                .commit_view(into);
            return;
        }

        let mut u: RowScale<Chips, Cluster, Slice, LocalRows, Source> = device
            .main
            .begin(matrix.view())
            .fetch::<m![{ LocalRows }, Source], m![Target # 8]>()
            .collect::<m![{ LocalRows }, Source], m![Target # 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_trim::<m![Target # 4]>()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), &v)
            .vector_fp_binary(FpBinaryOp::AddF, eps_term)
            .vector_intra_slice_reduce::<Target, m![{ LocalRows }, Source], m![1 # 4]>(
                IntraSliceReduceOpF32::Add,
            )
            .vector_fp_div_with_mode(BinaryArgMode::Mode10, 1.0f32)
            .vector_widen_pad::<m![1 # 8]>()
            .vector_final()
            .to_vrf(&mut device.sub);

        v = Self::col_step(device, &matrix, &u, &v, eps_term);

        #[unroll]
        for _ in 0..const { ITERS.saturating_sub(2) } {
            u = Self::row_step(device, &matrix, &u, &v, eps_term);
            v = Self::col_step(device, &matrix, &u, &v, eps_term);
        }

        device
            .main
            .begin(matrix.view())
            .fetch::<m![{ LocalRows }, Source], m![Target # 8]>()
            .collect::<m![{ LocalRows }, Source], m![Target # 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_trim::<m![Target # 4]>()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &u)
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), &v)
            .vector_widen_pad::<m![Target # 8]>()
            .vector_final()
            .commit_trim::<m![Target]>()
            .commit_view(into);
    }

    pub(crate) fn balance_dm_rolled<
        Chips: M,
        Cluster: M,
        Slice: M,
        LocalRows: M,
        Source: AxisName,
        Target: AxisName,
    >(
        device: &mut Device,
        logits: DmTensorView<'_, f32, Chips, Cluster, Slice, m![{ LocalRows }, Source, Target]>,
    ) -> LogitsDm<Chips, Cluster, Slice, LocalRows, Source, Target>
    where
        Streams: AxisName,
    {
        const {
            assert!(Streams::SIZE >= 1 && Streams::SIZE <= 4);
            assert!(Source::SIZE == Streams::SIZE && Target::SIZE == Streams::SIZE);
            assert!(ITERS >= 2);
        }

        let eps = const { decode_eps::<EPSILON>() };
        let eps_term = const { decode_eps::<EPSILON>() / Streams::SIZE as f32 };

        let top: RowScale<Chips, Cluster, Slice, LocalRows, Source> = device
            .main
            .begin(logits.clone())
            .fetch::<m![{ LocalRows }, Source], m![Target # 8]>()
            .fetch_cast::<f32>()
            .collect::<m![{ LocalRows }, Source], m![Target # 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_trim::<m![Target # 4]>()
            .vector_intra_slice_reduce::<Target, m![{ LocalRows }, Source], m![1 # 4]>(
                IntraSliceReduceOpF32::Max,
            )
            .vector_widen_pad::<m![1 # 8]>()
            .vector_final()
            .to_vrf(&mut device.sub);

        let total: RowScale<Chips, Cluster, Slice, LocalRows, Source> = device
            .main
            .begin(logits.clone())
            .fetch::<m![{ LocalRows }, Source], m![Target # 8]>()
            .fetch_cast::<f32>()
            .collect::<m![{ LocalRows }, Source], m![Target # 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_trim::<m![Target # 4]>()
            .vector_fp_binary(FpBinaryOp::SubF, &top)
            .vector_fp_unary(FpUnaryOp::Exp)
            .vector_intra_slice_reduce::<Target, m![{ LocalRows }, Source], m![1 # 4]>(
                IntraSliceReduceOpF32::Add,
            )
            .vector_widen_pad::<m![1 # 8]>()
            .vector_final()
            .to_vrf(&mut device.sub);

        let matrix: LogitsDm<Chips, Cluster, Slice, LocalRows, Source, Target> = device
            .main
            .begin(logits)
            .fetch::<m![{ LocalRows }, Source], m![Target # 8]>()
            .fetch_cast::<f32>()
            .collect::<m![{ LocalRows }, Source], m![Target # 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_trim::<m![Target # 4]>()
            .vector_fp_binary(FpBinaryOp::SubF, &top)
            .vector_fp_unary(FpUnaryOp::Exp)
            .vector_fp_div(&total)
            .vector_widen_pad::<m![Target # 8]>()
            .vector_clip(ClipBinaryOpF32::Add, eps)
            .vector_final()
            .commit_trim::<m![Target]>()
            .commit();

        let mut v_dm: DmTensor<f32, Chips, Cluster, Slice, m![{ LocalRows }, Target # 8]> = device
            .main
            .begin(matrix.view())
            .fetch::<m![{ LocalRows }, Source], m![Target # 8]>()
            .collect::<m![{ LocalRows }, Source], m![Target # 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_trim::<m![Target # 4]>()
            .vector_fp_binary(FpBinaryOp::AddF, eps_term)
            .vector_intra_slice_reduce::<Source, m![{ LocalRows }], m![Target # 4]>(
                IntraSliceReduceOpF32::Add,
            )
            .vector_fp_div_with_mode(BinaryArgMode::Mode10, 1.0f32)
            .vector_widen_pad::<m![Target # 8]>()
            .vector_final()
            .commit_trim::<m![Target # 8]>()
            .commit();

        let v0: ColScale<Chips, Cluster, Slice, LocalRows, Target> = device
            .sub
            .begin(v_dm.view())
            .fetch::<m![{ LocalRows }], m![Target # 8]>()
            .collect::<m![{ LocalRows }], m![Target # 8]>()
            .to_vrf();

        let mut u_dm: DmTensor<f32, Chips, Cluster, Slice, m![{ LocalRows }, Source, 1 # 8]> =
            device
                .main
                .begin(matrix.view())
                .fetch::<m![{ LocalRows }, Source], m![Target # 8]>()
                .collect::<m![{ LocalRows }, Source], m![Target # 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_trim::<m![Target # 4]>()
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), &v0)
                .vector_fp_binary(FpBinaryOp::AddF, eps_term)
                .vector_intra_slice_reduce::<Target, m![{ LocalRows }, Source], m![1 # 4]>(
                    IntraSliceReduceOpF32::Add,
                )
                .vector_fp_div_with_mode(BinaryArgMode::Mode10, 1.0f32)
                .vector_widen_pad::<m![1 # 8]>()
                .vector_final()
                .commit_trim::<m![1 # 8]>()
                .commit();
        drop(v0);

        for _ in 0..const { ITERS - 1 } {
            let u_vrf: RowScale<Chips, Cluster, Slice, LocalRows, Source> = device
                .sub
                .begin(u_dm.view())
                .fetch::<m![{ LocalRows }, Source], m![1 # 8]>()
                .collect::<m![{ LocalRows }, Source], m![1 # 8]>()
                .to_vrf();
            let v_vrf: ColScale<Chips, Cluster, Slice, LocalRows, Target> = device
                .sub
                .begin(v_dm.view())
                .fetch::<m![{ LocalRows }], m![Target # 8]>()
                .collect::<m![{ LocalRows }], m![Target # 8]>()
                .to_vrf();
            v_dm = device
                .main
                .begin(matrix.view())
                .fetch::<m![{ LocalRows }, Source], m![Target # 8]>()
                .collect::<m![{ LocalRows }, Source], m![Target # 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_trim::<m![Target # 4]>()
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &u_vrf)
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), &v_vrf)
                .vector_fp_binary(FpBinaryOp::AddF, eps_term)
                .vector_intra_slice_reduce::<Source, m![{ LocalRows }], m![Target # 4]>(
                    IntraSliceReduceOpF32::Add,
                )
                .vector_fp_div_with_mode(BinaryArgMode::Mode10, &v_vrf)
                .vector_widen_pad::<m![Target # 8]>()
                .vector_final()
                .commit_trim::<m![Target # 8]>()
                .commit();
            drop(v_vrf);

            let v_next: ColScale<Chips, Cluster, Slice, LocalRows, Target> = device
                .sub
                .begin(v_dm.view())
                .fetch::<m![{ LocalRows }], m![Target # 8]>()
                .collect::<m![{ LocalRows }], m![Target # 8]>()
                .to_vrf();
            u_dm = device
                .main
                .begin(matrix.view())
                .fetch::<m![{ LocalRows }, Source], m![Target # 8]>()
                .collect::<m![{ LocalRows }, Source], m![Target # 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_trim::<m![Target # 4]>()
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &u_vrf)
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), &v_next)
                .vector_fp_binary(FpBinaryOp::AddF, eps_term)
                .vector_intra_slice_reduce::<Target, m![{ LocalRows }, Source], m![1 # 4]>(
                    IntraSliceReduceOpF32::Add,
                )
                .vector_fp_div_with_mode(BinaryArgMode::Mode10, &u_vrf)
                .vector_widen_pad::<m![1 # 8]>()
                .vector_final()
                .commit_trim::<m![1 # 8]>()
                .commit();
            drop(u_vrf);
            drop(v_next);
        }

        let u_fin: RowScale<Chips, Cluster, Slice, LocalRows, Source> = device
            .sub
            .begin(u_dm.view())
            .fetch::<m![{ LocalRows }, Source], m![1 # 8]>()
            .collect::<m![{ LocalRows }, Source], m![1 # 8]>()
            .to_vrf();
        let v_fin: ColScale<Chips, Cluster, Slice, LocalRows, Target> = device
            .sub
            .begin(v_dm.view())
            .fetch::<m![{ LocalRows }], m![Target # 8]>()
            .collect::<m![{ LocalRows }], m![Target # 8]>()
            .to_vrf();
        device
            .main
            .begin(matrix.view())
            .fetch::<m![{ LocalRows }, Source], m![Target # 8]>()
            .collect::<m![{ LocalRows }, Source], m![Target # 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_trim::<m![Target # 4]>()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &u_fin)
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), &v_fin)
            .vector_widen_pad::<m![Target # 8]>()
            .vector_final()
            .commit_trim::<m![Target]>()
            .commit()
    }

    fn row_step<
        Chips: M,
        Cluster: M,
        Slice: M,
        LocalRows: M,
        Source: AxisName,
        Target: AxisName,
    >(
        device: &mut Device,
        matrix: &LogitsDm<Chips, Cluster, Slice, LocalRows, Source, Target>,
        u: &RowScale<Chips, Cluster, Slice, LocalRows, Source>,
        v: &ColScale<Chips, Cluster, Slice, LocalRows, Target>,
        eps_term: f32,
    ) -> RowScale<Chips, Cluster, Slice, LocalRows, Source> {
        device
            .main
            .begin(matrix.view())
            .fetch::<m![{ LocalRows }, Source], m![Target # 8]>()
            .collect::<m![{ LocalRows }, Source], m![Target # 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_trim::<m![Target # 4]>()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), u)
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), v)
            .vector_fp_binary(FpBinaryOp::AddF, eps_term)
            .vector_intra_slice_reduce::<Target, m![{ LocalRows }, Source], m![1 # 4]>(
                IntraSliceReduceOpF32::Add,
            )
            .vector_fp_div_with_mode(BinaryArgMode::Mode10, u)
            .vector_widen_pad::<m![1 # 8]>()
            .vector_final()
            .to_vrf(&mut device.sub)
    }

    fn col_step<
        Chips: M,
        Cluster: M,
        Slice: M,
        LocalRows: M,
        Source: AxisName,
        Target: AxisName,
    >(
        device: &mut Device,
        matrix: &LogitsDm<Chips, Cluster, Slice, LocalRows, Source, Target>,
        u: &RowScale<Chips, Cluster, Slice, LocalRows, Source>,
        v: &ColScale<Chips, Cluster, Slice, LocalRows, Target>,
        eps_term: f32,
    ) -> ColScale<Chips, Cluster, Slice, LocalRows, Target> {
        device
            .main
            .begin(matrix.view())
            .fetch::<m![{ LocalRows }, Source], m![Target # 8]>()
            .collect::<m![{ LocalRows }, Source], m![Target # 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_trim::<m![Target # 4]>()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), u)
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), v)
            .vector_fp_binary(FpBinaryOp::AddF, eps_term)
            .vector_intra_slice_reduce::<Source, m![{ LocalRows }], m![Target # 4]>(
                IntraSliceReduceOpF32::Add,
            )
            .vector_fp_div_with_mode(BinaryArgMode::Mode10, v)
            .vector_widen_pad::<m![Target # 8]>()
            .vector_final()
            .to_vrf(&mut device.sub)
    }
}

impl<Streams, const ITERS: usize, const EPSILON: usize> Default
    for Sinkhorn<Streams, ITERS, EPSILON>
{
    fn default() -> Self {
        Self::new()
    }
}

impl<
    Chips: M,
    Rows: AxisName,
    Streams: AxisName,
    Source: AxisName,
    Target: AxisName,
    const ITERS: usize,
    const EPSILON: usize,
> Op<&MatrixHbm<Chips, Rows, Source, Target>> for Sinkhorn<Streams, ITERS, EPSILON>
{
    type Output = MatrixHbm<Chips, Rows, Source, Target>;

    fn forward(
        &self,
        device: &mut Device,
        logits: &MatrixHbm<Chips, Rows, Source, Target>,
    ) -> Self::Output {
        type Dm<C, R, Sr, Tg> =
            LogitsDm<C, BalanceCluster<R>, BalanceSlice<R>, BalanceLocal<R>, Sr, Tg>;

        let dm: Dm<Chips, Rows, Source, Target> = logits.view().to_dm(&mut device.tdma);
        let mut balanced: Dm<Chips, Rows, Source, Target> = DmTensor::new();
        Self::balance_dm::<
            Chips,
            BalanceCluster<Rows>,
            BalanceSlice<Rows>,
            BalanceLocal<Rows>,
            Source,
            Target,
            _,
        >(device, dm.view(), balanced.view_mut());
        balanced.to_hbm(&mut device.tdma)
    }
}
