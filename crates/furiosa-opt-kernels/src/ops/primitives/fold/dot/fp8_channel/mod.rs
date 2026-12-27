//! FP8 per-channel 2-operand contraction (Weight-in-TRF and Act-in-TRF): reduces full `K` in the
//! DPE before multiplying activation and weight scales once in VE.

use furiosa_opt_std::prelude::*;

use super::{Contract, ContractScalar};

mod act;
mod stationary;

pub(crate) use stationary::Descale;

pub(super) const FP8_BYTES: usize = 1;
pub(super) const FP8_CHUNK: usize = 64;

/// Shared VE post-contraction scaling helpers for per-channel FP8 contractions.
pub(super) struct ChannelScale;

impl ChannelScale {
    pub(super) fn raw_view<
        DstD,
        Chips,
        Cluster,
        DstSlice,
        Time,
        Lane,
        ActScale,
        WeightScale,
        DstElem,
    >(
        main: &mut TuContext<{ Tu::Main }>,
        raw: DmTensorView<'_, f32, Chips, Cluster, DstSlice, m![{ Time }, { Lane }]>,
        act_scales: &VrfTensor<f32, Chips, Cluster, DstSlice, ActScale>,
        weight_scales: &VrfTensor<f32, Chips, Cluster, DstSlice, WeightScale>,
        dst: DmTensorViewMut<'_, DstD, Chips, Cluster, DstSlice, DstElem>,
    ) where
        DstD: ContractScalar,
        Chips: M,
        Cluster: M,
        DstSlice: M,
        Time: M,
        Lane: M,
        ActScale: M,
        WeightScale: M,
        DstElem: M,
    {
        let scaled = main
            .begin(raw)
            .fetch::<Time, Lane>()
            .collect::<Time, Lane>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![{ Time }, { Lane } / 4], m![{ Lane } % 4]>()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), weight_scales)
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), act_scales)
            .vector_widen_concat::<Time, Lane>()
            .vector_final();
        DstD::commit_view(scaled, dst);
    }

    pub(super) fn raw_transposed<
        DstD,
        Chips,
        Cluster,
        DstSlice,
        Time,
        Lane,
        ActScale,
        WeightScale,
        Outer,
        Inner,
        DstElem,
    >(
        main: &mut TuContext<{ Tu::Main }>,
        raw: DmTensorView<'_, f32, Chips, Cluster, DstSlice, m![{ Time }, { Lane }]>,
        act_scales: &VrfTensor<f32, Chips, Cluster, DstSlice, ActScale>,
        weight_scales: &VrfTensor<f32, Chips, Cluster, DstSlice, WeightScale>,
        dst: DmTensorViewMut<'_, DstD, Chips, Cluster, DstSlice, DstElem>,
    ) where
        DstD: ContractScalar,
        Chips: M,
        Cluster: M,
        DstSlice: M,
        Time: M,
        Lane: M,
        ActScale: M,
        WeightScale: M,
        Outer: M,
        Inner: M,
        DstElem: M,
    {
        let scaled = main
            .begin(raw)
            .fetch::<Time, Lane>()
            .collect::<Time, Lane>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![{ Time }, { Lane } / 4], m![{ Lane } % 4]>()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), weight_scales)
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), act_scales)
            .vector_widen_concat::<Time, Lane>()
            .vector_final();
        DstD::commit_transposed::<_, _, _, _, _, _, _, Outer, Inner, _>(scaled, dst);
    }

    pub(super) fn reduced_view<
        DstD,
        Chips,
        Cluster,
        Slice,
        DstSlice,
        Time,
        ReducedTime,
        Lane,
        ActScale,
        WeightScale,
        DstElem,
    >(
        lane: ContractTensor<'_, { Tu::Main }, f32, Chips, Cluster, Slice, Time, Lane>,
        act_scales: &VrfTensor<f32, Chips, Cluster, DstSlice, ActScale>,
        weight_scales: &VrfTensor<f32, Chips, Cluster, DstSlice, WeightScale>,
        dst: DmTensorViewMut<'_, DstD, Chips, Cluster, DstSlice, DstElem>,
    ) where
        DstD: ContractScalar,
        Chips: M,
        Cluster: M,
        Slice: M,
        DstSlice: M,
        Time: M,
        ReducedTime: M,
        Lane: M,
        ActScale: M,
        WeightScale: M,
        DstElem: M,
    {
        let scaled = lane
            .vector_init()
            .vector_inter_slice_reduce::<DstSlice, ReducedTime>(InterSliceReduceOpF32::Add)
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![{ ReducedTime }, { Lane } / 4], m![{ Lane } % 4]>()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), weight_scales)
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), act_scales)
            .vector_widen_concat::<ReducedTime, Lane>()
            .vector_final();
        DstD::commit_view(scaled, dst);
    }

    pub(super) fn reduced_transposed<
        DstD,
        Chips,
        Cluster,
        Slice,
        DstSlice,
        Time,
        ReducedTime,
        Lane,
        ActScale,
        WeightScale,
        Outer,
        Inner,
        DstElem,
    >(
        lane: ContractTensor<'_, { Tu::Main }, f32, Chips, Cluster, Slice, Time, Lane>,
        act_scales: &VrfTensor<f32, Chips, Cluster, DstSlice, ActScale>,
        weight_scales: &VrfTensor<f32, Chips, Cluster, DstSlice, WeightScale>,
        dst: DmTensorViewMut<'_, DstD, Chips, Cluster, DstSlice, DstElem>,
    ) where
        DstD: ContractScalar,
        Chips: M,
        Cluster: M,
        Slice: M,
        DstSlice: M,
        Time: M,
        ReducedTime: M,
        Lane: M,
        ActScale: M,
        WeightScale: M,
        Outer: M,
        Inner: M,
        DstElem: M,
    {
        let scaled = lane
            .vector_init()
            .vector_inter_slice_reduce::<DstSlice, ReducedTime>(InterSliceReduceOpF32::Add)
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![{ ReducedTime }, { Lane } / 4], m![{ Lane } % 4]>()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), weight_scales)
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), act_scales)
            .vector_widen_concat::<ReducedTime, Lane>()
            .vector_final();
        DstD::commit_transposed::<_, _, _, _, _, _, _, Outer, Inner, _>(scaled, dst);
    }
}
