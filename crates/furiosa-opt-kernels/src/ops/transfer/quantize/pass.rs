//! Quantization's tensor unit passes.

use furiosa_opt_std::prelude::*;

use super::{GroupedElem, QuantCodes};
use crate::ops::pointwise::cast::Finite;
use crate::tensor::map::AxisFactor;
use crate::tensor::quant::fp8::Group;

/// Reciprocal of E4M3 max finite value, matching reference quantizer rounding.
const RECIPROCAL: f32 = 1.0 / <f8e4m3 as Finite>::LARGEST;

/// Scale floor preventing division by zero on all-zero quantization groups.
const FLOOR: f32 = 1e-10 * RECIPROCAL;

/// Bitmask clearing the IEEE-754 FP32 sign bit.
const MAGNITUDE: f32 = f32::from_bits(0x7fff_ffff);

type GroupedView<'a, X, C, S, Codes> = DmTensorView<'a, bf16, X, C, S, GroupedElem<Codes>>;

pub(super) fn block_scales<const T: Tu, Chips, Cluster, Slice, Outer, Inner, SrcElem>(
    tu: &mut TuContext<T>,
    grouped: DmTensorView<'_, bf16, Chips, Cluster, Slice, SrcElem>,
) -> DmTensor<f32, Chips, Cluster, Slice, Pair<Outer, Inner>>
where
    Chips: M,
    Cluster: M,
    Slice: M,
    Outer: M,
    Inner: M,
    SrcElem: M,
{
    tu.begin(grouped)
        .fetch::<m![{ Outer }, { Inner }, Group / 16], m![Group % 16]>()
        .fetch_cast::<f32>()
        .collect::<m![{ Outer }, { Inner }, Group / 8], m![Group % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_logic(LogicBinaryOpF32::BitAnd, MAGNITUDE)
        .vector_narrow_split::<m![{ Outer }, { Inner }, Group / 4], m![Group % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), RECIPROCAL)
        .vector_intra_slice_reduce::<Group, m![{ Outer }, { Inner }], m![1 # 4]>(
            IntraSliceReduceOpF32::Max,
        )
        .vector_widen_pad::<m![1 # 8]>()
        .vector_clip(ClipBinaryOpF32::Max, FLOOR)
        .vector_final()
        .transpose::<m![{ Outer }, { Inner } / 2], m![{ Inner } % 2 # 8]>()
        .commit_trim::<m![{ Inner } % 2]>()
        .commit()
}

pub(super) fn block_codes<const T: Tu, Chips, Cluster, Slice, CodesElem, VrfElem>(
    tu: &mut TuContext<T>,
    grouped: GroupedView<'_, Chips, Cluster, Slice, CodesElem>,
    vrf: &VrfTensor<f32, Chips, Cluster, Slice, VrfElem>,
    codes: &mut DmTensor<f8e4m3, Chips, Cluster, Slice, CodesElem>,
) where
    Chips: M,
    Cluster: M,
    Slice: M,
    CodesElem: QuantCodes,
    VrfElem: M,
{
    type R<C> = <C as QuantCodes>::Rows;
    type Blocks<C> = m![{ <C as QuantCodes>::K } / 128];
    type LaneGrouped<C> =
        m![{ <C as QuantCodes>::Lane }, { <C as QuantCodes>::Outer }, { Blocks<C> }, Group];

    if const { !CodesElem::LANE_OUTER } {
        // SAFETY: contiguous `K == KBlocks * 128` local regrouping.
        let dst = unsafe {
            codes
                .view_mut()
                .reshape::<Chips, Cluster, Slice, GroupedElem<CodesElem>>()
        };
        scale_cast::<
            T,
            Chips,
            Cluster,
            Slice,
            _,
            m![{ R<CodesElem> }, { Blocks<CodesElem> }],
            m![Group],
            _,
            _,
        >(tu, grouped, vrf, dst);
    } else {
        // SAFETY: lane-outer `[Rows % 8, Rows / 8, K]` local regrouping for zero-LoadSfr StoTrf.
        let dst = unsafe {
            codes
                .view_mut()
                .reshape::<Chips, Cluster, Slice, LaneGrouped<CodesElem>>()
        };
        scale_cast::<
            T,
            Chips,
            Cluster,
            Slice,
            _,
            m![{ <CodesElem as QuantCodes>::Lane }, { <CodesElem as QuantCodes>::Outer }, { Blocks<CodesElem> }],
            m![Group],
            _,
            _,
        >(tu, grouped, vrf, dst);
    }
}

pub(super) fn channel_scales<const T: Tu, Chips, Cluster, Slice, SrcElem, Rows, K>(
    tu: &mut TuContext<T>,
    input: DmTensorView<'_, bf16, Chips, Cluster, Slice, SrcElem>,
) -> DmTensor<f32, Chips, Cluster, Slice, Rows>
where
    Chips: M,
    Cluster: M,
    Slice: M,
    SrcElem: M,
    Rows: M,
    K: AxisFactor,
{
    tu.begin(input)
        .fetch::<m![{ Rows }, { K } / 16], m![{ K } % 16]>()
        .fetch_cast::<f32>()
        .collect::<m![{ Rows }, { K } / 8], m![{ K } % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_logic(LogicBinaryOpF32::BitAnd, MAGNITUDE)
        .vector_narrow_split::<m![{ Rows }, { K } / 4], m![{ K } % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), RECIPROCAL)
        .vector_intra_slice_reduce::<<K as AxisFactor>::Axis, Rows, m![1 # 4]>(
            IntraSliceReduceOpF32::Max,
        )
        .vector_widen_pad::<m![1 # 8]>()
        .vector_clip(ClipBinaryOpF32::Max, FLOOR)
        .vector_final()
        .transpose::<m![{ Rows } / 2], m![{ Rows } % 2 # 8]>()
        .commit_trim::<m![{ Rows } % 2]>()
        .commit()
}

pub(super) fn channel_codes<const T: Tu, Chips, Cluster, Slice, SrcElem, CodesElem, VrfElem>(
    tu: &mut TuContext<T>,
    input: DmTensorView<'_, bf16, Chips, Cluster, Slice, SrcElem>,
    vrf: &VrfTensor<f32, Chips, Cluster, Slice, VrfElem>,
    codes: &mut DmTensor<f8e4m3, Chips, Cluster, Slice, CodesElem>,
) where
    Chips: M,
    Cluster: M,
    Slice: M,
    SrcElem: M,
    CodesElem: QuantCodes,
    VrfElem: M,
{
    type R<C> = <C as QuantCodes>::Rows;
    type K<C> = <C as QuantCodes>::K;

    if const { !CodesElem::LANE_OUTER } {
        scale_cast::<T, Chips, Cluster, Slice, SrcElem, R<CodesElem>, K<CodesElem>, _, _>(
            tu,
            input,
            vrf,
            codes.view_mut(),
        );
    } else {
        scale_cast::<
            T,
            Chips,
            Cluster,
            Slice,
            SrcElem,
            m![{ <CodesElem as QuantCodes>::Lane }, {
                <CodesElem as QuantCodes>::Outer
            }],
            K<CodesElem>,
            _,
            _,
        >(tu, input, vrf, codes.view_mut());
    }
}

fn scale_cast<const T: Tu, Chips, Cluster, Slice, SrcElem, Outer, Inner, VrfElem, DstElem>(
    tu: &mut TuContext<T>,
    input: DmTensorView<'_, bf16, Chips, Cluster, Slice, SrcElem>,
    vrf: &VrfTensor<f32, Chips, Cluster, Slice, VrfElem>,
    dst: DmTensorViewMut<'_, f8e4m3, Chips, Cluster, Slice, DstElem>,
) where
    Chips: M,
    Cluster: M,
    Slice: M,
    SrcElem: M,
    Outer: M,
    Inner: M,
    VrfElem: M,
    DstElem: M,
{
    tu.begin(input)
        .fetch::<m![{ Outer }, { Inner } / 16], m![{ Inner } % 16]>()
        .fetch_cast::<f32>()
        .collect::<m![{ Outer }, { Inner } / 8], m![{ Inner } % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![{ Outer }, { Inner } / 4], m![{ Inner } % 4]>()
        .vector_fp_div(vrf)
        .vector_widen_concat::<m![{ Outer }, { Inner } / 8], m![{ Inner } % 8]>()
        .vector_final()
        .cast::<f8e4m3, m![{ Inner } % 8 # 32]>()
        .commit_trim::<m![{ Inner } % 8]>()
        .commit_view(dst);
}
