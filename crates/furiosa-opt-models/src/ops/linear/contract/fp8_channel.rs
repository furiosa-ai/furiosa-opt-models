//! FP8 per-channel 2-operand contraction (Weight-in-TRF and Act-in-TRF): reduces full `K` in the
//! DPE before multiplying activation and weight scales once in VE.

use furiosa_opt_std::prelude::*;

use super::{
    ActDstOutSize, ActDstRowsSize, ActTrfElem, Contract, ContractScalar, FetchPo, PacketKStep,
    PacketPk, PacketPo, WeightDmElem, act_out_major, check_act_scatter, check_geometry,
    check_geometry_step, check_packet, check_scales, check_weight_dst, is_packed_act_dst,
    is_packed_packet, needs_act_transpose, needs_dm_transpose_weight, reorder_out_major,
    resolve_packet,
};
use crate::Op;
use crate::ops::method::{Direct, Main, Switch};
use crate::ops::scaled::{Fp8Channel, Scaled};
use crate::ops::transfer::{AlignSlice, AxisFactor, ConstMapping, SizeOf, switch_config};

const FP8_BYTES: usize = 1;
const FP8_CHUNK: usize = 64;

fn scale_raw_view<DstD, Chips, Cluster, DstSlice, Time, Lane, ActScale, WeightScale, DstElem>(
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

fn scale_raw_transposed<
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

fn scale_reduced_view<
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

fn scale_reduced_transposed<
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

pub(super) fn weight_trf_direct<
    DstD,
    Chips,
    Cluster,
    Slice,
    DstSlice,
    ActElem,
    ActScale,
    Lane,
    TrfOut,
    K,
    WeightScale,
    DstElem,
>(
    device: &mut Device,
    act_codes: DmTensorView<'_, f8e4m3, Chips, Cluster, Slice, ActElem>,
    act_scales: &VrfTensor<f32, Chips, Cluster, DstSlice, ActScale>,
    weight_codes: &TrfTensor<f8e4m3, Chips, Cluster, Slice, Lane, Pair<TrfOut, K>>,
    weight_scales: &VrfTensor<f32, Chips, Cluster, DstSlice, WeightScale>,
) -> DmTensor<DstD, Chips, Cluster, DstSlice, DstElem>
where
    DstD: ContractScalar,
    Chips: M,
    Cluster: M,
    Slice: ConstMapping,
    DstSlice: ConstMapping,
    ActElem: ConstMapping + 'static,
    ActScale: M,
    Lane: ConstMapping + 'static,
    TrfOut: ConstMapping + 'static,
    K: AxisFactor + 'static,
    WeightScale: M,
    DstElem: ConstMapping + 'static,
{
    type Rows<A, K> = m![{ A } / ({ Symbol<SizeOf<K>> })];
    type OutSlice<T, L> = m![{ T }, { L }];
    type DstOutCol<D, R> = m![{ D } / ({ Symbol<SizeOf<R>> })];

    const {
        assert!(
            ActElem::MAP.split_inner(K::SIZE).1.eq(K::MAP),
            "Fp8Channel Weight-in-TRF ActElem must end with TRF K"
        );
    }
    check_geometry::<
        Cluster,
        Slice,
        DstSlice,
        Rows<ActElem, K>,
        K,
        OutSlice<TrfOut, Lane>,
        Lane,
        OutSlice<TrfOut, Lane>,
        DstElem,
        FP8_BYTES,
        FP8_CHUNK,
    >();
    check_scales::<ActScale, WeightScale>();
    check_weight_dst::<Rows<ActElem, K>, OutSlice<TrfOut, Lane>, DstElem>();

    let mut out = DmTensor::<DstD, Chips, Cluster, DstSlice, DstElem>::new();
    let lane = device
        .main
        .begin(act_codes)
        .fetch::<m![{ Rows<ActElem, K> }, { K } / 32], m![{ K } % 32]>()
        .collect::<m![{ Rows<ActElem, K> }, { K } / 32], m![{ K } % 32]>()
        .contract_outer::<
            m![{ Rows<ActElem, K> }, { K } / 64, { TrfOut }],
            m![{ K } % 64],
            _,
            _,
            _,
        >(weight_codes)
        .contract_packet::<m![1]>()
        .contract_time::<m![{ Rows<ActElem, K> }, { TrfOut }]>()
        .contract_lane::<m![{ Rows<ActElem, K> }, { TrfOut }], Lane>(LaneMode::Interleaved);

    if const { needs_dm_transpose_weight::<DstD, Rows<ActElem, K>, OutSlice<TrfOut, Lane>, DstElem>() }
    {
        let mut tmp: DmTensor<
            DstD,
            Chips,
            Cluster,
            DstSlice,
            m![{ Rows<ActElem, K> }, { DstOutCol<DstElem, Rows<ActElem, K>> }],
        > = DmTensor::new();
        if const { Slice::MAP.eq(DstSlice::MAP) } {
            let mut raw: DmTensor<
                f32,
                Chips,
                Cluster,
                DstSlice,
                Pair<m![{ Rows<ActElem, K> }, { TrfOut }], Lane>,
            > = DmTensor::new();
            f32::commit_view(lane, raw.view_mut());
            scale_raw_view(
                &mut device.main,
                raw.view(),
                act_scales,
                weight_scales,
                tmp.view_mut(),
            );
        } else {
            scale_reduced_view::<_, _, _, _, _, _, m![{ Rows<ActElem, K> }, { TrfOut }], _, _, _, _>(
                lane,
                act_scales,
                weight_scales,
                tmp.view_mut(),
            );
        }
        DstD::transpose_dm::<
            _,
            _,
            _,
            Rows<ActElem, K>,
            m![{ DstOutCol<DstElem, Rows<ActElem, K>> } / 8],
            Lane,
            _,
            _,
        >(device, tmp.view(), out.view_mut());
    } else if const {
        matches!(
            DstElem::MAP.try_split_inner(Rows::<ActElem, K>::SIZE),
            Some((_, tail)) if tail.eq(Rows::<ActElem, K>::MAP)
        )
    } {
        if const { Slice::MAP.eq(DstSlice::MAP) } {
            let mut raw: DmTensor<
                f32,
                Chips,
                Cluster,
                DstSlice,
                Pair<m![{ Rows<ActElem, K> }, { TrfOut }], Lane>,
            > = DmTensor::new();
            f32::commit_view(lane, raw.view_mut());
            scale_raw_transposed::<
                _,
                _,
                _,
                _,
                _,
                _,
                _,
                _,
                Rows<ActElem, K>,
                m![{ DstOutCol<DstElem, Rows<ActElem, K>> } / 8],
                _,
            >(
                &mut device.main,
                raw.view(),
                act_scales,
                weight_scales,
                out.view_mut(),
            );
        } else {
            scale_reduced_transposed::<
                _,
                _,
                _,
                _,
                _,
                _,
                m![{ Rows<ActElem, K> }, { TrfOut }],
                _,
                _,
                _,
                Rows<ActElem, K>,
                m![{ DstOutCol<DstElem, Rows<ActElem, K>> } / 8],
                _,
            >(lane, act_scales, weight_scales, out.view_mut());
        }
    } else if const { Slice::MAP.eq(DstSlice::MAP) } {
        let mut raw: DmTensor<
            f32,
            Chips,
            Cluster,
            DstSlice,
            Pair<m![{ Rows<ActElem, K> }, { TrfOut }], Lane>,
        > = DmTensor::new();
        f32::commit_view(lane, raw.view_mut());
        scale_raw_view(
            &mut device.main,
            raw.view(),
            act_scales,
            weight_scales,
            out.view_mut(),
        );
    } else {
        scale_reduced_view::<_, _, _, _, _, _, m![{ Rows<ActElem, K> }, { TrfOut }], _, _, _, _>(
            lane,
            act_scales,
            weight_scales,
            out.view_mut(),
        );
    }
    out
}

fn weight_trf_switch<
    DstD,
    Chips,
    Cluster,
    SrcSlice,
    AlignedSrc,
    Slice,
    DstSlice,
    ActElem,
    LocalRows,
    MovedRows,
    Lane,
    TrfOut,
    K,
    ActScale,
    WeightScale,
    DstElem,
>(
    device: &mut Device,
    act_codes: DmTensorView<'_, f8e4m3, Chips, Cluster, AlignedSrc, ActElem>,
    act_scales: &VrfTensor<f32, Chips, Cluster, DstSlice, ActScale>,
    weight_codes: &TrfTensor<f8e4m3, Chips, Cluster, Slice, Lane, Pair<TrfOut, K>>,
    weight_scales: &VrfTensor<f32, Chips, Cluster, DstSlice, WeightScale>,
) -> DmTensor<DstD, Chips, Cluster, DstSlice, DstElem>
where
    DstD: ContractScalar,
    Chips: M,
    Cluster: M,
    SrcSlice: ConstMapping,
    AlignedSrc: M,
    Slice: ConstMapping,
    DstSlice: ConstMapping,
    ActElem: ConstMapping,
    LocalRows: ConstMapping + 'static,
    MovedRows: ConstMapping + 'static,
    Lane: ConstMapping + 'static,
    TrfOut: ConstMapping + 'static,
    K: AxisFactor + 'static,
    ActScale: M,
    WeightScale: M,
    DstElem: ConstMapping + 'static,
{
    type AllRows<L, Mv> = m![{ L }, { Mv }];
    type OutSlice<T, L> = m![{ T }, { L }];
    type InTime<L, K> = m![{ L }, { K } / 64];
    type SwTime<L, Mv, K> = m![{ L }, { K } / 64, { Mv }];
    type DstOutCol<D, R> = m![{ D } / ({ Symbol<SizeOf<R>> })];
    type RedTime<D, L> = m![{ D } / ({ Symbol<SizeOf<L>> })];

    check_geometry::<
        Cluster,
        Slice,
        DstSlice,
        AllRows<LocalRows, MovedRows>,
        K,
        OutSlice<TrfOut, Lane>,
        Lane,
        OutSlice<TrfOut, Lane>,
        DstElem,
        FP8_BYTES,
        FP8_CHUNK,
    >();
    check_scales::<ActScale, WeightScale>();
    check_weight_dst::<AllRows<LocalRows, MovedRows>, OutSlice<TrfOut, Lane>, DstElem>();

    let config = const {
        switch_config::<SrcSlice, InTime<LocalRows, K>, Slice, SwTime<LocalRows, MovedRows, K>>()
    };
    let mut out = DmTensor::<DstD, Chips, Cluster, DstSlice, DstElem>::new();
    let lane = device
        .main
        .begin(act_codes)
        .fetch::<InTime<LocalRows, K>, m![{ K } % 64]>()
        .switch::<Slice, SwTime<LocalRows, MovedRows, K>>(config)
        .collect::<m![{ LocalRows }, { K } / 64, { MovedRows }, { K } % 64 / 32], m![{ K } % 32]>()
        .contract_outer::<
            m![{ LocalRows }, { K } / 64, { MovedRows }, { TrfOut }],
            m![{ K } % 64],
            _,
            _,
            _,
        >(weight_codes)
        .contract_packet::<m![1]>()
        .contract_time::<m![{ AllRows<LocalRows, MovedRows> }, { TrfOut }]>()
        .contract_lane::<m![{ AllRows<LocalRows, MovedRows> }, { TrfOut }], Lane>(
            LaneMode::Interleaved,
        );

    if const {
        needs_dm_transpose_weight::<
            DstD,
            AllRows<LocalRows, MovedRows>,
            OutSlice<TrfOut, Lane>,
            DstElem,
        >()
    } {
        let mut tmp: DmTensor<
            DstD,
            Chips,
            Cluster,
            DstSlice,
            m![
                { AllRows<LocalRows, MovedRows> },
                { DstOutCol<DstElem, AllRows<LocalRows, MovedRows>> }
            ],
        > = DmTensor::new();
        if const { Slice::MAP.eq(DstSlice::MAP) } {
            let mut raw: DmTensor<
                f32,
                Chips,
                Cluster,
                DstSlice,
                Pair<m![{ AllRows<LocalRows, MovedRows> }, { TrfOut }], Lane>,
            > = DmTensor::new();
            f32::commit_view(lane, raw.view_mut());
            scale_raw_view(
                &mut device.main,
                raw.view(),
                act_scales,
                weight_scales,
                tmp.view_mut(),
            );
        } else {
            scale_reduced_view::<
                _,
                _,
                _,
                _,
                _,
                _,
                RedTime<
                    m![
                        { AllRows<LocalRows, MovedRows> },
                        { DstOutCol<DstElem, AllRows<LocalRows, MovedRows>> }
                    ],
                    Lane,
                >,
                _,
                _,
                _,
                _,
            >(lane, act_scales, weight_scales, tmp.view_mut());
        }
        DstD::transpose_dm::<
            _,
            _,
            _,
            AllRows<LocalRows, MovedRows>,
            m![{ DstOutCol<DstElem, AllRows<LocalRows, MovedRows>> } / 8],
            Lane,
            _,
            _,
        >(device, tmp.view(), out.view_mut());
    } else if const {
        matches!(
            DstElem::MAP.try_split_inner(AllRows::<LocalRows, MovedRows>::SIZE),
            Some((_, tail)) if tail.eq(AllRows::<LocalRows, MovedRows>::MAP)
        )
    } {
        if const { Slice::MAP.eq(DstSlice::MAP) } {
            let mut raw: DmTensor<
                f32,
                Chips,
                Cluster,
                DstSlice,
                Pair<m![{ AllRows<LocalRows, MovedRows> }, { TrfOut }], Lane>,
            > = DmTensor::new();
            f32::commit_view(lane, raw.view_mut());
            scale_raw_transposed::<
                _,
                _,
                _,
                _,
                _,
                _,
                _,
                _,
                AllRows<LocalRows, MovedRows>,
                m![{ DstOutCol<DstElem, AllRows<LocalRows, MovedRows>> } / 8],
                _,
            >(
                &mut device.main,
                raw.view(),
                act_scales,
                weight_scales,
                out.view_mut(),
            );
        } else {
            scale_reduced_transposed::<
                _,
                _,
                _,
                _,
                _,
                _,
                RedTime<
                    m![
                        { AllRows<LocalRows, MovedRows> },
                        { DstOutCol<DstElem, AllRows<LocalRows, MovedRows>> }
                    ],
                    Lane,
                >,
                _,
                _,
                _,
                AllRows<LocalRows, MovedRows>,
                m![{ DstOutCol<DstElem, AllRows<LocalRows, MovedRows>> } / 8],
                _,
            >(lane, act_scales, weight_scales, out.view_mut());
        }
    } else if const { Slice::MAP.eq(DstSlice::MAP) } {
        let mut raw: DmTensor<
            f32,
            Chips,
            Cluster,
            DstSlice,
            Pair<m![{ AllRows<LocalRows, MovedRows> }, { TrfOut }], Lane>,
        > = DmTensor::new();
        f32::commit_view(lane, raw.view_mut());
        scale_raw_view(
            &mut device.main,
            raw.view(),
            act_scales,
            weight_scales,
            out.view_mut(),
        );
    } else {
        scale_reduced_view::<_, _, _, _, _, _, RedTime<DstElem, Lane>, _, _, _, _>(
            lane,
            act_scales,
            weight_scales,
            out.view_mut(),
        );
    }
    out
}

impl<
    DstD,
    Chips,
    Cluster,
    SrcSlice,
    Slice,
    DstSlice,
    LocalRows,
    MovedRows,
    DstOut,
    ActScale,
    Lane,
    TrfOut,
    K,
    WeightScale,
>
    Op<(
        &DmTensor<f8e4m3, Chips, Cluster, SrcSlice, Pair<LocalRows, K>>,
        &VrfTensor<f32, Chips, Cluster, DstSlice, ActScale>,
        &TrfTensor<f8e4m3, Chips, Cluster, Slice, Lane, Pair<TrfOut, K>>,
        &VrfTensor<f32, Chips, Cluster, DstSlice, WeightScale>,
    )>
    for Contract<
        DmTensor<DstD, Chips, Cluster, DstSlice, Pair<LocalRows, Pair<MovedRows, DstOut>>>,
        Switch<Main>,
    >
where
    DstD: ContractScalar,
    Chips: M,
    Cluster: M,
    SrcSlice: ConstMapping + AlignSlice<Slice>,
    Slice: ConstMapping + 'static,
    DstSlice: ConstMapping,
    LocalRows: ConstMapping + 'static,
    MovedRows: ConstMapping + 'static,
    DstOut: ConstMapping + 'static,
    ActScale: M,
    Lane: ConstMapping + 'static,
    TrfOut: ConstMapping + 'static,
    K: AxisFactor + 'static,
    WeightScale: M,
{
    type Output =
        DmTensor<DstD, Chips, Cluster, DstSlice, Pair<LocalRows, Pair<MovedRows, DstOut>>>;

    fn forward(
        &self,
        device: &mut Device,
        (act_codes, act_scales, weight_codes, weight_scales): (
            &DmTensor<f8e4m3, Chips, Cluster, SrcSlice, Pair<LocalRows, K>>,
            &VrfTensor<f32, Chips, Cluster, DstSlice, ActScale>,
            &TrfTensor<f8e4m3, Chips, Cluster, Slice, Lane, Pair<TrfOut, K>>,
            &VrfTensor<f32, Chips, Cluster, DstSlice, WeightScale>,
        ),
    ) -> Self::Output {
        const {
            assert!(
                SrcSlice::SIZE == <SrcSlice as AlignSlice<Slice>>::Aligned::SIZE,
                "Switch Contract aligned slice counts must match"
            );
        }
        let aligned = unsafe {
            act_codes.view().reshape::<
                Chips,
                Cluster,
                <SrcSlice as AlignSlice<Slice>>::Aligned,
                Pair<LocalRows, K>,
            >()
        };
        weight_trf_switch::<
            DstD,
            Chips,
            Cluster,
            SrcSlice,
            SrcSlice::Aligned,
            Slice,
            DstSlice,
            Pair<LocalRows, K>,
            LocalRows,
            MovedRows,
            Lane,
            TrfOut,
            K,
            ActScale,
            WeightScale,
            Pair<LocalRows, Pair<MovedRows, DstOut>>,
        >(device, aligned, act_scales, weight_codes, weight_scales)
    }
}

/// FP8 per-channel Weight-in-TRF (`Direct<Main>`): reduces full `K` (`VeOrder::InterFirst`)
/// before scaling `weight_scales -> act_scales`.
impl<
    DstD,
    Chips,
    Cluster,
    Slice,
    DstSlice,
    ActElem,
    ActScale,
    Lane,
    TrfOut,
    K,
    WeightScale,
    DstElem,
>
    Op<(
        &Scaled<
            DmTensor<f8e4m3, Chips, Cluster, Slice, ActElem>,
            VrfTensor<f32, Chips, Cluster, DstSlice, ActScale>,
            Fp8Channel,
        >,
        &Scaled<
            TrfTensor<f8e4m3, Chips, Cluster, Slice, Lane, Pair<TrfOut, K>>,
            VrfTensor<f32, Chips, Cluster, DstSlice, WeightScale>,
            Fp8Channel,
        >,
    )> for Contract<DmTensor<DstD, Chips, Cluster, DstSlice, DstElem>, Direct<Main>>
where
    DstD: ContractScalar,
    Chips: M,
    Cluster: M,
    Slice: ConstMapping,
    DstSlice: ConstMapping,
    ActElem: ConstMapping + 'static,
    ActScale: M,
    Lane: ConstMapping + 'static,
    TrfOut: ConstMapping + 'static,
    K: AxisFactor + 'static,
    WeightScale: M,
    DstElem: ConstMapping + 'static,
{
    type Output = DmTensor<DstD, Chips, Cluster, DstSlice, DstElem>;

    fn forward(
        &self,
        device: &mut Device,
        (act, weight): (
            &Scaled<
                DmTensor<f8e4m3, Chips, Cluster, Slice, ActElem>,
                VrfTensor<f32, Chips, Cluster, DstSlice, ActScale>,
                Fp8Channel,
            >,
            &Scaled<
                TrfTensor<f8e4m3, Chips, Cluster, Slice, Lane, Pair<TrfOut, K>>,
                VrfTensor<f32, Chips, Cluster, DstSlice, WeightScale>,
                Fp8Channel,
            >,
        ),
    ) -> Self::Output {
        weight_trf_direct(
            device,
            act.codes.view(),
            &act.scales,
            &weight.codes,
            &weight.scales,
        )
    }
}

impl<
    DstD,
    Chips,
    Cluster,
    Slice,
    DstSlice,
    ActElem,
    ActScale,
    Lane,
    TrfOut,
    K,
    WeightScale,
    DstElem,
>
    Op<(
        &DmTensor<f8e4m3, Chips, Cluster, Slice, ActElem>,
        &VrfTensor<f32, Chips, Cluster, DstSlice, ActScale>,
        &TrfTensor<f8e4m3, Chips, Cluster, Slice, Lane, Pair<TrfOut, K>>,
        &VrfTensor<f32, Chips, Cluster, DstSlice, WeightScale>,
    )> for Contract<DmTensor<DstD, Chips, Cluster, DstSlice, DstElem>, Direct<Main>>
where
    DstD: ContractScalar,
    Chips: M,
    Cluster: M,
    Slice: ConstMapping,
    DstSlice: ConstMapping,
    ActElem: ConstMapping + 'static,
    ActScale: M,
    Lane: ConstMapping + 'static,
    TrfOut: ConstMapping + 'static,
    K: AxisFactor + 'static,
    WeightScale: M,
    DstElem: ConstMapping + 'static,
{
    type Output = DmTensor<DstD, Chips, Cluster, DstSlice, DstElem>;

    fn forward(
        &self,
        device: &mut Device,
        (act_codes, act_scales, weight_codes, weight_scales): (
            &DmTensor<f8e4m3, Chips, Cluster, Slice, ActElem>,
            &VrfTensor<f32, Chips, Cluster, DstSlice, ActScale>,
            &TrfTensor<f8e4m3, Chips, Cluster, Slice, Lane, Pair<TrfOut, K>>,
            &VrfTensor<f32, Chips, Cluster, DstSlice, WeightScale>,
        ),
    ) -> Self::Output {
        weight_trf_direct(
            device,
            act_codes.view(),
            act_scales,
            weight_codes,
            weight_scales,
        )
    }
}

pub(super) fn act_trf_direct<
    DstD,
    Chips,
    Cluster,
    Slice,
    DstSlice,
    Lane,
    TrfElem,
    ActScale,
    WeightElem,
    WeightScale,
    DstElem,
>(
    device: &mut Device,
    act_codes: &TrfTensor<f8e4m3, Chips, Cluster, Slice, Lane, TrfElem>,
    act_scales: &VrfTensor<f32, Chips, Cluster, DstSlice, ActScale>,
    weight_codes: DmTensorView<'_, f8e4m3, Chips, Cluster, Slice, WeightElem>,
    weight_scales: &VrfTensor<f32, Chips, Cluster, DstSlice, WeightScale>,
) -> DmTensor<DstD, Chips, Cluster, DstSlice, DstElem>
where
    DstD: ContractScalar,
    Chips: M,
    Cluster: M,
    Slice: ConstMapping,
    DstSlice: ConstMapping,
    Lane: ConstMapping + 'static,
    TrfElem: ActTrfElem,
    ActScale: ConstMapping,
    WeightElem: WeightDmElem,
    WeightScale: ConstMapping,
    DstElem: ConstMapping + 'static,
{
    type TrfRows<E> = <E as ActTrfElem>::TrfRows;
    type K<E> = <E as ActTrfElem>::K;
    type Rows<E, L> = m![{ TrfRows<E> }, { L }];
    type OutSlice<W> = <W as WeightDmElem>::Out;
    type Po<W, E> = Symbol<PacketPo<W, E, FP8_BYTES>>;
    type Pk<W, E> = Symbol<PacketPk<W, E, FP8_BYTES>>;
    type FPo<W, E> = Symbol<FetchPo<W, E, FP8_BYTES>>;
    type KStep<W, E> = Symbol<PacketKStep<W, E, FP8_BYTES>>;
    type RowSize<W, L, D> = Symbol<ActDstRowsSize<OutSlice<W>, L, D>>;
    type OutSize<W, L, D> = Symbol<ActDstOutSize<OutSlice<W>, L, D>>;
    type DstRowsRow<W, L, D> = m![{ D } / ({ OutSize<W, L, D> })];
    type DstRowsCol<W, L, D> = m![{ D } % ({ RowSize<W, L, D> })];
    type DstTrfRow<W, L, D> = m![{ DstRowsRow<W, L, D> } / ({ Symbol<SizeOf<L>> })];
    type DstTrfCol<W, L, D> = m![{ DstRowsCol<W, L, D> } / ({ Symbol<SizeOf<L>> })];
    type DstOutRow<W, L, D> = m![{ D } % ({ OutSize<W, L, D> })];
    type DstOutCol<W, L, D> = m![{ D } / ({ RowSize<W, L, D> })];
    type PktTime<W, E> = m![
        { OutSlice<W> } / ({ Po<W, E> }),
        { TrfRows<E> },
        { OutSlice<W> } % ({ Po<W, E> })
    ];

    check_packet::<WeightElem, TrfElem, Lane, FP8_BYTES>();
    check_geometry_step::<
        Cluster,
        Slice,
        DstSlice,
        Rows<TrfElem, Lane>,
        K<TrfElem>,
        OutSlice<WeightElem>,
        Lane,
        Rows<TrfElem, Lane>,
        DstElem,
        KStep<WeightElem, TrfElem>,
        FP8_BYTES,
        FP8_CHUNK,
    >();
    check_scales::<ActScale, WeightScale>();
    const {
        assert!(
            DstSlice::MAP
                .concat(ActScale::MAP)
                .contains_map(Rows::<TrfElem, Lane>::MAP)
                && DstSlice::MAP
                    .concat(WeightScale::MAP)
                    .contains_map(OutSlice::<WeightElem>::MAP)
                && ActScale::MAP.disjoint(OutSlice::<WeightElem>::MAP)
                && WeightScale::MAP.disjoint(Rows::<TrfElem, Lane>::MAP),
            "Fp8Channel scale coverage must cover destination rows and output channels"
        );
    }
    let packed_dst = const {
        is_packed_act_dst::<OutSlice<WeightElem>, TrfRows<TrfElem>, Lane, DstElem>(
            resolve_packet::<WeightElem, TrfElem, FP8_BYTES>().0,
        )
    };
    if !packed_dst {
        check_act_scatter::<OutSlice<WeightElem>, Rows<TrfElem, Lane>, Lane, DstElem>();
    }

    let mut out = DmTensor::<DstD, Chips, Cluster, DstSlice, DstElem>::new();
    if const { is_packed_packet::<WeightElem, TrfElem, FP8_BYTES>() } {
        type FetchTime<W, E> = m![
            { OutSlice<W> } / ({ Po<W, E> }),
            { K<E> } / ({ Pk<W, E> }),
            { OutSlice<W> } % ({ Po<W, E> }) / ({ FPo<W, E> })
        ];
        type FetchPkt<W, E> = m![
            { OutSlice<W> } % ({ FPo<W, E> }),
            { K<E> } % ({ Pk<W, E> })
        ];
        let lane = device
            .main
            .begin(weight_codes)
            .fetch::<FetchTime<WeightElem, TrfElem>, FetchPkt<WeightElem, TrfElem>>()
            .collect::<FetchTime<WeightElem, TrfElem>, FetchPkt<WeightElem, TrfElem>>()
            .contract_outer::<m![
                { OutSlice<WeightElem> } / ({ Po<WeightElem, TrfElem> }),
                { K<TrfElem> } / ({ Pk<WeightElem, TrfElem> }),
                { TrfRows<TrfElem> }
            ], m![
                { OutSlice<WeightElem> } % ({ Po<WeightElem, TrfElem> }),
                { K<TrfElem> } % ({ Pk<WeightElem, TrfElem> })
            ], _, _, _>(act_codes)
            .contract_packet::<m![{ OutSlice<WeightElem> } % ({ Po<WeightElem, TrfElem> })]>()
            .contract_time::<m![
                { OutSlice<WeightElem> } / ({ Po<WeightElem, TrfElem> }),
                { TrfRows<TrfElem> }
            ]>()
            .contract_lane::<PktTime<WeightElem, TrfElem>, Lane>(LaneMode::Interleaved);

        let out_major = const { act_out_major::<Lane, DstElem>() };
        if packed_dst {
            if const { Slice::MAP.eq(DstSlice::MAP) } {
                let mut raw: DmTensor<
                    f32,
                    Chips,
                    Cluster,
                    DstSlice,
                    m![{ PktTime<WeightElem, TrfElem> }, { Lane }],
                > = DmTensor::new();
                f32::commit_view(lane, raw.view_mut());
                scale_raw_view(
                    &mut device.main,
                    raw.view(),
                    act_scales,
                    weight_scales,
                    out.view_mut(),
                );
            } else {
                type PackedRed<D, L> = m![{ D } / ({ Symbol<SizeOf<L>> })];
                scale_reduced_view::<_, _, _, _, _, _, PackedRed<DstElem, Lane>, _, _, _, _>(
                    lane,
                    act_scales,
                    weight_scales,
                    out.view_mut(),
                );
            }
        } else if out_major && const { DstTrfCol::<WeightElem, Lane, DstElem>::SIZE == 1 } {
            if const { Slice::MAP.eq(DstSlice::MAP) } {
                let mut raw: DmTensor<
                    f32,
                    Chips,
                    Cluster,
                    DstSlice,
                    m![{ PktTime<WeightElem, TrfElem> }, { Lane }],
                > = DmTensor::new();
                f32::commit_view(lane, raw.view_mut());
                scale_raw_view(
                    &mut device.main,
                    raw.view(),
                    act_scales,
                    weight_scales,
                    out.view_mut(),
                );
            } else {
                type ColRed1<W, E, L, D> = m![
                    { DstOutCol<W, L, D> } / ({ Po<W, E> }),
                    { DstOutCol<W, L, D> } % ({ Po<W, E> })
                ];
                scale_reduced_view::<
                    _,
                    _,
                    _,
                    _,
                    _,
                    _,
                    ColRed1<WeightElem, TrfElem, Lane, DstElem>,
                    _,
                    _,
                    _,
                    _,
                >(lane, act_scales, weight_scales, out.view_mut());
            }
        } else if out_major {
            type ColRed<W, E, L, D> = m![
                { DstOutCol<W, L, D> } / ({ Po<W, E> }),
                { DstTrfCol<W, L, D> },
                { DstOutCol<W, L, D> } % ({ Po<W, E> })
            ];
            let mut tmp: DmTensor<
                DstD,
                Chips,
                Cluster,
                DstSlice,
                m![{ ColRed<WeightElem, TrfElem, Lane, DstElem> }, { Lane }],
            > = DmTensor::new();
            if const { Slice::MAP.eq(DstSlice::MAP) } {
                let mut raw: DmTensor<
                    f32,
                    Chips,
                    Cluster,
                    DstSlice,
                    m![{ PktTime<WeightElem, TrfElem> }, { Lane }],
                > = DmTensor::new();
                f32::commit_view(lane, raw.view_mut());
                scale_raw_view(
                    &mut device.main,
                    raw.view(),
                    act_scales,
                    weight_scales,
                    tmp.view_mut(),
                );
            } else {
                scale_reduced_view::<
                    _,
                    _,
                    _,
                    _,
                    _,
                    _,
                    ColRed<WeightElem, TrfElem, Lane, DstElem>,
                    _,
                    _,
                    _,
                    _,
                >(lane, act_scales, weight_scales, tmp.view_mut());
            }
            reorder_out_major::<
                DstD,
                _,
                _,
                _,
                DstOutCol<WeightElem, Lane, DstElem>,
                DstTrfCol<WeightElem, Lane, DstElem>,
                Lane,
                _,
                _,
            >(device, tmp.view(), out.view_mut());
        } else if const { needs_act_transpose::<DstD, OutSlice<WeightElem>, Lane, DstElem>(true) } {
            type RowRed<W, E, L, D> = m![
                { DstOutRow<W, L, D> } / ({ Po<W, E> }),
                { DstTrfRow<W, L, D> },
                { DstOutRow<W, L, D> } % ({ Po<W, E> })
            ];
            let mut tmp: DmTensor<
                DstD,
                Chips,
                Cluster,
                DstSlice,
                m![{ RowRed<WeightElem, TrfElem, Lane, DstElem> }, { Lane }],
            > = DmTensor::new();
            if const { Slice::MAP.eq(DstSlice::MAP) } {
                let mut raw: DmTensor<
                    f32,
                    Chips,
                    Cluster,
                    DstSlice,
                    m![{ PktTime<WeightElem, TrfElem> }, { Lane }],
                > = DmTensor::new();
                f32::commit_view(lane, raw.view_mut());
                scale_raw_view(
                    &mut device.main,
                    raw.view(),
                    act_scales,
                    weight_scales,
                    tmp.view_mut(),
                );
            } else {
                scale_reduced_view::<
                    _,
                    _,
                    _,
                    _,
                    _,
                    _,
                    RowRed<WeightElem, TrfElem, Lane, DstElem>,
                    _,
                    _,
                    _,
                    _,
                >(lane, act_scales, weight_scales, tmp.view_mut());
            }
            DstD::transpose_dm::<
                _,
                _,
                _,
                DstOutRow<WeightElem, Lane, DstElem>,
                DstTrfRow<WeightElem, Lane, DstElem>,
                Lane,
                _,
                _,
            >(device, tmp.view(), out.view_mut());
        } else if const { Slice::MAP.eq(DstSlice::MAP) } {
            let mut raw: DmTensor<
                f32,
                Chips,
                Cluster,
                DstSlice,
                m![{ PktTime<WeightElem, TrfElem> }, { Lane }],
            > = DmTensor::new();
            f32::commit_view(lane, raw.view_mut());
            scale_raw_transposed::<
                _,
                _,
                _,
                _,
                _,
                _,
                _,
                _,
                DstOutRow<WeightElem, Lane, DstElem>,
                m![1],
                _,
            >(
                &mut device.main,
                raw.view(),
                act_scales,
                weight_scales,
                out.view_mut(),
            );
        } else {
            type RowRed1<W, E, L, D> = m![
                { DstOutRow<W, L, D> } / ({ Po<W, E> }),
                { DstOutRow<W, L, D> } % ({ Po<W, E> })
            ];
            scale_reduced_transposed::<
                _,
                _,
                _,
                _,
                _,
                _,
                RowRed1<WeightElem, TrfElem, Lane, DstElem>,
                _,
                _,
                _,
                DstOutRow<WeightElem, Lane, DstElem>,
                m![1],
                _,
            >(lane, act_scales, weight_scales, out.view_mut());
        }
        return out;
    }

    let lane = device
        .main
        .begin(weight_codes)
        .fetch::<m![{ OutSlice<WeightElem> }, { K<TrfElem> } / 32], m![{ K<TrfElem> } % 32]>()
        .collect::<m![{ OutSlice<WeightElem> }, { K<TrfElem> } / 32], m![{ K<TrfElem> } % 32]>()
        .contract_outer::<
            m![{ OutSlice<WeightElem> }, { K<TrfElem> } / 64, { TrfRows<TrfElem> }],
            m![{ K<TrfElem> } % 64],
            _,
            _,
            _,
        >(act_codes)
        .contract_packet::<m![1]>()
        .contract_time::<m![{ OutSlice<WeightElem> }, { TrfRows<TrfElem> }]>()
        .contract_lane::<m![{ OutSlice<WeightElem> }, { TrfRows<TrfElem> }], Lane>(
            LaneMode::Interleaved,
        );

    type RawE<W, E, L> = Pair<m![{ OutSlice<W> }, { TrfRows<E> }], L>;
    type RowPair<W, L, D> = m![{ DstOutRow<W, L, D> }, { DstTrfRow<W, L, D> }];
    type ColPair<W, L, D> = m![{ DstOutCol<W, L, D> }, { DstTrfCol<W, L, D> }];

    if const { needs_act_transpose::<DstD, OutSlice<WeightElem>, Lane, DstElem>(false) } {
        let mut tmp: DmTensor<
            DstD,
            Chips,
            Cluster,
            DstSlice,
            m![{ RowPair<WeightElem, Lane, DstElem> }, { Lane }],
        > = DmTensor::new();
        if const { Slice::MAP.eq(DstSlice::MAP) } {
            let mut raw: DmTensor<f32, Chips, Cluster, DstSlice, RawE<WeightElem, TrfElem, Lane>> =
                DmTensor::new();
            f32::commit_view(lane, raw.view_mut());
            scale_raw_view(
                &mut device.main,
                raw.view(),
                act_scales,
                weight_scales,
                tmp.view_mut(),
            );
        } else {
            scale_reduced_view::<_, _, _, _, _, _, RowPair<WeightElem, Lane, DstElem>, _, _, _, _>(
                lane,
                act_scales,
                weight_scales,
                tmp.view_mut(),
            );
        }
        DstD::transpose_dm::<
            _,
            _,
            _,
            DstOutRow<WeightElem, Lane, DstElem>,
            DstTrfRow<WeightElem, Lane, DstElem>,
            Lane,
            _,
            _,
        >(device, tmp.view(), out.view_mut());
    } else if const { act_out_major::<Lane, DstElem>() } {
        if const { Slice::MAP.eq(DstSlice::MAP) } {
            let mut raw: DmTensor<f32, Chips, Cluster, DstSlice, RawE<WeightElem, TrfElem, Lane>> =
                DmTensor::new();
            f32::commit_view(lane, raw.view_mut());
            scale_raw_view(
                &mut device.main,
                raw.view(),
                act_scales,
                weight_scales,
                out.view_mut(),
            );
        } else if const { DstTrfCol::<WeightElem, Lane, DstElem>::SIZE == 1 } {
            scale_reduced_view::<_, _, _, _, _, _, DstOutCol<WeightElem, Lane, DstElem>, _, _, _, _>(
                lane,
                act_scales,
                weight_scales,
                out.view_mut(),
            );
        } else {
            scale_reduced_view::<_, _, _, _, _, _, ColPair<WeightElem, Lane, DstElem>, _, _, _, _>(
                lane,
                act_scales,
                weight_scales,
                out.view_mut(),
            );
        }
    } else if const { Slice::MAP.eq(DstSlice::MAP) } {
        let mut raw: DmTensor<f32, Chips, Cluster, DstSlice, RawE<WeightElem, TrfElem, Lane>> =
            DmTensor::new();
        f32::commit_view(lane, raw.view_mut());
        scale_raw_transposed::<
            _,
            _,
            _,
            _,
            _,
            _,
            _,
            _,
            DstOutRow<WeightElem, Lane, DstElem>,
            DstTrfRow<WeightElem, Lane, DstElem>,
            _,
        >(
            &mut device.main,
            raw.view(),
            act_scales,
            weight_scales,
            out.view_mut(),
        );
    } else if const { DstTrfRow::<WeightElem, Lane, DstElem>::SIZE == 1 } {
        scale_reduced_transposed::<
            _,
            _,
            _,
            _,
            _,
            _,
            DstOutRow<WeightElem, Lane, DstElem>,
            _,
            _,
            _,
            DstOutRow<WeightElem, Lane, DstElem>,
            m![1],
            _,
        >(lane, act_scales, weight_scales, out.view_mut());
    } else {
        scale_reduced_transposed::<
            _,
            _,
            _,
            _,
            _,
            _,
            RowPair<WeightElem, Lane, DstElem>,
            _,
            _,
            _,
            DstOutRow<WeightElem, Lane, DstElem>,
            DstTrfRow<WeightElem, Lane, DstElem>,
            _,
        >(lane, act_scales, weight_scales, out.view_mut());
    }
    out
}

/// FP8 per-channel Act-in-TRF (`Direct<Main>`): supports generic `(Po, Pk)` packet-packed weights
/// and reduces full `K` (`VeOrder::InterFirst`) before scaling `weight_scales -> act_scales`.
impl<
    DstD,
    Chips,
    Cluster,
    Slice,
    DstSlice,
    Lane,
    TrfElem,
    ActScale,
    WeightElem,
    WeightScale,
    DstElem,
>
    Op<(
        &Scaled<
            TrfTensor<f8e4m3, Chips, Cluster, Slice, Lane, TrfElem>,
            VrfTensor<f32, Chips, Cluster, DstSlice, ActScale>,
            Fp8Channel,
        >,
        &Scaled<
            DmTensor<f8e4m3, Chips, Cluster, Slice, WeightElem>,
            VrfTensor<f32, Chips, Cluster, DstSlice, WeightScale>,
            Fp8Channel,
        >,
    )> for Contract<DmTensor<DstD, Chips, Cluster, DstSlice, DstElem>, Direct<Main>>
where
    DstD: ContractScalar,
    Chips: M,
    Cluster: M,
    Slice: ConstMapping,
    DstSlice: ConstMapping,
    Lane: ConstMapping + 'static,
    TrfElem: ActTrfElem,
    ActScale: ConstMapping,
    WeightElem: WeightDmElem,
    WeightScale: ConstMapping,
    DstElem: ConstMapping + 'static,
{
    type Output = DmTensor<DstD, Chips, Cluster, DstSlice, DstElem>;

    fn forward(
        &self,
        device: &mut Device,
        (act, weight): (
            &Scaled<
                TrfTensor<f8e4m3, Chips, Cluster, Slice, Lane, TrfElem>,
                VrfTensor<f32, Chips, Cluster, DstSlice, ActScale>,
                Fp8Channel,
            >,
            &Scaled<
                DmTensor<f8e4m3, Chips, Cluster, Slice, WeightElem>,
                VrfTensor<f32, Chips, Cluster, DstSlice, WeightScale>,
                Fp8Channel,
            >,
        ),
    ) -> Self::Output {
        act_trf_direct(
            device,
            &act.codes,
            &act.scales,
            weight.codes.view(),
            &weight.scales,
        )
    }
}

impl<
    DstD,
    Chips,
    Cluster,
    Slice,
    DstSlice,
    Lane,
    TrfElem,
    ActScale,
    WeightElem,
    WeightScaleDm,
    WeightScaleVrf,
    DstElem,
>
    Op<(
        &Scaled<
            TrfTensor<f8e4m3, Chips, Cluster, Slice, Lane, TrfElem>,
            VrfTensor<f32, Chips, Cluster, DstSlice, ActScale>,
            Fp8Channel,
        >,
        &Scaled<
            DmTensor<f8e4m3, Chips, Cluster, Slice, WeightElem>,
            DmTensor<f32, Chips, Cluster, DstSlice, WeightScaleDm>,
            Fp8Channel,
        >,
        &VrfTensor<f32, Chips, Cluster, DstSlice, WeightScaleVrf>,
    )> for Contract<DmTensor<DstD, Chips, Cluster, DstSlice, DstElem>, Direct<Main>>
where
    DstD: ContractScalar,
    Chips: M,
    Cluster: M,
    Slice: ConstMapping,
    DstSlice: ConstMapping,
    Lane: ConstMapping + 'static,
    TrfElem: ActTrfElem,
    ActScale: ConstMapping,
    WeightElem: WeightDmElem,
    WeightScaleDm: M,
    WeightScaleVrf: ConstMapping,
    DstElem: ConstMapping + 'static,
{
    type Output = DmTensor<DstD, Chips, Cluster, DstSlice, DstElem>;

    fn forward(
        &self,
        device: &mut Device,
        (act, weight, weight_scales): (
            &Scaled<
                TrfTensor<f8e4m3, Chips, Cluster, Slice, Lane, TrfElem>,
                VrfTensor<f32, Chips, Cluster, DstSlice, ActScale>,
                Fp8Channel,
            >,
            &Scaled<
                DmTensor<f8e4m3, Chips, Cluster, Slice, WeightElem>,
                DmTensor<f32, Chips, Cluster, DstSlice, WeightScaleDm>,
                Fp8Channel,
            >,
            &VrfTensor<f32, Chips, Cluster, DstSlice, WeightScaleVrf>,
        ),
    ) -> Self::Output {
        act_trf_direct(
            device,
            &act.codes,
            &act.scales,
            weight.codes.view(),
            weight_scales,
        )
    }
}

impl<
    DstD,
    Chips,
    ActCluster,
    ActSlice,
    ScaleSlice,
    WCluster,
    WSlice,
    DstCluster,
    DstSlice,
    Lane,
    TrfElem,
    ActScale,
    WeightElem,
    WeightScaleSlice,
    WeightScaleDm,
    WeightScaleVrf,
    DstElem,
>
    Op<(
        &TrfTensor<f8e4m3, Chips, ActCluster, ActSlice, Lane, TrfElem>,
        &VrfTensor<f32, Chips, ActCluster, ScaleSlice, ActScale>,
        &Scaled<
            DmTensor<f8e4m3, Chips, WCluster, WSlice, WeightElem>,
            DmTensor<f32, Chips, WCluster, WeightScaleSlice, WeightScaleDm>,
            Fp8Channel,
        >,
        &VrfTensor<f32, Chips, ActCluster, ScaleSlice, WeightScaleVrf>,
    )> for Contract<DmTensor<DstD, Chips, DstCluster, DstSlice, DstElem>, Direct<Main>>
where
    DstD: ContractScalar,
    Chips: M,
    ActCluster: M,
    ActSlice: ConstMapping,
    ScaleSlice: ConstMapping,
    WCluster: M,
    WSlice: M,
    DstCluster: M,
    DstSlice: M,
    Lane: ConstMapping + 'static,
    TrfElem: ActTrfElem,
    ActScale: ConstMapping,
    WeightElem: WeightDmElem,
    WeightScaleSlice: M,
    WeightScaleDm: M,
    WeightScaleVrf: ConstMapping,
    DstElem: ConstMapping + 'static,
{
    type Output = DmTensor<DstD, Chips, DstCluster, DstSlice, DstElem>;

    fn forward(
        &self,
        device: &mut Device,
        (act_codes, act_scales, weight, weight_scales): (
            &TrfTensor<f8e4m3, Chips, ActCluster, ActSlice, Lane, TrfElem>,
            &VrfTensor<f32, Chips, ActCluster, ScaleSlice, ActScale>,
            &Scaled<
                DmTensor<f8e4m3, Chips, WCluster, WSlice, WeightElem>,
                DmTensor<f32, Chips, WCluster, WeightScaleSlice, WeightScaleDm>,
                Fp8Channel,
            >,
            &VrfTensor<f32, Chips, ActCluster, ScaleSlice, WeightScaleVrf>,
        ),
    ) -> Self::Output {
        const {
            assert!(
                ActCluster::SIZE == WCluster::SIZE
                    && ActCluster::SIZE == DstCluster::SIZE
                    && ActSlice::SIZE == WSlice::SIZE
                    && ScaleSlice::SIZE == DstSlice::SIZE,
                "Fp8Channel Act-in-TRF cluster and slice counts must match"
            );
        }
        // SAFETY: equivalent physical cluster and slice counts; preserves per-slice layout.
        let codes = unsafe {
            weight
                .codes
                .view()
                .reshape::<Chips, ActCluster, ActSlice, WeightElem>()
        };
        let out: DmTensor<DstD, Chips, ActCluster, ScaleSlice, DstElem> =
            act_trf_direct(device, act_codes, act_scales, codes, weight_scales);
        // SAFETY: equivalent physical cluster and slice counts; relabels output group axes.
        unsafe { out.reshape() }
    }
}

impl<
    DstD,
    Chips,
    Cluster,
    Slice,
    DstSlice,
    Lane,
    TrfElem,
    ActScale,
    WeightElem,
    WeightScale,
    DstElem,
>
    Op<(
        &TrfTensor<f8e4m3, Chips, Cluster, Slice, Lane, TrfElem>,
        &VrfTensor<f32, Chips, Cluster, DstSlice, ActScale>,
        &DmTensor<f8e4m3, Chips, Cluster, Slice, WeightElem>,
        &VrfTensor<f32, Chips, Cluster, DstSlice, WeightScale>,
    )> for Contract<DmTensor<DstD, Chips, Cluster, DstSlice, DstElem>, Direct<Main>>
where
    DstD: ContractScalar,
    Chips: M,
    Cluster: M,
    Slice: ConstMapping,
    DstSlice: ConstMapping,
    Lane: ConstMapping + 'static,
    TrfElem: ActTrfElem,
    ActScale: ConstMapping,
    WeightElem: WeightDmElem,
    WeightScale: ConstMapping,
    DstElem: ConstMapping + 'static,
{
    type Output = DmTensor<DstD, Chips, Cluster, DstSlice, DstElem>;

    fn forward(
        &self,
        device: &mut Device,
        (act_codes, act_scales, weight_codes, weight_scales): (
            &TrfTensor<f8e4m3, Chips, Cluster, Slice, Lane, TrfElem>,
            &VrfTensor<f32, Chips, Cluster, DstSlice, ActScale>,
            &DmTensor<f8e4m3, Chips, Cluster, Slice, WeightElem>,
            &VrfTensor<f32, Chips, Cluster, DstSlice, WeightScale>,
        ),
    ) -> Self::Output {
        act_trf_direct(
            device,
            act_codes,
            act_scales,
            weight_codes.view(),
            weight_scales,
        )
    }
}
