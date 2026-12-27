//! FP8 per-channel 2-operand contraction (Weight-in-TRF and Act-in-TRF): reduces full `K` in the
//! DPE before multiplying activation and weight scales once in VE.

use furiosa_opt_std::prelude::*;

use super::layout::Layout;
use super::{Contract, ContractScalar};
use crate::Module;
use crate::ops::primitives::contramap::route::{AlignSlice, switch_config};
use crate::ops::primitives::method::{Direct, Main, Switch};
use crate::tensor::map::{AxisFactor, ConstMapping, SizeOf};
use crate::tensor::quant::scaled::{Fp8Channel, Scaled};

mod act;
mod stationary;

pub use stationary::Descale;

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
    Module<(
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
        // SAFETY: equivalent physical slice count; Broadcast slots carry identical data.
        let aligned = unsafe {
            act_codes.view().reshape::<
                Chips,
                Cluster,
                <SrcSlice as AlignSlice<Slice>>::Aligned,
                Pair<LocalRows, K>,
            >()
        };
        weight_switch::<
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
    Module<(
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
        weight_direct(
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
    Module<(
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
        weight_direct(
            device,
            act_codes.view(),
            act_scales,
            weight_codes,
            weight_scales,
        )
    }
}

fn weight_direct<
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
    type RawDm<X, C, S, A, K, T, L> = DmTensor<f32, X, C, S, Pair<m![{ Rows<A, K> }, { T }], L>>;
    type TmpDm<D, X, C, S, A, K, Dst> =
        DmTensor<D, X, C, S, m![{ Rows<A, K> }, { DstOutCol<Dst, Rows<A, K>> }]>;

    const {
        assert!(
            ActElem::MAP.split_tail(K::SIZE).1.eq(K::MAP),
            "Fp8Channel Weight-in-TRF ActElem must end with TRF K"
        );
    }
    Layout::check_geometry::<
        Cluster,
        Slice,
        DstSlice,
        Rows<ActElem, K>,
        K,
        OutSlice<TrfOut, Lane>,
        Lane,
        OutSlice<TrfOut, Lane>,
        FP8_BYTES,
        FP8_CHUNK,
    >();
    Layout::check_scales::<ActScale, WeightScale>();
    Layout::check_weight::<Rows<ActElem, K>, OutSlice<TrfOut, Lane>, DstElem>();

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

    if const { Layout::weight_transpose::<DstD, Rows<ActElem, K>, OutSlice<TrfOut, Lane>, DstElem>() }
    {
        let mut tmp: TmpDm<DstD, Chips, Cluster, DstSlice, ActElem, K, DstElem> = DmTensor::new();
        if const { Slice::MAP.eq(DstSlice::MAP) } {
            let mut raw: RawDm<Chips, Cluster, DstSlice, ActElem, K, TrfOut, Lane> =
                DmTensor::new();
            f32::commit_view(lane, raw.view_mut());
            ChannelScale::raw_view(
                &mut device.main,
                raw.view(),
                act_scales,
                weight_scales,
                tmp.view_mut(),
            );
        } else {
            ChannelScale::reduced_view::<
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
                _,
            >(lane, act_scales, weight_scales, tmp.view_mut());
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
            DstElem::MAP.try_split_tail(Rows::<ActElem, K>::SIZE),
            Some((_, tail)) if tail.eq(Rows::<ActElem, K>::MAP)
        )
    } {
        if const { Slice::MAP.eq(DstSlice::MAP) } {
            let mut raw: RawDm<Chips, Cluster, DstSlice, ActElem, K, TrfOut, Lane> =
                DmTensor::new();
            f32::commit_view(lane, raw.view_mut());
            ChannelScale::raw_transposed::<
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
            ChannelScale::reduced_transposed::<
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
        let mut raw: RawDm<Chips, Cluster, DstSlice, ActElem, K, TrfOut, Lane> = DmTensor::new();
        f32::commit_view(lane, raw.view_mut());
        ChannelScale::raw_view(
            &mut device.main,
            raw.view(),
            act_scales,
            weight_scales,
            out.view_mut(),
        );
    } else {
        ChannelScale::reduced_view::<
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
            _,
        >(lane, act_scales, weight_scales, out.view_mut());
    }
    out
}

fn weight_switch<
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
    type SwRawDm<X, C, S, Lr, Mv, T, L> =
        DmTensor<f32, X, C, S, Pair<m![{ AllRows<Lr, Mv> }, { T }], L>>;
    type SwTmpDm<D, X, C, S, Lr, Mv, Dst> =
        DmTensor<D, X, C, S, m![{ AllRows<Lr, Mv> }, { DstOutCol<Dst, AllRows<Lr, Mv>> }]>;

    Layout::check_geometry::<
        Cluster,
        Slice,
        DstSlice,
        AllRows<LocalRows, MovedRows>,
        K,
        OutSlice<TrfOut, Lane>,
        Lane,
        OutSlice<TrfOut, Lane>,
        FP8_BYTES,
        FP8_CHUNK,
    >();
    Layout::check_scales::<ActScale, WeightScale>();
    Layout::check_weight::<AllRows<LocalRows, MovedRows>, OutSlice<TrfOut, Lane>, DstElem>();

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
        Layout::weight_transpose::<
            DstD,
            AllRows<LocalRows, MovedRows>,
            OutSlice<TrfOut, Lane>,
            DstElem,
        >()
    } {
        let mut tmp: SwTmpDm<DstD, Chips, Cluster, DstSlice, LocalRows, MovedRows, DstElem> =
            DmTensor::new();
        if const { Slice::MAP.eq(DstSlice::MAP) } {
            let mut raw: SwRawDm<Chips, Cluster, DstSlice, LocalRows, MovedRows, TrfOut, Lane> =
                DmTensor::new();
            f32::commit_view(lane, raw.view_mut());
            ChannelScale::raw_view(
                &mut device.main,
                raw.view(),
                act_scales,
                weight_scales,
                tmp.view_mut(),
            );
        } else {
            ChannelScale::reduced_view::<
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
            DstElem::MAP.try_split_tail(AllRows::<LocalRows, MovedRows>::SIZE),
            Some((_, tail)) if tail.eq(AllRows::<LocalRows, MovedRows>::MAP)
        )
    } {
        if const { Slice::MAP.eq(DstSlice::MAP) } {
            let mut raw: SwRawDm<Chips, Cluster, DstSlice, LocalRows, MovedRows, TrfOut, Lane> =
                DmTensor::new();
            f32::commit_view(lane, raw.view_mut());
            ChannelScale::raw_transposed::<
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
            ChannelScale::reduced_transposed::<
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
        let mut raw: SwRawDm<Chips, Cluster, DstSlice, LocalRows, MovedRows, TrfOut, Lane> =
            DmTensor::new();
        f32::commit_view(lane, raw.view_mut());
        ChannelScale::raw_view(
            &mut device.main,
            raw.view(),
            act_scales,
            weight_scales,
            out.view_mut(),
        );
    } else {
        ChannelScale::reduced_view::<_, _, _, _, _, _, RedTime<DstElem, Lane>, _, _, _, _>(
            lane,
            act_scales,
            weight_scales,
            out.view_mut(),
        );
    }
    out
}
