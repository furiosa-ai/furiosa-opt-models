//! FP8 block-scaled (`GROUP = 128`) 2-operand contraction: Weight-in-TRF (`Direct<Main>` and
//! `Switch<Main>`) and Act-in-TRF (`Direct<Main>`).

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use super::{
    ActDstOutSize, ActDstRowsSize, ActTrfElem, Contract, ContractScalar, FetchPo, OUT_PASS_MAX,
    PacketPk, PacketPo, WeightDmElem, WeightDstOut, WeightDstRows, act_out_major,
    check_act_scatter, check_geometry, check_packet, check_scales, check_weight_dst,
    commit_act_split, finish_act_scatter, finish_act_split, finish_widen_weight, is_packed_act_dst,
    is_packed_packet, needs_act_transpose, needs_dm_transpose_weight, reorder_out_major,
    resolve_packet, stage_act_scatter, stage_act_split, stage_widen_weight,
};
use crate::Op;
use crate::ops::method::{Direct, Main, Switch};
use crate::ops::scaled::{Fp8Block, Scaled};
use crate::ops::transfer::{AlignSlice, AxisFactor, ConstMap, ConstMapping, SizeOf, switch_config};
use crate::tensor::form::fp8::GROUP;

const FP8_BYTES: usize = 1;

#[derive(Clone, Debug)]
struct RowPass<W, E>(PhantomData<fn() -> (W, E)>);

impl<W: WeightDmElem, E: ActTrfElem> AxisName for RowPass<W, E> {
    const NAME: Ident = Ident::new("RowPass");
    const SIZE: usize = {
        let trf_rows = E::TrfRows::SIZE;
        let po = resolve_packet::<W, E, FP8_BYTES>().0;
        let max_step = OUT_PASS_MAX / (8 * po);
        let mut step = if max_step == 0 { 1 } else { max_step };
        if trf_rows < step {
            step = trf_rows;
        }
        while !trf_rows.is_multiple_of(step) {
            step /= 2;
        }
        step
    };
}

type ScaledDm<X, C, S, E, Sc> =
    Scaled<DmTensor<f8e4m3, X, C, S, E>, VrfTensor<f32, X, C, S, Sc>, Fp8Block>;
type ScaledSwDm<X, C, SrcS, S, E, Sc> =
    Scaled<DmTensor<f8e4m3, X, C, SrcS, E>, VrfTensor<f32, X, C, S, Sc>, Fp8Block>;
type ScaledTrf<X, C, S, L, T, K, Sc> =
    Scaled<TrfTensor<f8e4m3, X, C, S, L, Pair<T, K>>, VrfTensor<f32, X, C, S, Sc>, Fp8Block>;
type ScaledActTrf<X, C, S, L, E, Sc> =
    Scaled<TrfTensor<f8e4m3, X, C, S, L, E>, VrfTensor<f32, X, C, S, Sc>, Fp8Block>;
type PartialsDm<X, C, S, Outer, K, Inner, L> =
    DmTensor<f32, X, C, S, m![{ Outer }, { K } / 128, { Inner }, { L }]>;

struct ScaledView<'a, C, Sc> {
    codes: C,
    scales: &'a Sc,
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
    act: ScaledView<
        '_,
        DmTensorView<'_, f8e4m3, Chips, Cluster, Slice, ActElem>,
        VrfTensor<f32, Chips, Cluster, Slice, ActScale>,
    >,
    weight: &ScaledTrf<Chips, Cluster, Slice, Lane, TrfOut, K, WeightScale>,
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

    const {
        assert!(
            ActElem::MAP.split_inner(K::SIZE).1.eq(K::MAP),
            "Fp8Block Weight-in-TRF ActElem must end with TRF K"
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
        GROUP,
    >();
    check_scales::<ActScale, WeightScale>();
    check_weight_dst::<Rows<ActElem, K>, OutSlice<TrfOut, Lane>, DstElem>();

    let weight = ScaledView {
        codes: &weight.codes,
        scales: &weight.scales,
    };
    let mut out = DmTensor::<DstD, Chips, Cluster, DstSlice, DstElem>::new();
    let packet = device
        .main
        .begin(act.codes)
            .fetch::<m![{ Rows<ActElem, K> }, { K } / 32], m![{ K } % 32]>()
            .collect::<m![{ Rows<ActElem, K> }, { K } / 32], m![{ K } % 32]>()
            .contract_outer::<
                m![{ Rows<ActElem, K> }, { K } / 128, { K } % 128 / 64, { TrfOut }],
                m![{ K } % 64],
                _,
                _,
                _,
            >(&weight.codes)
            .contract_packet::<m![1]>();

    type DstOutCol<D, R> = m![{ D } / ({ Symbol<SizeOf<R>> })];

    if const { needs_dm_transpose_weight::<DstD, Rows<ActElem, K>, OutSlice<TrfOut, Lane>, DstElem>() }
    {
        let tmp = if const { K::SIZE == GROUP } {
            let scaled = packet
                    .contract_time::<m![{ Rows<ActElem, K> }, { TrfOut }]>()
                    .contract_lane::<m![{ Rows<ActElem, K> }, { TrfOut }], Lane>(
                        LaneMode::Interleaved,
                    )
                    .vector_init()
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_narrow_split::<
                        m![{ Rows<ActElem, K> }, { TrfOut }, { Lane } / 4],
                        m![{ Lane } % 4],
                    >()
                    .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), act.scales)
                    .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), weight.scales)
                    .vector_widen_concat::<m![{ Rows<ActElem, K> }, { TrfOut }], Lane>();
            stage_widen_weight::<
                DstD,
                _,
                _,
                _,
                DstSlice,
                Rows<ActElem, K>,
                TrfOut,
                Lane,
                DstOutCol<DstElem, Rows<ActElem, K>>,
            >(scaled)
        } else {
            let partials: PartialsDm<Chips, Cluster, Slice, Rows<ActElem, K>, K, TrfOut, Lane> =
                    packet
                        .contract_time::<m![{ Rows<ActElem, K> }, { K } / 128, { TrfOut }]>()
                        .contract_lane::<m![{ Rows<ActElem, K> }, { K } / 128, { TrfOut }], Lane>(
                            LaneMode::Interleaved,
                        )
                        .vector_init()
                        .vector_intra_slice_tag(TagMode::Zero)
                        .vector_narrow_split::<
                            m![{ Rows<ActElem, K> }, { K } / 128, { TrfOut }, { Lane } / 4],
                            m![{ Lane } % 4],
                        >()
                        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), act.scales)
                        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), weight.scales)
                        .vector_widen_concat::<
                            m![{ Rows<ActElem, K> }, { K } / 128, { TrfOut }],
                            Lane,
                        >()
                        .vector_final()
                        .commit_trim::<Lane>()
                        .commit();
            let reduced = reduce_blocks::<_, _, _, Rows<ActElem, K>, TrfOut, K, Lane, _>(
                device,
                partials.view(),
            );
            stage_widen_weight::<
                DstD,
                _,
                _,
                _,
                DstSlice,
                Rows<ActElem, K>,
                TrfOut,
                Lane,
                DstOutCol<DstElem, Rows<ActElem, K>>,
            >(reduced)
        };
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
        return out;
    }

    if const { K::SIZE == GROUP } {
        let scaled = packet
                .contract_time::<m![{ Rows<ActElem, K> }, { TrfOut }]>()
                .contract_lane::<m![{ Rows<ActElem, K> }, { TrfOut }], Lane>(LaneMode::Interleaved)
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<
                    m![{ Rows<ActElem, K> }, { TrfOut }, { Lane } / 4],
                    m![{ Lane } % 4],
                >()
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), act.scales)
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), weight.scales)
                .vector_widen_concat::<m![{ Rows<ActElem, K> }, { TrfOut }], Lane>();
        finish_widen_weight(scaled, out.view_mut());
    } else if const { OutSlice::<TrfOut, Lane>::SIZE <= OUT_PASS_MAX } {
        let reduced = packet
                .contract_time::<m![{ Rows<ActElem, K> }, { K } / 128, { TrfOut }]>()
                .contract_lane::<m![{ Rows<ActElem, K> }, { K } / 128, { TrfOut }], Lane>(
                    LaneMode::Interleaved,
                )
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<
                    m![{ Rows<ActElem, K> }, { K } / 128, { TrfOut }, { Lane } / 4],
                    m![{ Lane } % 4],
                >()
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), act.scales)
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), weight.scales)
                .vector_intra_slice_reduce::<
                    K::Axis,
                    m![{ Rows<ActElem, K> }, { TrfOut }, { Lane } / 4],
                    m![{ Lane } % 4],
                >(IntraSliceReduceOpF32::Add)
                .vector_widen_concat::<m![{ Rows<ActElem, K> }, { TrfOut }], Lane>();
        finish_widen_weight(reduced, out.view_mut());
    } else {
        let partials: PartialsDm<Chips, Cluster, Slice, Rows<ActElem, K>, K, TrfOut, Lane> =
                packet
                    .contract_time::<m![{ Rows<ActElem, K> }, { K } / 128, { TrfOut }]>()
                    .contract_lane::<m![{ Rows<ActElem, K> }, { K } / 128, { TrfOut }], Lane>(
                        LaneMode::Interleaved,
                    )
                    .vector_init()
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_narrow_split::<
                        m![{ Rows<ActElem, K> }, { K } / 128, { TrfOut }, { Lane } / 4],
                        m![{ Lane } % 4],
                    >()
                    .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), act.scales)
                    .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), weight.scales)
                    .vector_widen_concat::<m![{ Rows<ActElem, K> }, { K } / 128, { TrfOut }], Lane>(
                    )
                    .vector_final()
                    .commit_trim::<Lane>()
                    .commit();
        let reduced =
            reduce_blocks::<_, _, _, Rows<ActElem, K>, TrfOut, K, Lane, _>(device, partials.view());
        finish_widen_weight(reduced, out.view_mut());
    }
    out
}

/// Weight-in-TRF (`Direct<Main>`): streams FP8 activations against FP8 weights resident in TRF.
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
        &ScaledDm<Chips, Cluster, Slice, ActElem, ActScale>,
        &ScaledTrf<Chips, Cluster, Slice, Lane, TrfOut, K, WeightScale>,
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
            &ScaledDm<Chips, Cluster, Slice, ActElem, ActScale>,
            &ScaledTrf<Chips, Cluster, Slice, Lane, TrfOut, K, WeightScale>,
        ),
    ) -> Self::Output {
        weight_direct(
            device,
            ScaledView {
                codes: act.codes.view(),
                scales: &act.scales,
            },
            weight,
        )
    }
}

/// Weight-in-TRF (`Direct<Main>`) accepting separate DM activation + VRF scales without split/pair.
impl<
    DstD,
    Chips,
    ActCluster,
    Cluster,
    DstCluster,
    SrcSlice,
    Slice,
    DstSlice,
    ActElem,
    RawScale,
    ActScale,
    Lane,
    TrfOut,
    K,
    WeightScale,
    DstElem,
>
    Op<(
        &Scaled<
            DmTensor<f8e4m3, Chips, ActCluster, SrcSlice, ActElem>,
            DmTensor<f32, Chips, ActCluster, SrcSlice, RawScale>,
            Fp8Block,
        >,
        &VrfTensor<f32, Chips, Cluster, Slice, ActScale>,
        &ScaledTrf<Chips, Cluster, Slice, Lane, TrfOut, K, WeightScale>,
    )> for Contract<DmTensor<DstD, Chips, DstCluster, DstSlice, DstElem>, Direct<Main>>
where
    DstD: ContractScalar,
    Chips: M,
    ActCluster: M,
    Cluster: M,
    DstCluster: M,
    SrcSlice: ConstMapping + AlignSlice<Slice>,
    <SrcSlice as AlignSlice<Slice>>::Aligned: ConstMapping,
    Slice: ConstMapping,
    DstSlice: ConstMapping,
    ActElem: ConstMapping + 'static,
    RawScale: M,
    ActScale: M,
    Lane: ConstMapping + 'static,
    TrfOut: ConstMapping + 'static,
    K: AxisFactor + 'static,
    WeightScale: M,
    DstElem: ConstMapping + 'static,
{
    type Output = DmTensor<DstD, Chips, DstCluster, DstSlice, DstElem>;

    fn forward(
        &self,
        device: &mut Device,
        (act, act_scales, weight): (
            &Scaled<
                DmTensor<f8e4m3, Chips, ActCluster, SrcSlice, ActElem>,
                DmTensor<f32, Chips, ActCluster, SrcSlice, RawScale>,
                Fp8Block,
            >,
            &VrfTensor<f32, Chips, Cluster, Slice, ActScale>,
            &ScaledTrf<Chips, Cluster, Slice, Lane, TrfOut, K, WeightScale>,
        ),
    ) -> Self::Output {
        const {
            assert!(
                ActCluster::SIZE == Cluster::SIZE
                    && DstCluster::SIZE == Cluster::SIZE
                    && SrcSlice::SIZE == Slice::SIZE
                    && <SrcSlice as AlignSlice<Slice>>::Aligned::MAP.eq(Slice::MAP),
                "Direct Contract requires matching cluster/slice counts and broadcast-aligned slice"
            );
        }
        // SAFETY: equivalent physical cluster/slice count; Broadcast slots carry identical data.
        let codes = unsafe { act.codes.view().reshape::<Chips, Cluster, Slice, ActElem>() };
        let out: DmTensor<DstD, Chips, Cluster, DstSlice, DstElem> = weight_direct(
            device,
            ScaledView {
                codes,
                scales: act_scales,
            },
            weight,
        );
        // SAFETY: equivalent physical cluster count; preserves per-cluster/slice layout.
        unsafe { out.reshape() }
    }
}

impl<
    DstD,
    Chips,
    ActCluster,
    Cluster,
    DstCluster,
    SrcSlice,
    Slice,
    DstSlice,
    ActElem,
    RawScale,
    ActScale,
    Lane,
    TrfOut,
    K,
    WeightScale,
    DstElem,
>
    Op<(
        &Scaled<
            DmTensor<f8e4m3, Chips, ActCluster, SrcSlice, ActElem>,
            DmTensor<f32, Chips, ActCluster, SrcSlice, RawScale>,
            Fp8Block,
        >,
        &ScaledTrf<Chips, Cluster, Slice, Lane, TrfOut, K, WeightScale>,
        &VrfTensor<f32, Chips, Cluster, Slice, ActScale>,
    )> for Contract<DmTensor<DstD, Chips, DstCluster, DstSlice, DstElem>, Direct<Main>>
where
    DstD: ContractScalar,
    Chips: M,
    ActCluster: M,
    Cluster: M,
    DstCluster: M,
    SrcSlice: ConstMapping,
    Slice: ConstMapping + 'static,
    DstSlice: ConstMapping,
    ActElem: ConstMapping + 'static,
    RawScale: M,
    ActScale: M,
    Lane: ConstMapping + 'static,
    TrfOut: ConstMapping + 'static,
    K: AxisFactor + 'static,
    WeightScale: M,
    DstElem: ConstMapping + 'static,
{
    type Output = DmTensor<DstD, Chips, DstCluster, DstSlice, DstElem>;

    fn forward(
        &self,
        device: &mut Device,
        (act, weight, act_scales): (
            &Scaled<
                DmTensor<f8e4m3, Chips, ActCluster, SrcSlice, ActElem>,
                DmTensor<f32, Chips, ActCluster, SrcSlice, RawScale>,
                Fp8Block,
            >,
            &ScaledTrf<Chips, Cluster, Slice, Lane, TrfOut, K, WeightScale>,
            &VrfTensor<f32, Chips, Cluster, Slice, ActScale>,
        ),
    ) -> Self::Output {
        const {
            assert!(
                ActCluster::SIZE == Cluster::SIZE
                    && DstCluster::SIZE == Cluster::SIZE
                    && SrcSlice::SIZE == Slice::SIZE,
                "Direct Contract requires matching cluster and slice counts"
            );
        }
        // SAFETY: equivalent physical cluster/slice count; Broadcast slots carry identical data.
        let codes = unsafe { act.codes.view().reshape::<Chips, Cluster, Slice, ActElem>() };
        type WOut<T, L> = m![{ T }, { L }];
        type WRows<A, K> = m![{ A } / ({ Symbol<SizeOf<K>> })];
        type WScOut<T, L, D> = m![{ WOut<T, L> } / ({ Symbol<WeightDstOut<WOut<T, L>, D>> })];
        type WScRowOuter<A, K, T, L, D> =
            m![{ WRows<A, K> } / ({ Symbol<WeightDstRows<WOut<T, L>, D>> })];
        type WScRowInner<A, K, T, L, D> = m![
            { WRows<A, K> } % ({ Symbol<SizeOf<WScRowOuter<A, K, T, L, D>>> })
        ];
        type WKeep<S, A, K, T, L, D> = m![
            { S } / ({ Symbol<ScatterReduce<S, K, WScOut<T, L, D>, WScRowOuter<A, K, T, L, D>>> })
        ];
        type WPadInner<S, A, K, T, L, D> = m![
            { WScRowInner<A, K, T, L, D> } # ({ Symbol<ScatterPad<S, K, WScOut<T, L, D>, WScRowOuter<A, K, T, L, D>>> })
        ];
        type WPadOuter<S, A, K, T, L, D> = m![
            { WScRowOuter<A, K, T, L, D> } # ({ Symbol<ScatterPad<S, K, WScOut<T, L, D>, WScRowOuter<A, K, T, L, D>>> })
        ];
        type WScatterInner<S, A, K, T, L, D> = m![
            { WKeep<S, A, K, T, L, D> },
            { WScOut<T, L, D> },
            { WPadInner<S, A, K, T, L, D> }
        ];
        type WScatterOuter<S, A, K, T, L, D> = m![
            { WKeep<S, A, K, T, L, D> },
            { WScOut<T, L, D> },
            { WPadOuter<S, A, K, T, L, D> }
        ];
        if const {
            DstSlice::MAP.axes_in(
                Slice::MAP,
                WOut::<TrfOut, Lane>::MAP,
                WRows::<ActElem, K>::MAP,
            )
        } {
            let out: DmTensor<DstD, Chips, Cluster, DstSlice, DstElem> = weight_direct(
                device,
                ScaledView {
                    codes,
                    scales: act_scales,
                },
                weight,
            );
            // SAFETY: equivalent physical cluster count; preserves per-cluster/slice layout.
            unsafe { out.reshape() }
        } else if const {
            DstElem::MAP
                .split_inner(WeightDstOut::<WOut<TrfOut, Lane>, DstElem>::SIZE)
                .0
                .eq(WRows::<ActElem, K>::MAP
                    .split_inner(WScRowOuter::<ActElem, K, TrfOut, Lane, DstElem>::SIZE)
                    .0)
        } {
            let out: DmTensor<
                DstD,
                Chips,
                Cluster,
                WScatterInner<Slice, ActElem, K, TrfOut, Lane, DstElem>,
                DstElem,
            > = weight_direct(
                device,
                ScaledView {
                    codes,
                    scales: act_scales,
                },
                weight,
            );
            // SAFETY: equivalent physical cluster and slice counts; relabels output group axes.
            unsafe { out.reshape() }
        } else {
            let out: DmTensor<
                DstD,
                Chips,
                Cluster,
                WScatterOuter<Slice, ActElem, K, TrfOut, Lane, DstElem>,
                DstElem,
            > = weight_direct(
                device,
                ScaledView {
                    codes,
                    scales: act_scales,
                },
                weight,
            );
            // SAFETY: equivalent physical cluster and slice counts; relabels output group axes.
            unsafe { out.reshape() }
        }
    }
}

/// Weight-in-TRF (`Switch<Main>`): routes FP8 activations via compile-time derived `SwitchConfig`
/// against FP8 weights resident in TRF.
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
        &ScaledSwDm<Chips, Cluster, SrcSlice, Slice, Pair<LocalRows, K>, ActScale>,
        &ScaledTrf<Chips, Cluster, Slice, Lane, TrfOut, K, WeightScale>,
    )>
    for Contract<
        DmTensor<DstD, Chips, Cluster, DstSlice, Pair<LocalRows, Pair<MovedRows, DstOut>>>,
        Switch<Main>,
    >
where
    DstD: ContractScalar,
    Chips: M,
    Cluster: M,
    SrcSlice: ConstMapping,
    Slice: ConstMapping,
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
        (act, weight): (
            &ScaledSwDm<Chips, Cluster, SrcSlice, Slice, Pair<LocalRows, K>, ActScale>,
            &ScaledTrf<Chips, Cluster, Slice, Lane, TrfOut, K, WeightScale>,
        ),
    ) -> Self::Output {
        check_scales::<ActScale, WeightScale>();
        let mut out = Self::Output::new();
        switch_weight::<
            DstD,
            Chips,
            Cluster,
            SrcSlice,
            SrcSlice,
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
        >(
            device,
            ScaledView {
                codes: act.codes.view(),
                scales: &act.scales,
            },
            weight,
            out.view_mut(),
        );
        out
    }
}

/// Weight-in-TRF (`Switch<Main>`) accepting separate DM activation + VRF scales and flat rows.
impl<
    DstD,
    Chips,
    ActCluster,
    Cluster,
    DstCluster,
    SrcSlice,
    Slice,
    DstSlice,
    Rows,
    Split,
    DstOut,
    RawScale,
    ActScale,
    Lane,
    TrfOut,
    K,
    WeightScale,
>
    Op<(
        &Scaled<
            DmTensor<f8e4m3, Chips, ActCluster, SrcSlice, Pair<Stride<Symbol<Rows>, Split>, K>>,
            DmTensor<f32, Chips, ActCluster, SrcSlice, RawScale>,
            Fp8Block,
        >,
        &VrfTensor<f32, Chips, Cluster, Slice, ActScale>,
        &ScaledTrf<Chips, Cluster, Slice, Lane, TrfOut, K, WeightScale>,
    )>
    for Contract<
        DmTensor<DstD, Chips, DstCluster, DstSlice, Pair<Symbol<Rows>, DstOut>>,
        Switch<Main>,
    >
where
    DstD: ContractScalar,
    Chips: M,
    ActCluster: M,
    Cluster: M,
    DstCluster: M,
    SrcSlice: ConstMapping + AlignSlice<Slice>,
    Slice: ConstMapping + 'static,
    DstSlice: ConstMapping,
    Rows: AxisName + 'static,
    Split: Count + 'static,
    DstOut: ConstMapping + 'static,
    RawScale: M,
    ActScale: M,
    Lane: ConstMapping + 'static,
    TrfOut: ConstMapping + 'static,
    K: AxisFactor + 'static,
    WeightScale: M,
{
    type Output = DmTensor<DstD, Chips, DstCluster, DstSlice, Pair<Symbol<Rows>, DstOut>>;

    fn forward(
        &self,
        device: &mut Device,
        (act, act_scales, weight): (
            &Scaled<
                DmTensor<f8e4m3, Chips, ActCluster, SrcSlice, Pair<Stride<Symbol<Rows>, Split>, K>>,
                DmTensor<f32, Chips, ActCluster, SrcSlice, RawScale>,
                Fp8Block,
            >,
            &VrfTensor<f32, Chips, Cluster, Slice, ActScale>,
            &ScaledTrf<Chips, Cluster, Slice, Lane, TrfOut, K, WeightScale>,
        ),
    ) -> Self::Output {
        type LocalRows<R, F> = Stride<Symbol<R>, F>;
        type MovedRows<R, F> = Modulo<Symbol<R>, F>;
        const {
            assert!(
                ActCluster::SIZE == Cluster::SIZE
                    && DstCluster::SIZE == Cluster::SIZE
                    && SrcSlice::SIZE == <SrcSlice as AlignSlice<Slice>>::Aligned::SIZE,
                "Switch Contract cluster and aligned slice counts must match"
            );
        }
        check_scales::<ActScale, WeightScale>();
        // SAFETY: equivalent physical cluster/slice count; Broadcast slots carry identical data.
        let codes = unsafe {
            act.codes.view().reshape::<
                Chips,
                Cluster,
                <SrcSlice as AlignSlice<Slice>>::Aligned,
                Pair<LocalRows<Rows, Split>, K>,
            >()
        };
        type OutSlice<T, L> = m![{ T }, { L }];
        type AllRows<R, F> = m![{ LocalRows<R, F> }, { MovedRows<R, F> }];
        type SwDstElem<R, F, O> = Pair<LocalRows<R, F>, Pair<MovedRows<R, F>, O>>;
        type SwRed<S, K, O, T, L> =
            ScatterReduce<S, K, m![{ OutSlice<T, L> } / ({ Symbol<SizeOf<O>> })], m![1]>;
        type SwKeep<S, K, O, T, L> = m![{ S } / ({ Symbol<SwRed<S, K, O, T, L>> })];
        type SwRelabel<S, K, D, O, T, L> =
            m![{ SwKeep<S, K, O, T, L> }, { D } % ({ Symbol<SwRed<S, K, O, T, L>> })];
        if const {
            DstSlice::MAP.axes_in(
                Slice::MAP,
                OutSlice::<TrfOut, Lane>::MAP,
                AllRows::<Rows, Split>::MAP,
            )
        } {
            let mut out =
                DmTensor::<DstD, Chips, Cluster, DstSlice, SwDstElem<Rows, Split, DstOut>>::new();
            switch_weight::<
                DstD,
                Chips,
                Cluster,
                SrcSlice,
                <SrcSlice as AlignSlice<Slice>>::Aligned,
                Slice,
                DstSlice,
                Pair<LocalRows<Rows, Split>, K>,
                LocalRows<Rows, Split>,
                MovedRows<Rows, Split>,
                Lane,
                TrfOut,
                K,
                ActScale,
                WeightScale,
                SwDstElem<Rows, Split, DstOut>,
            >(
                device,
                ScaledView {
                    codes,
                    scales: act_scales,
                },
                weight,
                out.view_mut(),
            );
            // SAFETY: `[Rows / Split, Rows % Split, DstOut]` matches `[Rows, DstOut]` layout.
            unsafe { out.reshape() }
        } else {
            let mut out = DmTensor::<
                DstD,
                Chips,
                Cluster,
                SwRelabel<Slice, K, DstSlice, DstOut, TrfOut, Lane>,
                SwDstElem<Rows, Split, DstOut>,
            >::new();
            switch_weight::<
                DstD,
                Chips,
                Cluster,
                SrcSlice,
                <SrcSlice as AlignSlice<Slice>>::Aligned,
                Slice,
                SwRelabel<Slice, K, DstSlice, DstOut, TrfOut, Lane>,
                Pair<LocalRows<Rows, Split>, K>,
                LocalRows<Rows, Split>,
                MovedRows<Rows, Split>,
                Lane,
                TrfOut,
                K,
                ActScale,
                WeightScale,
                SwDstElem<Rows, Split, DstOut>,
            >(
                device,
                ScaledView {
                    codes,
                    scales: act_scales,
                },
                weight,
                out.view_mut(),
            );
            // SAFETY: equivalent physical slice count and `[Rows / Split, Rows % Split, DstOut]` layout.
            unsafe { out.reshape() }
        }
    }
}

impl<
    DstD,
    Chips,
    ActCluster,
    Cluster,
    DstCluster,
    SrcSlice,
    Slice,
    DstSlice,
    Rows,
    Split,
    DstOut,
    RawScale,
    ActScale,
    Lane,
    TrfOut,
    K,
    WeightScale,
>
    Op<(
        &Scaled<
            DmTensor<f8e4m3, Chips, ActCluster, SrcSlice, Pair<Stride<Symbol<Rows>, Split>, K>>,
            DmTensor<f32, Chips, ActCluster, SrcSlice, RawScale>,
            Fp8Block,
        >,
        &ScaledTrf<Chips, Cluster, Slice, Lane, TrfOut, K, WeightScale>,
        &VrfTensor<f32, Chips, Cluster, Slice, ActScale>,
    )>
    for Contract<
        DmTensor<DstD, Chips, DstCluster, DstSlice, Pair<Symbol<Rows>, DstOut>>,
        Switch<Main>,
    >
where
    DstD: ContractScalar,
    Chips: M,
    ActCluster: M,
    Cluster: M,
    DstCluster: M,
    SrcSlice: ConstMapping + AlignSlice<Slice>,
    Slice: ConstMapping + 'static,
    DstSlice: ConstMapping,
    Rows: AxisName,
    Split: Count + 'static,
    DstOut: ConstMapping + 'static,
    RawScale: M,
    ActScale: M,
    Lane: ConstMapping + 'static,
    TrfOut: ConstMapping + 'static,
    K: AxisFactor + 'static,
    WeightScale: M,
{
    type Output = DmTensor<DstD, Chips, DstCluster, DstSlice, Pair<Symbol<Rows>, DstOut>>;

    fn forward(
        &self,
        device: &mut Device,
        (act, weight, act_scales): (
            &Scaled<
                DmTensor<f8e4m3, Chips, ActCluster, SrcSlice, Pair<Stride<Symbol<Rows>, Split>, K>>,
                DmTensor<f32, Chips, ActCluster, SrcSlice, RawScale>,
                Fp8Block,
            >,
            &ScaledTrf<Chips, Cluster, Slice, Lane, TrfOut, K, WeightScale>,
            &VrfTensor<f32, Chips, Cluster, Slice, ActScale>,
        ),
    ) -> Self::Output {
        Op::forward(self, device, (act, act_scales, weight))
    }
}

impl<
    DstD,
    Chips,
    ActCluster,
    Cluster,
    DstCluster,
    SrcSlice,
    Slice,
    DstSlice,
    Rows,
    Split,
    DstSplit,
    DstOut,
    RawScale,
    ActScale,
    Lane,
    TrfOut,
    K,
    WeightScale,
>
    Op<(
        &Scaled<
            DmTensor<f8e4m3, Chips, ActCluster, SrcSlice, Pair<Stride<Symbol<Rows>, Split>, K>>,
            DmTensor<f32, Chips, ActCluster, SrcSlice, RawScale>,
            Fp8Block,
        >,
        &ScaledTrf<Chips, Cluster, Slice, Lane, TrfOut, K, WeightScale>,
        &VrfTensor<f32, Chips, Cluster, Slice, ActScale>,
    )>
    for Contract<
        DmTensor<DstD, Chips, DstCluster, DstSlice, Pair<Modulo<Symbol<Rows>, DstSplit>, DstOut>>,
        Switch<Main>,
    >
where
    DstD: ContractScalar,
    Chips: M,
    ActCluster: M,
    Cluster: M,
    DstCluster: M,
    SrcSlice: ConstMapping + AlignSlice<Slice>,
    Slice: ConstMapping,
    DstSlice: ConstMapping,
    Rows: AxisName + 'static,
    Split: Count + 'static,
    DstSplit: Count + 'static,
    DstOut: ConstMapping + 'static,
    RawScale: M,
    ActScale: M,
    Lane: ConstMapping + 'static,
    TrfOut: ConstMapping + 'static,
    K: AxisFactor + 'static,
    WeightScale: M,
{
    type Output =
        DmTensor<DstD, Chips, DstCluster, DstSlice, Pair<Modulo<Symbol<Rows>, DstSplit>, DstOut>>;

    fn forward(
        &self,
        device: &mut Device,
        (act, weight, act_scales): (
            &Scaled<
                DmTensor<f8e4m3, Chips, ActCluster, SrcSlice, Pair<Stride<Symbol<Rows>, Split>, K>>,
                DmTensor<f32, Chips, ActCluster, SrcSlice, RawScale>,
                Fp8Block,
            >,
            &ScaledTrf<Chips, Cluster, Slice, Lane, TrfOut, K, WeightScale>,
            &VrfTensor<f32, Chips, Cluster, Slice, ActScale>,
        ),
    ) -> Self::Output {
        type LocalRows<R, F> = Stride<Symbol<R>, F>;
        type MovedRows<R, F> = Modulo<Symbol<R>, F>;
        const {
            assert!(
                ActCluster::SIZE == Cluster::SIZE
                    && DstCluster::SIZE == Cluster::SIZE
                    && SrcSlice::SIZE == <SrcSlice as AlignSlice<Slice>>::Aligned::SIZE,
                "Switch Contract cluster and aligned slice counts must match"
            );
        }
        check_scales::<ActScale, WeightScale>();
        // SAFETY: equivalent physical cluster/slice count; Broadcast slots carry identical data.
        let codes = unsafe {
            act.codes.view().reshape::<
                Chips,
                Cluster,
                <SrcSlice as AlignSlice<Slice>>::Aligned,
                Pair<LocalRows<Rows, Split>, K>,
            >()
        };
        let mut out = DmTensor::<
            DstD,
            Chips,
            Cluster,
            DstSlice,
            Pair<Modulo<Symbol<Rows>, DstSplit>, DstOut>,
        >::new();
        switch_weight::<
            DstD,
            Chips,
            Cluster,
            SrcSlice,
            <SrcSlice as AlignSlice<Slice>>::Aligned,
            Slice,
            DstSlice,
            Pair<LocalRows<Rows, Split>, K>,
            LocalRows<Rows, Split>,
            MovedRows<Rows, Split>,
            Lane,
            TrfOut,
            K,
            ActScale,
            WeightScale,
            Pair<Modulo<Symbol<Rows>, DstSplit>, DstOut>,
        >(
            device,
            ScaledView {
                codes,
                scales: act_scales,
            },
            weight,
            out.view_mut(),
        );
        // SAFETY: equivalent physical cluster count; preserves per-cluster/slice layout.
        unsafe { out.reshape() }
    }
}

/// Weight-in-TRF (`Switch<Main>`) accepting separate DM activation + VRF scales and row-sharded output.
impl<
    DstD,
    Chips,
    ActCluster,
    Cluster,
    DstCluster,
    SrcSlice,
    Slice,
    DstSlice,
    Rows,
    Split,
    DstSplit,
    DstOut,
    RawScale,
    ActScale,
    Lane,
    TrfOut,
    K,
    WeightScale,
>
    Op<(
        &Scaled<
            DmTensor<f8e4m3, Chips, ActCluster, SrcSlice, Pair<Stride<Symbol<Rows>, Split>, K>>,
            DmTensor<f32, Chips, ActCluster, SrcSlice, RawScale>,
            Fp8Block,
        >,
        &VrfTensor<f32, Chips, Cluster, Slice, ActScale>,
        &ScaledTrf<Chips, Cluster, Slice, Lane, TrfOut, K, WeightScale>,
    )>
    for Contract<
        DmTensor<DstD, Chips, DstCluster, DstSlice, Pair<Stride<Symbol<Rows>, DstSplit>, DstOut>>,
        Switch<Main>,
    >
where
    DstD: ContractScalar,
    Chips: M,
    ActCluster: M,
    Cluster: M,
    DstCluster: M,
    SrcSlice: ConstMapping + AlignSlice<Slice>,
    Slice: ConstMapping,
    DstSlice: ConstMapping,
    Rows: AxisName,
    Split: Count + 'static,
    DstSplit: Count + 'static,
    DstOut: ConstMapping + 'static,
    RawScale: M,
    ActScale: M,
    Lane: ConstMapping + 'static,
    TrfOut: ConstMapping + 'static,
    K: AxisFactor + 'static,
    WeightScale: M,
{
    type Output =
        DmTensor<DstD, Chips, DstCluster, DstSlice, Pair<Stride<Symbol<Rows>, DstSplit>, DstOut>>;

    fn forward(
        &self,
        device: &mut Device,
        (act, act_scales, weight): (
            &Scaled<
                DmTensor<f8e4m3, Chips, ActCluster, SrcSlice, Pair<Stride<Symbol<Rows>, Split>, K>>,
                DmTensor<f32, Chips, ActCluster, SrcSlice, RawScale>,
                Fp8Block,
            >,
            &VrfTensor<f32, Chips, Cluster, Slice, ActScale>,
            &ScaledTrf<Chips, Cluster, Slice, Lane, TrfOut, K, WeightScale>,
        ),
    ) -> Self::Output {
        type LocalRows<R, F> = Stride<Symbol<R>, F>;
        type MovedRows<R, F> = Modulo<Symbol<R>, F>;
        const {
            assert!(
                ActCluster::SIZE == Cluster::SIZE
                    && DstCluster::SIZE == Cluster::SIZE
                    && SrcSlice::SIZE == <SrcSlice as AlignSlice<Slice>>::Aligned::SIZE,
                "Switch Contract cluster and aligned slice counts must match"
            );
        }
        check_scales::<ActScale, WeightScale>();
        // SAFETY: equivalent physical cluster/slice count; Broadcast slots carry identical data.
        let codes = unsafe {
            act.codes.view().reshape::<
                Chips,
                Cluster,
                <SrcSlice as AlignSlice<Slice>>::Aligned,
                Pair<LocalRows<Rows, Split>, K>,
            >()
        };
        let mut out = DmTensor::<
            DstD,
            Chips,
            Cluster,
            DstSlice,
            Pair<Stride<Symbol<Rows>, DstSplit>, DstOut>,
        >::new();
        switch_weight::<
            DstD,
            Chips,
            Cluster,
            SrcSlice,
            <SrcSlice as AlignSlice<Slice>>::Aligned,
            Slice,
            DstSlice,
            Pair<LocalRows<Rows, Split>, K>,
            LocalRows<Rows, Split>,
            MovedRows<Rows, Split>,
            Lane,
            TrfOut,
            K,
            ActScale,
            WeightScale,
            Pair<Stride<Symbol<Rows>, DstSplit>, DstOut>,
        >(
            device,
            ScaledView {
                codes,
                scales: act_scales,
            },
            weight,
            out.view_mut(),
        );
        // SAFETY: `DstCluster::SIZE == Cluster::SIZE` verified above.
        unsafe { out.reshape() }
    }
}

fn act_direct<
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
    act: &ScaledActTrf<Chips, Cluster, Slice, Lane, TrfElem, ActScale>,
    weight: ScaledView<
        '_,
        DmTensorView<'_, f8e4m3, Chips, Cluster, Slice, WeightElem>,
        VrfTensor<f32, Chips, Cluster, Slice, WeightScale>,
    >,
) -> DmTensor<DstD, Chips, Cluster, DstSlice, DstElem>
where
    DstD: ContractScalar,
    Chips: M,
    Cluster: M,
    Slice: ConstMapping,
    DstSlice: ConstMapping,
    Lane: ConstMapping + 'static,
    TrfElem: ActTrfElem,
    ActScale: M,
    WeightElem: WeightDmElem,
    WeightScale: M,
    DstElem: ConstMapping + 'static,
{
    type TrfRows<E> = <E as ActTrfElem>::TrfRows;
    type K<E> = <E as ActTrfElem>::K;
    type Rows<E, L> = m![{ TrfRows<E> }, { L }];
    type OutSlice<W> = <W as WeightDmElem>::Out;
    type Po<W, E> = Symbol<PacketPo<W, E, FP8_BYTES>>;
    type Pk<W, E> = Symbol<PacketPk<W, E, FP8_BYTES>>;
    type FPo<W, E> = Symbol<FetchPo<W, E, FP8_BYTES>>;
    type Pass<W, E> = Symbol<RowPass<W, E>>;
    type RowSize<W, L, D> = Symbol<ActDstRowsSize<OutSlice<W>, L, D>>;
    type OutSize<W, L, D> = Symbol<ActDstOutSize<OutSlice<W>, L, D>>;
    type DstRowsRow<W, L, D> = m![{ D } / ({ OutSize<W, L, D> })];
    type DstRowsCol<W, L, D> = m![{ D } % ({ RowSize<W, L, D> })];
    type DstTrfRow<W, L, D> = m![{ DstRowsRow<W, L, D> } / ({ Symbol<SizeOf<L>> })];
    type DstTrfCol<W, L, D> = m![{ DstRowsCol<W, L, D> } / ({ Symbol<SizeOf<L>> })];
    type DstOutRow<W, L, D> = m![{ D } % ({ OutSize<W, L, D> })];
    type DstOutCol<W, L, D> = m![{ D } / ({ RowSize<W, L, D> })];

    check_packet::<WeightElem, TrfElem, Lane, FP8_BYTES>();
    check_geometry::<
        Cluster,
        Slice,
        DstSlice,
        Rows<TrfElem, Lane>,
        K<TrfElem>,
        OutSlice<WeightElem>,
        Lane,
        Rows<TrfElem, Lane>,
        DstElem,
        FP8_BYTES,
        GROUP,
    >();
    check_scales::<ActScale, WeightScale>();
    if const {
        !is_packed_act_dst::<OutSlice<WeightElem>, TrfRows<TrfElem>, Lane, DstElem>(
            resolve_packet::<WeightElem, TrfElem, FP8_BYTES>().0,
        )
    } {
        check_act_scatter::<OutSlice<WeightElem>, Rows<TrfElem, Lane>, Lane, DstElem>();
    }

    let act = ScaledView {
        codes: &act.codes,
        scales: &act.scales,
    };
    let mut out = DmTensor::<DstD, Chips, Cluster, DstSlice, DstElem>::new();
    if const { is_packed_packet::<WeightElem, TrfElem, FP8_BYTES>() } {
        let packed_dst = const {
            is_packed_act_dst::<OutSlice<WeightElem>, TrfRows<TrfElem>, Lane, DstElem>(
                resolve_packet::<WeightElem, TrfElem, FP8_BYTES>().0,
            )
        };
        let out_major = const { act_out_major::<Lane, DstElem>() };
        if const { K::<TrfElem>::SIZE == GROUP } {
            let scaled = device
                .main
                .begin(weight.codes)
                .fetch::<
                    m![
                        { OutSlice<WeightElem> } / ({ Po<WeightElem, TrfElem> }),
                        { K<TrfElem> } / ({ Pk<WeightElem, TrfElem> }),
                        { OutSlice<WeightElem> } % ({ Po<WeightElem, TrfElem> }) / ({ FPo<WeightElem, TrfElem> })
                    ],
                    m![
                        { OutSlice<WeightElem> } % ({ FPo<WeightElem, TrfElem> }),
                        { K<TrfElem> } % ({ Pk<WeightElem, TrfElem> })
                    ],
                >()
                .collect::<
                    m![
                        { OutSlice<WeightElem> } / ({ Po<WeightElem, TrfElem> }),
                        { K<TrfElem> } / ({ Pk<WeightElem, TrfElem> }),
                        { OutSlice<WeightElem> } % ({ Po<WeightElem, TrfElem> }) / ({ FPo<WeightElem, TrfElem> })
                    ],
                    m![
                        { OutSlice<WeightElem> } % ({ FPo<WeightElem, TrfElem> }),
                        { K<TrfElem> } % ({ Pk<WeightElem, TrfElem> })
                    ],
                >()
                .contract_outer::<
                    m![
                        { OutSlice<WeightElem> } / ({ Po<WeightElem, TrfElem> }),
                        { K<TrfElem> } / 128,
                        { K<TrfElem> } % 128 / ({ Pk<WeightElem, TrfElem> }),
                        { TrfRows<TrfElem> }
                    ],
                    m![
                        { OutSlice<WeightElem> } % ({ Po<WeightElem, TrfElem> }),
                        { K<TrfElem> } % ({ Pk<WeightElem, TrfElem> })
                    ],
                    _,
                    _,
                    _,
                >(&act.codes)
                .contract_packet::<m![{ OutSlice<WeightElem> } % ({ Po<WeightElem, TrfElem> })]>()
                .contract_time::<
                    m![
                        { OutSlice<WeightElem> } / ({ Po<WeightElem, TrfElem> }),
                        { TrfRows<TrfElem> }
                    ],
                >()
                .contract_lane::<
                    m![
                        { OutSlice<WeightElem> } / ({ Po<WeightElem, TrfElem> }),
                        { TrfRows<TrfElem> },
                        { OutSlice<WeightElem> } % ({ Po<WeightElem, TrfElem> })
                    ],
                    Lane,
                >(LaneMode::Interleaved)
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<
                    m![
                        { OutSlice<WeightElem> } / ({ Po<WeightElem, TrfElem> }),
                        { TrfRows<TrfElem> },
                        { OutSlice<WeightElem> } % ({ Po<WeightElem, TrfElem> }),
                        { Lane } / 4
                    ],
                    m![{ Lane } % 4],
                >()
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), act.scales)
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), weight.scales)
                .vector_widen_concat::<
                    m![
                        { OutSlice<WeightElem> } / ({ Po<WeightElem, TrfElem> }),
                        { TrfRows<TrfElem> },
                        { OutSlice<WeightElem> } % ({ Po<WeightElem, TrfElem> })
                    ],
                    Lane,
                >();
            if packed_dst || (out_major && const { TrfRows::<TrfElem>::SIZE == 1 }) {
                commit_act_split::<
                    DstD,
                    _,
                    _,
                    _,
                    DstSlice,
                    OutSlice<WeightElem>,
                    TrfRows<TrfElem>,
                    Lane,
                    DstElem,
                    Po<WeightElem, TrfElem>,
                >(scaled, out.view_mut());
            } else if out_major {
                let tmp = stage_act_split::<
                    DstD,
                    _,
                    _,
                    _,
                    DstSlice,
                    OutSlice<WeightElem>,
                    TrfRows<TrfElem>,
                    DstTrfCol<WeightElem, Lane, DstElem>,
                    Lane,
                    DstOutCol<WeightElem, Lane, DstElem>,
                    Po<WeightElem, TrfElem>,
                >(scaled);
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
            } else if const { needs_act_transpose::<DstD, OutSlice<WeightElem>, Lane, DstElem>(true) }
            {
                let tmp = stage_act_split::<
                    DstD,
                    _,
                    _,
                    _,
                    DstSlice,
                    OutSlice<WeightElem>,
                    TrfRows<TrfElem>,
                    DstTrfRow<WeightElem, Lane, DstElem>,
                    Lane,
                    DstOutRow<WeightElem, Lane, DstElem>,
                    Po<WeightElem, TrfElem>,
                >(scaled);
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
            } else {
                finish_act_split::<
                    DstD,
                    _,
                    _,
                    _,
                    DstSlice,
                    OutSlice<WeightElem>,
                    TrfRows<TrfElem>,
                    Lane,
                    DstOutRow<WeightElem, Lane, DstElem>,
                    DstElem,
                    Po<WeightElem, TrfElem>,
                >(scaled, out.view_mut());
            }
        } else if const { resolve_packet::<WeightElem, TrfElem, FP8_BYTES>().0 <= 4 } {
            let reduced = device
                .main
                .begin(weight.codes)
                .fetch::<m![
                    { OutSlice<WeightElem> } / ({ Po<WeightElem, TrfElem> }),
                    { TrfRows<TrfElem> } / ({ Pass<WeightElem, TrfElem> }),
                    { K<TrfElem> } / ({ Pk<WeightElem, TrfElem> }),
                    { OutSlice<WeightElem> } % ({ Po<WeightElem, TrfElem> }) / ({ FPo<WeightElem, TrfElem> })
                ], m![
                    { OutSlice<WeightElem> } % ({ FPo<WeightElem, TrfElem> }),
                    { K<TrfElem> } % ({ Pk<WeightElem, TrfElem> })
                ]>()
                .collect::<m![
                    { OutSlice<WeightElem> } / ({ Po<WeightElem, TrfElem> }),
                    { TrfRows<TrfElem> } / ({ Pass<WeightElem, TrfElem> }),
                    { K<TrfElem> } / ({ Pk<WeightElem, TrfElem> }),
                    { OutSlice<WeightElem> } % ({ Po<WeightElem, TrfElem> }) / ({ FPo<WeightElem, TrfElem> })
                ], m![
                    { OutSlice<WeightElem> } % ({ FPo<WeightElem, TrfElem> }),
                    { K<TrfElem> } % ({ Pk<WeightElem, TrfElem> })
                ]>()
                .contract_outer::<m![
                    { OutSlice<WeightElem> } / ({ Po<WeightElem, TrfElem> }),
                    { TrfRows<TrfElem> } / ({ Pass<WeightElem, TrfElem> }),
                    { K<TrfElem> } / 128,
                    { K<TrfElem> } % 128 / ({ Pk<WeightElem, TrfElem> }),
                    { TrfRows<TrfElem> } % ({ Pass<WeightElem, TrfElem> })
                ], m![
                    { OutSlice<WeightElem> } % ({ Po<WeightElem, TrfElem> }),
                    { K<TrfElem> } % ({ Pk<WeightElem, TrfElem> })
                ], _, _, _>(&act.codes)
                .contract_packet::<m![{ OutSlice<WeightElem> } % ({ Po<WeightElem, TrfElem> })]>()
                .contract_time::<m![
                    { OutSlice<WeightElem> } / ({ Po<WeightElem, TrfElem> }),
                    { TrfRows<TrfElem> } / ({ Pass<WeightElem, TrfElem> }),
                    { K<TrfElem> } / 128,
                    { TrfRows<TrfElem> } % ({ Pass<WeightElem, TrfElem> })
                ]>()
                .contract_lane::<m![
                    { OutSlice<WeightElem> } / ({ Po<WeightElem, TrfElem> }),
                    { TrfRows<TrfElem> } / ({ Pass<WeightElem, TrfElem> }),
                    { K<TrfElem> } / 128,
                    { TrfRows<TrfElem> } % ({ Pass<WeightElem, TrfElem> }),
                    { OutSlice<WeightElem> } % ({ Po<WeightElem, TrfElem> })
                ], Lane>(LaneMode::Interleaved)
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<m![
                    { OutSlice<WeightElem> } / ({ Po<WeightElem, TrfElem> }),
                    { TrfRows<TrfElem> } / ({ Pass<WeightElem, TrfElem> }),
                    { K<TrfElem> } / 128,
                    { TrfRows<TrfElem> } % ({ Pass<WeightElem, TrfElem> }),
                    { OutSlice<WeightElem> } % ({ Po<WeightElem, TrfElem> }),
                    { Lane } / 4
                ], m![{ Lane } % 4]>()
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), act.scales)
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), weight.scales)
                .vector_intra_slice_reduce::<<K<TrfElem> as AxisFactor>::Axis, m![
                    { OutSlice<WeightElem> } / ({ Po<WeightElem, TrfElem> }),
                    { TrfRows<TrfElem> } / ({ Pass<WeightElem, TrfElem> }),
                    { TrfRows<TrfElem> } % ({ Pass<WeightElem, TrfElem> }),
                    { OutSlice<WeightElem> } % ({ Po<WeightElem, TrfElem> }),
                    { Lane } / 4
                ], m![{ Lane } % 4]>(IntraSliceReduceOpF32::Add)
                .vector_widen_concat::<m![
                    { OutSlice<WeightElem> } / ({ Po<WeightElem, TrfElem> }),
                    { TrfRows<TrfElem> },
                    { OutSlice<WeightElem> } % ({ Po<WeightElem, TrfElem> })
                ], Lane>();
            if packed_dst || (out_major && const { TrfRows::<TrfElem>::SIZE == 1 }) {
                commit_act_split::<
                    DstD,
                    _,
                    _,
                    _,
                    DstSlice,
                    OutSlice<WeightElem>,
                    TrfRows<TrfElem>,
                    Lane,
                    DstElem,
                    Po<WeightElem, TrfElem>,
                >(reduced, out.view_mut());
            } else if out_major {
                let tmp = stage_act_split::<
                    DstD,
                    _,
                    _,
                    _,
                    DstSlice,
                    OutSlice<WeightElem>,
                    TrfRows<TrfElem>,
                    DstTrfCol<WeightElem, Lane, DstElem>,
                    Lane,
                    DstOutCol<WeightElem, Lane, DstElem>,
                    Po<WeightElem, TrfElem>,
                >(reduced);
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
            } else if const { needs_act_transpose::<DstD, OutSlice<WeightElem>, Lane, DstElem>(true) }
            {
                let tmp = stage_act_split::<
                    DstD,
                    _,
                    _,
                    _,
                    DstSlice,
                    OutSlice<WeightElem>,
                    TrfRows<TrfElem>,
                    DstTrfRow<WeightElem, Lane, DstElem>,
                    Lane,
                    DstOutRow<WeightElem, Lane, DstElem>,
                    Po<WeightElem, TrfElem>,
                >(reduced);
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
            } else {
                finish_act_split::<
                    DstD,
                    _,
                    _,
                    _,
                    DstSlice,
                    OutSlice<WeightElem>,
                    TrfRows<TrfElem>,
                    Lane,
                    DstOutRow<WeightElem, Lane, DstElem>,
                    DstElem,
                    Po<WeightElem, TrfElem>,
                >(reduced, out.view_mut());
            }
        } else {
            type PackedPartials<X, C, S, W, E, L> = DmTensor<
                f32,
                X,
                C,
                S,
                m![
                    { OutSlice<W> } / ({ Po<W, E> }),
                    { K<E> } / 128,
                    { TrfRows<E> },
                    { OutSlice<W> } % ({ Po<W, E> }),
                    { L }
                ],
            >;
            let partials: PackedPartials<Chips, Cluster, Slice, WeightElem, TrfElem, Lane> = device
                .main
                .begin(weight.codes)
                .fetch::<m![
                    { OutSlice<WeightElem> } / ({ Po<WeightElem, TrfElem> }),
                    { K<TrfElem> } / ({ Pk<WeightElem, TrfElem> }),
                    { OutSlice<WeightElem> } % ({ Po<WeightElem, TrfElem> }) / ({ FPo<WeightElem, TrfElem> })
                ], m![
                    { OutSlice<WeightElem> } % ({ FPo<WeightElem, TrfElem> }),
                    { K<TrfElem> } % ({ Pk<WeightElem, TrfElem> })
                ]>()
                .collect::<m![
                    { OutSlice<WeightElem> } / ({ Po<WeightElem, TrfElem> }),
                    { K<TrfElem> } / ({ Pk<WeightElem, TrfElem> }),
                    { OutSlice<WeightElem> } % ({ Po<WeightElem, TrfElem> }) / ({ FPo<WeightElem, TrfElem> })
                ], m![
                    { OutSlice<WeightElem> } % ({ FPo<WeightElem, TrfElem> }),
                    { K<TrfElem> } % ({ Pk<WeightElem, TrfElem> })
                ]>()
                .contract_outer::<m![
                    { OutSlice<WeightElem> } / ({ Po<WeightElem, TrfElem> }),
                    { K<TrfElem> } / 128,
                    { K<TrfElem> } % 128 / ({ Pk<WeightElem, TrfElem> }),
                    { TrfRows<TrfElem> }
                ], m![
                    { OutSlice<WeightElem> } % ({ Po<WeightElem, TrfElem> }),
                    { K<TrfElem> } % ({ Pk<WeightElem, TrfElem> })
                ], _, _, _>(&act.codes)
                .contract_packet::<m![{ OutSlice<WeightElem> } % ({ Po<WeightElem, TrfElem> })]>()
                .contract_time::<m![
                    { OutSlice<WeightElem> } / ({ Po<WeightElem, TrfElem> }),
                    { K<TrfElem> } / 128,
                    { TrfRows<TrfElem> }
                ]>()
                .contract_lane::<m![
                    { OutSlice<WeightElem> } / ({ Po<WeightElem, TrfElem> }),
                    { K<TrfElem> } / 128,
                    { TrfRows<TrfElem> },
                    { OutSlice<WeightElem> } % ({ Po<WeightElem, TrfElem> })
                ], Lane>(LaneMode::Interleaved)
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<m![
                    { OutSlice<WeightElem> } / ({ Po<WeightElem, TrfElem> }),
                    { K<TrfElem> } / 128,
                    { TrfRows<TrfElem> },
                    { OutSlice<WeightElem> } % ({ Po<WeightElem, TrfElem> }),
                    { Lane } / 4
                ], m![{ Lane } % 4]>()
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), act.scales)
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), weight.scales)
                .vector_widen_concat::<m![
                    { OutSlice<WeightElem> } / ({ Po<WeightElem, TrfElem> }),
                    { K<TrfElem> } / 128,
                    { TrfRows<TrfElem> },
                    { OutSlice<WeightElem> } % ({ Po<WeightElem, TrfElem> })
                ], Lane>()
                .vector_final()
                .commit_trim::<Lane>()
                .commit();
            let reduced = device
                .main
                .begin(partials.view())
                .fetch::<m![
                    { OutSlice<WeightElem> } / ({ Po<WeightElem, TrfElem> }),
                    { TrfRows<TrfElem> },
                    { OutSlice<WeightElem> } % ({ Po<WeightElem, TrfElem> }),
                    { K<TrfElem> } / 128
                ], Lane>()
                .collect::<m![
                    { OutSlice<WeightElem> } / ({ Po<WeightElem, TrfElem> }),
                    { TrfRows<TrfElem> },
                    { OutSlice<WeightElem> } % ({ Po<WeightElem, TrfElem> }),
                    { K<TrfElem> } / 128
                ], Lane>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<m![
                    { OutSlice<WeightElem> } / ({ Po<WeightElem, TrfElem> }),
                    { TrfRows<TrfElem> },
                    { OutSlice<WeightElem> } % ({ Po<WeightElem, TrfElem> }),
                    { K<TrfElem> } / 128,
                    { Lane } / 4
                ], m![{ Lane } % 4]>()
                .vector_intra_slice_reduce::<<K<TrfElem> as AxisFactor>::Axis, m![
                    { OutSlice<WeightElem> } / ({ Po<WeightElem, TrfElem> }),
                    { TrfRows<TrfElem> },
                    { OutSlice<WeightElem> } % ({ Po<WeightElem, TrfElem> }),
                    { Lane } / 4
                ], m![{ Lane } % 4]>(IntraSliceReduceOpF32::Add)
                .vector_widen_concat::<m![
                    { OutSlice<WeightElem> } / ({ Po<WeightElem, TrfElem> }),
                    { TrfRows<TrfElem> },
                    { OutSlice<WeightElem> } % ({ Po<WeightElem, TrfElem> })
                ], Lane>();
            if packed_dst || (out_major && const { TrfRows::<TrfElem>::SIZE == 1 }) {
                commit_act_split::<
                    DstD,
                    _,
                    _,
                    _,
                    DstSlice,
                    OutSlice<WeightElem>,
                    TrfRows<TrfElem>,
                    Lane,
                    DstElem,
                    Po<WeightElem, TrfElem>,
                >(reduced, out.view_mut());
            } else if out_major {
                let tmp = stage_act_split::<
                    DstD,
                    _,
                    _,
                    _,
                    DstSlice,
                    OutSlice<WeightElem>,
                    TrfRows<TrfElem>,
                    DstTrfCol<WeightElem, Lane, DstElem>,
                    Lane,
                    DstOutCol<WeightElem, Lane, DstElem>,
                    Po<WeightElem, TrfElem>,
                >(reduced);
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
            } else if const { needs_act_transpose::<DstD, OutSlice<WeightElem>, Lane, DstElem>(true) }
            {
                let tmp = stage_act_split::<
                    DstD,
                    _,
                    _,
                    _,
                    DstSlice,
                    OutSlice<WeightElem>,
                    TrfRows<TrfElem>,
                    DstTrfRow<WeightElem, Lane, DstElem>,
                    Lane,
                    DstOutRow<WeightElem, Lane, DstElem>,
                    Po<WeightElem, TrfElem>,
                >(reduced);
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
            } else {
                finish_act_split::<
                    DstD,
                    _,
                    _,
                    _,
                    DstSlice,
                    OutSlice<WeightElem>,
                    TrfRows<TrfElem>,
                    Lane,
                    DstOutRow<WeightElem, Lane, DstElem>,
                    DstElem,
                    Po<WeightElem, TrfElem>,
                >(reduced, out.view_mut());
            }
        }
        return out;
    }

    if const { needs_act_transpose::<DstD, OutSlice<WeightElem>, Lane, DstElem>(false) } {
        let tmp = if const { K::<TrfElem>::SIZE == GROUP } {
            let scaled = device
                    .main
                    .begin(weight.codes)
                    .fetch::<m![{ OutSlice<WeightElem> }, { K<TrfElem> } / 32], m![{ K<TrfElem> } % 32]>()
                    .collect::<m![{ OutSlice<WeightElem> }, { K<TrfElem> } / 32], m![{ K<TrfElem> } % 32]>()
                    .contract_outer::<
                        m![{ OutSlice<WeightElem> }, { K<TrfElem> } / 128, { K<TrfElem> } % 128 / 64, { TrfRows<TrfElem> }],
                        m![{ K<TrfElem> } % 64],
                        _,
                        _,
                        _,
                    >(&act.codes)
                    .contract_packet::<m![1]>()
                    .contract_time::<m![{ OutSlice<WeightElem> }, { TrfRows<TrfElem> }]>()
                    .contract_lane::<m![{ OutSlice<WeightElem> }, { TrfRows<TrfElem> }], Lane>(
                        LaneMode::Interleaved,
                    )
                    .vector_init()
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_narrow_split::<
                        m![{ OutSlice<WeightElem> }, { TrfRows<TrfElem> }, { Lane } / 4],
                        m![{ Lane } % 4],
                    >()
                    .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), act.scales)
                    .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), weight.scales)
                    .vector_widen_concat::<m![{ OutSlice<WeightElem> }, { TrfRows<TrfElem> }], Lane>();
            stage_act_scatter::<
                DstD,
                _,
                _,
                _,
                DstSlice,
                OutSlice<WeightElem>,
                TrfRows<TrfElem>,
                DstTrfRow<WeightElem, Lane, DstElem>,
                Lane,
                DstOutRow<WeightElem, Lane, DstElem>,
            >(scaled)
        } else {
            let reduced = device
                    .main
                    .begin(weight.codes)
                    .fetch::<
                        m![{ OutSlice<WeightElem> }, { TrfRows<TrfElem> } / ({ Pass<WeightElem, TrfElem> }), { K<TrfElem> } / 32],
                        m![{ K<TrfElem> } % 32],
                    >()
                    .collect::<
                        m![{ OutSlice<WeightElem> }, { TrfRows<TrfElem> } / ({ Pass<WeightElem, TrfElem> }), { K<TrfElem> } / 32],
                        m![{ K<TrfElem> } % 32],
                    >()
                    .contract_outer::<
                        m![
                            { OutSlice<WeightElem> },
                            { TrfRows<TrfElem> } / ({ Pass<WeightElem, TrfElem> }),
                            { K<TrfElem> } / 128,
                            { K<TrfElem> } % 128 / 64,
                            { TrfRows<TrfElem> } % ({ Pass<WeightElem, TrfElem> })
                        ],
                        m![{ K<TrfElem> } % 64],
                        _,
                        _,
                        _,
                    >(&act.codes)
                    .contract_packet::<m![1]>()
                    .contract_time::<
                        m![
                            { OutSlice<WeightElem> },
                            { TrfRows<TrfElem> } / ({ Pass<WeightElem, TrfElem> }),
                            { K<TrfElem> } / 128,
                            { TrfRows<TrfElem> } % ({ Pass<WeightElem, TrfElem> })
                        ],
                    >()
                    .contract_lane::<
                        m![
                            { OutSlice<WeightElem> },
                            { TrfRows<TrfElem> } / ({ Pass<WeightElem, TrfElem> }),
                            { K<TrfElem> } / 128,
                            { TrfRows<TrfElem> } % ({ Pass<WeightElem, TrfElem> })
                        ],
                        Lane,
                    >(LaneMode::Interleaved)
                    .vector_init()
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_narrow_split::<
                        m![
                            { OutSlice<WeightElem> },
                            { TrfRows<TrfElem> } / ({ Pass<WeightElem, TrfElem> }),
                            { K<TrfElem> } / 128,
                            { TrfRows<TrfElem> } % ({ Pass<WeightElem, TrfElem> }),
                            { Lane } / 4
                        ],
                        m![{ Lane } % 4],
                    >()
                    .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), act.scales)
                    .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), weight.scales)
                    .vector_intra_slice_reduce::<
                        <K<TrfElem> as AxisFactor>::Axis,
                        m![
                            { OutSlice<WeightElem> },
                            { TrfRows<TrfElem> } / ({ Pass<WeightElem, TrfElem> }),
                            { TrfRows<TrfElem> } % ({ Pass<WeightElem, TrfElem> }),
                            { Lane } / 4
                        ],
                        m![{ Lane } % 4],
                    >(IntraSliceReduceOpF32::Add)
                    .vector_widen_concat::<m![{ OutSlice<WeightElem> }, { TrfRows<TrfElem> }], Lane>();
            stage_act_scatter::<
                DstD,
                _,
                _,
                _,
                DstSlice,
                OutSlice<WeightElem>,
                TrfRows<TrfElem>,
                DstTrfRow<WeightElem, Lane, DstElem>,
                Lane,
                DstOutRow<WeightElem, Lane, DstElem>,
            >(reduced)
        };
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
        return out;
    }

    if const { K::<TrfElem>::SIZE == GROUP } {
        let scaled = device
                .main
                .begin(weight.codes)
                .fetch::<m![{ OutSlice<WeightElem> }, { K<TrfElem> } / 32], m![{ K<TrfElem> } % 32]>()
                .collect::<m![{ OutSlice<WeightElem> }, { K<TrfElem> } / 32], m![{ K<TrfElem> } % 32]>()
                .contract_outer::<
                    m![{ OutSlice<WeightElem> }, { K<TrfElem> } / 128, { K<TrfElem> } % 128 / 64, { TrfRows<TrfElem> }],
                    m![{ K<TrfElem> } % 64],
                    _,
                    _,
                    _,
                >(&act.codes)
                .contract_packet::<m![1]>()
                .contract_time::<m![{ OutSlice<WeightElem> }, { TrfRows<TrfElem> }]>()
                .contract_lane::<m![{ OutSlice<WeightElem> }, { TrfRows<TrfElem> }], Lane>(
                    LaneMode::Interleaved,
                )
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<
                    m![{ OutSlice<WeightElem> }, { TrfRows<TrfElem> }, { Lane } / 4],
                    m![{ Lane } % 4],
                >()
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), act.scales)
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), weight.scales)
                .vector_widen_concat::<m![{ OutSlice<WeightElem> }, { TrfRows<TrfElem> }], Lane>();
        if const { act_out_major::<Lane, DstElem>() } {
            finish_act_scatter::<
                DstD,
                _,
                _,
                _,
                DstSlice,
                OutSlice<WeightElem>,
                TrfRows<TrfElem>,
                DstTrfCol<WeightElem, Lane, DstElem>,
                Lane,
                DstOutCol<WeightElem, Lane, DstElem>,
                DstOutCol<WeightElem, Lane, DstElem>,
                DstElem,
            >(scaled, out.view_mut());
        } else {
            finish_act_scatter::<
                DstD,
                _,
                _,
                _,
                DstSlice,
                OutSlice<WeightElem>,
                TrfRows<TrfElem>,
                DstTrfRow<WeightElem, Lane, DstElem>,
                Lane,
                DstOutRow<WeightElem, Lane, DstElem>,
                DstOutRow<WeightElem, Lane, DstElem>,
                DstElem,
            >(scaled, out.view_mut());
        }
    } else {
        let reduced = device
                .main
                .begin(weight.codes)
                .fetch::<
                    m![{ OutSlice<WeightElem> }, { TrfRows<TrfElem> } / ({ Pass<WeightElem, TrfElem> }), { K<TrfElem> } / 32],
                    m![{ K<TrfElem> } % 32],
                >()
                .collect::<
                    m![{ OutSlice<WeightElem> }, { TrfRows<TrfElem> } / ({ Pass<WeightElem, TrfElem> }), { K<TrfElem> } / 32],
                    m![{ K<TrfElem> } % 32],
                >()
                .contract_outer::<
                    m![
                        { OutSlice<WeightElem> },
                        { TrfRows<TrfElem> } / ({ Pass<WeightElem, TrfElem> }),
                        { K<TrfElem> } / 128,
                        { K<TrfElem> } % 128 / 64,
                        { TrfRows<TrfElem> } % ({ Pass<WeightElem, TrfElem> })
                    ],
                    m![{ K<TrfElem> } % 64],
                    _,
                    _,
                    _,
                >(&act.codes)
                .contract_packet::<m![1]>()
                .contract_time::<
                    m![
                        { OutSlice<WeightElem> },
                        { TrfRows<TrfElem> } / ({ Pass<WeightElem, TrfElem> }),
                        { K<TrfElem> } / 128,
                        { TrfRows<TrfElem> } % ({ Pass<WeightElem, TrfElem> })
                    ],
                >()
                .contract_lane::<
                    m![
                        { OutSlice<WeightElem> },
                        { TrfRows<TrfElem> } / ({ Pass<WeightElem, TrfElem> }),
                        { K<TrfElem> } / 128,
                        { TrfRows<TrfElem> } % ({ Pass<WeightElem, TrfElem> })
                    ],
                    Lane,
                >(LaneMode::Interleaved)
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<
                    m![
                        { OutSlice<WeightElem> },
                        { TrfRows<TrfElem> } / ({ Pass<WeightElem, TrfElem> }),
                        { K<TrfElem> } / 128,
                        { TrfRows<TrfElem> } % ({ Pass<WeightElem, TrfElem> }),
                        { Lane } / 4
                    ],
                    m![{ Lane } % 4],
                >()
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), act.scales)
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), weight.scales)
                .vector_intra_slice_reduce::<
                    <K<TrfElem> as AxisFactor>::Axis,
                    m![
                        { OutSlice<WeightElem> },
                        { TrfRows<TrfElem> } / ({ Pass<WeightElem, TrfElem> }),
                        { TrfRows<TrfElem> } % ({ Pass<WeightElem, TrfElem> }),
                        { Lane } / 4
                    ],
                    m![{ Lane } % 4],
                >(IntraSliceReduceOpF32::Add)
                .vector_widen_concat::<m![{ OutSlice<WeightElem> }, { TrfRows<TrfElem> }], Lane>();
        if const { act_out_major::<Lane, DstElem>() } {
            finish_act_scatter::<
                DstD,
                _,
                _,
                _,
                DstSlice,
                OutSlice<WeightElem>,
                TrfRows<TrfElem>,
                DstTrfCol<WeightElem, Lane, DstElem>,
                Lane,
                DstOutCol<WeightElem, Lane, DstElem>,
                DstOutCol<WeightElem, Lane, DstElem>,
                DstElem,
            >(reduced, out.view_mut());
        } else {
            finish_act_scatter::<
                DstD,
                _,
                _,
                _,
                DstSlice,
                OutSlice<WeightElem>,
                TrfRows<TrfElem>,
                DstTrfRow<WeightElem, Lane, DstElem>,
                Lane,
                DstOutRow<WeightElem, Lane, DstElem>,
                DstOutRow<WeightElem, Lane, DstElem>,
                DstElem,
            >(reduced, out.view_mut());
        }
    }
    out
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
        &ScaledActTrf<Chips, Cluster, Slice, Lane, TrfElem, ActScale>,
        &ScaledDm<Chips, Cluster, Slice, WeightElem, WeightScale>,
    )> for Contract<DmTensor<DstD, Chips, Cluster, DstSlice, DstElem>, Direct<Main>>
where
    DstD: ContractScalar,
    Chips: M,
    Cluster: M,
    Slice: ConstMapping,
    DstSlice: ConstMapping,
    Lane: ConstMapping + 'static,
    TrfElem: ActTrfElem,
    ActScale: M,
    WeightElem: WeightDmElem,
    WeightScale: M,
    DstElem: ConstMapping + 'static,
{
    type Output = DmTensor<DstD, Chips, Cluster, DstSlice, DstElem>;

    fn forward(
        &self,
        device: &mut Device,
        (act, weight): (
            &ScaledActTrf<Chips, Cluster, Slice, Lane, TrfElem, ActScale>,
            &ScaledDm<Chips, Cluster, Slice, WeightElem, WeightScale>,
        ),
    ) -> Self::Output {
        act_direct(
            device,
            act,
            ScaledView {
                codes: weight.codes.view(),
                scales: &weight.scales,
            },
        )
    }
}

#[derive(Clone, Debug)]
struct ScatterReduce<Slice, K, ScatterOut, ScatterRow>(
    PhantomData<(Slice, K, ScatterOut, ScatterRow)>,
);

impl<
    Slice: ConstMapping + 'static,
    K: AxisFactor + 'static,
    ScatterOut: M + 'static,
    ScatterRow: M + 'static,
> AxisName for ScatterReduce<Slice, K, ScatterOut, ScatterRow>
{
    const NAME: Ident = Ident::new("ScatterReduce");
    const SIZE: usize = {
        let k_slice = Slice::SIZE / Slice::MAP.leading_disjoint_size(ConstMap::symbol::<K::Axis>());
        let min = ScatterOut::SIZE * ScatterRow::SIZE;
        if k_slice >= min && k_slice.is_multiple_of(ScatterOut::SIZE) {
            k_slice
        } else {
            min
        }
    };
}

#[derive(Clone, Debug)]
struct ScatterRowDiv<OutSlice, Lane, DstElem>(PhantomData<(OutSlice, Lane, DstElem)>);

impl<
    OutSlice: ConstMapping + 'static,
    Lane: ConstMapping + 'static,
    DstElem: ConstMapping + 'static,
> AxisName for ScatterRowDiv<OutSlice, Lane, DstElem>
{
    const NAME: Ident = Ident::new("ScatterRowDiv");
    const SIZE: usize = ActDstRowsSize::<OutSlice, Lane, DstElem>::SIZE / Lane::SIZE;
}

#[derive(Clone, Debug)]
struct ScatterPad<Slice, K, ScatterOut, ScatterRow>(
    PhantomData<(Slice, K, ScatterOut, ScatterRow)>,
);

impl<
    Slice: ConstMapping + 'static,
    K: AxisFactor + 'static,
    ScatterOut: M + 'static,
    ScatterRow: M + 'static,
> AxisName for ScatterPad<Slice, K, ScatterOut, ScatterRow>
{
    const NAME: Ident = Ident::new("ScatterPad");
    const SIZE: usize = ScatterReduce::<Slice, K, ScatterOut, ScatterRow>::SIZE / ScatterOut::SIZE;
}

impl<
    DstD,
    Chips,
    Cluster,
    WtCluster,
    DstCluster,
    Slice,
    WtSlice,
    DstSlice,
    Lane,
    TrfElem,
    ActScale,
    WeightElem,
    WtRawScale,
    WeightScale,
    DstElem,
>
    Op<(
        &ScaledActTrf<Chips, Cluster, Slice, Lane, TrfElem, ActScale>,
        &Scaled<
            DmTensor<f8e4m3, Chips, WtCluster, WtSlice, WeightElem>,
            DmTensor<f32, Chips, WtCluster, WtSlice, WtRawScale>,
            Fp8Block,
        >,
        &VrfTensor<f32, Chips, Cluster, Slice, WeightScale>,
    )> for Contract<DmTensor<DstD, Chips, DstCluster, DstSlice, DstElem>, Direct<Main>>
where
    DstD: ContractScalar,
    Chips: M,
    Cluster: M,
    WtCluster: M,
    DstCluster: M,
    Slice: ConstMapping + 'static,
    WtSlice: M,
    DstSlice: ConstMapping,
    Lane: ConstMapping + 'static,
    TrfElem: ActTrfElem,
    ActScale: M,
    WeightElem: WeightDmElem,
    WtRawScale: M,
    WeightScale: M,
    DstElem: ConstMapping + 'static,
{
    type Output = DmTensor<DstD, Chips, DstCluster, DstSlice, DstElem>;

    fn forward(
        &self,
        device: &mut Device,
        (act, weight, weight_scales): (
            &ScaledActTrf<Chips, Cluster, Slice, Lane, TrfElem, ActScale>,
            &Scaled<
                DmTensor<f8e4m3, Chips, WtCluster, WtSlice, WeightElem>,
                DmTensor<f32, Chips, WtCluster, WtSlice, WtRawScale>,
                Fp8Block,
            >,
            &VrfTensor<f32, Chips, Cluster, Slice, WeightScale>,
        ),
    ) -> Self::Output {
        type OutSlice<W> = <W as WeightDmElem>::Out;
        type ScatterOut<W, L, D> =
            m![{ OutSlice<W> } / ({ Symbol<ActDstOutSize<OutSlice<W>, L, D>> })];
        type ScatterRow<W, E, L, D> =
            m![{ <E as ActTrfElem>::TrfRows } / ({ Symbol<ScatterRowDiv<OutSlice<W>, L, D>> })];
        type KeepSlice<S, W, E, L, D> = m![
            { S } / ({ Symbol<ScatterReduce<S, <E as ActTrfElem>::K, ScatterOut<W, L, D>, ScatterRow<W, E, L, D>>> })
        ];
        type PaddedRow<S, W, E, L, D> = m![
            { ScatterRow<W, E, L, D> } # ({ Symbol<ScatterPad<S, <E as ActTrfElem>::K, ScatterOut<W, L, D>, ScatterRow<W, E, L, D>>> })
        ];
        type ScatterSlice<S, W, E, L, D> = m![
            { KeepSlice<S, W, E, L, D> },
            { ScatterOut<W, L, D> },
            { PaddedRow<S, W, E, L, D> }
        ];

        const {
            assert!(
                WtCluster::SIZE == Cluster::SIZE
                    && WtSlice::SIZE == Slice::SIZE
                    && DstCluster::SIZE == Cluster::SIZE
                    && DstSlice::SIZE == Slice::SIZE,
                "Act-in-TRF Contract cluster and slice counts must match"
            );
        }
        // SAFETY: equivalent physical cluster and slice counts; preserves per-slice layout.
        let codes = unsafe {
            weight
                .codes
                .view()
                .reshape::<Chips, Cluster, Slice, WeightElem>()
        };
        let weight_view = ScaledView {
            codes,
            scales: weight_scales,
        };
        if const {
            DstSlice::MAP.axes_in(
                Slice::MAP,
                OutSlice::<WeightElem>::MAP,
                TrfElem::TrfRows::MAP,
            )
        } {
            let out: DmTensor<DstD, Chips, Cluster, DstSlice, DstElem> =
                act_direct(device, act, weight_view);
            // SAFETY: equivalent physical cluster count; preserves per-cluster/slice layout.
            unsafe { out.reshape() }
        } else {
            let out: DmTensor<
                DstD,
                Chips,
                Cluster,
                ScatterSlice<Slice, WeightElem, TrfElem, Lane, DstElem>,
                DstElem,
            > = act_direct(device, act, weight_view);
            // SAFETY: equivalent physical cluster and slice counts; relabels output group axes.
            unsafe { out.reshape() }
        }
    }
}

fn switch_weight<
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
    act: ScaledView<
        '_,
        DmTensorView<'_, f8e4m3, Chips, Cluster, AlignedSrc, ActElem>,
        VrfTensor<f32, Chips, Cluster, Slice, ActScale>,
    >,
    weight: &ScaledTrf<Chips, Cluster, Slice, Lane, TrfOut, K, WeightScale>,
    dst: DmTensorViewMut<'_, DstD, Chips, Cluster, DstSlice, DstElem>,
) where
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
        GROUP,
    >();
    check_weight_dst::<AllRows<LocalRows, MovedRows>, OutSlice<TrfOut, Lane>, DstElem>();

    let weight = ScaledView {
        codes: &weight.codes,
        scales: &weight.scales,
    };
    let config = const {
        switch_config::<SrcSlice, InTime<LocalRows, K>, Slice, SwTime<LocalRows, MovedRows, K>>()
    };
    let packet = device
        .main
        .begin(act.codes)
        .fetch::<InTime<LocalRows, K>, m![{ K } % 64]>()
        .switch::<Slice, SwTime<LocalRows, MovedRows, K>>(config)
        .collect::<m![{ LocalRows }, { K } / 64, { MovedRows }, { K } % 64 / 32], m![{ K } % 32]>()
        .contract_outer::<m![
            { LocalRows },
            { K } / 128,
            { K } % 128 / 64,
            { MovedRows },
            { TrfOut }
        ], m![{ K } % 64], _, _, _>(&weight.codes)
        .contract_packet::<m![1]>();

    if const { K::SIZE == GROUP } {
        let scaled = packet
            .contract_time::<m![{ AllRows<LocalRows, MovedRows> }, { TrfOut }]>()
            .contract_lane::<m![{ AllRows<LocalRows, MovedRows> }, { TrfOut }], Lane>(
                LaneMode::Interleaved,
            )
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<
                m![{ AllRows<LocalRows, MovedRows> }, { TrfOut }, { Lane } / 4],
                m![{ Lane } % 4],
            >()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), act.scales)
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), weight.scales)
            .vector_widen_concat::<m![{ AllRows<LocalRows, MovedRows> }, { TrfOut }], Lane>();
        finish_widen_weight(scaled, dst);
    } else {
        let partials: PartialsDm<
            Chips,
            Cluster,
            Slice,
            AllRows<LocalRows, MovedRows>,
            K,
            TrfOut,
            Lane,
        > = packet
            .contract_time::<m![{ LocalRows }, { K } / 128, { MovedRows }, { TrfOut }]>()
            .contract_lane::<m![{ LocalRows }, { K } / 128, { MovedRows }, { TrfOut }], Lane>(
                LaneMode::Interleaved,
            )
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![
                { LocalRows },
                { K } / 128,
                { MovedRows },
                { TrfOut },
                { Lane } / 4
            ], m![{ Lane } % 4]>()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), act.scales)
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), weight.scales)
            .vector_widen_concat::<m![{ LocalRows }, { K } / 128, { MovedRows }, { TrfOut }], Lane>(
            )
            .vector_final()
            .commit_trim::<Lane>()
            .commit();
        let reduced = reduce_blocks::<_, _, _, AllRows<LocalRows, MovedRows>, TrfOut, K, Lane, _>(
            device,
            partials.view(),
        );
        finish_widen_weight(reduced, dst);
    }
}

fn reduce_blocks<'l, Chips, Cluster, Slice, Outer, Inner, K, Lane, PartElem>(
    device: &'l mut Device,
    partials: DmTensorView<'l, f32, Chips, Cluster, Slice, PartElem>,
) -> VectorTensor<
    'l,
    { Tu::Main },
    stage::Widen,
    f32,
    Chips,
    Cluster,
    Slice,
    m![{ Outer }, { Inner }],
    Lane,
    Fresh,
    { stage::VeOrder::IntraFirst },
>
where
    Chips: M,
    Cluster: M,
    Slice: M,
    Outer: M,
    Inner: M,
    K: AxisFactor,
    Lane: M,
    PartElem: M,
{
    device
        .main
        .begin(partials)
        .fetch::<m![{ Outer }, { Inner }, { K } / 128], Lane>()
        .collect::<m![{ Outer }, { Inner }, { K } / 128], Lane>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![{ Outer }, { Inner }, { K } / 128, { Lane } / 4], m![{ Lane } % 4]>(
        )
        .vector_intra_slice_reduce::<K::Axis, m![{ Outer }, { Inner }, { Lane } / 4], m![{ Lane } % 4]>(
            IntraSliceReduceOpF32::Add,
        )
        .vector_widen_concat::<m![{ Outer }, { Inner }], Lane>()
}
