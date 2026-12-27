//! Native BF16 2-operand contraction (Weight-in-TRF and Act-in-TRF) using 64B (`32`-element) DPE
//! chunks across both `[Row, Out]` and `[Out, Row]` destination layouts.

use furiosa_opt_std::prelude::*;

use super::layout::{ActDstOut, ActDstRows, DstOrder, Layout, WeightDstOut};
use super::{Contract, ContractScalar};
use crate::Module;
use crate::ops::primitives::method::SLICES;
use crate::ops::primitives::method::{Direct, Main, Switch};
use crate::tensor::map::{AxisFactor, ConstMapping, SizeOf};

const BF16_BYTES: usize = 2;
const BF16_CHUNK: usize = 32;

/// Safe per-slice VRF vector budget for `vector_inter_slice_reduce` (64 physical VRF regs).
pub const INTER_SLICE_VRF_MAX: usize = 48;

/// Native BF16 Weight-in-TRF (`Direct<Main>`): streams BF16 activations against BF16 weights in TRF.
impl<DstD, Chips, Cluster, Slice, DstSlice, ActElem, Lane, TrfOut, K, DstElem>
    Module<(
        &DmTensor<bf16, Chips, Cluster, Slice, ActElem>,
        &TrfTensor<bf16, Chips, Cluster, Slice, Lane, Pair<TrfOut, K>>,
    )> for Contract<DmTensor<DstD, Chips, Cluster, DstSlice, DstElem>, Direct<Main>>
where
    DstD: ContractScalar,
    Chips: M,
    Cluster: M,
    Slice: ConstMapping,
    DstSlice: ConstMapping,
    ActElem: ConstMapping + 'static,
    Lane: ConstMapping + 'static,
    TrfOut: ConstMapping + 'static,
    K: AxisFactor + 'static,
    DstElem: ConstMapping + 'static,
{
    type Output = DmTensor<DstD, Chips, Cluster, DstSlice, DstElem>;

    fn forward(
        &self,
        device: &mut Device,
        (act, weight): (
            &DmTensor<bf16, Chips, Cluster, Slice, ActElem>,
            &TrfTensor<bf16, Chips, Cluster, Slice, Lane, Pair<TrfOut, K>>,
        ),
    ) -> Self::Output {
        type Rows<A, K> = m![{ A } / ({ Symbol<SizeOf<K>> })];
        type OutSlice<T, L> = m![{ T }, { L }];
        type DstRowsRow<D, O> = m![{ D } / ({ Symbol<WeightDstOut<O, D>> })];
        type DstOutRow<D, O> = m![{ D } % ({ Symbol<WeightDstOut<O, D>> })];
        type DstOutCol<D, R> = m![{ D } / ({ Symbol<SizeOf<R>> })];
        type StagedWeight<D, X, C, S, A, K, Dst> =
            DmTensor<D, X, C, S, m![{ Rows<A, K> }, { DstOutCol<Dst, Rows<A, K>> }]>;

        const {
            assert!(
                ActElem::MAP.split_tail(K::SIZE).1.eq(K::MAP),
                "Native Weight-in-TRF ActElem must end with TRF K"
            );
            assert!(
                Slice::MAP.eq(DstSlice::MAP)
                    || vrf_reduce_fits(Rows::<ActElem, K>::SIZE, OutSlice::<TrfOut, Lane>::SIZE),
                "Native BF16 inter-slice reduce exceeds 48-reg VRF budget"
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
            BF16_BYTES,
            BF16_CHUNK,
        >();
        Layout::check_weight::<Rows<ActElem, K>, OutSlice<TrfOut, Lane>, DstElem>();

        let mut out = Self::Output::new();
        if const { Layout::weight_transpose::<DstD, Rows<ActElem, K>, OutSlice<TrfOut, Lane>, DstElem>() }
        {
            let tmp: StagedWeight<DstD, Chips, Cluster, DstSlice, ActElem, K, DstElem> = {
                let contracted = device
                    .main
                    .begin(act.view())
                    .fetch::<m![{ Rows<ActElem, K> }, { K } / 16], m![{ K } % 16]>()
                    .collect::<m![{ Rows<ActElem, K> }, { K } / 16], m![{ K } % 16]>()
                    .contract_outer::<
                        m![{ Rows<ActElem, K> }, { K } / 32, { TrfOut }],
                        m![{ K } % 32],
                        _,
                        _,
                        _,
                    >(weight)
                    .contract_packet::<m![1]>()
                    .contract_time::<m![{ Rows<ActElem, K> }, { TrfOut }]>()
                    .contract_lane::<m![{ Rows<ActElem, K> }, { TrfOut }], Lane>(
                        LaneMode::Interleaved,
                    );
                if const { Slice::MAP.eq(DstSlice::MAP) } {
                    let mut staged = DmTensor::new();
                    DstD::commit_view(contracted, staged.view_mut());
                    staged
                } else {
                    DstD::commit_owned(
                        contracted
                            .vector_init()
                            .vector_inter_slice_reduce::<
                                DstSlice,
                                m![{ Rows<ActElem, K> }, { DstOutCol<DstElem, Rows<ActElem, K>> } / 8],
                            >(InterSliceReduceOpF32::Add)
                            .vector_final(),
                    )
                }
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

        let contracted = device
            .main
            .begin(act.view())
            .fetch::<m![{ Rows<ActElem, K> }, { K } / 16], m![{ K } % 16]>()
            .collect::<m![{ Rows<ActElem, K> }, { K } / 16], m![{ K } % 16]>()
            .contract_outer::<
                m![{ Rows<ActElem, K> }, { K } / 32, { TrfOut }],
                m![{ K } % 32],
                _,
                _,
                _,
            >(weight)
            .contract_packet::<m![1]>()
            .contract_time::<m![{ Rows<ActElem, K> }, { TrfOut }]>()
            .contract_lane::<m![{ Rows<ActElem, K> }, { TrfOut }], Lane>(LaneMode::Interleaved);

        if const {
            matches!(
                Layout::classify(
                    Rows::<ActElem, K>::MAP,
                    OutSlice::<TrfOut, Lane>::MAP,
                    DstElem::MAP,
                ),
                Some(Layout {
                    order: DstOrder::RowMajor,
                    ..
                })
            )
        } {
            if const { Slice::MAP.eq(DstSlice::MAP) } {
                DstD::commit_view(contracted, out.view_mut());
            } else {
                DstD::commit_view(
                    contracted
                        .vector_init()
                        .vector_inter_slice_reduce::<DstSlice, m![
                            { DstRowsRow<DstElem, OutSlice<TrfOut, Lane>> },
                            { DstOutRow<DstElem, OutSlice<TrfOut, Lane>> } / 8
                        ]>(InterSliceReduceOpF32::Add)
                        .vector_final(),
                    out.view_mut(),
                );
            }
        } else if const { Slice::MAP.eq(DstSlice::MAP) } {
            DstD::commit_transposed::<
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
            >(contracted, out.view_mut());
        } else {
            DstD::commit_transposed::<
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
                contracted
                    .vector_init()
                    .vector_inter_slice_reduce::<
                        DstSlice,
                        m![{ Rows<ActElem, K> }, { DstOutCol<DstElem, Rows<ActElem, K>> } / 8],
                    >(InterSliceReduceOpF32::Add)
                    .vector_final(),
                out.view_mut(),
            );
        }
        out
    }
}

/// Native BF16 Act-in-TRF (`Direct<Main>`): streams BF16 weights against BF16 activations in TRF.
impl<DstD, Chips, Cluster, DstCluster, Slice, DstSlice, Lane, TrfRows, K, WeightElem, DstElem>
    Module<(
        &TrfTensor<bf16, Chips, Cluster, Slice, Lane, Pair<TrfRows, K>>,
        &DmTensor<bf16, Chips, Cluster, Slice, WeightElem>,
    )> for Contract<DmTensor<DstD, Chips, DstCluster, DstSlice, DstElem>, Direct<Main>>
where
    DstD: ContractScalar,
    Chips: M,
    Cluster: M,
    DstCluster: M,
    Slice: ConstMapping,
    DstSlice: ConstMapping,
    Lane: ConstMapping + 'static,
    TrfRows: ConstMapping + 'static,
    K: AxisFactor + 'static,
    WeightElem: ConstMapping + 'static,
    DstElem: ConstMapping + 'static,
{
    type Output = DmTensor<DstD, Chips, DstCluster, DstSlice, DstElem>;

    fn forward(
        &self,
        device: &mut Device,
        (act, weight): (
            &TrfTensor<bf16, Chips, Cluster, Slice, Lane, Pair<TrfRows, K>>,
            &DmTensor<bf16, Chips, Cluster, Slice, WeightElem>,
        ),
    ) -> Self::Output {
        type Rows<T, L> = m![{ T }, { L }];
        type OutSlice<W, K> = m![{ W } / ({ Symbol<SizeOf<K>> })];
        type RowSize<W, K, L, D> = Symbol<ActDstRows<OutSlice<W, K>, L, D>>;
        type OutSize<W, K, L, D> = Symbol<ActDstOut<OutSlice<W, K>, L, D>>;
        type DstRowsRow<W, K, L, D> = m![{ D } / ({ OutSize<W, K, L, D> })];
        type DstRowsCol<W, K, L, D> = m![{ D } % ({ RowSize<W, K, L, D> })];
        type DstTrfRow<W, K, L, D> = m![{ DstRowsRow<W, K, L, D> } / ({ Symbol<SizeOf<L>> })];
        type DstTrfCol<W, K, L, D> = m![{ DstRowsCol<W, K, L, D> } / ({ Symbol<SizeOf<L>> })];
        type DstOutRow<W, K, L, D> = m![{ D } % ({ OutSize<W, K, L, D> })];
        type DstOutCol<W, K, L, D> = m![{ D } / ({ RowSize<W, K, L, D> })];
        type StagedDm<D, X, C, S, O, T, L> = DmTensor<D, X, C, S, m![{ O }, { T }, { L }]>;

        const {
            assert!(
                DstCluster::SIZE == Cluster::SIZE,
                "Native Act-in-TRF DstCluster size must match Cluster"
            );
            assert!(
                WeightElem::MAP.split_tail(K::SIZE).1.eq(K::MAP),
                "Native Act-in-TRF WeightElem must end with TRF K"
            );
        }
        Layout::check_geometry::<
            Cluster,
            Slice,
            DstSlice,
            Rows<TrfRows, Lane>,
            K,
            OutSlice<WeightElem, K>,
            Lane,
            Rows<TrfRows, Lane>,
            BF16_BYTES,
            BF16_CHUNK,
        >();
        Layout::check_scatter::<OutSlice<WeightElem, K>, Rows<TrfRows, Lane>, Lane, DstElem>();

        let mut out: DmTensor<DstD, Chips, Cluster, DstSlice, DstElem> = DmTensor::new();
        if const { Layout::scatter_transpose::<DstD, OutSlice<WeightElem, K>, Lane, DstElem>(false) }
        {
            let tmp: StagedDm<
                DstD,
                Chips,
                Cluster,
                DstSlice,
                DstOutRow<WeightElem, K, Lane, DstElem>,
                DstTrfRow<WeightElem, K, Lane, DstElem>,
                Lane,
            > = {
                let contracted = device
                    .main
                    .begin(weight.view())
                    .fetch::<m![{ OutSlice<WeightElem, K> }, { K } / 16], m![{ K } % 16]>()
                    .collect::<m![{ OutSlice<WeightElem, K> }, { K } / 16], m![{ K } % 16]>()
                    .contract_outer::<
                        m![{ OutSlice<WeightElem, K> }, { K } / 32, { TrfRows }],
                        m![{ K } % 32],
                        _,
                        _,
                        _,
                    >(act)
                    .contract_packet::<m![1]>()
                    .contract_time::<m![{ OutSlice<WeightElem, K> }, { TrfRows }]>()
                    .contract_lane::<m![{ OutSlice<WeightElem, K> }, { TrfRows }], Lane>(
                        LaneMode::Interleaved,
                    );
                if const { Slice::MAP.eq(DstSlice::MAP) } {
                    let mut staged = DmTensor::new();
                    DstD::commit_view(contracted, staged.view_mut());
                    staged
                } else {
                    DstD::commit_owned(
                        contracted
                            .vector_init()
                            .vector_inter_slice_reduce::<DstSlice, m![
                                { DstOutRow<WeightElem, K, Lane, DstElem> },
                                { DstTrfRow<WeightElem, K, Lane, DstElem> }
                            ]>(InterSliceReduceOpF32::Add)
                            .vector_final(),
                    )
                }
            };
            DstD::transpose_dm::<
                _,
                _,
                _,
                DstOutRow<WeightElem, K, Lane, DstElem>,
                DstTrfRow<WeightElem, K, Lane, DstElem>,
                Lane,
                _,
                _,
            >(device, tmp.view(), out.view_mut());
            // SAFETY: `DstCluster::SIZE == Cluster::SIZE`; preserves physical cluster placement.
            return unsafe { out.reshape::<Chips, DstCluster, DstSlice, DstElem>() };
        }

        let contracted = device
            .main
            .begin(weight.view())
            .fetch::<m![{ OutSlice<WeightElem, K> }, { K } / 16], m![{ K } % 16]>()
            .collect::<m![{ OutSlice<WeightElem, K> }, { K } / 16], m![{ K } % 16]>()
            .contract_outer::<
                m![{ OutSlice<WeightElem, K> }, { K } / 32, { TrfRows }],
                m![{ K } % 32],
                _,
                _,
                _,
            >(act)
            .contract_packet::<m![1]>()
            .contract_time::<m![{ OutSlice<WeightElem, K> }, { TrfRows }]>()
            .contract_lane::<m![{ OutSlice<WeightElem, K> }, { TrfRows }], Lane>(
                LaneMode::Interleaved,
            );

        if const { Layout::act_out_major::<Lane, DstElem>() } {
            if const { Slice::MAP.eq(DstSlice::MAP) } {
                DstD::commit_view(contracted, out.view_mut());
            } else {
                DstD::commit_view(
                    contracted
                        .vector_init()
                        .vector_inter_slice_reduce::<DstSlice, m![
                            { DstOutCol<WeightElem, K, Lane, DstElem> },
                            { DstTrfCol<WeightElem, K, Lane, DstElem> }
                        ]>(InterSliceReduceOpF32::Add)
                        .vector_final(),
                    out.view_mut(),
                );
            }
        } else if const { Slice::MAP.eq(DstSlice::MAP) } {
            DstD::commit_transposed::<
                _,
                _,
                _,
                _,
                _,
                _,
                _,
                DstOutRow<WeightElem, K, Lane, DstElem>,
                DstTrfRow<WeightElem, K, Lane, DstElem>,
                _,
            >(contracted, out.view_mut());
        } else {
            DstD::commit_transposed::<
                _,
                _,
                _,
                _,
                _,
                _,
                _,
                DstOutRow<WeightElem, K, Lane, DstElem>,
                DstTrfRow<WeightElem, K, Lane, DstElem>,
                _,
            >(
                contracted
                    .vector_init()
                    .vector_inter_slice_reduce::<DstSlice, m![
                        { DstOutRow<WeightElem, K, Lane, DstElem> },
                        { DstTrfRow<WeightElem, K, Lane, DstElem> }
                    ]>(InterSliceReduceOpF32::Add)
                    .vector_final(),
                out.view_mut(),
            );
        }
        // SAFETY: `DstCluster::SIZE == Cluster::SIZE`; preserves physical cluster placement.
        unsafe { out.reshape::<Chips, DstCluster, DstSlice, DstElem>() }
    }
}

/// Native BF16 `Switch<Main>` contraction (`Broadcast01` routing across query/key slice groups),
/// keeping unrounded FP32 sums so downstream softmax exponents preserve full precision.
impl<Chips, Cl, QSl, QSub, KSl, R, KBlk, Head>
    Module<(
        &DmTensor<bf16, Chips, Cl, Pair<QSl, QSub>, m![R, Head]>,
        &TrfTensor<
            bf16,
            Chips,
            Cl,
            Pair<QSl, KSl>,
            m![KBlk % 8],
            m![KBlk / 16, Head / 16, KBlk % 16 / 8, Head % 16],
        >,
    )> for Contract<DmTensor<f32, Chips, Cl, Pair<QSl, KSl>, m![{ QSub }, R, KBlk]>, Switch<Main>>
where
    Chips: M,
    Cl: M,
    QSl: M,
    QSub: M,
    KSl: M,
    R: AxisName,
    KBlk: AxisName,
    Head: AxisName,
{
    type Output = DmTensor<f32, Chips, Cl, Pair<QSl, KSl>, m![{ QSub }, R, KBlk]>;

    fn forward(
        &self,
        device: &mut Device,
        (q, k_trf): (
            &DmTensor<bf16, Chips, Cl, Pair<QSl, QSub>, m![R, Head]>,
            &TrfTensor<
                bf16,
                Chips,
                Cl,
                Pair<QSl, KSl>,
                m![KBlk % 8],
                m![KBlk / 16, Head / 16, KBlk % 16 / 8, Head % 16],
            >,
        ),
    ) -> Self::Output {
        type Stream<R, KBlk, QSub, Head> = m![R / 2, KBlk / 16, { QSub }, Head / 16];
        type Steps<R, KBlk, QSub, Head> = m![{ Stream<R, KBlk, QSub, Head> }, KBlk % 16 / 8];
        type Sums<R, KBlk, QSub> = m![R / 2, KBlk / 16, { QSub }, KBlk % 16 / 8];
        const {
            assert!(
                QSl::SIZE * QSub::SIZE == SLICES && QSub::SIZE == KSl::SIZE,
                "Switch BF16 Contract requires matching 256-slice query/key groups"
            );
            assert!(
                R::SIZE >= 2 && R::SIZE.is_multiple_of(2),
                "Switch BF16 Contract requires even per-slice rows"
            );
            assert!(
                KBlk::SIZE >= 16 && KBlk::SIZE.is_multiple_of(16),
                "Switch BF16 Contract requires KBlk divisible by 16"
            );
            assert!(
                Head::SIZE >= 16 && Head::SIZE.is_multiple_of(16),
                "Switch BF16 Contract requires Head divisible by 16"
            );
        }
        let mut out: Self::Output = DmTensor::new();
        device
            .main
            .begin(q.view())
            .fetch::<m![R / 2, KBlk / 16, Head / 16], m![R % 2, Head % 16]>()
            .switch::<Pair<QSl, KSl>, Stream<R, KBlk, QSub, Head>>(SwitchConfig::Broadcast01 {
                slice1: KSl::SIZE,
                slice0: 1,
                time0: const { Head::SIZE / 16 },
            })
            .collect::<m![{ Stream<R, KBlk, QSub, Head> }, R % 2], m![Head % 16]>()
            .contract_outer::<Steps<R, KBlk, QSub, Head>, m![R % 2, Head % 16], _, _, _>(k_trf)
            .contract_packet::<m![R % 2]>()
            .contract_time::<Sums<R, KBlk, QSub>>()
            .contract_lane::<m![{ Sums<R, KBlk, QSub> }, R % 2], m![KBlk % 8]>(
                LaneMode::Interleaved,
            )
            .commit_trim::<m![KBlk % 8]>()
            .commit_view(out.view_mut());
        out
    }
}

/// Packeted `R % 2` BF16 Weight-in-TRF contraction with inter-slice FP32 sum onto query slices.
impl<Chips, Cl, QSl, QSub, KSl, R, KBlk, Channel>
    Module<(
        &DmTensor<bf16, Chips, Cl, Pair<QSl, KSl>, m![{ QSub }, R, KBlk]>,
        &TrfTensor<
            bf16,
            Chips,
            Cl,
            Pair<QSl, KSl>,
            m![Channel % 8],
            m![KBlk / 16, Channel / 8, KBlk % 16],
        >,
    )> for Contract<DmTensor<f32, Chips, Cl, Pair<QSl, QSub>, m![R, Channel]>, Direct<Main>>
where
    Chips: M,
    Cl: M,
    QSl: M,
    QSub: M,
    KSl: M,
    R: AxisName,
    KBlk: AxisName,
    Channel: AxisName,
{
    type Output = DmTensor<f32, Chips, Cl, Pair<QSl, QSub>, m![R, Channel]>;

    fn forward(
        &self,
        device: &mut Device,
        (weights, values): (
            &DmTensor<bf16, Chips, Cl, Pair<QSl, KSl>, m![{ QSub }, R, KBlk]>,
            &TrfTensor<
                bf16,
                Chips,
                Cl,
                Pair<QSl, KSl>,
                m![Channel % 8],
                m![KBlk / 16, Channel / 8, KBlk % 16],
            >,
        ),
    ) -> Self::Output {
        type Fetch<R, QSub, KBlk> = m![R / 2, { QSub }, KBlk / 16];
        type Steps<R, QSub, KBlk, Ch> = m![{ Fetch<R, QSub, KBlk> }, Ch / 8];
        type Sums<R, QSub, Ch> = m![R / 2, { QSub }, Ch / 8];
        const {
            assert!(
                QSl::SIZE * QSub::SIZE == SLICES && QSub::SIZE == KSl::SIZE,
                "Packeted Weight-in-TRF Contract requires matching 256-slice groups"
            );
            assert!(
                R::SIZE >= 2 && R::SIZE.is_multiple_of(2),
                "Packeted Weight-in-TRF Contract requires even rows"
            );
            assert!(
                KBlk::SIZE >= 16 && KBlk::SIZE.is_multiple_of(16),
                "Packeted Weight-in-TRF Contract requires KBlk divisible by 16"
            );
            assert!(
                Channel::SIZE >= 8 && Channel::SIZE.is_multiple_of(8),
                "Packeted Weight-in-TRF Contract requires Channel divisible by 8"
            );
        }
        let mut out: Self::Output = DmTensor::new();
        device
            .main
            .begin(weights.view())
            .fetch::<Fetch<R, QSub, KBlk>, m![R % 2, KBlk % 16]>()
            .collect::<m![{ Fetch<R, QSub, KBlk> }, R % 2], m![KBlk % 16]>()
            .contract_outer::<Steps<R, QSub, KBlk, Channel>, m![R % 2, KBlk % 16], _, _, _>(values)
            .contract_packet::<m![R % 2]>()
            .contract_time::<Sums<R, QSub, Channel>>()
            .contract_lane::<m![{ Sums<R, QSub, Channel> }, R % 2], m![Channel % 8]>(
                LaneMode::Interleaved,
            )
            .vector_init()
            .vector_inter_slice_reduce::<Pair<QSl, QSub>, m![R / 2, Channel / 8, R % 2]>(
                InterSliceReduceOpF32::Add,
            )
            .vector_final()
            .commit_trim::<m![Channel % 8]>()
            .commit_view(out.view_mut());
        out
    }
}

/// Checks whether a `rows x out` BF16 inter-slice reduction fits in the 48-register VRF budget.
pub const fn vrf_reduce_fits(rows: usize, out: usize) -> bool {
    (rows * out).div_ceil(8) <= INTER_SLICE_VRF_MAX
}
