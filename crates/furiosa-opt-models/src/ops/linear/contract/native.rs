//! Native BF16 2-operand contraction (Weight-in-TRF and Act-in-TRF) using 64B (`32`-element) DPE
//! chunks across both `[Row, Out]` and `[Out, Row]` destination layouts.

use furiosa_opt_std::prelude::*;

use super::{
    Contract, ContractScalar, DstLayout, DstOrder, WeightDstOut, check_act_dst, check_geometry,
    check_weight_dst, classify_dst, needs_dm_transpose_act, needs_dm_transpose_weight,
};
use crate::Op;
use crate::ops::method::{Direct, Main};
use crate::ops::transfer::{AxisFactor, ConstMapping, SizeOf};

const BF16_BYTES: usize = 2;
const BF16_CHUNK: usize = 32;

/// Safe per-slice VRF vector budget for `vector_inter_slice_reduce` (64 physical VRF regs).
pub const INTER_SLICE_VRF_MAX: usize = 48;

/// Checks whether a `rows x out` BF16 inter-slice reduction fits in the 48-register VRF budget.
pub const fn vrf_reduce_fits(rows: usize, out: usize) -> bool {
    (rows * out).div_ceil(8) <= INTER_SLICE_VRF_MAX
}

/// Native BF16 Weight-in-TRF (`Direct<Main>`): streams BF16 activations against BF16 weights in TRF.
impl<DstD, Chips, Cluster, Slice, DstSlice, ActElem, Lane, TrfOut, K, DstElem>
    Op<(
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

        const {
            assert!(
                ActElem::MAP.split_inner(K::SIZE).1.eq(K::MAP),
                "Native Weight-in-TRF ActElem must end with TRF K"
            );
            assert!(
                Slice::MAP.eq(DstSlice::MAP)
                    || vrf_reduce_fits(Rows::<ActElem, K>::SIZE, OutSlice::<TrfOut, Lane>::SIZE,),
                "Native BF16 inter-slice reduce exceeds 48-reg VRF budget"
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
            BF16_BYTES,
            BF16_CHUNK,
        >();
        check_weight_dst::<Rows<ActElem, K>, OutSlice<TrfOut, Lane>, DstElem>();

        type StagedWeight<D, X, C, S, A, K, Dst> =
            DmTensor<D, X, C, S, m![{ Rows<A, K> }, { DstOutCol<Dst, Rows<A, K>> }]>;

        let mut out = Self::Output::new();
        if const {
            needs_dm_transpose_weight::<DstD, Rows<ActElem, K>, OutSlice<TrfOut, Lane>, DstElem>()
        } {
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
                classify_dst(
                    Rows::<ActElem, K>::MAP,
                    OutSlice::<TrfOut, Lane>::MAP,
                    DstElem::MAP,
                ),
                Some(DstLayout {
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
impl<DstD, Chips, Cluster, Slice, DstSlice, Lane, TrfRows, K, WeightElem, DstElem>
    Op<(
        &TrfTensor<bf16, Chips, Cluster, Slice, Lane, Pair<TrfRows, K>>,
        &DmTensor<bf16, Chips, Cluster, Slice, WeightElem>,
    )> for Contract<DmTensor<DstD, Chips, Cluster, DstSlice, DstElem>, Direct<Main>>
where
    DstD: ContractScalar,
    Chips: M,
    Cluster: M,
    Slice: ConstMapping,
    DstSlice: ConstMapping,
    Lane: ConstMapping + 'static,
    TrfRows: ConstMapping + 'static,
    K: AxisFactor + 'static,
    WeightElem: ConstMapping + 'static,
    DstElem: ConstMapping + 'static,
{
    type Output = DmTensor<DstD, Chips, Cluster, DstSlice, DstElem>;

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
        type DstOutCol<D, T, L> = m![{ D } / ({ Symbol<SizeOf<Rows<T, L>>> })];
        type DstOutRow<D, T, L> = m![{ D } % ({ D } / ({ Symbol<SizeOf<Rows<T, L>>> }))];

        const {
            assert!(
                WeightElem::MAP.split_inner(K::SIZE).1.eq(K::MAP),
                "Native Act-in-TRF WeightElem must end with TRF K"
            );
            assert!(
                Slice::MAP.eq(DstSlice::MAP)
                    || vrf_reduce_fits(
                        Rows::<TrfRows, Lane>::SIZE,
                        OutSlice::<WeightElem, K>::SIZE,
                    ),
                "Native BF16 inter-slice reduce exceeds 48-reg VRF budget"
            );
        }
        check_geometry::<
            Cluster,
            Slice,
            DstSlice,
            Rows<TrfRows, Lane>,
            K,
            OutSlice<WeightElem, K>,
            Lane,
            Rows<TrfRows, Lane>,
            DstElem,
            BF16_BYTES,
            BF16_CHUNK,
        >();
        check_act_dst::<Rows<TrfRows, Lane>, DstElem>();

        type StagedDm<D, X, C, S, O, T, L> = DmTensor<D, X, C, S, m![{ O }, { T }, { L }]>;

        let mut out = Self::Output::new();
        if const { needs_dm_transpose_act::<DstD, TrfRows, Lane, DstElem>() } {
            let tmp: StagedDm<
                DstD,
                Chips,
                Cluster,
                DstSlice,
                DstOutRow<DstElem, TrfRows, Lane>,
                TrfRows,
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
                            .vector_inter_slice_reduce::<
                                DstSlice,
                                m![{ DstOutRow<DstElem, TrfRows, Lane> }, { TrfRows }],
                            >(InterSliceReduceOpF32::Add)
                            .vector_final(),
                    )
                }
            };
            DstD::transpose_dm::<_, _, _, DstOutRow<DstElem, TrfRows, Lane>, TrfRows, Lane, _, _>(
                device,
                tmp.view(),
                out.view_mut(),
            );
            return out;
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

        if const {
            DstElem::MAP
                .split_inner(Rows::<TrfRows, Lane>::SIZE)
                .1
                .eq(Rows::<TrfRows, Lane>::MAP)
        } {
            if const { Slice::MAP.eq(DstSlice::MAP) } {
                DstD::commit_view(contracted, out.view_mut());
            } else {
                DstD::commit_view(
                    contracted
                        .vector_init()
                        .vector_inter_slice_reduce::<
                            DstSlice,
                            m![{ DstOutCol<DstElem, TrfRows, Lane> }, { TrfRows }],
                        >(InterSliceReduceOpF32::Add)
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
                DstOutRow<DstElem, TrfRows, Lane>,
                TrfRows,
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
                DstOutRow<DstElem, TrfRows, Lane>,
                TrfRows,
                _,
            >(
                contracted
                    .vector_init()
                    .vector_inter_slice_reduce::<
                        DstSlice,
                        m![{ DstOutRow<DstElem, TrfRows, Lane> }, { TrfRows }],
                    >(InterSliceReduceOpF32::Add)
                    .vector_final(),
                out.view_mut(),
            );
        }
        out
    }
}
