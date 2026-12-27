//! FP8 block-scaled (`GROUP = 128`) Act-in-TRF (`Direct<Main>`) contraction supporting unpacked
//! and generic `(Po, Pk)` packet-packed DM weights.

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use super::{
    DmView, FP8_BYTES, GROUP, ScaledActTrf, ScaledDm, ScaledView, ScatterPad, ScatterReduce,
};
use crate::Module;
use crate::ops::primitives::fold::dot::layout::{
    ActDstOut, ActDstRows, FetchPo, Layout, Packet, PacketPk, PacketPo, SplitDm, SplitWiden, Stage,
};
use crate::ops::primitives::fold::dot::{
    ActTrfElem, Contract, ContractScalar, OUT_PASS_MAX, WeightDmElem,
};
use crate::ops::primitives::method::{Direct, Main};
use crate::tensor::map::{AxisFactor, ConstMapping, SizeOf};
use crate::tensor::quant::scaled::{Fp8Block, Scaled};

#[derive(Clone, Debug)]
struct RowPass<W, E>(PhantomData<fn() -> (W, E)>);

impl<W: WeightDmElem, E: ActTrfElem> AxisName for RowPass<W, E> {
    const NAME: Ident = Ident::new("RowPass");
    const SIZE: usize = {
        let trf_rows = E::TrfRows::SIZE;
        let po = Packet::<W, E, FP8_BYTES>::resolve().0;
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

#[derive(Clone, Debug)]
struct ScatterRowDiv<OutSlice, Lane, DstElem>(PhantomData<(OutSlice, Lane, DstElem)>);

impl<
    OutSlice: ConstMapping + 'static,
    Lane: ConstMapping + 'static,
    DstElem: ConstMapping + 'static,
> AxisName for ScatterRowDiv<OutSlice, Lane, DstElem>
{
    const NAME: Ident = Ident::new("ScatterRowDiv");
    const SIZE: usize = ActDstRows::<OutSlice, Lane, DstElem>::SIZE / Lane::SIZE;
}

type ScatterWiden<'l, X, C, S, W, E, L> = VectorTensor<
    'l,
    { Tu::Main },
    stage::Widen,
    f32,
    X,
    C,
    S,
    m![{ <W as WeightDmElem>::Out }, { <E as ActTrfElem>::TrfRows }],
    L,
    Fresh,
    { stage::VeOrder::IntraFirst },
>;

type ActColTmp<D, X, C, S, W, E, L, Dst> = SplitDm<
    D,
    X,
    C,
    S,
    m![{ Dst } / ({ Symbol<ActDstRows<<W as WeightDmElem>::Out, L, Dst>> })],
    m![{ m![{ Dst } % ({ Symbol<ActDstRows<<W as WeightDmElem>::Out, L, Dst>> })] } / ({ Symbol<SizeOf<L>> })],
    L,
    Symbol<PacketPo<W, E, FP8_BYTES>>,
>;
type ActRowTmp<D, X, C, S, W, E, L, Dst> = SplitDm<
    D,
    X,
    C,
    S,
    m![{ Dst } % ({ Symbol<ActDstOut<<W as WeightDmElem>::Out, L, Dst>> })],
    m![{ m![{ Dst } / ({ Symbol<ActDstOut<<W as WeightDmElem>::Out, L, Dst>> })] } / ({ Symbol<SizeOf<L>> })],
    L,
    Symbol<PacketPo<W, E, FP8_BYTES>>,
>;
type ActSplitWiden<'l, X, C, S, W, E, L> = SplitWiden<
    'l,
    X,
    C,
    S,
    <W as WeightDmElem>::Out,
    <E as ActTrfElem>::TrfRows,
    L,
    Symbol<PacketPo<W, E, FP8_BYTES>>,
>;

type ActStage<D, X, C, S, W, E, L, Dst> =
    PackedStage<ActColTmp<D, X, C, S, W, E, L, Dst>, ActRowTmp<D, X, C, S, W, E, L, Dst>>;

enum PackedStage<R, T> {
    Done,
    Reorder(R),
    Transpose(T),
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
    Module<(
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
    Module<(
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
        type ScatterOut<W, L, D> = m![{ OutSlice<W> } / ({ Symbol<ActDstOut<OutSlice<W>, L, D>> })];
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
        type ScatterDm<D, X, C, S, W, E, L, Dst> =
            DmTensor<D, X, C, ScatterSlice<S, W, E, L, Dst>, Dst>;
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
            let out: ScatterDm<DstD, Chips, Cluster, Slice, WeightElem, TrfElem, Lane, DstElem> =
                act_direct(device, act, weight_view);
            // SAFETY: equivalent physical cluster and slice counts; relabels output group axes.
            unsafe { out.reshape() }
        }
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
    weight: DmView<'_, Chips, Cluster, Slice, WeightElem, WeightScale>,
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
    type RowSize<W, L, D> = Symbol<ActDstRows<OutSlice<W>, L, D>>;
    type OutSize<W, L, D> = Symbol<ActDstOut<OutSlice<W>, L, D>>;
    type DstRowsRow<W, L, D> = m![{ D } / ({ OutSize<W, L, D> })];
    type DstRowsCol<W, L, D> = m![{ D } % ({ RowSize<W, L, D> })];
    type DstTrfRow<W, L, D> = m![{ DstRowsRow<W, L, D> } / ({ Symbol<SizeOf<L>> })];
    type DstTrfCol<W, L, D> = m![{ DstRowsCol<W, L, D> } / ({ Symbol<SizeOf<L>> })];
    type DstOutRow<W, L, D> = m![{ D } % ({ OutSize<W, L, D> })];
    type DstOutCol<W, L, D> = m![{ D } / ({ RowSize<W, L, D> })];

    Packet::<WeightElem, TrfElem, FP8_BYTES>::check::<Lane>();
    Layout::check_geometry::<
        Cluster,
        Slice,
        DstSlice,
        Rows<TrfElem, Lane>,
        K<TrfElem>,
        OutSlice<WeightElem>,
        Lane,
        Rows<TrfElem, Lane>,
        FP8_BYTES,
        GROUP,
    >();
    Layout::check_scales::<ActScale, WeightScale>();
    if const {
        !Layout::packed_act::<OutSlice<WeightElem>, TrfRows<TrfElem>, Lane, DstElem>(
            Packet::<WeightElem, TrfElem, FP8_BYTES>::resolve().0,
        )
    } {
        Layout::check_scatter::<OutSlice<WeightElem>, Rows<TrfElem, Lane>, Lane, DstElem>();
    }

    let act = ScaledView {
        codes: &act.codes,
        scales: &act.scales,
    };
    let mut out = DmTensor::<DstD, Chips, Cluster, DstSlice, DstElem>::new();

    if const { Packet::<WeightElem, TrfElem, FP8_BYTES>::is_packed() } {
        let stage = if const { K::<TrfElem>::SIZE == GROUP } {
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
                >(act.codes)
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
            stage_packed::<DstD, _, _, _, DstSlice, WeightElem, TrfElem, Lane, DstElem>(
                scaled,
                out.view_mut(),
            )
        } else if const { Packet::<WeightElem, TrfElem, FP8_BYTES>::resolve().0 <= 4 } {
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
                ], _, _, _>(act.codes)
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
            stage_packed::<DstD, _, _, _, DstSlice, WeightElem, TrfElem, Lane, DstElem>(
                reduced,
                out.view_mut(),
            )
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
                ], _, _, _>(act.codes)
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
            stage_packed::<DstD, _, _, _, DstSlice, WeightElem, TrfElem, Lane, DstElem>(
                reduced,
                out.view_mut(),
            )
        };
        match stage {
            PackedStage::Done => {}
            PackedStage::Reorder(tmp) => Stage::reorder_major::<
                DstD,
                _,
                _,
                _,
                DstOutCol<WeightElem, Lane, DstElem>,
                DstTrfCol<WeightElem, Lane, DstElem>,
                Lane,
                _,
                _,
            >(device, tmp.view(), out.view_mut()),
            PackedStage::Transpose(tmp) => DstD::transpose_dm::<
                _,
                _,
                _,
                DstOutRow<WeightElem, Lane, DstElem>,
                DstTrfRow<WeightElem, Lane, DstElem>,
                Lane,
                _,
                _,
            >(device, tmp.view(), out.view_mut()),
        }
        return out;
    }

    if const { Layout::scatter_transpose::<DstD, OutSlice<WeightElem>, Lane, DstElem>(false) } {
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
                >(act.codes)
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
            Stage::stage_scatter::<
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
                >(act.codes)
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
            Stage::stage_scatter::<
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
            >(act.codes)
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
        commit_scatter::<DstD, _, _, _, DstSlice, WeightElem, TrfElem, Lane, DstElem>(
            scaled,
            out.view_mut(),
        );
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
            >(act.codes)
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
        commit_scatter::<DstD, _, _, _, DstSlice, WeightElem, TrfElem, Lane, DstElem>(
            reduced,
            out.view_mut(),
        );
    }
    out
}

fn stage_packed<'l, DstD, Chips, Cluster, Slice, DstSlice, WeightElem, TrfElem, Lane, DstElem>(
    stream: ActSplitWiden<'l, Chips, Cluster, Slice, WeightElem, TrfElem, Lane>,
    dst: DmTensorViewMut<'l, DstD, Chips, Cluster, DstSlice, DstElem>,
) -> ActStage<DstD, Chips, Cluster, DstSlice, WeightElem, TrfElem, Lane, DstElem>
where
    DstD: ContractScalar,
    Chips: M,
    Cluster: M,
    Slice: ConstMapping,
    DstSlice: ConstMapping,
    WeightElem: WeightDmElem,
    TrfElem: ActTrfElem,
    Lane: ConstMapping + 'static,
    DstElem: ConstMapping + 'static,
{
    type OutSlice<W> = <W as WeightDmElem>::Out;
    type TrfRows<E> = <E as ActTrfElem>::TrfRows;
    type Po<W, E> = Symbol<PacketPo<W, E, FP8_BYTES>>;
    type RowSize<W, L, D> = Symbol<ActDstRows<OutSlice<W>, L, D>>;
    type OutSize<W, L, D> = Symbol<ActDstOut<OutSlice<W>, L, D>>;
    type DstRowsRow<W, L, D> = m![{ D } / ({ OutSize<W, L, D> })];
    type DstRowsCol<W, L, D> = m![{ D } % ({ RowSize<W, L, D> })];
    type DstTrfRow<W, L, D> = m![{ DstRowsRow<W, L, D> } / ({ Symbol<SizeOf<L>> })];
    type DstTrfCol<W, L, D> = m![{ DstRowsCol<W, L, D> } / ({ Symbol<SizeOf<L>> })];
    type DstOutRow<W, L, D> = m![{ D } % ({ OutSize<W, L, D> })];
    type DstOutCol<W, L, D> = m![{ D } / ({ RowSize<W, L, D> })];

    let packed_dst = const {
        Layout::packed_act::<OutSlice<WeightElem>, TrfRows<TrfElem>, Lane, DstElem>(
            Packet::<WeightElem, TrfElem, FP8_BYTES>::resolve().0,
        )
    };
    let out_major = const { Layout::act_out_major::<Lane, DstElem>() };

    if packed_dst || (out_major && const { TrfRows::<TrfElem>::SIZE == 1 }) {
        Stage::commit_split::<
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
        >(stream, dst);
        PackedStage::Done
    } else if out_major {
        PackedStage::Reorder(Stage::stage_split::<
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
        >(stream))
    } else if const { Layout::scatter_transpose::<DstD, OutSlice<WeightElem>, Lane, DstElem>(true) }
    {
        PackedStage::Transpose(Stage::stage_split::<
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
        >(stream))
    } else {
        Stage::finish_split::<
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
        >(stream, dst);
        PackedStage::Done
    }
}

fn commit_scatter<'l, DstD, Chips, Cluster, Slice, DstSlice, WeightElem, TrfElem, Lane, DstElem>(
    stream: ScatterWiden<'l, Chips, Cluster, Slice, WeightElem, TrfElem, Lane>,
    dst: DmTensorViewMut<'l, DstD, Chips, Cluster, DstSlice, DstElem>,
) where
    DstD: ContractScalar,
    Chips: M,
    Cluster: M,
    Slice: ConstMapping,
    DstSlice: ConstMapping,
    WeightElem: WeightDmElem,
    TrfElem: ActTrfElem,
    Lane: ConstMapping + 'static,
    DstElem: ConstMapping + 'static,
{
    type OutSlice<W> = <W as WeightDmElem>::Out;
    type TrfRows<E> = <E as ActTrfElem>::TrfRows;
    type RowSize<W, L, D> = Symbol<ActDstRows<OutSlice<W>, L, D>>;
    type OutSize<W, L, D> = Symbol<ActDstOut<OutSlice<W>, L, D>>;
    type DstRowsRow<W, L, D> = m![{ D } / ({ OutSize<W, L, D> })];
    type DstRowsCol<W, L, D> = m![{ D } % ({ RowSize<W, L, D> })];
    type DstTrfRow<W, L, D> = m![{ DstRowsRow<W, L, D> } / ({ Symbol<SizeOf<L>> })];
    type DstTrfCol<W, L, D> = m![{ DstRowsCol<W, L, D> } / ({ Symbol<SizeOf<L>> })];
    type DstOutRow<W, L, D> = m![{ D } % ({ OutSize<W, L, D> })];
    type DstOutCol<W, L, D> = m![{ D } / ({ RowSize<W, L, D> })];

    if const { Layout::act_out_major::<Lane, DstElem>() } {
        Stage::finish_scatter::<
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
        >(stream, dst);
    } else {
        Stage::finish_scatter::<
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
        >(stream, dst);
    }
}
