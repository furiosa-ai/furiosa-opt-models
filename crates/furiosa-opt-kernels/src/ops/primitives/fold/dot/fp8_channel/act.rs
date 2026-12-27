//! FP8 per-channel Act-in-TRF (`Direct<Main>`) contraction supporting generic `(Po, Pk)`
//! packet-packed DM weights and reducing full `K` before scaling.

use furiosa_opt_std::prelude::*;

use super::{ChannelScale, FP8_BYTES, FP8_CHUNK};
use crate::Module;
use crate::ops::primitives::fold::dot::layout::{
    ActDstOut, ActDstRows, FetchPo, Layout, Packet, PacketKStep, PacketPk, PacketPo, Stage, Unsplit,
};
use crate::ops::primitives::fold::dot::{ActTrfElem, Contract, ContractScalar, WeightDmElem};
use crate::ops::primitives::method::{Direct, Main};
use crate::tensor::map::{ConstMapping, SizeOf};
use crate::tensor::quant::scaled::{Fp8Channel, Scaled};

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
    Module<(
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
        act_direct(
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
    Module<(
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
        act_direct(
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
    Module<(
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
            act_direct(device, act_codes, act_scales, codes, weight_scales);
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
    Module<(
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
        act_direct(
            device,
            act_codes,
            act_scales,
            weight_codes.view(),
            weight_scales,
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
    WeightScale,
    Outer,
    DstElem,
>
    Module<(
        DmTensor<DstD, Chips, Cluster, DstSlice, Pair<Outer, DstElem>>,
        usize,
        &TrfTensor<f8e4m3, Chips, Cluster, Slice, Lane, TrfElem>,
        &VrfTensor<f32, Chips, Cluster, DstSlice, ActScale>,
        &DmTensor<f8e4m3, Chips, Cluster, Slice, WeightElem>,
        &VrfTensor<f32, Chips, Cluster, DstSlice, WeightScale>,
    )> for Contract<DmTensor<DstD, Chips, Cluster, DstSlice, Pair<Outer, DstElem>>, Direct<Main>>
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
    Outer: M + 'static,
    DstElem: ConstMapping + 'static,
{
    type Output = DmTensor<DstD, Chips, Cluster, DstSlice, Pair<Outer, DstElem>>;

    fn forward(
        &self,
        device: &mut Device,
        (mut dst, slot, act_codes, act_scales, weight_codes, weight_scales): (
            DmTensor<DstD, Chips, Cluster, DstSlice, Pair<Outer, DstElem>>,
            usize,
            &TrfTensor<f8e4m3, Chips, Cluster, Slice, Lane, TrfElem>,
            &VrfTensor<f32, Chips, Cluster, DstSlice, ActScale>,
            &DmTensor<f8e4m3, Chips, Cluster, Slice, WeightElem>,
            &VrfTensor<f32, Chips, Cluster, DstSlice, WeightScale>,
        ),
    ) -> Self::Output {
        let tile = dst
            .view_mut()
            .tile::<Outer, 1, m![1 #{!} ({ Symbol<SizeOf<Outer>> }), { DstElem }]>(slot);
        act_direct_into::<_, _, _, _, _, _, _, _, _, _, DstElem, _>(
            device,
            act_codes,
            act_scales,
            weight_codes.view(),
            weight_scales,
            tile,
        );
        dst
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
    let mut out = DmTensor::<DstD, Chips, Cluster, DstSlice, DstElem>::new();
    act_direct_into::<_, _, _, _, _, _, _, _, _, _, DstElem, DstElem>(
        device,
        act_codes,
        act_scales,
        weight_codes,
        weight_scales,
        out.view_mut(),
    );
    out
}

fn act_direct_into<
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
    DstOutElem,
>(
    device: &mut Device,
    act_codes: &TrfTensor<f8e4m3, Chips, Cluster, Slice, Lane, TrfElem>,
    act_scales: &VrfTensor<f32, Chips, Cluster, DstSlice, ActScale>,
    weight_codes: DmTensorView<'_, f8e4m3, Chips, Cluster, Slice, WeightElem>,
    weight_scales: &VrfTensor<f32, Chips, Cluster, DstSlice, WeightScale>,
    dst: DmTensorViewMut<'_, DstD, Chips, Cluster, DstSlice, DstOutElem>,
) where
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
    DstOutElem: M,
{
    type TrfRows<E> = <E as ActTrfElem>::TrfRows;
    type K<E> = <E as ActTrfElem>::K;
    type Chunk<E> = Symbol<Unsplit<K<E>, FP8_BYTES>>;
    type Rows<E, L> = m![{ TrfRows<E> }, { L }];
    type OutSlice<W> = <W as WeightDmElem>::Out;
    type Po<W, E> = Symbol<PacketPo<W, E, FP8_BYTES>>;
    type Pk<W, E> = Symbol<PacketPk<W, E, FP8_BYTES>>;
    type FPo<W, E> = Symbol<FetchPo<W, E, FP8_BYTES>>;
    type KStep<W, E> = Symbol<PacketKStep<W, E, FP8_BYTES>>;
    type RowSize<W, L, D> = Symbol<ActDstRows<OutSlice<W>, L, D>>;
    type OutSize<W, L, D> = Symbol<ActDstOut<OutSlice<W>, L, D>>;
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

    Packet::<WeightElem, TrfElem, FP8_BYTES>::check::<Lane>();
    Layout::check_step::<
        Cluster,
        Slice,
        DstSlice,
        Rows<TrfElem, Lane>,
        K<TrfElem>,
        OutSlice<WeightElem>,
        Lane,
        Rows<TrfElem, Lane>,
        KStep<WeightElem, TrfElem>,
        FP8_BYTES,
        FP8_CHUNK,
    >();
    Layout::check_scales::<ActScale, WeightScale>();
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
        Layout::packed_act::<OutSlice<WeightElem>, TrfRows<TrfElem>, Lane, DstElem>(
            Packet::<WeightElem, TrfElem, FP8_BYTES>::resolve().0,
        )
    };
    if !packed_dst {
        Layout::check_scatter::<OutSlice<WeightElem>, Rows<TrfElem, Lane>, Lane, DstElem>();
    }

    if const { Packet::<WeightElem, TrfElem, FP8_BYTES>::is_packed() } {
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

        let out_major = const { Layout::act_out_major::<Lane, DstElem>() };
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
                ChannelScale::raw_view(
                    &mut device.main,
                    raw.view(),
                    act_scales,
                    weight_scales,
                    dst,
                );
            } else {
                type PackedRed<D, L> = m![{ D } / ({ Symbol<SizeOf<L>> })];
                ChannelScale::reduced_view::<_, _, _, _, _, _, PackedRed<DstElem, Lane>, _, _, _, _>(
                    lane,
                    act_scales,
                    weight_scales,
                    dst,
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
                ChannelScale::raw_view(
                    &mut device.main,
                    raw.view(),
                    act_scales,
                    weight_scales,
                    dst,
                );
            } else {
                type ColRed1<W, E, L, D> = m![
                    { DstOutCol<W, L, D> } / ({ Po<W, E> }),
                    { DstOutCol<W, L, D> } % ({ Po<W, E> })
                ];
                ChannelScale::reduced_view::<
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
                >(lane, act_scales, weight_scales, dst);
            }
        } else if out_major {
            type ColRed<W, E, L, D> = m![
                { DstOutCol<W, L, D> } / ({ Po<W, E> }),
                { DstTrfCol<W, L, D> },
                { DstOutCol<W, L, D> } % ({ Po<W, E> })
            ];
            type ColTmp<D, X, C, S, W, E, L, Dst> =
                DmTensor<D, X, C, S, m![{ ColRed<W, E, L, Dst> }, { L }]>;
            let mut tmp: ColTmp<
                DstD,
                Chips,
                Cluster,
                DstSlice,
                WeightElem,
                TrfElem,
                Lane,
                DstElem,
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
                    ColRed<WeightElem, TrfElem, Lane, DstElem>,
                    _,
                    _,
                    _,
                    _,
                >(lane, act_scales, weight_scales, tmp.view_mut());
            }
            Stage::reorder_major::<
                DstD,
                _,
                _,
                _,
                DstOutCol<WeightElem, Lane, DstElem>,
                DstTrfCol<WeightElem, Lane, DstElem>,
                Lane,
                _,
                _,
            >(device, tmp.view(), dst);
        } else if const { Layout::scatter_transpose::<DstD, OutSlice<WeightElem>, Lane, DstElem>(true) }
        {
            type RowRed<W, E, L, D> = m![
                { DstOutRow<W, L, D> } / ({ Po<W, E> }),
                { DstTrfRow<W, L, D> },
                { DstOutRow<W, L, D> } % ({ Po<W, E> })
            ];
            type RowTmp<D, X, C, S, W, E, L, Dst> =
                DmTensor<D, X, C, S, m![{ RowRed<W, E, L, Dst> }, { L }]>;
            let mut tmp: RowTmp<
                DstD,
                Chips,
                Cluster,
                DstSlice,
                WeightElem,
                TrfElem,
                Lane,
                DstElem,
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
            >(device, tmp.view(), dst);
        } else if const { Slice::MAP.eq(DstSlice::MAP) } {
            let mut raw: DmTensor<
                f32,
                Chips,
                Cluster,
                DstSlice,
                m![{ PktTime<WeightElem, TrfElem> }, { Lane }],
            > = DmTensor::new();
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
                DstOutRow<WeightElem, Lane, DstElem>,
                m![1],
                _,
            >(&mut device.main, raw.view(), act_scales, weight_scales, dst);
        } else {
            type RowRed1<W, E, L, D> = m![
                { DstOutRow<W, L, D> } / ({ Po<W, E> }),
                { DstOutRow<W, L, D> } % ({ Po<W, E> })
            ];
            ChannelScale::reduced_transposed::<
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
            >(lane, act_scales, weight_scales, dst);
        }
        return;
    }

    let lane = device
        .main
        .begin(weight_codes)
        .fetch::<m![{ OutSlice<WeightElem> }, { K<TrfElem> } / 32], m![{ K<TrfElem> } % 32]>()
        .collect::<m![{ OutSlice<WeightElem> }, { K<TrfElem> } / 32], m![{ K<TrfElem> } % 32]>()
        .contract_outer::<
            m![{ OutSlice<WeightElem> }, { K<TrfElem> } / ({ Chunk<TrfElem> }), { TrfRows<TrfElem> }],
            m![{ K<TrfElem> } % ({ Chunk<TrfElem> })],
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
    type UnpackedTmp<D, X, C, S, W, L, Dst> =
        DmTensor<D, X, C, S, m![{ RowPair<W, L, Dst> }, { L }]>;

    if const { Layout::scatter_transpose::<DstD, OutSlice<WeightElem>, Lane, DstElem>(false) } {
        let mut tmp: UnpackedTmp<DstD, Chips, Cluster, DstSlice, WeightElem, Lane, DstElem> =
            DmTensor::new();
        if const { Slice::MAP.eq(DstSlice::MAP) } {
            let mut raw: DmTensor<f32, Chips, Cluster, DstSlice, RawE<WeightElem, TrfElem, Lane>> =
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
                RowPair<WeightElem, Lane, DstElem>,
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
        >(device, tmp.view(), dst);
    } else if const { Layout::act_out_major::<Lane, DstElem>() } {
        if const { Slice::MAP.eq(DstSlice::MAP) } {
            let mut raw: DmTensor<f32, Chips, Cluster, DstSlice, RawE<WeightElem, TrfElem, Lane>> =
                DmTensor::new();
            f32::commit_view(lane, raw.view_mut());
            ChannelScale::raw_view(&mut device.main, raw.view(), act_scales, weight_scales, dst);
        } else if const { DstTrfCol::<WeightElem, Lane, DstElem>::SIZE == 1 } {
            ChannelScale::reduced_view::<
                _,
                _,
                _,
                _,
                _,
                _,
                DstOutCol<WeightElem, Lane, DstElem>,
                _,
                _,
                _,
                _,
            >(lane, act_scales, weight_scales, dst);
        } else {
            ChannelScale::reduced_view::<
                _,
                _,
                _,
                _,
                _,
                _,
                ColPair<WeightElem, Lane, DstElem>,
                _,
                _,
                _,
                _,
            >(lane, act_scales, weight_scales, dst);
        }
    } else if const { Slice::MAP.eq(DstSlice::MAP) } {
        let mut raw: DmTensor<f32, Chips, Cluster, DstSlice, RawE<WeightElem, TrfElem, Lane>> =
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
            DstOutRow<WeightElem, Lane, DstElem>,
            DstTrfRow<WeightElem, Lane, DstElem>,
            _,
        >(&mut device.main, raw.view(), act_scales, weight_scales, dst);
    } else if const { DstTrfRow::<WeightElem, Lane, DstElem>::SIZE == 1 } {
        ChannelScale::reduced_transposed::<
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
        >(lane, act_scales, weight_scales, dst);
    } else {
        ChannelScale::reduced_transposed::<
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
        >(lane, act_scales, weight_scales, dst);
    }
}
