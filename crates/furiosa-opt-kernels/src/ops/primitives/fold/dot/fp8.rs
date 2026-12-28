//! FP8 2-operand contractions: per-channel Act-in-TRF (`Direct<Main>`), per-tensor Act-in-TRF
//! (`Direct<Main>`), and stationary-row `Switch<Main>` with deferred [`Descale`].

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use super::layout::{
    DstOutCol, DstOutRow, DstTrfCol, DstTrfRow, FetchPo, Layout, Packet, PacketKStep, PacketPk,
    PacketPo, Stage, Unsplit,
};
use super::{ActTrfElem, Contract, ContractScalar, VRF_SCALE_LIMIT, WeightDmElem};
use crate::Module;
use crate::ops::primitives::method::{Direct, Main, Switch, TRF};
use crate::tensor::map::{ConstMapping, SizeOf};
use crate::tensor::quant::scaled::{Fp8Channel, Scaled};

const FP8_BYTES: usize = 1;
const FP8_CHUNK: usize = 64;

type TrfRows<E> = <E as ActTrfElem>::TrfRows;
type K<E> = <E as ActTrfElem>::K;
type Rows<E, L> = m![{ TrfRows<E> }, { L }];
type OutSlice<W> = <W as WeightDmElem>::Out;
type Po<W, E> = Symbol<PacketPo<W, E, FP8_BYTES>>;
type Pk<W, E> = Symbol<PacketPk<W, E, FP8_BYTES>>;
type FPo<W, E> = Symbol<FetchPo<W, E, FP8_BYTES>>;
type KStep<W, E> = Symbol<PacketKStep<W, E, FP8_BYTES>>;
type PktTime<W, E> = m![
    { OutSlice<W> } / ({ Po<W, E> }),
    { TrfRows<E> },
    { OutSlice<W> } % ({ Po<W, E> })
];

/// All inputs of a slice's rows: a ring's slices hold `Low` of them each.
type StationaryInputs<RowGroups, Low, Ring> =
    Pair<RowGroups, m![{ Low } / 32, { Ring }, { Low } % 32]>;
type Sums<Chips, Cluster, Slice, Out, RowGroups, Lane> =
    DmTensor<f32, Chips, Cluster, Slice, Pair<Out, Pair<RowGroups, Lane>>>;

#[derive(Clone, Debug)]
struct SplitK<W, T>(PhantomData<fn() -> (W, T)>);

impl<W: WeightDmElem, T: ActTrfElem> AxisName for SplitK<W, T> {
    const NAME: Ident = Ident::new("SplitK");
    const SIZE: usize = {
        let pk = Packet::<W, T, FP8_BYTES>::resolve().1;
        if T::SPLIT_PK > pk && T::SPLIT_PK.is_multiple_of(pk) {
            T::SPLIT_PK
        } else {
            pk
        }
    };
}

/// Sums of codes as values, each times its row's and its output's scale, in place `slot`.
#[derive(Clone, Copy, Debug, Default, DeviceSend)]
pub(crate) struct Descale<Dst>(PhantomData<fn() -> Dst>);

impl<Dst> Descale<Dst> {
    pub(crate) const fn new() -> Self {
        Self(PhantomData)
    }
}

struct ChannelPacked<'a, Chips: M, Cluster: M, Slice: M, Lane: M, TrfElem: M, WeightElem: M> {
    act: &'a TrfTensor<f8e4m3, Chips, Cluster, Slice, Lane, TrfElem>,
    weight: DmTensorView<'a, f8e4m3, Chips, Cluster, Slice, WeightElem>,
}

struct ChannelUnpacked<'a, Chips: M, Cluster: M, Slice: M, Lane: M, TrfElem: M, WeightElem: M> {
    act: &'a TrfTensor<f8e4m3, Chips, Cluster, Slice, Lane, TrfElem>,
    weight: DmTensorView<'a, f8e4m3, Chips, Cluster, Slice, WeightElem>,
}

struct TensorPacked<'a, Chips: M, Cluster: M, Slice: M, Lane: M, TrfElem: M, WeightElem: M> {
    act: &'a TrfTensor<f8e4m3, Chips, Cluster, Slice, Lane, TrfElem>,
    weight: DmTensorView<'a, f8e4m3, Chips, Cluster, Slice, WeightElem>,
}

trait Scales<Chips: M, Cluster: M, DstSlice: M>: Copy {
    fn scale_raw<'l, const T: Tu, Time: M, Lane: M>(
        self,
        tu: &'l mut TuContext<T>,
        raw: DmTensorView<'l, f32, Chips, Cluster, DstSlice, m![{ Time }, { Lane }]>,
    ) -> VectorFinalTensor<'l, T, f32, Chips, Cluster, DstSlice, Time, Lane>;

    fn scale_reduced<'l, Slice: M, Time: M, ReducedTime: M, Lane: M>(
        self,
        lane: ContractTensor<'l, { Tu::Main }, f32, Chips, Cluster, Slice, Time, Lane>,
    ) -> VectorFinalTensor<'l, { Tu::Main }, f32, Chips, Cluster, DstSlice, ReducedTime, Lane>;
}

impl<Chips: M, Cluster: M, DstSlice: M, Scale: M> Scales<Chips, Cluster, DstSlice>
    for &VrfTensor<f32, Chips, Cluster, DstSlice, Scale>
{
    fn scale_raw<'l, const T: Tu, Time: M, Lane: M>(
        self,
        tu: &'l mut TuContext<T>,
        raw: DmTensorView<'l, f32, Chips, Cluster, DstSlice, m![{ Time }, { Lane }]>,
    ) -> VectorFinalTensor<'l, T, f32, Chips, Cluster, DstSlice, Time, Lane> {
        tu.begin(raw)
            .fetch::<Time, Lane>()
            .collect::<Time, Lane>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![{ Time }, { Lane } / 4], m![{ Lane } % 4]>()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), self)
            .vector_widen_concat::<Time, Lane>()
            .vector_final()
    }

    fn scale_reduced<'l, Slice: M, Time: M, ReducedTime: M, Lane: M>(
        self,
        lane: ContractTensor<'l, { Tu::Main }, f32, Chips, Cluster, Slice, Time, Lane>,
    ) -> VectorFinalTensor<'l, { Tu::Main }, f32, Chips, Cluster, DstSlice, ReducedTime, Lane> {
        lane.vector_init()
            .vector_inter_slice_reduce::<DstSlice, ReducedTime>(InterSliceReduceOpF32::Add)
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![{ ReducedTime }, { Lane } / 4], m![{ Lane } % 4]>()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), self)
            .vector_widen_concat::<ReducedTime, Lane>()
            .vector_final()
    }
}

impl<Chips: M, Cluster: M, DstSlice: M, WeightScale: M, ActScale: M>
    Scales<Chips, Cluster, DstSlice>
    for (
        &VrfTensor<f32, Chips, Cluster, DstSlice, WeightScale>,
        &VrfTensor<f32, Chips, Cluster, DstSlice, ActScale>,
    )
{
    fn scale_raw<'l, const T: Tu, Time: M, Lane: M>(
        self,
        tu: &'l mut TuContext<T>,
        raw: DmTensorView<'l, f32, Chips, Cluster, DstSlice, m![{ Time }, { Lane }]>,
    ) -> VectorFinalTensor<'l, T, f32, Chips, Cluster, DstSlice, Time, Lane> {
        tu.begin(raw)
            .fetch::<Time, Lane>()
            .collect::<Time, Lane>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![{ Time }, { Lane } / 4], m![{ Lane } % 4]>()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), self.0)
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), self.1)
            .vector_widen_concat::<Time, Lane>()
            .vector_final()
    }

    fn scale_reduced<'l, Slice: M, Time: M, ReducedTime: M, Lane: M>(
        self,
        lane: ContractTensor<'l, { Tu::Main }, f32, Chips, Cluster, Slice, Time, Lane>,
    ) -> VectorFinalTensor<'l, { Tu::Main }, f32, Chips, Cluster, DstSlice, ReducedTime, Lane> {
        lane.vector_init()
            .vector_inter_slice_reduce::<DstSlice, ReducedTime>(InterSliceReduceOpF32::Add)
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![{ ReducedTime }, { Lane } / 4], m![{ Lane } % 4]>()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), self.0)
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), self.1)
            .vector_widen_concat::<ReducedTime, Lane>()
            .vector_final()
    }
}

trait LaneContract<Chips: M, Cluster: M, Slice: M, Time: M, Lane: M> {
    fn lane<'l>(
        self,
        main: &'l mut TuContext<{ Tu::Main }>,
    ) -> ContractTensor<'l, { Tu::Main }, f32, Chips, Cluster, Slice, Time, Lane>
    where
        Self: 'l;
}

impl<Chips: M, Cluster: M, Slice: M, Lane: M, TrfElem: ActTrfElem, WeightElem: WeightDmElem>
    LaneContract<Chips, Cluster, Slice, PktTime<WeightElem, TrfElem>, Lane>
    for ChannelPacked<'_, Chips, Cluster, Slice, Lane, TrfElem, WeightElem>
{
    fn lane<'l>(
        self,
        main: &'l mut TuContext<{ Tu::Main }>,
    ) -> ContractTensor<
        'l,
        { Tu::Main },
        f32,
        Chips,
        Cluster,
        Slice,
        PktTime<WeightElem, TrfElem>,
        Lane,
    >
    where
        Self: 'l,
    {
        type FetchTime<W, E> = m![
            { OutSlice<W> } / ({ Po<W, E> }),
            { K<E> } / ({ Pk<W, E> }),
            { OutSlice<W> } % ({ Po<W, E> }) / ({ FPo<W, E> })
        ];
        type FetchPkt<W, E> = m![
            { OutSlice<W> } % ({ FPo<W, E> }),
            { K<E> } % ({ Pk<W, E> })
        ];
        main.begin(self.weight)
            .fetch::<FetchTime<WeightElem, TrfElem>, FetchPkt<WeightElem, TrfElem>>()
            .collect::<FetchTime<WeightElem, TrfElem>, FetchPkt<WeightElem, TrfElem>>()
            .contract_outer::<m![
                { OutSlice<WeightElem> } / ({ Po<WeightElem, TrfElem> }),
                { K<TrfElem> } / ({ Pk<WeightElem, TrfElem> }),
                { TrfRows<TrfElem> }
            ], m![
                { OutSlice<WeightElem> } % ({ Po<WeightElem, TrfElem> }),
                { K<TrfElem> } % ({ Pk<WeightElem, TrfElem> })
            ], _, _, _>(self.act)
            .contract_packet::<m![{ OutSlice<WeightElem> } % ({ Po<WeightElem, TrfElem> })]>()
            .contract_time::<m![
                { OutSlice<WeightElem> } / ({ Po<WeightElem, TrfElem> }),
                { TrfRows<TrfElem> }
            ]>()
            .contract_lane::<PktTime<WeightElem, TrfElem>, Lane>(LaneMode::Interleaved)
    }
}

impl<Chips: M, Cluster: M, Slice: M, Lane: M, TrfElem: ActTrfElem, WeightElem: WeightDmElem>
    LaneContract<Chips, Cluster, Slice, m![{ OutSlice<WeightElem> }, { TrfRows<TrfElem> }], Lane>
    for ChannelUnpacked<'_, Chips, Cluster, Slice, Lane, TrfElem, WeightElem>
{
    fn lane<'l>(
        self,
        main: &'l mut TuContext<{ Tu::Main }>,
    ) -> ContractTensor<
        'l,
        { Tu::Main },
        f32,
        Chips,
        Cluster,
        Slice,
        m![{ OutSlice<WeightElem> }, { TrfRows<TrfElem> }],
        Lane,
    >
    where
        Self: 'l,
    {
        type Chunk<E> = Symbol<Unsplit<K<E>, FP8_BYTES>>;
        main.begin(self.weight)
            .fetch::<m![{ OutSlice<WeightElem> }, { K<TrfElem> } / 32], m![{ K<TrfElem> } % 32]>()
            .collect::<m![{ OutSlice<WeightElem> }, { K<TrfElem> } / 32], m![{ K<TrfElem> } % 32]>()
            .contract_outer::<
                m![{ OutSlice<WeightElem> }, { K<TrfElem> } / ({ Chunk<TrfElem> }), { TrfRows<TrfElem> }],
                m![{ K<TrfElem> } % ({ Chunk<TrfElem> })],
                _,
                _,
                _,
            >(self.act)
            .contract_packet::<m![1]>()
            .contract_time::<m![{ OutSlice<WeightElem> }, { TrfRows<TrfElem> }]>()
            .contract_lane::<m![{ OutSlice<WeightElem> }, { TrfRows<TrfElem> }], Lane>(
                LaneMode::Interleaved,
            )
    }
}

impl<Chips: M, Cluster: M, Slice: M, Lane: M, TrfElem: ActTrfElem, WeightElem: WeightDmElem>
    LaneContract<Chips, Cluster, Slice, PktTime<WeightElem, TrfElem>, Lane>
    for TensorPacked<'_, Chips, Cluster, Slice, Lane, TrfElem, WeightElem>
{
    fn lane<'l>(
        self,
        main: &'l mut TuContext<{ Tu::Main }>,
    ) -> ContractTensor<
        'l,
        { Tu::Main },
        f32,
        Chips,
        Cluster,
        Slice,
        PktTime<WeightElem, TrfElem>,
        Lane,
    >
    where
        Self: 'l,
    {
        type Grain<W, E> = Symbol<SplitK<W, E>>;
        type Feed<W, E> = m![
            { OutSlice<W> } / ({ Po<W, E> }),
            { K<E> } / ({ Grain<W, E> }),
            { K<E> } % ({ Grain<W, E> }) / ({ Pk<W, E> })
        ];
        type CollectTime<W, E> = m![
            { Feed<W, E> },
            { OutSlice<W> } % ({ Po<W, E> }) / ({ FPo<W, E> })
        ];
        type CollectPkt<W, E> = m![
            { OutSlice<W> } % ({ FPo<W, E> }),
            { K<E> } % ({ Pk<W, E> })
        ];
        main.begin(self.weight)
            .fetch::<Feed<WeightElem, TrfElem>, m![{ OutSlice<WeightElem> } % ({ Po<WeightElem, TrfElem> }), { K<TrfElem> } % ({ Pk<WeightElem, TrfElem> })]>()
            .collect::<CollectTime<WeightElem, TrfElem>, CollectPkt<WeightElem, TrfElem>>()
            .contract_outer::<
                m![{ Feed<WeightElem, TrfElem> }, { TrfRows<TrfElem> }],
                m![{ OutSlice<WeightElem> } % ({ Po<WeightElem, TrfElem> }), { K<TrfElem> } % ({ Pk<WeightElem, TrfElem> })],
                _,
                _,
                _,
            >(self.act)
            .contract_packet::<m![{ OutSlice<WeightElem> } % ({ Po<WeightElem, TrfElem> })]>()
            .contract_time::<m![{ OutSlice<WeightElem> } / ({ Po<WeightElem, TrfElem> }), { TrfRows<TrfElem> }]>()
            .contract_lane::<PktTime<WeightElem, TrfElem>, Lane>(LaneMode::Interleaved)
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
        check_fp8_geometry::<ActCluster, ActSlice, ScaleSlice, Lane, TrfElem, WeightElem>();
        Layout::check_scales::<ActScale, WeightScaleVrf>();
        const {
            assert!(
                ScaleSlice::MAP
                    .concat(ActScale::MAP)
                    .contains_map(Rows::<TrfElem, Lane>::MAP)
                    && ScaleSlice::MAP
                        .concat(WeightScaleVrf::MAP)
                        .contains_map(OutSlice::<WeightElem>::MAP)
                    && ActScale::MAP.disjoint(OutSlice::<WeightElem>::MAP)
                    && WeightScaleVrf::MAP.disjoint(Rows::<TrfElem, Lane>::MAP),
                "Fp8Channel scale coverage must cover destination rows and output channels"
            );
        }
        let mut out: DmTensor<DstD, Chips, ActCluster, ScaleSlice, DstElem> = DmTensor::new();
        let scales = (weight_scales, act_scales);
        if const { Packet::<WeightElem, TrfElem, FP8_BYTES>::is_packed() } {
            commit_packed::<_, _, _, _, _, _, TrfElem, WeightElem, DstElem, _, _>(
                device,
                ChannelPacked {
                    act: act_codes,
                    weight: codes,
                },
                scales,
                out.view_mut(),
            );
        } else {
            commit_unpacked::<_, _, _, _, _, _, TrfElem, WeightElem, DstElem, _, _>(
                device,
                ChannelUnpacked {
                    act: act_codes,
                    weight: codes,
                },
                scales,
                out.view_mut(),
            );
        }
        // SAFETY: equivalent physical cluster and slice counts; relabels output group axes.
        unsafe { out.reshape() }
    }
}

impl<DstD, Chips, Cluster, Slice, DstSlice, Lane, TrfElem, WeightElem, ScaleElem, DstElem>
    Module<(
        &TrfTensor<f8e4m3, Chips, Cluster, Slice, Lane, TrfElem>,
        &DmTensor<f8e4m3, Chips, Cluster, Slice, WeightElem>,
        &VrfTensor<f32, Chips, Cluster, DstSlice, ScaleElem>,
    )> for Contract<DmTensor<DstD, Chips, Cluster, DstSlice, DstElem>, Direct<Main>>
where
    DstD: ContractScalar,
    Chips: M,
    Cluster: M,
    Slice: ConstMapping,
    DstSlice: ConstMapping,
    Lane: ConstMapping + 'static,
    TrfElem: ActTrfElem,
    WeightElem: WeightDmElem,
    ScaleElem: ConstMapping,
    DstElem: ConstMapping + 'static,
{
    type Output = DmTensor<DstD, Chips, Cluster, DstSlice, DstElem>;

    fn forward(
        &self,
        device: &mut Device,
        (act_codes, weight_codes, scale): (
            &TrfTensor<f8e4m3, Chips, Cluster, Slice, Lane, TrfElem>,
            &DmTensor<f8e4m3, Chips, Cluster, Slice, WeightElem>,
            &VrfTensor<f32, Chips, Cluster, DstSlice, ScaleElem>,
        ),
    ) -> Self::Output {
        check_fp8_geometry::<Cluster, Slice, DstSlice, Lane, TrfElem, WeightElem>();
        const {
            assert!(
                ScaleElem::SIZE * size_of::<f32>() <= VRF_SCALE_LIMIT,
                "Fp8Tensor VRF scale exceeds register cache budget"
            );
            assert!(
                ScaleElem::MAP.disjoint(Rows::<TrfElem, Lane>::MAP),
                "Fp8Tensor scale must be row-invariant"
            );
            assert!(
                Packet::<WeightElem, TrfElem, FP8_BYTES>::is_packed(),
                "Fp8Tensor Contract requires packet-packed (Po, Pk) DM weights"
            );
        }
        let mut out = DmTensor::<DstD, Chips, Cluster, DstSlice, DstElem>::new();
        commit_packed::<_, _, _, _, _, _, TrfElem, WeightElem, DstElem, _, _>(
            device,
            TensorPacked {
                act: act_codes,
                weight: weight_codes.view(),
            },
            scale,
            out.view_mut(),
        );
        out
    }
}

impl<Chips, RowCluster, Cluster, RowGroup, Group, RowSlices, Ring, Lane, RowGroups, Low, Out>
    Module<(
        &TrfTensor<
            f8e4m3,
            Chips,
            RowCluster,
            Pair<RowGroup, RowSlices>,
            Lane,
            StationaryInputs<RowGroups, Low, Ring>,
        >,
        &DmTensor<f8e4m3, Chips, Cluster, Pair<Group, Ring>, Pair<Out, Low>>,
    )>
    for Contract<
        DmTensor<f32, Chips, Cluster, Pair<Group, RowSlices>, Pair<Out, Pair<RowGroups, Lane>>>,
        Switch<Main>,
    >
where
    Chips: M,
    RowCluster: M,
    Cluster: M,
    RowGroup: M + 'static,
    Group: M + 'static,
    RowSlices: M + 'static,
    Ring: M + 'static,
    Lane: ConstMapping + 'static,
    RowGroups: M + 'static,
    Low: M + 'static,
    Out: M + 'static,
{
    type Output =
        DmTensor<f32, Chips, Cluster, Pair<Group, RowSlices>, Pair<Out, Pair<RowGroups, Lane>>>;

    fn forward(
        &self,
        device: &mut Device,
        (rows, codes): (
            &TrfTensor<
                f8e4m3,
                Chips,
                RowCluster,
                Pair<RowGroup, RowSlices>,
                Lane,
                StationaryInputs<RowGroups, Low, Ring>,
            >,
            &DmTensor<f8e4m3, Chips, Cluster, Pair<Group, Ring>, Pair<Out, Low>>,
        ),
    ) -> Self::Output {
        const {
            assert!(
                Lane::SIZE == 8 && RowGroups::SIZE == 2,
                "a flit of weights meets two groups of 8 rows, the multipliers' whole width"
            );
            assert!(
                Lane::SIZE * RowGroups::SIZE * Low::SIZE * Ring::SIZE * FP8_BYTES <= TRF,
                "a slice's rows with all their inputs exceed the register"
            );
            assert!(
                RowCluster::SIZE == Cluster::SIZE
                    && RowGroup::SIZE == Group::SIZE
                    && RowSlices::SIZE == Ring::SIZE,
                "a group's slices hold its weights and its rows alike"
            );
        }
        // SAFETY: as many clusters and groups, a slice's bytes in place.
        let codes = unsafe {
            (codes.view()).reshape::<Chips, RowCluster, Pair<RowGroup, Ring>, Pair<Out, Low>>()
        };
        let sums: DmTensor<
            f32,
            Chips,
            RowCluster,
            Pair<RowGroup, RowSlices>,
            Pair<Out, Pair<RowGroups, Lane>>,
        > = device
            .main
            .begin(codes)
            .fetch::<m![{ Out }, { Low } / 32], m![{ Low } % 32]>()
            .switch::<Pair<RowGroup, RowSlices>, m![{ Out }, { Low } / 32, { Ring }]>(
                SwitchConfig::Broadcast1 {
                    slice1: Ring::SIZE,
                    slice0: 1,
                },
            )
            .collect::<m![{ Out }, { Low } / 32, { Ring }], m![{ Low } % 32]>()
            .contract_outer::<
                m![{ Out }, { Low } / 32, { Ring } / 2, { RowGroups }],
                m![{ Ring } % 2, { Low } % 32],
                _,
                _,
                _,
            >(rows)
            .contract_packet::<m![1]>()
            .contract_time::<m![{ Out }, { RowGroups }]>()
            .contract_lane::<m![{ Out }, { RowGroups }], Lane>(LaneMode::Interleaved)
            .commit_trim::<Lane>()
            .commit();
        // SAFETY: as many clusters and groups, under the names their weights have.
        unsafe { sums.reshape() }
    }
}

impl<
    Chips,
    Cluster,
    Slice,
    ScaleCluster,
    ScaleSlice,
    RowScale,
    OutScale,
    Out,
    RowGroups,
    Lane,
    Slots,
    Elem,
>
    Module<(
        DmTensor<bf16, Chips, Cluster, Slice, Pair<Slots, Elem>>,
        usize,
        (
            &Sums<Chips, Cluster, Slice, Out, RowGroups, Lane>,
            &VrfTensor<f32, Chips, ScaleCluster, ScaleSlice, RowScale>,
            &VrfTensor<f32, Chips, ScaleCluster, ScaleSlice, OutScale>,
        ),
    )> for Descale<DmTensor<bf16, Chips, Cluster, Slice, Pair<Slots, Elem>>>
where
    Chips: M,
    Cluster: M,
    Slice: M,
    ScaleCluster: M,
    ScaleSlice: M,
    RowScale: M,
    OutScale: M,
    Out: M + 'static,
    RowGroups: M + 'static,
    Lane: M + 'static,
    Slots: M + 'static,
    Elem: M + 'static,
{
    type Output = DmTensor<bf16, Chips, Cluster, Slice, Pair<Slots, Elem>>;

    fn forward(
        &self,
        device: &mut Device,
        (mut dst, slot, (sums, rows, outputs)): (
            DmTensor<bf16, Chips, Cluster, Slice, Pair<Slots, Elem>>,
            usize,
            (
                &Sums<Chips, Cluster, Slice, Out, RowGroups, Lane>,
                &VrfTensor<f32, Chips, ScaleCluster, ScaleSlice, RowScale>,
                &VrfTensor<f32, Chips, ScaleCluster, ScaleSlice, OutScale>,
            ),
        ),
    ) -> Self::Output {
        const {
            assert!(
                Cluster::SIZE == ScaleCluster::SIZE && Slice::SIZE == ScaleSlice::SIZE,
                "sums and their scales lie on the same slices"
            );
        }
        // SAFETY: as many clusters and slices, under the names the scales have.
        let (sums, places) = unsafe {
            (
                (sums.view()).reshape::<Chips, ScaleCluster, ScaleSlice, Pair<m![{ Out }, { RowGroups }], Lane>>(),
                (dst.view_mut()).reshape::<Chips, ScaleCluster, ScaleSlice, Pair<Slots, Elem>>(),
            )
        };
        let place = places.tile::<Slots, 1, m![1 #{!} ({ Symbol<SizeOf<Slots>> }), { Elem }]>(slot);
        let scaled = (outputs, rows)
            .scale_raw::<{ Tu::Sub }, m![{ Out }, { RowGroups }], Lane>(&mut device.sub, sums);
        scaled
            .cast::<bf16, m![{ Lane } # 16]>()
            .transpose::<m![{ Out } / 4, { RowGroups }, { Lane }], m![{ Out } % 4 # 16]>()
            .commit_trim::<m![{ Out } % 4]>()
            .commit_view(place);
        dst
    }
}

impl<
    Chips,
    Cluster,
    Slice,
    ScaleCluster,
    ScaleSlice,
    RowScale,
    OutScale,
    Out,
    RowGroups,
    Lane,
    Elem,
>
    Module<(
        &Sums<Chips, Cluster, Slice, Out, RowGroups, Lane>,
        &VrfTensor<f32, Chips, ScaleCluster, ScaleSlice, RowScale>,
        &VrfTensor<f32, Chips, ScaleCluster, ScaleSlice, OutScale>,
    )> for Descale<DmTensor<bf16, Chips, Cluster, Slice, Elem>>
where
    Chips: M,
    Cluster: M,
    Slice: M,
    ScaleCluster: M,
    ScaleSlice: M,
    RowScale: M,
    OutScale: M,
    Out: M + 'static,
    RowGroups: M + 'static,
    Lane: M + 'static,
    Elem: M + 'static,
{
    type Output = DmTensor<bf16, Chips, Cluster, Slice, Elem>;

    fn forward(
        &self,
        device: &mut Device,
        scaled: (
            &Sums<Chips, Cluster, Slice, Out, RowGroups, Lane>,
            &VrfTensor<f32, Chips, ScaleCluster, ScaleSlice, RowScale>,
            &VrfTensor<f32, Chips, ScaleCluster, ScaleSlice, OutScale>,
        ),
    ) -> Self::Output {
        type Slot<X, C, S, E> = DmTensor<bf16, X, C, S, Pair<m![1], E>>;
        let values = Descale::<Slot<Chips, Cluster, Slice, Elem>>::new().forward(
            device,
            (Slot::<Chips, Cluster, Slice, Elem>::new(), 0, scaled),
        );
        // SAFETY: one slot is the whole.
        unsafe { values.reshape() }
    }
}

fn check_fp8_geometry<Cluster, Slice, DstSlice, Lane, TrfElem, WeightElem>()
where
    Cluster: M,
    Slice: ConstMapping,
    DstSlice: ConstMapping,
    Lane: ConstMapping + 'static,
    TrfElem: ActTrfElem,
    WeightElem: WeightDmElem,
{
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
}

fn commit_scaled<DstD, Chips, Cluster, Slice, DstSlice, Time, ReducedTime, Lane, DstElem, C, S>(
    device: &mut Device,
    contract: C,
    scales: S,
    dst: DmTensorViewMut<'_, DstD, Chips, Cluster, DstSlice, DstElem>,
) where
    DstD: ContractScalar,
    Chips: M,
    Cluster: M,
    Slice: ConstMapping,
    DstSlice: ConstMapping,
    Time: M,
    ReducedTime: M,
    Lane: M,
    DstElem: M,
    C: LaneContract<Chips, Cluster, Slice, Time, Lane>,
    S: Scales<Chips, Cluster, DstSlice>,
{
    if const { Slice::MAP.eq(DstSlice::MAP) } {
        let mut raw: DmTensor<f32, Chips, Cluster, DstSlice, m![{ Time }, { Lane }]> =
            DmTensor::new();
        f32::write_view(contract.lane(&mut device.main), raw.view_mut());
        DstD::write_view(scales.scale_raw(&mut device.main, raw.view()), dst);
    } else {
        DstD::write_view(
            scales.scale_reduced::<_, _, ReducedTime, _>(contract.lane(&mut device.main)),
            dst,
        );
    }
}

fn commit_scaled_transposed<
    DstD,
    Chips,
    Cluster,
    Slice,
    DstSlice,
    Time,
    ReducedTime,
    Lane,
    Outer,
    Inner,
    DstElem,
    C,
    S,
>(
    device: &mut Device,
    contract: C,
    scales: S,
    dst: DmTensorViewMut<'_, DstD, Chips, Cluster, DstSlice, DstElem>,
) where
    DstD: ContractScalar,
    Chips: M,
    Cluster: M,
    Slice: ConstMapping,
    DstSlice: ConstMapping,
    Time: M,
    ReducedTime: M,
    Lane: M,
    Outer: M,
    Inner: M,
    DstElem: M,
    C: LaneContract<Chips, Cluster, Slice, Time, Lane>,
    S: Scales<Chips, Cluster, DstSlice>,
{
    if const { Slice::MAP.eq(DstSlice::MAP) } {
        let mut raw: DmTensor<f32, Chips, Cluster, DstSlice, m![{ Time }, { Lane }]> =
            DmTensor::new();
        f32::write_view(contract.lane(&mut device.main), raw.view_mut());
        DstD::commit_transposed::<_, _, _, _, _, _, _, Outer, Inner, _>(
            scales.scale_raw(&mut device.main, raw.view()),
            dst,
        );
    } else {
        DstD::commit_transposed::<_, _, _, _, _, _, _, Outer, Inner, _>(
            scales.scale_reduced::<_, _, ReducedTime, _>(contract.lane(&mut device.main)),
            dst,
        );
    }
}

fn commit_packed<DstD, Chips, Cluster, Slice, DstSlice, Lane, TrfElem, WeightElem, DstElem, C, S>(
    device: &mut Device,
    contract: C,
    scales: S,
    dst: DmTensorViewMut<'_, DstD, Chips, Cluster, DstSlice, DstElem>,
) where
    DstD: ContractScalar,
    Chips: M,
    Cluster: M,
    Slice: ConstMapping,
    DstSlice: ConstMapping,
    Lane: ConstMapping + 'static,
    TrfElem: ActTrfElem,
    WeightElem: WeightDmElem,
    DstElem: ConstMapping + 'static,
    C: LaneContract<Chips, Cluster, Slice, PktTime<WeightElem, TrfElem>, Lane>,
    S: Scales<Chips, Cluster, DstSlice>,
{
    type O<W> = OutSlice<W>;
    let packed_dst = const {
        Layout::packed_act::<O<WeightElem>, TrfRows<TrfElem>, Lane, DstElem>(
            Packet::<WeightElem, TrfElem, FP8_BYTES>::resolve().0,
        )
    };
    if !packed_dst {
        Layout::check_scatter::<O<WeightElem>, Rows<TrfElem, Lane>, Lane, DstElem>();
    }
    let out_major = const { Layout::act_out_major::<Lane, DstElem>() };
    if packed_dst {
        type PackedRed<D, L> = m![{ D } / ({ Symbol<SizeOf<L>> })];
        commit_scaled::<_, _, _, _, _, _, PackedRed<DstElem, Lane>, _, _, _, _>(
            device, contract, scales, dst,
        );
    } else if out_major && const { DstTrfCol::<O<WeightElem>, Lane, DstElem>::SIZE == 1 } {
        type ColRed1<W, E, L, D> = m![
            { DstOutCol<O<W>, L, D> } / ({ Po<W, E> }),
            { DstOutCol<O<W>, L, D> } % ({ Po<W, E> })
        ];
        commit_scaled::<_, _, _, _, _, _, ColRed1<WeightElem, TrfElem, Lane, DstElem>, _, _, _, _>(
            device, contract, scales, dst,
        );
    } else if out_major {
        type ColRed<W, E, L, D> = m![
            { DstOutCol<O<W>, L, D> } / ({ Po<W, E> }),
            { DstTrfCol<O<W>, L, D> },
            { DstOutCol<O<W>, L, D> } % ({ Po<W, E> })
        ];
        let mut tmp: DmTensor<
            DstD,
            Chips,
            Cluster,
            DstSlice,
            m![{ ColRed<WeightElem, TrfElem, Lane, DstElem> }, { Lane }],
        > = DmTensor::new();
        commit_scaled::<_, _, _, _, _, _, ColRed<WeightElem, TrfElem, Lane, DstElem>, _, _, _, _>(
            device,
            contract,
            scales,
            tmp.view_mut(),
        );
        Stage::reorder_major::<
            DstD,
            _,
            _,
            _,
            DstOutCol<O<WeightElem>, Lane, DstElem>,
            DstTrfCol<O<WeightElem>, Lane, DstElem>,
            Lane,
            _,
            _,
        >(device, tmp.view(), dst);
    } else if const { Layout::scatter_transpose::<DstD, O<WeightElem>, Lane, DstElem>(true) } {
        type RowRed<W, E, L, D> = m![
            { DstOutRow<O<W>, L, D> } / ({ Po<W, E> }),
            { DstTrfRow<O<W>, L, D> },
            { DstOutRow<O<W>, L, D> } % ({ Po<W, E> })
        ];
        let mut tmp: DmTensor<
            DstD,
            Chips,
            Cluster,
            DstSlice,
            m![{ RowRed<WeightElem, TrfElem, Lane, DstElem> }, { Lane }],
        > = DmTensor::new();
        commit_scaled::<_, _, _, _, _, _, RowRed<WeightElem, TrfElem, Lane, DstElem>, _, _, _, _>(
            device,
            contract,
            scales,
            tmp.view_mut(),
        );
        DstD::transpose_dm::<
            _,
            _,
            _,
            DstOutRow<O<WeightElem>, Lane, DstElem>,
            DstTrfRow<O<WeightElem>, Lane, DstElem>,
            Lane,
            _,
            _,
        >(device, tmp.view(), dst);
    } else {
        type RowRed1<W, E, L, D> = m![
            { DstOutRow<O<W>, L, D> } / ({ Po<W, E> }),
            { DstOutRow<O<W>, L, D> } % ({ Po<W, E> })
        ];
        commit_scaled_transposed::<
            _,
            _,
            _,
            _,
            _,
            _,
            RowRed1<WeightElem, TrfElem, Lane, DstElem>,
            _,
            DstOutRow<O<WeightElem>, Lane, DstElem>,
            m![1],
            _,
            _,
            _,
        >(device, contract, scales, dst);
    }
}

fn commit_unpacked<
    DstD,
    Chips,
    Cluster,
    Slice,
    DstSlice,
    Lane,
    TrfElem,
    WeightElem,
    DstElem,
    C,
    S,
>(
    device: &mut Device,
    contract: C,
    scales: S,
    dst: DmTensorViewMut<'_, DstD, Chips, Cluster, DstSlice, DstElem>,
) where
    DstD: ContractScalar,
    Chips: M,
    Cluster: M,
    Slice: ConstMapping,
    DstSlice: ConstMapping,
    Lane: ConstMapping + 'static,
    TrfElem: ActTrfElem,
    WeightElem: WeightDmElem,
    DstElem: ConstMapping + 'static,
    C: LaneContract<
            Chips,
            Cluster,
            Slice,
            m![{ OutSlice<WeightElem> }, { TrfRows<TrfElem> }],
            Lane,
        >,
    S: Scales<Chips, Cluster, DstSlice>,
{
    type O<W> = OutSlice<W>;
    type RowPair<W, L, D> = m![{ DstOutRow<O<W>, L, D> }, { DstTrfRow<O<W>, L, D> }];
    type ColPair<W, L, D> = m![{ DstOutCol<O<W>, L, D> }, { DstTrfCol<O<W>, L, D> }];
    Layout::check_scatter::<O<WeightElem>, Rows<TrfElem, Lane>, Lane, DstElem>();
    if const { Layout::scatter_transpose::<DstD, O<WeightElem>, Lane, DstElem>(false) } {
        let mut tmp: DmTensor<
            DstD,
            Chips,
            Cluster,
            DstSlice,
            m![{ RowPair<WeightElem, Lane, DstElem> }, { Lane }],
        > = DmTensor::new();
        commit_scaled::<_, _, _, _, _, _, RowPair<WeightElem, Lane, DstElem>, _, _, _, _>(
            device,
            contract,
            scales,
            tmp.view_mut(),
        );
        DstD::transpose_dm::<
            _,
            _,
            _,
            DstOutRow<O<WeightElem>, Lane, DstElem>,
            DstTrfRow<O<WeightElem>, Lane, DstElem>,
            Lane,
            _,
            _,
        >(device, tmp.view(), dst);
    } else if const { Layout::act_out_major::<Lane, DstElem>() } {
        if const { DstTrfCol::<O<WeightElem>, Lane, DstElem>::SIZE == 1 } {
            commit_scaled::<_, _, _, _, _, _, DstOutCol<O<WeightElem>, Lane, DstElem>, _, _, _, _>(
                device, contract, scales, dst,
            );
        } else {
            commit_scaled::<_, _, _, _, _, _, ColPair<WeightElem, Lane, DstElem>, _, _, _, _>(
                device, contract, scales, dst,
            );
        }
    } else if const { DstTrfRow::<O<WeightElem>, Lane, DstElem>::SIZE == 1 } {
        commit_scaled_transposed::<
            _,
            _,
            _,
            _,
            _,
            _,
            DstOutRow<O<WeightElem>, Lane, DstElem>,
            _,
            DstOutRow<O<WeightElem>, Lane, DstElem>,
            m![1],
            _,
            _,
            _,
        >(device, contract, scales, dst);
    } else {
        commit_scaled_transposed::<
            _,
            _,
            _,
            _,
            _,
            _,
            RowPair<WeightElem, Lane, DstElem>,
            _,
            DstOutRow<O<WeightElem>, Lane, DstElem>,
            DstTrfRow<O<WeightElem>, Lane, DstElem>,
            _,
            _,
            _,
        >(device, contract, scales, dst);
    }
}
