//! Contractions of FP8 codes: a tensor or channel scale after the sums, and rows that stay while the
//! weights pass the switch, whose sums stay unscaled.

use furiosa_opt_std::prelude::*;

use commit::commit_packed;
use lanes::{Feed, Operands, Scales};
use unpacked::commit_unpacked;

use super::layout::{self, FetchPo, Packet, PacketKStep, PacketPk, PacketPo};
use super::{Contract, Operand, VRF_SCALE_LIMIT};
use crate::primitives::Command;
use crate::primitives::hardware::engine::{TRF, Transport};
use crate::primitives::hardware::layout::ConstMapping;
use crate::primitives::hardware::ve::Stored;
use crate::tensor::quantization::{Quantization, Scaled};

mod commit;
mod lanes;
mod unpacked;

const FP8_BYTES: usize = 1;
const FP8_CHUNK: usize = 64;

type TrfRows<E> = <E as Operand>::Rows;
type K<E> = <E as Operand>::K;
type Rows<E, L> = m![{ TrfRows<E> }, { L }];
type OutSlice<W> = <W as Operand<true>>::Rows;
type Po<W, E> = Symbol<PacketPo<W, E, FP8_BYTES>>;
type Pk<W, E> = Symbol<PacketPk<W, E, FP8_BYTES>>;
type FPo<W, E> = Symbol<FetchPo<W, E, FP8_BYTES>>;
type KStep<W, E> = Symbol<PacketKStep<W, E, FP8_BYTES>>;
type PktTime<W, E> = m![
    { OutSlice<W> } / ({ Po<W, E> }),
    { TrfRows<E> },
    { OutSlice<W> } % ({ Po<W, E> })
];

type Unpacked<W, E> = m![{ OutSlice<W> }, { TrfRows<E> }];

/// All inputs of a slice's rows: a ring's slices hold `Low` of them each.
type StationaryInputs<RowGroups, Low, Ring> =
    Pair<RowGroups, m![{ Low } / 32, { Ring }, { Low } % 32]>;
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
    Command<(
        &TrfTensor<f8e4m3, Chips, ActCluster, ActSlice, Lane, TrfElem>,
        &VrfTensor<f32, Chips, ActCluster, ScaleSlice, ActScale>,
        &Scaled<
            DmTensor<f8e4m3, Chips, WCluster, WSlice, WeightElem>,
            DmTensor<f32, Chips, WCluster, WeightScaleSlice, WeightScaleDm>,
            { Quantization::Fp8Channel },
        >,
        &VrfTensor<f32, Chips, ActCluster, ScaleSlice, WeightScaleVrf>,
    )> for Contract<DmTensor<DstD, Chips, DstCluster, DstSlice, DstElem>>
where
    DstD: Stored<Lane = f32>,
    Chips: M,
    ActCluster: M,
    ActSlice: ConstMapping,
    ScaleSlice: ConstMapping,
    WCluster: M,
    WSlice: M,
    DstCluster: M,
    DstSlice: M,
    Lane: ConstMapping + 'static,
    TrfElem: Operand,
    ActScale: ConstMapping,
    WeightElem: Operand<true>,
    WeightScaleSlice: M,
    WeightScaleDm: M,
    WeightScaleVrf: ConstMapping,
    DstElem: ConstMapping + 'static,
{
    type Output = DmTensor<DstD, Chips, DstCluster, DstSlice, DstElem>;

    fn execute(
        self,
        device: &mut Device,
        (act_codes, act_scales, weight, weight_scales): (
            &TrfTensor<f8e4m3, Chips, ActCluster, ActSlice, Lane, TrfElem>,
            &VrfTensor<f32, Chips, ActCluster, ScaleSlice, ActScale>,
            &Scaled<
                DmTensor<f8e4m3, Chips, WCluster, WSlice, WeightElem>,
                DmTensor<f32, Chips, WCluster, WeightScaleSlice, WeightScaleDm>,
                { Quantization::Fp8Channel },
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
        layout::check_scales::<ActScale, WeightScaleVrf>();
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
        let scales = Scales {
            weight: weight_scales,
            act: Some(act_scales),
        };
        if const { Packet::<WeightElem, TrfElem, FP8_BYTES>::is_packed() } {
            commit_packed::<_, _, _, _, _, _, TrfElem, WeightElem, DstElem, _, _, _>(
                device,
                Operands::<{ Feed::Packets }, _, _, _, _, _, _> {
                    act: act_codes,
                    weight: codes,
                },
                scales,
                out.view_mut(),
            );
        } else {
            commit_unpacked::<_, _, _, _, _, _, TrfElem, WeightElem, DstElem, _, _, _>(
                device,
                Operands::<{ Feed::Rows }, _, _, _, _, _, _> {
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
    Command<(
        &TrfTensor<f8e4m3, Chips, Cluster, Slice, Lane, TrfElem>,
        &DmTensor<f8e4m3, Chips, Cluster, Slice, WeightElem>,
        &VrfTensor<f32, Chips, Cluster, DstSlice, ScaleElem>,
    )> for Contract<DmTensor<DstD, Chips, Cluster, DstSlice, DstElem>>
where
    DstD: Stored<Lane = f32>,
    Chips: M,
    Cluster: M,
    Slice: ConstMapping,
    DstSlice: ConstMapping,
    Lane: ConstMapping + 'static,
    TrfElem: Operand,
    WeightElem: Operand<true>,
    ScaleElem: ConstMapping,
    DstElem: ConstMapping + 'static,
{
    type Output = DmTensor<DstD, Chips, Cluster, DstSlice, DstElem>;

    fn execute(
        self,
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
        commit_packed::<_, _, _, _, _, _, TrfElem, WeightElem, DstElem, _, _, _>(
            device,
            Operands::<{ Feed::Grains }, _, _, _, _, _, _> {
                act: act_codes,
                weight: weight_codes.view(),
            },
            Scales::<_, _, _, _, m![1]> {
                weight: scale,
                act: None,
            },
            out.view_mut(),
        );
        out
    }
}

impl<Chips, RowCluster, Cluster, RowGroup, Group, RowSlices, Ring, Lane, RowGroups, Low, Out>
    Command<(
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
        { Transport::Switch(Tu::Main) },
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

    fn execute(
        self,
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

fn check_fp8_geometry<Cluster, Slice, DstSlice, Lane, TrfElem, WeightElem>()
where
    Cluster: M,
    Slice: ConstMapping,
    DstSlice: ConstMapping,
    Lane: ConstMapping + 'static,
    TrfElem: Operand,
    WeightElem: Operand<true>,
{
    Packet::<WeightElem, TrfElem, FP8_BYTES>::check::<Lane>();
    layout::check_step::<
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
