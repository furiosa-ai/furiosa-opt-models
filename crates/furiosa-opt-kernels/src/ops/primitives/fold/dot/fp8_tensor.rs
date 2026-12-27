//! Static per-tensor / single-scale FP8 Act-in-TRF (`Direct<Main>`) contraction reusing
//! [`ActTrfElem`], [`WeightDmElem`], and [`ContractScalar`] with one VE `MulF` pass.

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use super::layout::{
    ActDstOut, ActDstRows, FetchPo, Layout, Packet, PacketKStep, PacketPk, PacketPo, Stage,
};
use super::{ActTrfElem, Contract, ContractScalar, WeightDmElem};
use crate::Module;
use crate::ops::primitives::method::{Direct, Main};
use crate::tensor::map::{ConstMapping, SizeOf};

const FP8_BYTES: usize = 1;
const FP8_CHUNK: usize = 64;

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
        let mut out = DmTensor::<DstD, Chips, Cluster, DstSlice, DstElem>::new();
        tensor_direct_into::<_, _, _, _, _, _, _, _, _, DstElem, DstElem>(
            device,
            act_codes,
            weight_codes.view(),
            scale,
            out.view_mut(),
        );
        out
    }
}

fn tensor_direct_into<
    DstD,
    Chips,
    Cluster,
    Slice,
    DstSlice,
    Lane,
    TrfElem,
    WeightElem,
    ScaleElem,
    DstElem,
    DstOutElem,
>(
    device: &mut Device,
    act_codes: &TrfTensor<f8e4m3, Chips, Cluster, Slice, Lane, TrfElem>,
    weight_codes: DmTensorView<'_, f8e4m3, Chips, Cluster, Slice, WeightElem>,
    scale: &VrfTensor<f32, Chips, Cluster, DstSlice, ScaleElem>,
    dst: DmTensorViewMut<'_, DstD, Chips, Cluster, DstSlice, DstOutElem>,
) where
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
    DstOutElem: M,
{
    type TrfRows<E> = <E as ActTrfElem>::TrfRows;
    type K<E> = <E as ActTrfElem>::K;
    type Rows<E, L> = m![{ TrfRows<E> }, { L }];
    type OutSlice<W> = <W as WeightDmElem>::Out;
    type Po<W, E> = Symbol<PacketPo<W, E, FP8_BYTES>>;
    type Pk<W, E> = Symbol<PacketPk<W, E, FP8_BYTES>>;
    type FPo<W, E> = Symbol<FetchPo<W, E, FP8_BYTES>>;
    type KStep<W, E> = Symbol<PacketKStep<W, E, FP8_BYTES>>;
    type Grain<W, E> = Symbol<SplitK<W, E>>;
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
    const {
        assert!(
            ScaleElem::SIZE * size_of::<f32>() <= super::VRF_SCALE_LIMIT,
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

    let packed_dst = const {
        Layout::packed_act::<OutSlice<WeightElem>, TrfRows<TrfElem>, Lane, DstElem>(
            Packet::<WeightElem, TrfElem, FP8_BYTES>::resolve().0,
        )
    };
    if !packed_dst {
        Layout::check_scatter::<OutSlice<WeightElem>, Rows<TrfElem, Lane>, Lane, DstElem>();
    }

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

    let lane = device
        .main
        .begin(weight_codes)
        .fetch::<Feed<WeightElem, TrfElem>, m![{ OutSlice<WeightElem> } % ({ Po<WeightElem, TrfElem> }), { K<TrfElem> } % ({ Pk<WeightElem, TrfElem> })]>()
        .collect::<CollectTime<WeightElem, TrfElem>, CollectPkt<WeightElem, TrfElem>>()
        .contract_outer::<
            m![{ Feed<WeightElem, TrfElem> }, { TrfRows<TrfElem> }],
            m![{ OutSlice<WeightElem> } % ({ Po<WeightElem, TrfElem> }), { K<TrfElem> } % ({ Pk<WeightElem, TrfElem> })],
            _,
            _,
            _,
        >(act_codes)
        .contract_packet::<m![{ OutSlice<WeightElem> } % ({ Po<WeightElem, TrfElem> })]>()
        .contract_time::<m![{ OutSlice<WeightElem> } / ({ Po<WeightElem, TrfElem> }), { TrfRows<TrfElem> }]>()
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
            scale_raw_view(&mut device.main, raw.view(), scale, dst);
        } else {
            type PackedRed<D, L> = m![{ D } / ({ Symbol<SizeOf<L>> })];
            scale_reduced_view::<_, _, _, _, _, _, PackedRed<DstElem, Lane>, _, _, _>(
                lane, scale, dst,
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
            scale_raw_view(&mut device.main, raw.view(), scale, dst);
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
            >(lane, scale, dst);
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
            scale_raw_view(&mut device.main, raw.view(), scale, tmp.view_mut());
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
            >(lane, scale, tmp.view_mut());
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
            scale_raw_view(&mut device.main, raw.view(), scale, tmp.view_mut());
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
            >(lane, scale, tmp.view_mut());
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
        scale_raw_transposed::<_, _, _, _, _, _, _, DstOutRow<WeightElem, Lane, DstElem>, m![1], _>(
            &mut device.main,
            raw.view(),
            scale,
            dst,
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
            DstOutRow<WeightElem, Lane, DstElem>,
            m![1],
            _,
        >(lane, scale, dst);
    }
}

fn scale_raw_view<DstD, Chips, Cluster, DstSlice, Time, Lane, Scale, DstElem>(
    main: &mut TuContext<{ Tu::Main }>,
    raw: DmTensorView<'_, f32, Chips, Cluster, DstSlice, m![{ Time }, { Lane }]>,
    scale: &VrfTensor<f32, Chips, Cluster, DstSlice, Scale>,
    dst: DmTensorViewMut<'_, DstD, Chips, Cluster, DstSlice, DstElem>,
) where
    DstD: ContractScalar,
    Chips: M,
    Cluster: M,
    DstSlice: M,
    Time: M,
    Lane: M,
    Scale: M,
    DstElem: M,
{
    let scaled = main
        .begin(raw)
        .fetch::<Time, Lane>()
        .collect::<Time, Lane>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![{ Time }, { Lane } / 4], m![{ Lane } % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), scale)
        .vector_widen_concat::<Time, Lane>()
        .vector_final();
    DstD::commit_view(scaled, dst);
}

fn scale_raw_transposed<DstD, Chips, Cluster, DstSlice, Time, Lane, Scale, Outer, Inner, DstElem>(
    main: &mut TuContext<{ Tu::Main }>,
    raw: DmTensorView<'_, f32, Chips, Cluster, DstSlice, m![{ Time }, { Lane }]>,
    scale: &VrfTensor<f32, Chips, Cluster, DstSlice, Scale>,
    dst: DmTensorViewMut<'_, DstD, Chips, Cluster, DstSlice, DstElem>,
) where
    DstD: ContractScalar,
    Chips: M,
    Cluster: M,
    DstSlice: M,
    Time: M,
    Lane: M,
    Scale: M,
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
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), scale)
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
    Scale,
    DstElem,
>(
    lane: ContractTensor<'_, { Tu::Main }, f32, Chips, Cluster, Slice, Time, Lane>,
    scale: &VrfTensor<f32, Chips, Cluster, DstSlice, Scale>,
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
    Scale: M,
    DstElem: M,
{
    let scaled = lane
        .vector_init()
        .vector_inter_slice_reduce::<DstSlice, ReducedTime>(InterSliceReduceOpF32::Add)
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![{ ReducedTime }, { Lane } / 4], m![{ Lane } % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), scale)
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
    Scale,
    Outer,
    Inner,
    DstElem,
>(
    lane: ContractTensor<'_, { Tu::Main }, f32, Chips, Cluster, Slice, Time, Lane>,
    scale: &VrfTensor<f32, Chips, Cluster, DstSlice, Scale>,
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
    Scale: M,
    Outer: M,
    Inner: M,
    DstElem: M,
{
    let scaled = lane
        .vector_init()
        .vector_inter_slice_reduce::<DstSlice, ReducedTime>(InterSliceReduceOpF32::Add)
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![{ ReducedTime }, { Lane } / 4], m![{ Lane } % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), scale)
        .vector_widen_concat::<ReducedTime, Lane>()
        .vector_final();
    DstD::commit_transposed::<_, _, _, _, _, _, _, Outer, Inner, _>(scaled, dst);
}
