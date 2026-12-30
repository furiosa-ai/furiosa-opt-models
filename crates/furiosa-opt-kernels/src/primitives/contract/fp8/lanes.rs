//! The contraction of FP8 codes in each layout of a weight, and the scales of its sums.

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use super::{FP8_BYTES, FPo, K, OutSlice, Pk, Po, TrfRows};
use crate::primitives::contract::layout::{Packet, Unsplit};
use crate::primitives::contract::{DPE_CHUNK_BYTES, Operand};

#[derive(Clone, Debug)]
struct SplitK<W, T>(PhantomData<fn() -> (W, T)>);

impl<W: Operand<true>, T: Operand> AxisName for SplitK<W, T> {
    const NAME: Ident = Ident::new("SplitK");
    const SIZE: usize = {
        let pk = Packet::<W, T, FP8_BYTES>::resolve().1;
        if T::SPLIT > pk && T::SPLIT.is_multiple_of(pk) {
            T::SPLIT
        } else {
            pk
        }
    };
}

/// How the codes of a weight stream: in packets of several outputs, an output's row at a time, or in
/// packets fetched in the grain that the rows in registers are split by.
#[derive(Clone, Copy, Debug, PartialEq, Eq, core::marker::ConstParamTy)]
pub(super) enum Feed {
    Grains,
    Packets,
    Rows,
}

/// Rows in registers, and the weight that streams against them.
pub(super) struct Operands<
    'a,
    const FEED: Feed,
    Chips: M,
    Cluster: M,
    Slice: M,
    Lane: M,
    TrfElem: M,
    WeightElem: M,
> {
    pub(super) act: &'a TrfTensor<f8e4m3, Chips, Cluster, Slice, Lane, TrfElem>,
    pub(super) weight: DmTensorView<'a, f8e4m3, Chips, Cluster, Slice, WeightElem>,
}

type ScaleStream<
    'l,
    const T: Tu,
    Stage,
    Chips,
    Cluster,
    Slice,
    Time,
    Lane,
    const ORDER: stage::VeOrder,
> = VectorTensor<
    'l,
    T,
    Stage,
    f32,
    Chips,
    Cluster,
    Slice,
    Time,
    Lane,
    Fresh,
    ORDER,
    stage::Standalone,
    { stage::Way::Way4 },
>;

/// The scales of a contraction's sums in registers: those of the weights, and those of the rows where
/// the weights' are not theirs too.
pub(super) struct Scales<'a, Chips: M, Cluster: M, Slice: M, Weight: M, Act: M> {
    pub(super) weight: &'a VrfTensor<f32, Chips, Cluster, Slice, Weight>,
    pub(super) act: Option<&'a VrfTensor<f32, Chips, Cluster, Slice, Act>>,
}

impl<Chips: M, Cluster: M, DstSlice: M, Weight: M, Act: M>
    Scales<'_, Chips, Cluster, DstSlice, Weight, Act>
{
    pub(super) fn scale_raw<'l, const T: Tu, Time: M, Lane: M>(
        self,
        tu: &'l mut TuContext<T>,
        raw: DmTensorView<'l, f32, Chips, Cluster, DstSlice, m![{ Time }, { Lane }]>,
    ) -> VectorFinalTensor<'l, T, f32, Chips, Cluster, DstSlice, Time, Lane> {
        let narrow = tu
            .begin(raw)
            .fetch::<Time, Lane>()
            .collect::<Time, Lane>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![{ Time }, { Lane } / 4], m![{ Lane } % 4]>();
        self.mul_scales(narrow)
            .vector_widen_concat::<Time, Lane>()
            .vector_final()
    }

    pub(super) fn scale_reduced<'l, Slice: M, Time: M, ReducedTime: M, Lane: M>(
        self,
        lane: ContractTensor<'l, { Tu::Main }, f32, Chips, Cluster, Slice, Time, Lane>,
    ) -> VectorFinalTensor<'l, { Tu::Main }, f32, Chips, Cluster, DstSlice, ReducedTime, Lane> {
        let narrow = lane
            .vector_init()
            .vector_inter_slice_reduce::<DstSlice, ReducedTime>(InterSliceReduceOpF32::Add)
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![{ ReducedTime }, { Lane } / 4], m![{ Lane } % 4]>();
        self.mul_scales(narrow)
            .vector_widen_concat::<ReducedTime, Lane>()
            .vector_final()
    }

    fn mul_scales<'l, const T: Tu, Time: M, Lane: M, const ORDER: stage::VeOrder>(
        self,
        stream: ScaleStream<'l, T, stage::Narrow, Chips, Cluster, DstSlice, Time, Lane, ORDER>,
    ) -> ScaleStream<'l, T, stage::Fp, Chips, Cluster, DstSlice, Time, Lane, ORDER> {
        let scaled = stream.vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), self.weight);
        match self.act {
            Some(act) => scaled.vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), act),
            None => scaled,
        }
    }
}

impl<
    const FEED: Feed,
    Chips: M,
    Cluster: M,
    Slice: M,
    Lane: M,
    TrfElem: Operand,
    WeightElem: Operand<true>,
> Operands<'_, FEED, Chips, Cluster, Slice, Lane, TrfElem, WeightElem>
{
    /// The sums of the products, which leave the lanes in `Time`.
    pub(super) fn lane<'l, Time: M>(
        self,
        main: &'l mut TuContext<{ Tu::Main }>,
    ) -> ContractTensor<'l, { Tu::Main }, f32, Chips, Cluster, Slice, Time, Lane>
    where
        Self: 'l,
    {
        if const { matches!(FEED, Feed::Packets) } {
            self.packets(main)
        } else if const { matches!(FEED, Feed::Rows) } {
            self.rows(main)
        } else {
            self.grains(main)
        }
    }

    fn packets<'l, Time: M>(
        self,
        main: &'l mut TuContext<{ Tu::Main }>,
    ) -> ContractTensor<'l, { Tu::Main }, f32, Chips, Cluster, Slice, Time, Lane>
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
            .contract_lane::<Time, Lane>(LaneMode::Interleaved)
    }

    fn rows<'l, Sums: M>(
        self,
        main: &'l mut TuContext<{ Tu::Main }>,
    ) -> ContractTensor<'l, { Tu::Main }, f32, Chips, Cluster, Slice, Sums, Lane>
    where
        Self: 'l,
    {
        type Chunk<E> = Symbol<Unsplit<K<E>, DPE_CHUNK_BYTES>>;
        type Flit<E> = Symbol<Unsplit<K<E>, { DPE_CHUNK_BYTES / 2 }>>;
        type Time<W, E> = m![{ OutSlice<W> }, { K<E> } / ({ Flit<E> })];
        type Packet<E> = m![{ K<E> } % ({ Flit<E> }) # 32];
        main.begin(self.weight)
            .fetch::<Time<WeightElem, TrfElem>, Packet<TrfElem>>()
            .collect::<Time<WeightElem, TrfElem>, Packet<TrfElem>>()
            .contract_outer::<
                m![{ OutSlice<WeightElem> }, { K<TrfElem> } / ({ Chunk<TrfElem> }), { TrfRows<TrfElem> }],
                m![{ K<TrfElem> } % ({ Chunk<TrfElem> }) # 64],
                _,
                _,
                _,
            >(self.act)
            .contract_packet::<m![1]>()
            .contract_time::<m![{ OutSlice<WeightElem> }, { TrfRows<TrfElem> }]>()
            .contract_lane::<Sums, Lane>(
                LaneMode::Interleaved,
            )
    }

    fn grains<'l, Time: M>(
        self,
        main: &'l mut TuContext<{ Tu::Main }>,
    ) -> ContractTensor<'l, { Tu::Main }, f32, Chips, Cluster, Slice, Time, Lane>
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
            .contract_lane::<Time, Lane>(LaneMode::Interleaved)
    }
}
