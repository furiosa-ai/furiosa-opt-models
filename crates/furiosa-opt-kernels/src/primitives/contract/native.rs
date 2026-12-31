//! Native BF16 2-operand contraction (Weight-in-TRF and Act-in-TRF) using 64B (`32`-element) DPE
//! chunks across both `[Row, Out]` and `[Out, Row]` destination layouts.

use furiosa_opt_std::prelude::*;

use super::Contract;
use super::layout::{ActDst, DstOutCol, DstOutRow, DstPart, DstTrfCol, DstTrfRow, OutsTurned};
use crate::primitives::hardware::engine::{SLICES, Transport};
use crate::primitives::{Command, contramap};
use crate::tensor::layout::{AxisFactor, SizeOf, same_mapping};

const BF16_BYTES: usize = 2;
const BF16_CHUNK: usize = 32;

/// The outputs of a weight that ends in `K`.
type Outs<W, K> = m![{ W } / ({ Symbol<SizeOf<K>> })];

/// Native BF16 Act-in-TRF: streams BF16 weights against BF16 activations in TRF.
impl<DstD, Chips, Cluster, DstCluster, Slice, DstSlice, Lane, TrfRows, K, WeightElem, DstElem>
    Command<(
        &TrfTensor<bf16, Chips, Cluster, Slice, Lane, Pair<TrfRows, K>>,
        &DmTensor<bf16, Chips, Cluster, Slice, WeightElem>,
    )> for Contract<DmTensor<DstD, Chips, DstCluster, DstSlice, DstElem>>
where
    DstD: CommitScalar<Lane = f32>,
    Chips: M,
    Cluster: M,
    DstCluster: M,
    Slice: M + 'static,
    DstSlice: M + 'static,
    Lane: M + 'static,
    TrfRows: M + 'static,
    K: AxisFactor + 'static,
    WeightElem: M + 'static,
    DstElem: M + 'static,
{
    type Output = DmTensor<DstD, Chips, DstCluster, DstSlice, DstElem>;

    fn execute(
        self,
        device: &mut Device,
        (act, weight): (
            &TrfTensor<bf16, Chips, Cluster, Slice, Lane, Pair<TrfRows, K>>,
            &DmTensor<bf16, Chips, Cluster, Slice, WeightElem>,
        ),
    ) -> Self::Output {
        type Rows<T, L> = m![{ T }, { L }];
        type RowPair<O, L, D> = m![{ DstOutRow<O, L, D> }, { DstTrfRow<O, L, D> }];

        const {
            assert!(
                DstCluster::SIZE == Cluster::SIZE,
                "Native Act-in-TRF DstCluster size must match Cluster"
            );
            assert!(
                WeightElem::CONST
                    .try_split_tail(K::SIZE)
                    .expect("a whole tail")
                    .1
                    .eq(K::CONST),
                "Native Act-in-TRF WeightElem must end with TRF K"
            );
        }
        Self::check_step::<
            Cluster,
            Slice,
            DstSlice,
            Rows<TrfRows, Lane>,
            K,
            Outs<WeightElem, K>,
            Lane,
            Rows<TrfRows, Lane>,
            Broadcast<BF16_CHUNK>,
            BF16_BYTES,
            BF16_CHUNK,
        >();
        ActDst::<{ DstPart::Rows }, Outs<WeightElem, K>, Lane, DstElem>::check::<Rows<TrfRows, Lane>>(
        );

        let mut out: DmTensor<DstD, Chips, Cluster, DstSlice, DstElem> = DmTensor::new();
        let sums = device
            .main
            .begin(weight.view())
            .fetch::<m![{ Outs<WeightElem, K> }, { K } / 16], m![{ K } % 16]>()
            .collect::<m![{ Outs<WeightElem, K> }, { K } / 16], m![{ K } % 16]>()
            .contract_outer::<m![{ Outs<WeightElem, K> }, { K } / 32, { TrfRows }], m![{ K } % 32], _, _, _>(act)
            .contract_packet::<m![1]>()
            .contract_time::<m![{ Outs<WeightElem, K> }, { TrfRows }]>()
            .contract_lane::<m![{ Outs<WeightElem, K> }, { TrfRows }], Lane>(LaneMode::Interleaved);
        if const { ActDst::<{ DstPart::Rows }, Outs<WeightElem, K>, Lane, DstElem>::turns::<DstD>(false) }
        {
            type Staged<D, X, C, S, O, L, E> =
                DmTensor<D, X, C, S, m![{ RowPair<O, L, E> }, { L }]>;
            let staged: Staged<DstD, Chips, Cluster, DstSlice, Outs<WeightElem, K>, Lane, DstElem> =
                if const { same_mapping::<Slice, DstSlice>() } {
                    let mut staged = DmTensor::<DstD, Chips, Cluster, DstSlice, _>::new();
                    sums.trim_as::<DstD, Lane>().commit_view(staged.view_mut());
                    staged
                } else {
                    sums.vector_init()
                        .vector_inter_slice_reduce::<DstSlice, RowPair<Outs<WeightElem, K>, Lane, DstElem>>(InterSliceReduceOpF32::Add)
                        .vector_final()
                        .trim_as::<DstD, Lane>()
                        .commit()
                };
            contramap::<
                DmTensor<DstD, Chips, Cluster, DstSlice, DstElem>,
                { Transport::Te(Tu::Main) },
                OutsTurned<DstD, Outs<WeightElem, K>, Lane, DstElem>,
                _,
            >(device, (staged.view(), out.view_mut()));
        } else if const { ActDst::<{ DstPart::Rows }, Outs<WeightElem, K>, Lane, DstElem>::out_major() }
        {
            type Kept<O, L, D> = m![{ DstOutCol<O, L, D> }, { DstTrfCol<O, L, D> }];
            if const { same_mapping::<Slice, DstSlice>() } {
                sums.trim_as::<DstD, Lane>().commit_view(out.view_mut());
            } else {
                sums.vector_init()
                    .vector_inter_slice_reduce::<DstSlice, Kept<Outs<WeightElem, K>, Lane, DstElem>>(InterSliceReduceOpF32::Add)
                    .vector_final()
                    .trim_as::<DstD, Lane>()
                    .commit_view(out.view_mut());
            }
        } else {
            type Time<D, O, L, E> = m![{ DstOutRow<O, L, E> } / ({ <D as CommitScalar>::Word }), { DstTrfRow<O, L, E> }, { L }];
            type Kept<D, O, L, E> = m![{ DstOutRow<O, L, E> } % ({ <D as CommitScalar>::Word })];
            if const { same_mapping::<Slice, DstSlice>() } {
                sums.turn_as::<DstD, Time<DstD, Outs<WeightElem, K>, Lane, DstElem>, Kept<DstD, Outs<WeightElem, K>, Lane, DstElem>>()
                    .commit_view(out.view_mut());
            } else {
                sums.vector_init()
                    .vector_inter_slice_reduce::<DstSlice, RowPair<Outs<WeightElem, K>, Lane, DstElem>>(InterSliceReduceOpF32::Add)
                    .vector_final()
                    .turn_as::<DstD, Time<DstD, Outs<WeightElem, K>, Lane, DstElem>, Kept<DstD, Outs<WeightElem, K>, Lane, DstElem>>()
                    .commit_view(out.view_mut());
            }
        }
        // SAFETY: `DstCluster::SIZE == Cluster::SIZE`; preserves physical cluster placement.
        unsafe { out.reshape::<Chips, DstCluster, DstSlice, DstElem>() }
    }
}

/// Native BF16 contraction past the switch (`Broadcast01` routing across query/key slice groups),
/// keeping unrounded FP32 sums so downstream softmax exponents preserve full precision.
impl<Chips, Cl, QSl, QSub, KSl, R, KBlk, Head>
    Command<(
        &DmTensor<bf16, Chips, Cl, Pair<QSl, QSub>, m![R, Head]>,
        &TrfTensor<
            bf16,
            Chips,
            Cl,
            Pair<QSl, KSl>,
            m![KBlk % 8],
            m![KBlk / 16, Head / 16, KBlk % 16 / 8, Head % 16],
        >,
    )>
    for Contract<
        DmTensor<f32, Chips, Cl, Pair<QSl, KSl>, m![{ QSub }, R, KBlk]>,
        { Transport::Switch(Tu::Main) },
    >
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

    fn execute(
        self,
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
            Self::check_groups::<QSl, QSub, KSl, R, KBlk>();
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
    Command<(
        &DmTensor<bf16, Chips, Cl, Pair<QSl, KSl>, m![{ QSub }, R, KBlk]>,
        &TrfTensor<
            bf16,
            Chips,
            Cl,
            Pair<QSl, KSl>,
            m![Channel % 8],
            m![KBlk / 16, Channel / 8, KBlk % 16],
        >,
    )> for Contract<DmTensor<f32, Chips, Cl, Pair<QSl, QSub>, m![R, Channel]>>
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

    fn execute(
        self,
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
            Self::check_groups::<QSl, QSub, KSl, R, KBlk>();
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

impl<Dst, const BY: Transport> Contract<Dst, BY> {
    /// Query and key groups that split a cluster, two rows and sixteen keys a packet.
    const fn check_groups<QSl: M, QSub: M, KSl: M, R: AxisName, KBlk: AxisName>() {
        assert!(
            QSl::SIZE * QSub::SIZE == SLICES && QSub::SIZE == KSl::SIZE,
            "a BF16 attention Contract requires matching 256-slice query/key groups"
        );
        assert!(
            R::SIZE >= 2
                && R::SIZE.is_multiple_of(2)
                && KBlk::SIZE >= 16
                && KBlk::SIZE.is_multiple_of(16),
            "a BF16 attention Contract requires even per-slice rows and KBlk divisible by 16"
        );
    }
}
