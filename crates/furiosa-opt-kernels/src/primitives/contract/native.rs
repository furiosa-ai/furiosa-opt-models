//! Native BF16 2-operand contraction (Weight-in-TRF and Act-in-TRF) using 64B (`32`-element) DPE
//! chunks across both `[Row, Out]` and `[Out, Row]` destination layouts.

use furiosa_opt_std::prelude::*;

use super::Contract;
use super::layout::{self, DstOutCol, DstOutRow, DstTrfCol, DstTrfRow};
use super::sums::{store, store_turned, turn};
use crate::primitives::Command;
use crate::primitives::hardware::engine::{SLICES, Transport};
use crate::primitives::hardware::layout::{AxisFactor, SizeOf};
use crate::primitives::hardware::ve::Stored;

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
    DstD: Stored<Lane = f32>,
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
        layout::check_step::<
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
        layout::check_scatter::<Outs<WeightElem, K>, Rows<TrfRows, Lane>, Lane, DstElem>();

        let mut out: DmTensor<DstD, Chips, Cluster, DstSlice, DstElem> = DmTensor::new();
        if const { layout::scatter_transpose::<DstD, Outs<WeightElem, K>, Lane, DstElem>(false) } {
            type Staged<D, X, C, S, O, L, E> =
                DmTensor<D, X, C, S, m![{ RowPair<O, L, E> }, { L }]>;
            let staged: Staged<DstD, Chips, Cluster, DstSlice, Outs<WeightElem, K>, Lane, DstElem> = {
                let contracted = contract_bf16(&mut device.main, act, weight);
                if const { Slice::CONST.eq(DstSlice::CONST) } {
                    let mut staged = DmTensor::<DstD, Chips, Cluster, DstSlice, _>::new();
                    store(contracted, staged.view_mut());
                    staged
                } else {
                    DstD::trim::<_, _, _, _, _, _, _, Lane>(sum_slices::<
                        _,
                        _,
                        _,
                        DstSlice,
                        _,
                        RowPair<Outs<WeightElem, K>, Lane, DstElem>,
                        _,
                    >(contracted))
                    .commit()
                }
            };
            turn::<
                _,
                _,
                _,
                _,
                DstOutRow<Outs<WeightElem, K>, Lane, DstElem>,
                DstTrfRow<Outs<WeightElem, K>, Lane, DstElem>,
                Lane,
                _,
                _,
            >(device, staged.view(), out.view_mut());
            // SAFETY: `DstCluster::SIZE == Cluster::SIZE`; preserves physical cluster placement.
            return unsafe { out.reshape::<Chips, DstCluster, DstSlice, DstElem>() };
        }

        let contracted = contract_bf16(&mut device.main, act, weight);
        if const { layout::act_out_major::<Lane, DstElem>() } {
            type Kept<O, L, D> = m![{ DstOutCol<O, L, D> }, { DstTrfCol<O, L, D> }];
            if const { Slice::CONST.eq(DstSlice::CONST) } {
                store(contracted, out.view_mut());
            } else {
                store(
                    sum_slices::<_, _, _, DstSlice, _, Kept<Outs<WeightElem, K>, Lane, DstElem>, _>(
                        contracted,
                    ),
                    out.view_mut(),
                );
            }
        } else if const { Slice::CONST.eq(DstSlice::CONST) } {
            store_turned::<
                _,
                _,
                _,
                _,
                _,
                _,
                _,
                _,
                DstOutRow<Outs<WeightElem, K>, Lane, DstElem>,
                DstTrfRow<Outs<WeightElem, K>, Lane, DstElem>,
                _,
            >(contracted, out.view_mut());
        } else {
            store_turned::<
                _,
                _,
                _,
                _,
                _,
                _,
                _,
                _,
                DstOutRow<Outs<WeightElem, K>, Lane, DstElem>,
                DstTrfRow<Outs<WeightElem, K>, Lane, DstElem>,
                _,
            >(
                sum_slices::<_, _, _, DstSlice, _, RowPair<Outs<WeightElem, K>, Lane, DstElem>, _>(
                    contracted,
                ),
                out.view_mut(),
            );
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
            check_groups::<QSl, QSub, KSl, R, KBlk>();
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
            check_groups::<QSl, QSub, KSl, R, KBlk>();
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

fn contract_bf16<'l, X, C, S, Lane, R, K, W>(
    main: &'l mut TuContext<{ Tu::Main }>,
    act: &'l TrfTensor<bf16, X, C, S, Lane, Pair<R, K>>,
    weight: &'l DmTensor<bf16, X, C, S, W>,
) -> ContractTensor<'l, { Tu::Main }, f32, X, C, S, m![{ Outs<W, K> }, { R }], Lane>
where
    X: M,
    C: M,
    S: M,
    Lane: M,
    R: M,
    K: M + 'static,
    W: M,
{
    main.begin(weight.view())
        .fetch::<m![{ Outs<W, K> }, { K } / 16], m![{ K } % 16]>()
        .collect::<m![{ Outs<W, K> }, { K } / 16], m![{ K } % 16]>()
        .contract_outer::<m![{ Outs<W, K> }, { K } / 32, { R }], m![{ K } % 32], _, _, _>(act)
        .contract_packet::<m![1]>()
        .contract_time::<m![{ Outs<W, K> }, { R }]>()
        .contract_lane::<m![{ Outs<W, K> }, { R }], Lane>(LaneMode::Interleaved)
}

/// The sums of the slices that `To` does not tell apart, in `Rows` packets.
fn sum_slices<X: M, C: M, S: M, To: M, Time: M, Rows: M, Lane: M>(
    sums: ContractTensor<'_, { Tu::Main }, f32, X, C, S, Time, Lane>,
) -> VectorFinalTensor<'_, { Tu::Main }, f32, X, C, To, Rows, Lane> {
    sums.vector_init()
        .vector_inter_slice_reduce::<To, Rows>(InterSliceReduceOpF32::Add)
        .vector_final()
}
