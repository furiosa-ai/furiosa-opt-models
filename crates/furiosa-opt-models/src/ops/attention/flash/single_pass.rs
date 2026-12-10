//! Bidirectional attention of a 4,096-row query tile over a long key sequence, one chip's heads,
//! each span of keys resting in the tensor register files while the queries stream past it.
//!
//! - Uses the shared flash-attention tile primitives from the parent module with 136 value channels
//!   (128 head channels plus 8 mass channels of ones) and single-pass score-max scaling.
//! - A last span whose live keys fit its first half takes `HalfSpan` (32 keys a slice) with the
//!   same generic primitives.

use core::marker::PhantomData;
use furiosa_opt_std::prelude::*;

use super::{
    Absorb, Accumulate, Agreed, AgreedTop, Attended, Average, Calculate, ChannelMajor, Clear,
    Cluster, Decay, Exp, GROUP_ROWS, Groups, HalfSpan, Head, InDm, Keep, Key, KeyCount, LoadScore,
    Maximum, OnlineSoftmax, Operand, Peak, Product, Queries, Query, QuerySlices, Ready, Rows,
    SLICE_ROWS, Scattered, Score, Scores, Seen, Slices, Span, Tail, TailRows, ToDm, Tokens, Top,
    Transpose, Unit, Values, Visible, VisibleValues, Weights, Whole,
};
use crate::Op;
use crate::ops::attention::Attention;
use crate::schedule::algebra::{Context, Mapping};
use crate::specialize::attention::{Flash, Strategy};
use crate::tensor::live::Live;
use crate::tensor::parallel::Chip;
use crate::tensor::scalar::F32;

axes![Channel = 136];

/// Five-level hardware placement of single-pass bidirectional flash attention key/score tiles.
pub struct FlashSinglePassMap<Chips, Spans, const KEYS: usize = 64>(PhantomData<(Chips, Spans)>);

impl<Chips: M, Spans: AxisName, const KEYS: usize> Mapping
    for FlashSinglePassMap<Chips, Spans, KEYS>
{
    type Sequence = m![Spans];
    type Chip = Chips;
    type Cluster = Cluster;
    type Slice = Slices<Groups, Span, KEYS>;
    type InSlice = m![Rows % { GROUP_ROWS }, Span % { KEYS }];
}

type Transposed<Chips = Chip, K = Span, const KEYS: usize = 64> =
    ChannelMajor<Chips, Groups, Channel, K, KEYS>;
type ValueRegister<Chips = Chip, K = Span, const KEYS: usize = 64> = TrfTensor<
    bf16,
    Chips,
    Cluster,
    Slices<Groups, K, KEYS>,
    m![Channel % 8],
    m![K % { KEYS } / 16, Channel / 8, K % 16],
>;
type Sums<Chips = Chip> = Product<Chips, Groups, Rows, Channel, GROUP_ROWS, SLICE_ROWS>;
type Softmax<Chips = Chip, Max = Peak<Chips>> = OnlineSoftmax<Max, Sums<Chips>>;

trait Visibility<Spans: AxisName, Chips: M = Chip> {
    const PREFIX: bool;

    fn keys(&self) -> &Visible<Spans, Chips>;

    fn stage(
        &self,
        device: &mut Device,
        value: &Key<Chips>,
        span: usize,
        transposed: &mut Transposed<Chips>,
    );
}

impl<Spans: AxisName, Chips: M> Visibility<Spans, Chips> for Visible<Spans, Chips> {
    const PREFIX: bool = true;

    fn keys(&self) -> &Visible<Spans, Chips> {
        self
    }

    fn stage(
        &self,
        device: &mut Device,
        value: &Key<Chips>,
        _: usize,
        transposed: &mut Transposed<Chips>,
    ) {
        Transpose::<{ Head::SIZE }>.forward(device, (value, transposed));
    }
}

impl<Spans: AxisName, Chips: M> Visibility<Spans, Chips> for Scattered<'_, Spans, Chips> {
    const PREFIX: bool = false;

    fn keys(&self) -> &Visible<Spans, Chips> {
        self.0
    }

    fn stage(
        &self,
        device: &mut Device,
        value: &Key<Chips>,
        span: usize,
        transposed: &mut Transposed<Chips>,
    ) {
        let (kept, seen) = Keep::<{ Span::SIZE }>.forward(device, (value, self.0, span));
        VisibleValues::<{ Head::SIZE }, 8>.forward(device, ((&kept, &seen), transposed));
    }
}

struct Sweep<
    'a,
    Spans: AxisName,
    Pairs: AxisName,
    V,
    Chips: M,
    const SCALE: usize,
    const HALF: bool,
> {
    key: &'a Tokens<Spans, Pairs, Chips>,
    value: &'a Tokens<Spans, Pairs, Chips>,
    visible: &'a V,
    live: usize,
}

impl<
    R: AxisName,
    Spans: AxisName,
    Pairs: AxisName,
    V: Visibility<Spans, Chips>,
    Chips: M,
    const SCALE: usize,
    const HALF: bool,
>
    Op<(
        &Queries<R, Pairs, Chips>,
        &mut Queries<R, Pairs, Chips>,
        Live<(), R>,
    )> for Sweep<'_, Spans, Pairs, V, Chips, SCALE, HALF>
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        (query, output, interval): (
            &Queries<R, Pairs, Chips>,
            &mut Queries<R, Pairs, Chips>,
            Live<(), R>,
        ),
    ) {
        let (key, value, visible) = (self.key, self.value, self.visible);
        const {
            assert!(
                R::SIZE >= Rows::SIZE,
                "the query envelope holds one whole tile"
            )
        };
        let rows = interval.rows().max(Rows::SIZE);
        let start = interval.start().min(R::SIZE - rows);
        let tail = rows % Rows::SIZE == TailRows::SIZE
            && const { Pairs::SIZE >= <Tail as Unit<Pairs>>::PAIRS };
        let tiles = if tail {
            rows / Rows::SIZE
        } else {
            rows.div_ceil(Rows::SIZE)
        };
        let pairs = const { Pairs::SIZE };
        let first_row = |tile: usize| start + (tile * Rows::SIZE).min(rows - Rows::SIZE);
        let mut transposed = Transposed::<Chips>::new();
        transposed
            .view_mut()
            .tile::<m![Channel], 8, m![Channel = 8 #{!} Channel, Span % 64]>(Head::SIZE)
            .memset(const { bf16::from_f32(1.0) }, &mut device.sub);
        let in_dm = ToDm::<Whole>(PhantomData).forward(device, ((query, key, value), start, 0));
        let mut ready = {
            let InDm {
                rows,
                keys,
                first,
                second,
            } = in_dm;
            let scored = {
                let score = LoadScore::on(&mut device.main, keys);
                Calculate.forward(device, (score, &rows))
            };
            {
                let first = first;
                visible.stage(device, &first, 0, &mut transposed);
            }
            Ready {
                rows,
                scored,
                second,
            }
        };
        for tile in 0..tiles - 1 {
            let (from, next) = (first_row(tile), first_row(tile + 1));
            #[unroll]
            for pair in 0..pairs {
                let wraps = (pair + 1) / pairs;
                ready = UnitSweep::<Whole, _>(PhantomData, self).forward(
                    device,
                    (
                        (ready, &mut transposed),
                        (pair, |device: &mut Device| {
                            ToDm::<Whole>(PhantomData).forward(
                                device,
                                (
                                    (query, key, value),
                                    from + (next - from) * wraps,
                                    (pair + 1) % pairs,
                                ),
                            )
                        }),
                        |device: &mut Device, attended: &Attended<Chips>| {
                            Whole::store(device, attended, (&mut *output, from), pair)
                        },
                    ),
                );
            }
        }
        let from = first_row(tiles - 1);
        #[unroll]
        for pair in 0..pairs - 1 {
            ready = UnitSweep::<Whole, _>(PhantomData, self).forward(
                device,
                (
                    (ready, &mut transposed),
                    (pair, |device: &mut Device| {
                        ToDm::<Whole>(PhantomData)
                            .forward(device, ((query, key, value), from, pair + 1))
                    }),
                    |device: &mut Device, attended: &Attended<Chips>| {
                        Whole::store(device, attended, (&mut *output, from), pair)
                    },
                ),
            );
        }
        let last = pairs - 1;
        let store_last = |device: &mut Device, attended: &Attended<Chips>| {
            Whole::store(device, attended, (&mut *output, from), last)
        };
        if tail {
            let at = start + rows - TailRows::SIZE;
            ready = UnitSweep::<Whole, _>(PhantomData, self).forward(
                device,
                (
                    (ready, &mut transposed),
                    (last, |device: &mut Device| {
                        ToDm::<Tail>(PhantomData).forward(device, ((query, key, value), at, 0))
                    }),
                    store_last,
                ),
            );
            let units = const { Pairs::SIZE.div_ceil(<Tail as Unit<Pairs>>::PAIRS) };
            #[unroll]
            for unit in 0..units {
                let next = (unit + 1).min(units - 1);
                ready = UnitSweep::<Tail, _>(PhantomData, self).forward(
                    device,
                    (
                        (ready, &mut transposed),
                        (unit, |device: &mut Device| {
                            ToDm::<Tail>(PhantomData)
                                .forward(device, ((query, key, value), at, next))
                        }),
                        |device: &mut Device, attended: &Attended<Chips>| {
                            Tail::store(device, attended, (&mut *output, at), unit)
                        },
                    ),
                );
            }
        } else {
            ready = UnitSweep::<Whole, _>(PhantomData, self).forward(
                device,
                (
                    (ready, &mut transposed),
                    (last, |device: &mut Device| {
                        ToDm::<Whole>(PhantomData)
                            .forward(device, ((query, key, value), from, last))
                    }),
                    store_last,
                ),
            );
        }
        drop(ready);
    }
}

struct UnitSweep<'a, U, S>(PhantomData<U>, &'a S);

impl<
    Spans: AxisName,
    Pairs: AxisName,
    V: Visibility<Spans, Chips>,
    Chips: M,
    const SCALE: usize,
    const HALF: bool,
    U: Unit<Pairs>,
    F: FnOnce(&mut Device) -> InDm<Chips>,
    S: FnOnce(&mut Device, &Attended<Chips>),
> Op<((Ready<Chips>, &mut Transposed<Chips>), (usize, F), S)>
    for UnitSweep<'_, U, Sweep<'_, Spans, Pairs, V, Chips, SCALE, HALF>>
{
    type Output = Ready<Chips>;

    fn forward(
        &self,
        device: &mut Device,
        ((ready, transposed), (unit, following), store): (
            (Ready<Chips>, &mut Transposed<Chips>),
            (usize, F),
            S,
        ),
    ) -> Ready<Chips> {
        let (key, value, visible, live) = (self.1.key, self.1.value, self.1.visible, self.1.live);
        let scale = const { f32::from_bits(SCALE as u32) };
        let Ready {
            rows,
            scored,
            second: (later, values),
        } = ready;
        let score = LoadScore::on(&mut device.main, later);
        let (softmax, previous) = Softmax::<Chips>::start(device);
        let mut trip = Trip {
            score,
            scored,
            previous,
            values,
            softmax,
        };
        for step in 0..live - 3 {
            let landed = (
                U::tokens::<_, _, Span, 64, { Span::SIZE }>(
                    device,
                    key,
                    unit,
                    (step + 2).min(Spans::SIZE - 1),
                ),
                U::tokens::<_, _, Span, 64, { Span::SIZE }>(
                    device,
                    value,
                    unit,
                    (step + 2).min(Spans::SIZE - 1),
                ),
            );
            let staged = (visible, step + 1, &mut *transposed);
            trip = self
                .1
                .forward(&mut *device, (trip, (&rows, staged), landed));
        }
        if const { HALF } {
            return finish_half::<Spans, Pairs, V, Chips, SCALE, U, F, S>(
                device,
                (key, value, visible, live),
                (trip, rows, transposed),
                (unit, following),
                store,
            );
        }
        let landed = (
            U::tokens::<_, _, Span, 64, { Span::SIZE }>(device, key, unit, live - 1),
            U::tokens::<_, _, Span, 64, { Span::SIZE }>(device, value, unit, live - 1),
        );
        let Trip {
            score,
            scored,
            previous,
            values,
            softmax,
        } = self.1.forward(
            &mut *device,
            (trip, (&rows, (visible, live - 2, &mut *transposed)), landed),
        );
        let following = following(device);
        let top = Raise.forward(device, (&scored, previous, scale));
        let next = Calculate.forward(device, (score, &rows));
        drop(rows);
        let (weights, softmax) = Weigh.forward(device, (softmax, (scored, top), scale));
        let vreg = Register.forward(device, &*transposed);
        let product = Multiply.forward(device, (weights, vreg));
        let cleared = {
            let values = Values(values);
            let (kept, seen) =
                Keep::<{ Span::SIZE }>.forward(device, (&values.0, visible.keys(), live - 1));
            let mut transposed = Transposed::<Chips>::new();
            VisibleValues::<{ Head::SIZE }, 8>.forward(device, ((&kept, &seen), &mut transposed));
            transposed
        };
        let (softmax, previous, retired) = Absorb.forward(device, (softmax, product));
        let scored = next;
        let InDm {
            rows,
            keys,
            first,
            second,
        } = following;
        let top = Raise.forward(device, (&scored, previous, scale));
        let next = {
            let score = LoadScore::on(&mut device.main, keys);
            Calculate.forward(device, (score, &rows))
        };
        let (weights, softmax) = Weigh.forward(device, (softmax, (scored, top), scale));
        let vreg = {
            let cleared = cleared;
            Register.forward(device, &cleared)
        };
        let product = Multiply.forward(device, (weights, vreg));
        {
            let first = first;
            visible.stage(device, &first, 0, transposed);
        }
        let (finished, sum) = finish_unit(device, softmax, product);
        let _sums = (sum, retired);
        store(device, &finished);
        Ready {
            rows,
            scored: next,
            second,
        }
    }
}

struct Trip<Chips: M> {
    score: Score<Chips>,
    scored: Scores<Chips>,
    previous: AgreedTop<Chips>,
    values: Key<Chips>,
    softmax: Softmax<Chips>,
}

impl<
    Spans: AxisName,
    Pairs: AxisName,
    V: Visibility<Spans, Chips>,
    Chips: M,
    const SCALE: usize,
    const HALF: bool,
>
    Op<(
        Trip<Chips>,
        (&Query<Chips>, (&V, usize, &mut Transposed<Chips>)),
        (Key<Chips>, Key<Chips>),
    )> for Sweep<'_, Spans, Pairs, V, Chips, SCALE, HALF>
{
    type Output = Trip<Chips>;

    fn forward(
        &self,
        device: &mut Device,
        (trip, (rows, staged), (next_keys, next_values)): (
            Trip<Chips>,
            (&Query<Chips>, (&V, usize, &mut Transposed<Chips>)),
            (Key<Chips>, Key<Chips>),
        ),
    ) -> Self::Output {
        let Trip {
            score,
            scored,
            previous,
            values,
            softmax,
        } = trip;
        let (visible, span, transposed) = staged;
        let scale = const { f32::from_bits(SCALE as u32) };
        let top = Raise.forward(device, (&scored, previous, scale));
        let next = Calculate.forward(device, (score, rows));
        let (weights, softmax) = Weigh.forward(device, (softmax, (scored, top), scale));
        let vreg = Register.forward(device, &*transposed);
        let product = Multiply.forward(device, (weights, vreg));
        {
            let values = values;
            visible.stage(device, &values, span, transposed);
        }
        let (softmax, previous, score, _sum) =
            Absorb::interleaved::<{ Context::Main }, _, _, _, _, _, _, GROUP_ROWS, SLICE_ROWS, 64>(
                device, softmax, product, next_keys,
            );
        Trip {
            score,
            scored: next,
            previous,
            values: next_values,
            softmax,
        }
    }
}

struct Raise;

impl<Chips: M, K: AxisName, const KEYS: usize>
    Op<(
        &Scores<Chips, Groups, Rows, GROUP_ROWS, K, KEYS>,
        AgreedTop<Chips>,
        f32,
    )> for Raise
{
    type Output = Peak<Chips, Groups, Rows, GROUP_ROWS, K, KEYS>;

    fn forward(
        &self,
        device: &mut Device,
        (scores, held, scale): (
            &Scores<Chips, Groups, Rows, GROUP_ROWS, K, KEYS>,
            AgreedTop<Chips>,
            f32,
        ),
    ) -> Self::Output {
        // SAFETY: a group's key slices hold the same running maximum; only the slice axis is
        // renamed.
        let held: Top<Chips, Groups, Rows, GROUP_ROWS, K, KEYS> = unsafe { held.reshape() };
        let raised: DmTensor<f32, Chips, Cluster, Agreed, m![Rows % { GROUP_ROWS }]> = device
            .sub
            .begin(scores.view())
            .fetch::<m![Rows % { GROUP_ROWS }, K % { KEYS } / 16], m![K % 16]>()
            .fetch_cast::<f32>()
            .collect::<m![Rows % { GROUP_ROWS }, K % { KEYS } / 8], m![K % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![Rows % { GROUP_ROWS }, K % { KEYS } / 4], m![K % 4]>()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), scale)
            .vector_intra_slice_reduce::<K, m![Rows % { GROUP_ROWS }], m![1 # 4]>(
                IntraSliceReduceOpF32::Max,
            )
            .vector_widen_pad::<m![1 # 8]>()
            .vector_clip(ClipBinaryOpF32::Max, &held)
            .vector_inter_slice_reduce::<Agreed, m![Rows % { GROUP_ROWS }]>(
                InterSliceReduceOpF32::Max,
            )
            .vector_final()
            .transpose::<m![Rows % { GROUP_ROWS } / 2], m![Rows % 2 # 8]>()
            .commit_trim::<m![Rows % 2]>()
            .commit();
        // SAFETY: every key slice of a group received the same maximum.
        unsafe { raised.reshape() }
    }
}

struct Weigh;

impl<Chips: M, K: AxisName, const KEYS: usize>
    Op<(
        Softmax<Chips>,
        (
            Scores<Chips, Groups, Rows, GROUP_ROWS, K, KEYS>,
            Peak<Chips, Groups, Rows, GROUP_ROWS, K, KEYS>,
        ),
        f32,
    )> for Weigh
{
    type Output = (
        Weights<Chips, Groups, Rows, GROUP_ROWS, K, KEYS>,
        Softmax<Chips, (Peak<Chips>, Peak<Chips, Groups, Rows, GROUP_ROWS, K, KEYS>)>,
    );

    fn forward(
        &self,
        device: &mut Device,
        (softmax, (scores, top), scale): (
            Softmax<Chips>,
            (
                Scores<Chips, Groups, Rows, GROUP_ROWS, K, KEYS>,
                Peak<Chips, Groups, Rows, GROUP_ROWS, K, KEYS>,
            ),
            f32,
        ),
    ) -> Self::Output {
        let values = {
            let scores = scores;
            let operand = Operand.forward(&mut *device, &top);
            Exp.forward(device, (&scores, &operand, scale))
        };
        (
            Weights { values },
            OnlineSoftmax {
                max: (softmax.max, top),
                sum: softmax.sum,
            },
        )
    }
}

struct Register;

impl<Chips: M, K: AxisName, const KEYS: usize> Op<&Transposed<Chips, K, KEYS>> for Register {
    type Output = ValueRegister<Chips, K, KEYS>;

    fn forward(&self, device: &mut Device, value: &Transposed<Chips, K, KEYS>) -> Self::Output {
        device
            .main
            .begin(value.view())
            .fetch::<m![Channel % 8, K % { KEYS } / 16, Channel / 8], m![K % 16]>()
            .collect::<m![Channel % 8, K % { KEYS } / 16, Channel / 8], m![K % 16]>()
            .to_trf()
    }
}

struct Multiply;

impl<Chips: M, K: AxisName, const KEYS: usize>
    Op<(
        Weights<Chips, Groups, Rows, GROUP_ROWS, K, KEYS>,
        ValueRegister<Chips, K, KEYS>,
    )> for Multiply
{
    type Output = Sums<Chips>;

    fn forward(
        &self,
        device: &mut Device,
        (weights, value): (
            Weights<Chips, Groups, Rows, GROUP_ROWS, K, KEYS>,
            ValueRegister<Chips, K, KEYS>,
        ),
    ) -> Self::Output {
        let weights = weights.values;
        type Fetch<K, const KEYS: usize> = m![
            Rows % { SLICE_ROWS } / 2,
            Rows % { GROUP_ROWS } / { SLICE_ROWS },
            K % { KEYS } / 16
        ];
        type Steps<K, const KEYS: usize> = m![{ Fetch<K, KEYS> }, Channel / 8];
        type OutSums = m![
            Rows % { SLICE_ROWS } / 2,
            Rows % { GROUP_ROWS } / { SLICE_ROWS },
            Channel / 8
        ];
        let mut product = Sums::<Chips>::new();
        device
            .main
            .begin(weights.view())
            .fetch::<Fetch<K, KEYS>, m![Rows % 2, K % 16]>()
            .collect::<m![{ Fetch<K, KEYS> }, Rows % 2], m![K % 16]>()
            .contract_outer::<Steps<K, KEYS>, m![Rows % 2, K % 16], _, _, _>(&value)
            .contract_packet::<m![Rows % 2]>()
            .contract_time::<OutSums>()
            .contract_lane::<m![{ OutSums }, Rows % 2], m![Channel % 8]>(LaneMode::Interleaved)
            .vector_init()
            .vector_inter_slice_reduce::<
                QuerySlices,
                m![Rows % { SLICE_ROWS } / 2, Channel / 8, Rows % 2],
            >(InterSliceReduceOpF32::Add)
            .vector_final()
            .commit_trim::<m![Channel % 8]>()
            .commit_view(product.view_mut());
        product
    }
}

impl<
    R: AxisName,
    Spans: AxisName,
    Pairs: AxisName,
    Heads: AxisName,
    Chips: M,
    V: Visibility<Spans, Chips>,
    const BITS: usize,
>
    Op<(
        &Queries<R, Pairs, Chips>,
        &Tokens<Spans, Pairs, Chips>,
        &Tokens<Spans, Pairs, Chips>,
        (&V, &KeyCount<Spans, Chips>),
    )> for Attention<PhantomData<Heads>, F32<BITS>, { Strategy::Items }, { Flash::SinglePass }>
{
    type Output = Queries<R, Pairs, Chips>;

    fn forward(
        &self,
        device: &mut Device,
        (query, key, value, (visible, spans)): (
            &Queries<R, Pairs, Chips>,
            &Tokens<Spans, Pairs, Chips>,
            &Tokens<Spans, Pairs, Chips>,
            (&V, &KeyCount<Spans, Chips>),
        ),
    ) -> Self::Output {
        self.forward(
            device,
            (Live::all().with(query), key, value, (visible, spans)),
        )
        .into_value()
    }
}

impl<
    R: AxisName,
    Spans: AxisName,
    Pairs: AxisName,
    Heads: AxisName,
    Chips: M,
    V: Visibility<Spans, Chips>,
    const BITS: usize,
>
    Op<(
        Live<&Queries<R, Pairs, Chips>, R>,
        &Tokens<Spans, Pairs, Chips>,
        &Tokens<Spans, Pairs, Chips>,
        (&V, &KeyCount<Spans, Chips>),
    )> for Attention<PhantomData<Heads>, F32<BITS>, { Strategy::Items }, { Flash::SinglePass }>
{
    type Output = Live<Queries<R, Pairs, Chips>, R>;

    fn forward(
        &self,
        device: &mut Device,
        (query, key, value, (visible, spans)): (
            Live<&Queries<R, Pairs, Chips>, R>,
            &Tokens<Spans, Pairs, Chips>,
            &Tokens<Spans, Pairs, Chips>,
            (&V, &KeyCount<Spans, Chips>),
        ),
    ) -> Self::Output {
        const {
            assert!(
                Heads::SIZE == 2 * Pairs::SIZE,
                "a chip attends its heads in pairs"
            )
        };
        let interval = query.with(());
        let query = *query.value();
        let mut output = HbmTensor::new();
        if interval.rows() == 0 {
            return interval.with(output);
        }
        let keys = spans.extent();
        let live = (keys + Span::SIZE - 1) / Span::SIZE;
        let short = V::PREFIX && keys - (live - 1) * Span::SIZE <= HalfSpan::SIZE;
        if short {
            Sweep::<_, _, _, _, BITS, true> {
                key,
                value,
                visible,
                live,
            }
            .forward(device, (query, &mut output, interval));
        } else {
            Sweep::<_, _, _, _, BITS, false> {
                key,
                value,
                visible,
                live,
            }
            .forward(device, (query, &mut output, interval));
        }
        interval.with(output)
    }
}

fn finish_half<
    Spans: AxisName,
    Pairs: AxisName,
    V: Visibility<Spans, Chips>,
    Chips: M,
    const SCALE: usize,
    U: Unit<Pairs>,
    F: FnOnce(&mut Device) -> InDm<Chips>,
    S: FnOnce(&mut Device, &Attended<Chips>),
>(
    device: &mut Device,
    (key, value, visible, live): (
        &Tokens<Spans, Pairs, Chips>,
        &Tokens<Spans, Pairs, Chips>,
        &V,
        usize,
    ),
    (trip, rows, transposed): (Trip<Chips>, Query<Chips>, &mut Transposed<Chips>),
    (unit, following): (usize, F),
    store: S,
) -> Ready<Chips> {
    let scale = const { f32::from_bits(SCALE as u32) };
    let half = (
        U::tokens::<_, _, HalfSpan, 32, { HalfSpan::SIZE }>(device, key, unit, live - 1),
        U::tokens::<_, _, HalfSpan, 32, { HalfSpan::SIZE }>(device, value, unit, live - 1),
    );
    let Trip {
        score,
        scored,
        previous,
        values,
        softmax,
    } = trip;
    let top = Raise.forward(device, (&scored, previous, scale));
    let next = Calculate.forward(device, (score, &rows));
    let (weights, softmax) = Weigh.forward(device, (softmax, (scored, top), scale));
    let vreg = Register.forward(device, &*transposed);
    let product = Multiply.forward(device, (weights, vreg));
    visible.stage(device, &values, live - 2, transposed);
    drop(values);
    let score = LoadScore::on(&mut device.sub, half.0);
    let (softmax, previous, _sum) = Absorb.forward(device, (softmax, product));
    let (scored, values) = (next, half.1);
    let seen: Seen<Chips, Groups, HalfSpan, 32> =
        Keep::<{ HalfSpan::SIZE }>::seen(device, visible.keys(), live - 1);
    let InDm {
        rows: next_rows,
        keys,
        first,
        second,
    } = following(device);
    let top = Raise.forward(device, (&scored, previous, scale));
    let next = Calculate.forward(device, (score, &rows));
    drop(rows);
    let (weights, softmax) = Weigh.forward(device, (softmax, (scored, top), scale));
    let vreg = Register.forward(device, &*transposed);
    let product = Multiply.forward(device, (weights, vreg));
    let score = LoadScore::on(&mut device.sub, keys);
    let cleared = {
        let kept = Clear.forward(device, (&values, &seen));
        let mut cleared = Transposed::<Chips, HalfSpan, 32>::new();
        VisibleValues::<{ Head::SIZE }, 8>.forward(device, ((&kept, &seen), &mut cleared));
        cleared
    };
    drop(values);
    let (softmax, previous, retired) = Absorb.forward(device, (softmax, product));
    let (scored, rows) = (next, next_rows);
    let top = Raise.forward(device, (&scored, previous, scale));
    let next = Calculate.forward(device, (score, &rows));
    let (weights, softmax) = Weigh.forward(device, (softmax, (scored, top), scale));
    let vreg = Register.forward(device, &cleared);
    drop(cleared);
    let product = Multiply.forward(device, (weights, vreg));
    {
        let first = first;
        visible.stage(device, &first, 0, transposed);
    }
    let (finished, sum) = finish_unit(device, softmax, product);
    let _sums = (sum, retired);
    store(device, &finished);
    Ready {
        rows,
        scored: next,
        second,
    }
}

fn finish_unit<Chips: M, K: AxisName, const KEYS: usize>(
    device: &mut Device,
    softmax: Softmax<Chips, (Peak<Chips>, Peak<Chips, Groups, Rows, GROUP_ROWS, K, KEYS>)>,
    product: Sums<Chips>,
) -> (Attended<Chips>, Sums<Chips>) {
    let OnlineSoftmax {
        max: (held, top),
        sum,
    } = softmax;
    let raised = Maximum.forward(device, &top);
    let factor = Decay::<SLICE_ROWS>.forward(device, (&held, &raised));
    drop((held, top, raised));
    let next = Accumulate.forward(&mut *device, (&sum, &product, &factor));
    drop((factor, product));
    let finished = Average::<Head, { Head::SIZE }>(PhantomData).forward(device, &next);
    (finished, sum)
}
