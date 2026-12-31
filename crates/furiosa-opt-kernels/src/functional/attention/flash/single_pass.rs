//! Bidirectional attention of a 4,096-row query tile over a long key sequence, one chip's heads,
//! each span of keys resting in the tensor register files while the queries stream past it.
//!
//! - A cluster attends one head at a time; the chip's two clusters take a pair of heads.
//! - A span of 2,048 keys spreads over a cluster's 256 slices as eight query groups of 512 rows by
//!   32 key slices of 64 keys. A slice keeps its keys and its values in its tensor register file;
//!   its group's queries stream past the keys through the switch, and the weights it computed
//!   stream past the values.
//! - The values carry 8 channels of ones after their 128, the register's smallest channel group,
//!   so one product holds a row's weighted values and its mass; the products sum over the key
//!   slices onto the slice that holds the row.
//! - Each span's peaks combine over its key slices into every row's running maximum.
//! - `Scores<C>` round to BF16 before they are scaled; the maximum and the products are FP32.
//! - A call names its live keys, a prefix of the spans' keys; a last span whose live keys fit its
//!   first half takes that half alone, 32 keys a slice.

use super::{
    Agreed, AgreedTop, Attended, ChannelMajor, Cluster, Copies, Groups, Head, Key, KeyCount,
    KeyRegister, Keyed, OnlineSoftmax as Softmax, Peak, Queries, Query, QuerySlices, Rowed, Rows,
    START, Scattered, Score, Scores, Seen, Slices, Span, Tail, TailRows, Tokens, Top, Unit,
    Visible, Weights, Whole,
};
use crate::functional::attention::ScaledDotProductAttention;
use crate::primitives::contract::Nest;
use crate::primitives::contramap::Fill;
use crate::primitives::order::{Packets, Turned};
use crate::primitives::reduce::Along;
use crate::primitives::{
    Contract, Reduce, Transport, ZipWith, contract, contramap, reduce, zip_with,
};
use crate::tensor::Chip;
use crate::tensor::live::Live;
use crate::tensor::scalar::F32;
use furiosa_opt_std::prelude::*;

mod half;

axes![Channel = 136];

/// A slice's values channel-major, the head channels followed by the 8 channels of ones.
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
/// A row's weighted values, then its mass in the channels of ones.
type Product<Chips = Chip> = super::Product<Chips, Groups, Rows, Channel>;
type OnlineSoftmax<Chips, Max = Peak<Chips>> = Softmax<Max, Product<Chips>>;

/// A key visibility and where its absent keys may lie, which decides how each span's values enter
/// the sum.
pub(crate) trait Visibility<Spans: AxisName, Chips: M = Chip> {
    /// Whether the visible keys are a prefix, so that the live keys' count says where they end.
    const PREFIX: bool;

    fn keys(&self) -> &Visible<Spans, Chips>;

    /// `value`, span `span`'s values, channel-major into the value and mass channels of
    /// `transposed` for the span's trip.
    fn stage(
        &self,
        device: &mut Device,
        value: &Key<Chips>,
        span: usize,
        transposed: &mut Transposed<Chips>,
    );
}

/// Only the last attended span holds absent keys, so the spans before it enter whole.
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
        Keyed::transpose::<{ Head::SIZE }, _, _, _>(device, value, transposed);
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
        let (kept, seen) = Keyed::keep::<{ Span::SIZE }, _, _>(device, value, self.0, span);
        Trip::visible_values(device, (&kept, &seen), transposed);
    }
}

impl<
    Spans: AxisName,
    Pairs: AxisName,
    V: Visibility<Spans, Chips>,
    Chips: M,
    const SCALE: usize,
    const HALF: bool,
> Sweep<'_, Spans, Pairs, V, Chips, SCALE, HALF>
{
    /// softmax(scale * QKᵀ)V of every row of `query` over the visible keys of the first `spans` spans,
    /// a 4,096-row tile at a time; a tile's first unit lands and scores under the previous tile's last.
    fn run<R: AxisName>(
        &self,
        device: &mut Device,
        query: &Queries<R, Pairs, Chips>,
        output: &mut Queries<R, Pairs, Chips>,
        interval: Live<(), R>,
    ) {
        let (key, value, visible) = (self.key, self.value, self.visible);
        const {
            assert!(
                R::SIZE >= Rows::SIZE,
                "the query envelope holds one whole tile"
            )
        };
        // The entry skips empty intervals. Each remaining interval needs at least one whole
        // tile because the first landing and score execute before the tile loop.
        let rows = interval.rows().max(Rows::SIZE);
        let start = interval.start().min(R::SIZE - rows);
        // A quarter tile left over is the tail of four head pairs at once; any other remainder is a
        // last tile that ends at the last row and repeats rows the tile before it attended.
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
        let ones = transposed
            .view_mut()
            .tile::<m![Channel], 8, m![Channel = 8 #{!} Channel, Span % 64]>(Head::SIZE);
        contramap::<DmTensor<_, _, _, _, _>, { Transport::Direct(Tu::Sub) }, (), _>(
            device,
            (Fill::<{ bf16::from_f32(1.0).to_bits() as u32 }>, ones),
        );
        let landed = Landed::of::<Whole, _, _, _>(device, (query, key, value), start, 0);
        let mut ready = {
            let Landed {
                rows,
                keys,
                first,
                later,
                values,
            } = landed;
            let scored = {
                let score = Trip::load_score::<{ Tu::Main }>(device, keys);
                Rowed::calculate(device, score, &rows)
            };
            {
                let first = first;
                visible.stage(device, &first, 0, &mut transposed);
            }
            Ready {
                rows,
                scored,
                later,
                values,
            }
        };
        // Every tile but the last: its last pair lands the next tile's first.
        for tile in 0..tiles - 1 {
            let (from, next) = (first_row(tile), first_row(tile + 1));
            #[unroll]
            for pair in 0..pairs {
                let wraps = (pair + 1) / pairs;
                ready = self.unit::<Whole>(
                    device,
                    (ready, &mut transposed),
                    (pair, |device: &mut Device| {
                        Landed::of::<Whole, _, _, _>(
                            device,
                            (query, key, value),
                            from + (next - from) * wraps,
                            (pair + 1) % pairs,
                        )
                    }),
                    |device: &mut Device, attended: &Attended<Chips>| {
                        Whole::store(device, attended, (&mut *output, from), pair)
                    },
                );
            }
        }
        let from = first_row(tiles - 1);
        #[unroll]
        for pair in 0..pairs - 1 {
            ready = self.unit::<Whole>(
                device,
                (ready, &mut transposed),
                (pair, |device: &mut Device| {
                    Landed::of::<Whole, _, _, _>(device, (query, key, value), from, pair + 1)
                }),
                |device: &mut Device, attended: &Attended<Chips>| {
                    Whole::store(device, attended, (&mut *output, from), pair)
                },
            );
        }
        let last = pairs - 1;
        let store_last = |device: &mut Device, attended: &Attended<Chips>| {
            Whole::store(device, attended, (&mut *output, from), last)
        };
        if tail {
            let at = start + rows - TailRows::SIZE;
            ready = self.unit::<Whole>(
                device,
                (ready, &mut transposed),
                (last, |device: &mut Device| {
                    Landed::of::<Tail, _, _, _>(device, (query, key, value), at, 0)
                }),
                store_last,
            );
            let units = const { Pairs::SIZE.div_ceil(<Tail as Unit<Pairs>>::PAIRS) };
            #[unroll]
            for unit in 0..units {
                let next = (unit + 1).min(units - 1);
                ready = self.unit::<Tail>(
                    device,
                    (ready, &mut transposed),
                    (unit, |device: &mut Device| {
                        Landed::of::<Tail, _, _, _>(device, (query, key, value), at, next)
                    }),
                    |device: &mut Device, attended: &Attended<Chips>| {
                        Tail::store(device, attended, (&mut *output, at), unit)
                    },
                );
            }
        } else {
            ready = self.unit::<Whole>(
                device,
                (ready, &mut transposed),
                (last, |device: &mut Device| {
                    Landed::of::<Whole, _, _, _>(device, (query, key, value), from, last)
                }),
                store_last,
            );
        }
        drop(ready);
    }
}

/// What every unit of a call sweeps: the keys and values of its spans, their visibility, and the
/// live spans; `SCALE` holds the bits of the FP32 scale, and `HALF` whether no live key lies past
/// the first half of the last span.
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
    Spans: AxisName,
    Pairs: AxisName,
    V: Visibility<Spans, Chips>,
    Chips: M,
    const SCALE: usize,
    const HALF: bool,
> Sweep<'_, Spans, Pairs, V, Chips, SCALE, HALF>
{
    /// Unit `unit` of kind `U` from `ready`: its last span runs while `following` lands the next
    /// unit and Main scores that unit's first span; `store` takes the rows, the next unit returns.
    fn unit<U: Unit<Pairs>>(
        &self,
        device: &mut Device,
        (ready, transposed): (Ready<Chips>, &mut Transposed<Chips>),
        (unit, following): (usize, impl FnOnce(&mut Device) -> Landed<Chips>),
        store: impl FnOnce(&mut Device, &Attended<Chips>),
    ) -> Ready<Chips> {
        let (key, value, visible, live) = (self.key, self.value, self.visible, self.live);
        let scale = const { f32::from_bits(SCALE as u32) };
        let Ready {
            rows,
            scored,
            later,
            values,
        } = ready;
        let score = Trip::load_score::<{ Tu::Main }>(device, later);
        let mut held = Peak::<Chips>::new();
        contramap::<DmTensor<_, _, _, _, _>, { Transport::Direct(Tu::Sub) }, (), _>(
            device,
            (Fill::<{ START.to_bits() }>, held.view_mut()),
        );
        let previous = Rowed::maximum(device, &held);
        let mut sum = Product::<Chips>::new();
        contramap::<DmTensor<_, _, _, _, _>, { Transport::Direct(Tu::Sub) }, (), _>(
            device,
            (Fill::<0>, sum.view_mut()),
        );
        let mut trip = Trip {
            score,
            scored,
            previous,
            values,
            softmax: OnlineSoftmax { max: held, sum },
        };
        // A trip leaves its results apart from what it reads: trips run in pairs, the second writing
        // where the first read, and an odd last trip's results are copied there.
        let trips = live - 3;
        let mut run = |device: &mut Device,
                       trip: Trip<Chips>,
                       mut values: Key<Chips>,
                       step: usize| {
            let span = (step + 2).min(Spans::SIZE - 1);
            let keys = U::tokens::<_, _, Span, 64, { Span::SIZE }>(device, key, unit, span);
            U::stage::<_, _, Span, 64, { Span::SIZE }>(device, value, (unit, span), &mut values);
            let staged = (visible, step + 1, &mut *transposed);
            self.trip(device, trip, (&rows, staged), (keys, values))
        };
        for pair in 0..trips / 2 {
            let (first, read) = run(device, trip, Key::new(), 2 * pair);
            (trip, _) = run(device, first, read, 2 * pair + 1);
        }
        for _ in 0..trips % 2 {
            let (last, _) = run(device, trip, Key::new(), trips - 1);
            trip = last.copied(device);
        }
        if const { HALF } {
            return self.half::<U>(device, (trip, rows, transposed), (unit, following), store);
        }
        let landed = (
            U::tokens::<_, _, Span, 64, { Span::SIZE }>(device, key, unit, live - 1),
            U::tokens::<_, _, Span, 64, { Span::SIZE }>(device, value, unit, live - 1),
        );
        let (
            Trip {
                score,
                scored,
                previous,
                values,
                softmax,
            },
            _,
        ) = self.trip(
            &mut *device,
            trip,
            (&rows, (visible, live - 2, &mut *transposed)),
            landed,
        );
        let following = following(device);
        let top = Trip::raise(device, &scored, previous, scale);
        let next = Rowed::calculate(device, score, &rows);
        drop(rows);
        let (weights, softmax) = Trip::weigh(device, softmax, (scored, top), scale);
        let vreg = Trip::register(device, &*transposed);
        let product = Trip::multiply(device, weights, vreg);
        let cleared = {
            let (kept, seen) =
                Keyed::keep::<{ Span::SIZE }, _, _>(device, &values, visible.keys(), live - 1);
            let mut transposed = Transposed::<Chips>::new();
            Trip::visible_values(device, (&kept, &seen), &mut transposed);
            transposed
        };
        let (softmax, previous, retired) = Rowed::absorb(device, softmax, product);
        let scored = next;
        // The last span, while Main scores the next unit's first span.
        let Landed {
            rows,
            keys,
            first,
            later,
            values,
        } = following;
        let top = Trip::raise(device, &scored, previous, scale);
        let next = {
            let score = Trip::load_score::<{ Tu::Main }>(device, keys);
            Rowed::calculate(device, score, &rows)
        };
        let (weights, softmax) = Trip::weigh(device, softmax, (scored, top), scale);
        let vreg = {
            let cleared = cleared;
            Trip::register(device, &cleared)
        };
        let product = Trip::multiply(device, weights, vreg);
        {
            let first = first;
            visible.stage(device, &first, 0, transposed);
        }
        let (finished, sum) = {
            let Softmax {
                max: (held, top),
                sum,
            } = softmax;
            let raised = Rowed::maximum(device, &top);
            let factor = Rowed::decay::<16, _>(device, &held, &raised);
            drop((held, top, raised));
            let next = Rowed::accumulate(device, &sum, &product, &factor);
            drop((factor, product));
            let finished = Rowed::average::<Head, { Head::SIZE }, _, _, _>(device, &next);
            (finished, sum)
        };
        // Retired sums keep their original allocation lifetimes through the unit's store.
        let _sums = (sum, retired);
        let attended = finished;
        store(device, &attended);
        Ready {
            rows,
            scored: next,
            later,
            values,
        }
    }
}

/// A unit's queries and its first two spans' keys and values.
struct Landed<Chips: M> {
    rows: Query<Chips>,
    keys: Key<Chips>,
    first: Key<Chips>,
    later: Key<Chips>,
    values: Key<Chips>,
}

/// A unit ready for its first trip, all in data memory so it may cross a loop: its queries, its
/// first span's scores, and its second span's keys and values; its first span's values are staged.
struct Ready<Chips: M> {
    rows: Query<Chips>,
    scored: Scores<Chips>,
    later: Key<Chips>,
    values: Key<Chips>,
}

/// What trip c hands the next: span c's scores, the running maximum and sum before span c, and
/// span c + 1's keys in the register file and its values.
struct Trip<Chips: M> {
    score: Score<Chips>,
    scored: Scores<Chips>,
    previous: AgreedTop<Chips>,
    values: Key<Chips>,
    softmax: OnlineSoftmax<Chips>,
}

impl<Chips: M> Trip<Chips> {
    /// The same results, those in data memory in tensors of their own.
    fn copied(self, device: &mut Device) -> Self {
        let OnlineSoftmax { max, sum } = self.softmax;
        Self {
            scored: contramap::<DmTensor<_, _, _, _, _>, { Transport::Tdma }, (), _>(
                device,
                &self.scored,
            ),
            values: contramap::<DmTensor<_, _, _, _, _>, { Transport::Tdma }, (), _>(
                device,
                &self.values,
            ),
            softmax: OnlineSoftmax {
                max: contramap::<DmTensor<_, _, _, _, _>, { Transport::Tdma }, (), _>(device, &max),
                sum: contramap::<DmTensor<_, _, _, _, _>, { Transport::Tdma }, (), _>(device, &sum),
            },
            ..self
        }
    }
}

impl<
    Spans: AxisName,
    Pairs: AxisName,
    V: Visibility<Spans, Chips>,
    Chips: M,
    const SCALE: usize,
    const HALF: bool,
> Sweep<'_, Spans, Pairs, V, Chips, SCALE, HALF>
{
    /// Trip `c`: span c + 1's scores, span c's values weighed into the sum and handed back; the last
    /// operand holds span c + 2's keys and values, `staged` the buffers span c + 1 transposes into.
    fn trip(
        &self,
        device: &mut Device,
        trip: Trip<Chips>,
        (rows, staged): (&Query<Chips>, (&V, usize, &mut Transposed<Chips>)),
        (next_keys, next_values): (Key<Chips>, Key<Chips>),
    ) -> (Trip<Chips>, Key<Chips>) {
        let Trip {
            score,
            scored,
            previous,
            values,
            softmax,
        } = trip;
        let (visible, span, transposed) = staged;
        let scale = const { f32::from_bits(SCALE as u32) };
        // Sub raises the maximum first, so the pass starts as soon as the last trip's sum is in.
        let top = Trip::raise(device, &scored, previous, scale);
        let next = Rowed::calculate(device, score, rows);
        let (weights, softmax) = Trip::weigh(device, softmax, (scored, top), scale);
        let vreg = Trip::register(device, &*transposed);
        let product = Trip::multiply(device, weights, vreg);
        visible.stage(device, &values, span, transposed);
        let (softmax, previous, _sum) = Rowed::absorb(device, softmax, product);
        let results = Trip {
            score: Trip::load_score::<{ Tu::Main }>(device, next_keys),
            scored: next,
            previous,
            values: next_values,
            softmax,
        };
        (results, values)
    }
}

impl<Chips: M> Landed<Chips> {
    /// Unit `unit` of the query rows from row `from`, its queries and its first two spans in flight.
    #[inline(always)]
    fn of<U: Unit<Pairs>, Q: AxisName, Spans: AxisName, Pairs: AxisName>(
        device: &mut Device,
        (query, key, value): (
            &Queries<Q, Pairs, Chips>,
            &Tokens<Spans, Pairs, Chips>,
            &Tokens<Spans, Pairs, Chips>,
        ),
        from: usize,
        unit: usize,
    ) -> Landed<Chips> {
        Landed {
            rows: U::queries(device, query, from, unit),
            keys: U::tokens::<_, _, Span, 64, { Span::SIZE }>(device, key, unit, 0),
            first: U::tokens::<_, _, Span, 64, { Span::SIZE }>(device, value, unit, 0),
            later: U::tokens::<_, _, Span, 64, { Span::SIZE }>(
                device,
                key,
                unit,
                1.min(Spans::SIZE - 1),
            ),
            values: U::tokens::<_, _, Span, 64, { Span::SIZE }>(
                device,
                value,
                unit,
                1.min(Spans::SIZE - 1),
            ),
        }
    }
}

impl<Chips: M> Trip<Chips> {
    /// `key` into the register file by `T`: a load by Main holds Sub too, while Sub can load under a
    /// running product.
    #[inline(always)]
    fn load_score<const T: Tu>(device: &mut Device, key: Key<Chips>) -> Score<Chips> {
        type Order = Packets<m![Span % 8, Span % 64 / 16, Head / 16, Span % 16 / 8], m![Head % 16]>;
        // No transport can be named by a parameter.
        Score(if const { matches!(T, Tu::Main) } {
            contramap::<KeyRegister<Chips>, { Transport::Direct(Tu::Main) }, Order, _>(
                device,
                key.view(),
            )
        } else {
            contramap::<KeyRegister<Chips>, { Transport::Direct(Tu::Sub) }, Order, _>(
                device,
                key.view(),
            )
        })
    }
}

/// Bidirectional attention of the live query rows in one pass over the keys `visible` admits.
impl<
    R: AxisName,
    Spans: AxisName,
    Pairs: AxisName,
    Chips: M,
    V: Visibility<Spans, Chips>,
    const BITS: usize,
> ScaledDotProductAttention
    for (
        Live<&Queries<R, Pairs, Chips>, R>,
        &Tokens<Spans, Pairs, Chips>,
        &Tokens<Spans, Pairs, Chips>,
        (&V, &KeyCount<Spans, Chips>),
        F32<BITS>,
    )
{
    type Output = Live<Queries<R, Pairs, Chips>, R>;

    #[inline(always)]
    fn execute(self, device: &mut Device) -> Self::Output {
        let (query, key, value, (visible, spans), _) = self;
        let interval = query.with(());
        let query = *query.value();
        let mut output = HbmTensor::new();
        if interval.rows() == 0 {
            return interval.with(output);
        }
        let keys = spans.extent();
        #[expect(
            clippy::manual_div_ceil,
            reason = "a loop over a sum is allocated for exactly the envelope's trips"
        )]
        let live = (keys + Span::SIZE - 1) / Span::SIZE;
        // The last span's live keys within its first half take the half span's geometry.
        let short = V::PREFIX && keys - (live - 1) * Span::SIZE <= half::HalfSpan::SIZE;
        if short {
            Sweep::<_, _, _, _, BITS, true> {
                key,
                value,
                visible,
                live,
            }
            .run(device, query, &mut output, interval);
        } else {
            Sweep::<_, _, _, _, BITS, false> {
                key,
                value,
                visible,
                live,
            }
            .run(device, query, &mut output, interval);
        }
        interval.with(output)
    }
}

impl<Chips: M> Trip<Chips> {
    /// `held` raised to each row's scaled scores over its group's key slices in one pass; rounding
    /// a product by a positive scale keeps the order, so scaling first keeps the maximum.
    #[inline(always)]
    fn raise<K: AxisName, const KEYS: usize>(
        device: &mut Device,
        scores: &Scores<Chips, Groups, Rows, 512, K, KEYS>,
        held: AgreedTop<Chips>,
        scale: f32,
    ) -> Peak<Chips> {
        // A group's key slices hold the same running maximum; only the slice axis is renamed.
        let held: Top<Chips, Groups, Rows, 512, K, KEYS> = held.relabel();
        let raised: DmTensor<f32, Chips, Cluster, Agreed, m![Rows % 512]> = reduce(
            device,
            Reduce::<
                { ReduceOp::Max },
                DmTensor<f32, Chips, Cluster, Agreed, m![Rows % 512]>,
                Along<
                    K,
                    Packets<
                        m![Rows % 512, K % { KEYS } / 8],
                        m![K % 8],
                        m![K % 8],
                        m![Rows % 512, K % { KEYS } / 16],
                        m![K % 16],
                    >,
                    m![Rows % 512],
                    Turned<m![Rows % 512 / 2], m![Rows % 2]>,
                    true,
                >,
                { Tu::Sub },
            >::on(|x| x.narrow().mul(scale), |m| m.pad().max(&held)),
            scores.view(),
        );
        // Every key slice of a group received the same maximum.
        raised.relabel()
    }

    #[inline(always)]
    fn weigh<K: AxisName, const KEYS: usize>(
        device: &mut Device,
        softmax: OnlineSoftmax<Chips>,
        (scores, top): (Scores<Chips, Groups, Rows, 512, K, KEYS>, Peak<Chips>),
        scale: f32,
    ) -> (
        Weights<Chips, Groups, Rows, 512, K, KEYS>,
        OnlineSoftmax<Chips, (Peak<Chips>, Peak<Chips>)>,
    ) {
        let values = {
            // A group's key slices hold the same maximum; only the slice axis is renamed.
            let peak = top
                .view()
                .relabel::<Chips, Cluster, Slices<Groups, K, KEYS>, m![Rows % 512]>();
            let operand: Top<Chips, Groups, Rows, 512, K, KEYS> =
                contramap::<VrfTensor<_, _, _, _, _>, { Transport::Direct(Tu::Sub) }, (), _>(
                    device, peak,
                );
            zip_with(
                device,
                ZipWith::<DmTensor<bf16, _, _, _, _>, (), { Tu::Sub }>::on(
                    |x, (operand, scale): (_, f32)| x.mul_add(-scale, operand).neg_exp(),
                ),
                (scores.view(), (&operand, scale)),
            )
        };
        (
            Weights { values },
            Softmax {
                max: (softmax.max, top),
                sum: softmax.sum,
            },
        )
    }

    #[inline(always)]
    fn register<K: AxisName, const KEYS: usize>(
        device: &mut Device,
        value: &Transposed<Chips, K, KEYS>,
    ) -> ValueRegister<Chips, K, KEYS> {
        contramap::<
            ValueRegister<Chips, K, KEYS>,
            { Transport::Direct(Tu::Main) },
            Packets<m![Channel % 8, K % { KEYS } / 16, Channel / 8], m![K % 16]>,
            _,
        >(device, value.view())
    }

    /// Kept values channel-major into `transposed`, whose mass channels take the keys' visibility in
    /// place of ones.
    #[inline(always)]
    fn visible_values<K: AxisName, const KEYS: usize>(
        device: &mut Device,
        (kept, seen): (
            &Key<Chips, Groups, Head, K, KEYS>,
            &Seen<Chips, Groups, K, KEYS>,
        ),
        transposed: &mut Transposed<Chips, K, KEYS>,
    ) {
        Keyed::transpose::<{ Head::SIZE }, _, _, _>(device, kept, &mut *transposed);
        let mass = transposed
            .view_mut()
            .tile::<m![Channel], 8, m![Channel = 8 #{!} Channel, K % { KEYS }]>(Head::SIZE);
        // SAFETY: the visibility is written to every mass channel.
        let mass = unsafe {
            mass.reshape::<Chips, Cluster, Slices<Groups, K, KEYS>, m![[8] #{!} Channel, K % { KEYS }]>(
        )
        };
        contramap::<
            DmTensor<bf16, Chips, Cluster, Slices<Groups, K, KEYS>, m![[8], K % { KEYS }]>,
            { Transport::Direct(Tu::Sub) },
            Packets<m![8, K % { KEYS } / 16], m![K % 16]>,
            _,
        >(device, (seen.view(), mass));
    }

    /// Every row's weighted values and mass against the slice's keys, summed over the group's key
    /// slices onto the row's own slice.
    #[inline(always)]
    fn multiply<K: AxisName, const KEYS: usize>(
        device: &mut Device,
        weights: Weights<Chips, Groups, Rows, 512, K, KEYS>,
        value: ValueRegister<Chips, K, KEYS>,
    ) -> Product<Chips> {
        let weights = weights.values;
        // Each weight packet meets every channel group of the register, so the weights stream once.
        type Fetch<K, const KEYS: usize> = m![Rows % 16 / 2, Rows % 512 / 16, K % { KEYS } / 16];
        type Steps<K, const KEYS: usize> = m![{ Fetch<K, KEYS> }, Channel / 8];
        type Sums = m![Rows % 16 / 2, Rows % 512 / 16, Channel / 8];
        let mut product = Product::<Chips>::new();
        contract(
            &mut *device,
            Contract::<
                DmTensor<f32, _, _, QuerySlices, m![1]>,
                { Transport::Direct(Tu::Main) },
                Nest<
                    Packets<
                        m![{ Fetch<K, KEYS> }, Rows % 2],
                        m![K % 16],
                        m![K % 16],
                        Fetch<K, KEYS>,
                        m![Rows % 2, K % 16],
                    >,
                    Packets<Steps<K, KEYS>, m![Rows % 2, K % 16]>,
                    Packets<Sums, m![Rows % 2]>,
                    Packets<m![{ Sums }, Rows % 2], m![Channel % 8]>,
                >,
            >::then(LaneMode::Interleaved, |x| {
                x.reduce_slices::<{ ReduceOp::Sum }, _, m![Rows % 16 / 2, Channel / 8, Rows % 2]>()
            }),
            (weights.view(), &value, product.view_mut()),
        );
        product
    }
}
