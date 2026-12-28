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
    Absorb, Accumulate, Agreed, AgreedTop, Attended, Average, Calculate, ChannelMajor, Clear,
    Cluster, Copies, Decay, Groups, Head, Keep, Key, KeyCount, KeyRegister, Maximum,
    OnlineSoftmax as Softmax, Peak, Queries, Query, QuerySlices, Rows, START, Scattered, Score,
    Scores, Seen, Slices, Span, Tail, TailRows, Tokens, Top, Transpose, Unit, Visible, Weights,
    Whole,
};
use crate::Module;
use crate::ops::functional::attention::{Attention, Flash, Strategy};
use crate::ops::primitives::fold::dot::products::{Between, Products, Stay, Turned};
use crate::ops::primitives::method::{Direct, Main, Sub, TensorUnit};
use crate::ops::primitives::{
    Along, Contramap, Everywhere, Fold, Monoid, Ordered, Packets, ZipWith,
};
use crate::tensor::live::Live;
use crate::tensor::parallel::Chip;
use crate::tensor::scalar::F32;
use core::marker::PhantomData;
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
trait Visibility<Spans: AxisName, Chips: M = Chip> {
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
        VisibleValues.forward(device, ((&kept, &seen), transposed));
    }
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
    Module<(
        &Queries<R, Pairs, Chips>,
        &mut Queries<R, Pairs, Chips>,
        Live<(), R>,
    )> for Sweep<'_, Spans, Pairs, V, Chips, SCALE, HALF>
{
    /// softmax(scale * QKᵀ)V of every row of `query` over the visible keys of the first `spans` spans,
    /// a 4,096-row tile at a time; a tile's first unit lands and scores under the previous tile's last.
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
        transposed
            .view_mut()
            .tile::<m![Channel], 8, m![Channel = 8 #{!} Channel, Span % 64]>(Head::SIZE)
            .memset(const { bf16::from_f32(1.0) }, &mut device.sub);
        let landed = Landing::<Whole>(core::marker::PhantomData)
            .forward(device, ((query, key, value), start, 0));
        let mut ready = {
            let Landed {
                rows,
                keys,
                first,
                later,
                values,
            } = landed;
            let scored = {
                let score = LoadScore.forward(device, Main, keys);
                Calculate.forward(device, (score, &rows))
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
                ready = UnitSweep::<Whole, _>(core::marker::PhantomData, self).forward(
                    device,
                    (
                        (ready, &mut transposed),
                        (pair, |device: &mut Device| {
                            Landing::<Whole>(core::marker::PhantomData).forward(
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
            ready = UnitSweep::<Whole, _>(core::marker::PhantomData, self).forward(
                device,
                (
                    (ready, &mut transposed),
                    (pair, |device: &mut Device| {
                        Landing::<Whole>(core::marker::PhantomData)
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
            ready = UnitSweep::<Whole, _>(core::marker::PhantomData, self).forward(
                device,
                (
                    (ready, &mut transposed),
                    (last, |device: &mut Device| {
                        Landing::<Tail>(core::marker::PhantomData)
                            .forward(device, ((query, key, value), at, 0))
                    }),
                    store_last,
                ),
            );
            let units = const { Pairs::SIZE.div_ceil(<Tail as Unit<Pairs>>::PAIRS) };
            #[unroll]
            for unit in 0..units {
                let next = (unit + 1).min(units - 1);
                ready = UnitSweep::<Tail, _>(core::marker::PhantomData, self).forward(
                    device,
                    (
                        (ready, &mut transposed),
                        (unit, |device: &mut Device| {
                            Landing::<Tail>(core::marker::PhantomData)
                                .forward(device, ((query, key, value), at, next))
                        }),
                        |device: &mut Device, attended: &Attended<Chips>| {
                            Tail::store(device, attended, (&mut *output, at), unit)
                        },
                    ),
                );
            }
        } else {
            ready = UnitSweep::<Whole, _>(core::marker::PhantomData, self).forward(
                device,
                (
                    (ready, &mut transposed),
                    (last, |device: &mut Device| {
                        Landing::<Whole>(core::marker::PhantomData)
                            .forward(device, ((query, key, value), from, last))
                    }),
                    store_last,
                ),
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

struct UnitSweep<'a, U, S>(core::marker::PhantomData<U>, &'a S);

impl<
    Spans: AxisName,
    Pairs: AxisName,
    V: Visibility<Spans, Chips>,
    Chips: M,
    const SCALE: usize,
    const HALF: bool,
    U: Unit<Pairs>,
    F: FnOnce(&mut Device) -> Landed<Chips>,
    S: FnOnce(&mut Device, &Attended<Chips>),
> Module<((Ready<Chips>, &mut Transposed<Chips>), (usize, F), S)>
    for UnitSweep<'_, U, Sweep<'_, Spans, Pairs, V, Chips, SCALE, HALF>>
{
    type Output = Ready<Chips>;

    /// Unit `unit` of kind `U` from `ready`: its last span runs while `following` lands the next
    /// unit and Main scores that unit's first span; `store` takes the rows, the next unit returns.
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
            later,
            values,
        } = ready;
        let score = LoadScore.forward(device, Main, later);
        let mut held = Peak::<Chips>::new();
        held.view_mut().memset(START, &mut device.sub);
        let previous = Maximum.forward(device, &held);
        let mut sum = Product::<Chips>::new();
        sum.view_mut().memset(0.0, &mut device.sub);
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
            U::to_dm::<_, _, Span, 64, { Span::SIZE }>(device, value, (unit, span), &mut values);
            let staged = (visible, step + 1, &mut *transposed);
            self.1
                .forward(device, (trip, (&rows, staged), (keys, values)))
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
            return half::Finish::<U, _>(core::marker::PhantomData, self.1)
                .forward(device, ((trip, rows, transposed), (unit, following), store));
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
        ) = self.1.forward(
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
            let (kept, seen) =
                Keep::<{ Span::SIZE }>.forward(device, (&values, visible.keys(), live - 1));
            let mut transposed = Transposed::<Chips>::new();
            VisibleValues.forward(device, ((&kept, &seen), &mut transposed));
            transposed
        };
        let (softmax, previous, retired) = Absorb.forward(device, (softmax, product));
        let scored = next;
        // The last span, while Main scores the next unit's first span.
        let Landed {
            rows,
            keys,
            first,
            later,
            values,
        } = following;
        let top = Raise.forward(device, (&scored, previous, scale));
        let next = {
            let score = LoadScore.forward(device, Main, keys);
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
        let (finished, sum) = {
            let Softmax {
                max: (held, top),
                sum,
            } = softmax;
            let raised = Maximum.forward(device, &top);
            let factor = Decay::<16>.forward(device, (&held, &raised));
            drop((held, top, raised));
            let next = Accumulate.forward(&mut *device, (&sum, &product, &factor));
            drop((factor, product));
            let finished = Average::<Head, { Head::SIZE }>(PhantomData).forward(device, &next);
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

struct Landing<U>(core::marker::PhantomData<U>);

impl<Chips: M, U: Unit<Pairs>, Q: AxisName, Spans: AxisName, Pairs: AxisName>
    Module<(
        (
            &Queries<Q, Pairs, Chips>,
            &Tokens<Spans, Pairs, Chips>,
            &Tokens<Spans, Pairs, Chips>,
        ),
        usize,
        usize,
    )> for Landing<U>
{
    type Output = Landed<Chips>;

    fn forward(
        &self,
        device: &mut Device,
        ((query, key, value), from, unit): (
            (
                &Queries<Q, Pairs, Chips>,
                &Tokens<Spans, Pairs, Chips>,
                &Tokens<Spans, Pairs, Chips>,
            ),
            usize,
            usize,
        ),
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
            scored: self.scored.to_dm(&mut device.tdma),
            values: self.values.to_dm(&mut device.tdma),
            softmax: OnlineSoftmax {
                max: max.to_dm(&mut device.tdma),
                sum: sum.to_dm(&mut device.tdma),
            },
            ..self
        }
    }
}

/// Trip `c`: span c + 1's scores, span c's values weighed into the sum and handed back; `landed`
/// holds span c + 2's keys and values, `staged` the buffers span c + 1 transposes into.
impl<
    Spans: AxisName,
    Pairs: AxisName,
    V: Visibility<Spans, Chips>,
    Chips: M,
    const SCALE: usize,
    const HALF: bool,
>
    Module<(
        Trip<Chips>,
        (&Query<Chips>, (&V, usize, &mut Transposed<Chips>)),
        (Key<Chips>, Key<Chips>),
    )> for Sweep<'_, Spans, Pairs, V, Chips, SCALE, HALF>
{
    type Output = (Trip<Chips>, Key<Chips>);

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
        // Sub raises the maximum first, so the pass starts as soon as the last trip's sum is in.
        let top = Raise.forward(device, (&scored, previous, scale));
        let next = Calculate.forward(device, (score, rows));
        let (weights, softmax) = Weigh.forward(device, (softmax, (scored, top), scale));
        let vreg = Register.forward(device, &*transposed);
        let product = Multiply.forward(device, (weights, vreg));
        visible.stage(device, &values, span, transposed);
        let (softmax, previous, _sum) = Absorb.forward(device, (softmax, product));
        let results = Trip {
            score: LoadScore.forward(device, Main, next_keys),
            scored: next,
            previous,
            values: next_values,
            softmax,
        };
        (results, values)
    }
}

struct LoadScore;

impl LoadScore {
    /// `key` into the register file by `unit`: a load by Main holds Sub too, while Sub can load
    /// under a running product.
    fn forward<const T: Tu, Unit: TensorUnit<Context = TuContext<T>>, Chips: M>(
        &self,
        device: &mut Device,
        _: Unit,
        key: Key<Chips>,
    ) -> Score<Chips> {
        Score(
            Contramap::<
                KeyRegister<Chips>,
                Ordered<
                    Packets<m![Span % 8, Span % 64 / 16, Head / 16, Span % 16 / 8], m![Head % 16]>,
                    Unit,
                >,
            >::new()
            .forward(device, key.view()),
        )
    }
}

struct Raise;

impl<Chips: M, K: AxisName, const KEYS: usize>
    Module<(
        &Scores<Chips, Groups, Rows, 512, K, KEYS>,
        AgreedTop<Chips>,
        f32,
    )> for Raise
{
    type Output = Peak<Chips>;

    /// `held` raised to each row's scaled scores over its group's key slices in one pass; rounding
    /// a product by a positive scale keeps the order, so scaling first keeps the maximum.
    fn forward(
        &self,
        device: &mut Device,
        (scores, held, scale): (
            &Scores<Chips, Groups, Rows, 512, K, KEYS>,
            AgreedTop<Chips>,
            f32,
        ),
    ) -> Self::Output {
        // SAFETY: a group's key slices hold the same running maximum; only the slice axis is renamed.
        let held: Top<Chips, Groups, Rows, 512, K, KEYS> = unsafe { held.reshape() };
        let raised: DmTensor<f32, Chips, Cluster, Agreed, m![Rows % 512]> =
            Fold::<
                { Monoid::Max },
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
                    Turned<(), m![Rows % 512 / 2], m![Rows % 2]>,
                    Everywhere,
                >,
            >::on(Sub, |x| x.narrow().mul(scale), |m| m.pad().max(&held))
            .forward(device, scores.view());
        // SAFETY: every key slice of a group received the same maximum.
        unsafe { raised.reshape() }
    }
}

struct Weigh;

impl<Chips: M, K: AxisName, const KEYS: usize>
    Module<(
        OnlineSoftmax<Chips>,
        (Scores<Chips, Groups, Rows, 512, K, KEYS>, Peak<Chips>),
        f32,
    )> for Weigh
{
    type Output = (
        Weights<Chips, Groups, Rows, 512, K, KEYS>,
        OnlineSoftmax<Chips, (Peak<Chips>, Peak<Chips>)>,
    );

    fn forward(
        &self,
        device: &mut Device,
        (softmax, (scores, top), scale): (
            OnlineSoftmax<Chips>,
            (Scores<Chips, Groups, Rows, 512, K, KEYS>, Peak<Chips>),
            f32,
        ),
    ) -> Self::Output {
        let values = {
            // SAFETY: a group's key slices hold the same maximum; only the slice axis is renamed.
            let peak = unsafe {
                top.view()
                    .reshape::<Chips, Cluster, Slices<Groups, K, KEYS>, m![Rows % 512]>()
            };
            let operand: Top<Chips, Groups, Rows, 512, K, KEYS> =
                Contramap::<VrfTensor<_, _, _, _, _>, Direct<Sub>>::new().forward(device, peak);
            ZipWith::<DmTensor<bf16, _, _, _, _>>::on(Sub, |x, (operand, scale)| {
                x.fma_neg_scale(operand, scale).neg_exp()
            })
            .forward(device, (scores.view(), (&operand, scale)))
        };
        (
            Weights { values },
            Softmax {
                max: (softmax.max, top),
                sum: softmax.sum,
            },
        )
    }
}

struct Register;

impl<Chips: M, K: AxisName, const KEYS: usize> Module<&Transposed<Chips, K, KEYS>> for Register {
    type Output = ValueRegister<Chips, K, KEYS>;

    fn forward(&self, device: &mut Device, value: &Transposed<Chips, K, KEYS>) -> Self::Output {
        Contramap::<
            ValueRegister<Chips, K, KEYS>,
            Ordered<Packets<m![Channel % 8, K % { KEYS } / 16, Channel / 8], m![K % 16]>, Main>,
        >::new()
        .forward(device, value.view())
    }
}

struct VisibleValues;

impl<Chips: M, K: AxisName, const KEYS: usize>
    Module<(
        (
            &Key<Chips, Groups, Head, K, KEYS>,
            &Seen<Chips, Groups, K, KEYS>,
        ),
        &mut Transposed<Chips, K, KEYS>,
    )> for VisibleValues
{
    type Output = ();

    /// Kept values channel-major into `transposed`, whose mass channels take the keys' visibility in
    /// place of ones.
    fn forward(
        &self,
        device: &mut Device,
        ((kept, seen), transposed): (
            (
                &Key<Chips, Groups, Head, K, KEYS>,
                &Seen<Chips, Groups, K, KEYS>,
            ),
            &mut Transposed<Chips, K, KEYS>,
        ),
    ) {
        Transpose::<{ Head::SIZE }>.forward(device, (kept, &mut *transposed));
        let mass = transposed
            .view_mut()
            .tile::<m![Channel], 8, m![Channel = 8 #{!} Channel, K % { KEYS }]>(Head::SIZE);
        // SAFETY: each mass channel holds the same visibility; only the broadcast axis is renamed.
        let mass = unsafe {
            mass.reshape::<Chips, Cluster, Slices<Groups, K, KEYS>, m![[8] #{!} Channel, K % { KEYS }]>()
        };
        Contramap::<
            DmTensor<bf16, Chips, Cluster, Slices<Groups, K, KEYS>, m![[8], K % { KEYS }]>,
            Ordered<Packets<m![8, K % { KEYS } / 16], m![K % 16]>, Sub>,
        >::new()
        .forward(device, (seen.view(), mass));
    }
}

struct Multiply;

impl<Chips: M, K: AxisName, const KEYS: usize>
    Module<(
        Weights<Chips, Groups, Rows, 512, K, KEYS>,
        ValueRegister<Chips, K, KEYS>,
    )> for Multiply
{
    type Output = Product<Chips>;

    /// Every row's weighted values and mass against the slice's keys, summed over the group's key
    /// slices onto the row's own slice.
    fn forward(
        &self,
        device: &mut Device,
        (weights, value): (
            Weights<Chips, Groups, Rows, 512, K, KEYS>,
            ValueRegister<Chips, K, KEYS>,
        ),
    ) -> Self::Output {
        let weights = weights.values;
        // Each weight packet meets every channel group of the register, so the weights stream once.
        type Fetch<K, const KEYS: usize> = m![Rows % 16 / 2, Rows % 512 / 16, K % { KEYS } / 16];
        type Steps<K, const KEYS: usize> = m![{ Fetch<K, KEYS> }, Channel / 8];
        type Sums = m![Rows % 16 / 2, Rows % 512 / 16, Channel / 8];
        let mut product = Product::<Chips>::new();
        Fold::<
            { Monoid::Sum },
            DmTensor<f32, _, _, QuerySlices, m![1]>,
            Products<
                Packets<Fetch<K, KEYS>, m![Rows % 2, K % 16]>,
                Packets<m![{ Fetch<K, KEYS> }, Rows % 2], m![K % 16]>,
                Packets<Steps<K, KEYS>, m![Rows % 2, K % 16]>,
                Packets<Sums, m![Rows % 2]>,
                Packets<m![{ Sums }, Rows % 2], m![Channel % 8]>,
            >,
        >::products(
            Stay,
            LaneMode::Interleaved,
            Between::<m![Rows % 16 / 2, Channel / 8, Rows % 2]>::new(),
        )
        .forward(&mut *device, (weights.view(), &value, product.view_mut()));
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
    Module<(
        &Queries<R, Pairs, Chips>,
        &Tokens<Spans, Pairs, Chips>,
        &Tokens<Spans, Pairs, Chips>,
        (&V, &KeyCount<Spans, Chips>),
    )>
    for Attention<
        std::marker::PhantomData<Heads>,
        F32<BITS>,
        { Strategy::Items },
        { Flash::SinglePass },
    >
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
    Module<(
        Live<&Queries<R, Pairs, Chips>, R>,
        &Tokens<Spans, Pairs, Chips>,
        &Tokens<Spans, Pairs, Chips>,
        (&V, &KeyCount<Spans, Chips>),
    )>
    for Attention<
        std::marker::PhantomData<Heads>,
        F32<BITS>,
        { Strategy::Items },
        { Flash::SinglePass },
    >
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
        // The last span's live keys within its first half take the half span's geometry.
        let short = V::PREFIX && keys - (live - 1) * Span::SIZE <= half::HalfSpan::SIZE;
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
