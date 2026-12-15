use core::marker::PhantomData;
use furiosa_opt_std::prelude::*;

use super::{
    Attended, Average, Calculate, Clear, Cluster, GROUP_ROWS, Groups, HalfSpan, Head, InDm, Keep,
    Key, KeyCount, LoadScore, Product, Queries, Query, QuerySlices, Ready, Rows, SLICE_ROWS,
    Scattered, Score, Scores, Seen, Slices, Span, Tail, TailRows, Term, ToDm, Tokens, Unit, Values,
    Visible, Weights, Whole,
};
use crate::Op;
use crate::ops::attention::Attention;
use crate::specialize::attention::{Flash, Strategy};
use crate::tensor::live::Live;
use crate::tensor::parallel::Chip;
use crate::tensor::scalar::F32;

axes![Channel = 136];

const BASE: f32 = 4.0;

// Spread Channel/8 across DM banks (32B = 4-bank stride) so Sub Register avoids bank bursts.
type Transposed<Chips = Chip, K = Span, const KEYS: usize = 64> = DmTensor<
    bf16,
    Chips,
    Cluster,
    Slices<Groups, K, KEYS>,
    m![K % { KEYS } / 16, Channel % 8, Channel / 8, K % 16],
>;
type ValueRegister<Chips = Chip, K = Span, const KEYS: usize = 64> = TrfTensor<
    bf16,
    Chips,
    Cluster,
    Slices<Groups, K, KEYS>,
    m![Channel % 8],
    m![K % { KEYS } / 16, Channel / 8, K % 16],
>;
type Sums<Chips = Chip> = Product<Chips, Groups, Rows, Channel, GROUP_ROWS, SLICE_ROWS>;
type MassTotal<Chips = Chip> = VrfTensor<
    f32,
    Chips,
    Cluster,
    QuerySlices<Groups, Rows, GROUP_ROWS, SLICE_ROWS>,
    m![Rows % { SLICE_ROWS }, 1 # 8],
>;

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
        transpose_values(device, value, transposed);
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
        stage_visible_values(device, &kept, &seen, transposed);
    }
}

struct Pending<Chips: M> {
    sum: Sums<Chips>,
    product: Sums<Chips>,
}

impl<Chips: M> Pending<Chips> {
    fn empty(device: &mut Device) -> Self {
        let mut sum = Sums::<Chips>::new();
        sum.view_mut().memset(1.0_f32, &mut device.sub);
        let mut product = Sums::<Chips>::new();
        product.view_mut().memset(0.0_f32, &mut device.sub);
        Self { sum, product }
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
            .tile::<m![Channel / 8], 1, m![Span % 64 / 16, Channel % 8, Channel / 8 = 1 #{!} (Channel / 8), Span % 16]>(16)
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
        let mut pending = Pending::empty(device);
        for tile in 0..tiles - 1 {
            let (from, next) = (first_row(tile), first_row(tile + 1));
            let prev_tile_row = first_row(tile.max(1) - 1);
            #[unroll]
            for pair in 0..pairs {
                let wraps = (pair + 1) / pairs;
                let has_prev = tile > 0 || pair > 0;
                let (store_from, store_pair) = if const { HALF } {
                    (
                        if pair == 0 { prev_tile_row } else { from },
                        if pair == 0 { pairs - 1 } else { pair - 1 },
                    )
                } else {
                    (from, pair)
                };
                let (next_ready, next_pending) = UnitSweep::<Whole, _>(PhantomData, self).forward(
                    device,
                    (
                        (ready, &mut transposed, pending),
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
                        (
                            has_prev,
                            |device: &mut Device, attended: &Attended<Chips>| {
                                Whole::store(
                                    device,
                                    attended,
                                    (&mut *output, store_from),
                                    store_pair,
                                )
                            },
                        ),
                    ),
                );
                ready = next_ready;
                pending = next_pending;
            }
        }
        let from = first_row(tiles - 1);
        let prev_tile_row = first_row((tiles - 1).max(1) - 1);
        #[unroll]
        for pair in 0..pairs - 1 {
            let has_prev = tiles > 1 || pair > 0;
            let (store_from, store_pair) = if const { HALF } {
                (
                    if pair == 0 { prev_tile_row } else { from },
                    if pair == 0 { pairs - 1 } else { pair - 1 },
                )
            } else {
                (from, pair)
            };
            let (next_ready, next_pending) = UnitSweep::<Whole, _>(PhantomData, self).forward(
                device,
                (
                    (ready, &mut transposed, pending),
                    (pair, |device: &mut Device| {
                        ToDm::<Whole>(PhantomData)
                            .forward(device, ((query, key, value), from, pair + 1))
                    }),
                    (
                        has_prev,
                        |device: &mut Device, attended: &Attended<Chips>| {
                            Whole::store(device, attended, (&mut *output, store_from), store_pair)
                        },
                    ),
                ),
            );
            ready = next_ready;
            pending = next_pending;
        }
        let last = pairs - 1;
        let has_prev_last = tiles > 1 || last > 0;
        let (store_from_last, store_pair_last) = if const { HALF } {
            (
                if last == 0 { prev_tile_row } else { from },
                if last == 0 { pairs - 1 } else { last - 1 },
            )
        } else {
            (from, last)
        };
        if tail {
            let at = start + rows - TailRows::SIZE;
            let (next_ready, next_pending) = UnitSweep::<Whole, _>(PhantomData, self).forward(
                device,
                (
                    (ready, &mut transposed, pending),
                    (last, |device: &mut Device| {
                        ToDm::<Tail>(PhantomData).forward(device, ((query, key, value), at, 0))
                    }),
                    (
                        has_prev_last,
                        |device: &mut Device, attended: &Attended<Chips>| {
                            Whole::store(
                                device,
                                attended,
                                (&mut *output, store_from_last),
                                store_pair_last,
                            )
                        },
                    ),
                ),
            );
            ready = next_ready;
            pending = next_pending;
            let units = const { Pairs::SIZE.div_ceil(<Tail as Unit<Pairs>>::PAIRS) };
            #[unroll]
            for unit in 0..units {
                let next = (unit + 1).min(units - 1);
                let (next_ready, next_pending) = UnitSweep::<Tail, _>(PhantomData, self).forward(
                    device,
                    (
                        (ready, &mut transposed, pending),
                        (unit, |device: &mut Device| {
                            ToDm::<Tail>(PhantomData)
                                .forward(device, ((query, key, value), at, next))
                        }),
                        (true, |device: &mut Device, attended: &Attended<Chips>| {
                            if const { HALF } {
                                if unit == 0 {
                                    Whole::store(device, attended, (&mut *output, from), last);
                                } else {
                                    Tail::store(device, attended, (&mut *output, at), unit - 1);
                                }
                            } else {
                                Tail::store(device, attended, (&mut *output, at), unit);
                            }
                        }),
                    ),
                );
                ready = next_ready;
                pending = next_pending;
            }
            if const { HALF } {
                let Pending { sum, product } = pending;
                let finished = finish_unit(device, sum, product);
                Tail::store(device, &finished, (&mut *output, at), units - 1);
            }
        } else {
            let (next_ready, next_pending) = UnitSweep::<Whole, _>(PhantomData, self).forward(
                device,
                (
                    (ready, &mut transposed, pending),
                    (last, |device: &mut Device| {
                        ToDm::<Whole>(PhantomData)
                            .forward(device, ((query, key, value), from, last))
                    }),
                    (
                        has_prev_last,
                        |device: &mut Device, attended: &Attended<Chips>| {
                            Whole::store(
                                device,
                                attended,
                                (&mut *output, store_from_last),
                                store_pair_last,
                            )
                        },
                    ),
                ),
            );
            ready = next_ready;
            if const { HALF } {
                let Pending { sum, product } = next_pending;
                let finished = finish_unit(device, sum, product);
                Whole::store(device, &finished, (&mut *output, from), last);
            }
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
>
    Op<(
        (Ready<Chips>, &mut Transposed<Chips>, Pending<Chips>),
        (usize, F),
        (bool, S),
    )> for UnitSweep<'_, U, Sweep<'_, Spans, Pairs, V, Chips, SCALE, HALF>>
{
    type Output = (Ready<Chips>, Pending<Chips>);

    fn forward(
        &self,
        device: &mut Device,
        ((ready, transposed, prev), (unit, following), (has_prev, store)): (
            (Ready<Chips>, &mut Transposed<Chips>, Pending<Chips>),
            (usize, F),
            (bool, S),
        ),
    ) -> (Ready<Chips>, Pending<Chips>) {
        let (key, value, visible, live) = (self.1.key, self.1.value, self.1.visible, self.1.live);
        let scale = const { f32::from_bits(SCALE as u32) };
        let Ready {
            rows,
            scored,
            second: (later, values),
        } = ready;
        let score = LoadScore::on(&mut device.main, later);
        if const { HALF } {
            // Peel steps 0 and 1 (keeping the remaining rolled trip count even) so previous-unit
            // finish hides under step 0's Calculate and step 0/1 seed sum and pending directly.
            let landed0 = (
                U::tokens::<_, _, Span, 64, { Span::SIZE }>(
                    device,
                    key,
                    unit,
                    2usize.min(Spans::SIZE - 1),
                ),
                U::tokens::<_, _, Span, 64, { Span::SIZE }>(
                    device,
                    value,
                    unit,
                    2usize.min(Spans::SIZE - 1),
                ),
            );
            let next = Calculate.forward(device, (score, &rows));
            let weights = FixedExp.forward(device, (&scored, scale));
            drop(scored);
            let prev_total = AddSub.forward(device, (&prev.sum, &prev.product));
            drop(prev);
            let prev_finished = AverageSub.forward(device, &prev_total);
            drop(prev_total);
            let vreg = Register::on(&mut device.sub, &*transposed);
            if has_prev {
                store(device, &prev_finished);
            }
            drop(prev_finished);
            let sum = Multiply.forward(device, (weights, vreg));
            visible.stage(device, &values, 1, transposed);
            drop(values);
            let score = LoadScore::on(&mut device.sub, landed0.0);
            let landed1 = (
                U::tokens::<_, _, Span, 64, { Span::SIZE }>(
                    device,
                    key,
                    unit,
                    3usize.min(Spans::SIZE - 1),
                ),
                U::tokens::<_, _, Span, 64, { Span::SIZE }>(
                    device,
                    value,
                    unit,
                    3usize.min(Spans::SIZE - 1),
                ),
            );
            let next1 = Calculate.forward(device, (score, &rows));
            let weights1 = FixedExp.forward(device, (&next, scale));
            drop(next);
            let vreg1 = Register::on(&mut device.sub, &*transposed);
            let product1 = Multiply.forward(device, (weights1, vreg1));
            visible.stage(device, &landed0.1, 2, transposed);
            drop(landed0.1);
            let score1 = LoadScore::on(&mut device.sub, landed1.0);
            let mut trip = Trip {
                score: score1,
                scored: next1,
                values: landed1.1,
                sum,
                pending: product1,
            };
            for step in 2..live - 3 {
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
            return finish_half::<Spans, Pairs, V, Chips, SCALE, HALF, U, F>(
                device,
                self.1,
                (trip, rows, transposed),
                (unit, following),
            );
        }
        let mut sum = Sums::<Chips>::new();
        sum.view_mut().memset(0.0_f32, &mut device.sub);
        let mut pending = Sums::<Chips>::new();
        pending.view_mut().memset(0.0_f32, &mut device.sub);
        let mut trip = Trip {
            score,
            scored,
            values,
            sum,
            pending,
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
        let landed = (
            U::tokens::<_, _, Span, 64, { Span::SIZE }>(device, key, unit, live - 1),
            U::tokens::<_, _, Span, 64, { Span::SIZE }>(device, value, unit, live - 1),
        );
        let Trip {
            score,
            scored,
            values,
            sum,
            pending,
        } = self.1.forward(
            &mut *device,
            (trip, (&rows, (visible, live - 2, &mut *transposed)), landed),
        );
        let following = following(device);
        let next = Calculate.forward(device, (score, &rows));
        let weights = FixedExp.forward(device, (&scored, scale));
        drop((scored, rows));
        let sum = AddSub.forward(device, (&sum, &pending));
        drop(pending);
        let vreg = Register::on(&mut device.sub, &*transposed);
        let product = Multiply.forward(device, (weights, vreg));
        let cleared = {
            let values = Values(values);
            let (kept, seen) =
                Keep::<{ Span::SIZE }>.forward(device, (&values.0, visible.keys(), live - 1));
            let mut transposed = Transposed::<Chips>::new();
            stage_visible_values(device, &kept, &seen, &mut transposed);
            transposed
        };
        let pending = product;
        let scored = next;
        let InDm {
            rows,
            keys,
            first,
            second,
        } = following;
        let next = {
            let score = LoadScore::on(&mut device.main, keys);
            Calculate.forward(device, (score, &rows))
        };
        let weights = FixedExp.forward(device, (&scored, scale));
        drop(scored);
        let sum = AddSub.forward(device, (&sum, &pending));
        drop(pending);
        let vreg = {
            let cleared = cleared;
            Register::on(&mut device.sub, &cleared)
        };
        let product = Multiply.forward(device, (weights, vreg));
        {
            let first = first;
            visible.stage(device, &first, 0, transposed);
        }
        let finished = finish_unit(device, sum, product);
        store(device, &finished);
        (
            Ready {
                rows,
                scored: next,
                second,
            },
            prev,
        )
    }
}

struct Trip<Chips: M> {
    score: Score<Chips>,
    scored: Scores<Chips>,
    values: Key<Chips>,
    sum: Sums<Chips>,
    pending: Sums<Chips>,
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
            values,
            sum,
            pending,
        } = trip;
        let (visible, span, transposed) = staged;
        let scale = const { f32::from_bits(SCALE as u32) };
        let next = Calculate.forward(device, (score, rows));
        let weights = FixedExp.forward(device, (&scored, scale));
        drop(scored);
        let sum = AddSub.forward(device, (&sum, &pending));
        drop(pending);
        let vreg = Register::on(&mut device.sub, &*transposed);
        let product = Multiply.forward(device, (weights, vreg));
        {
            let values = values;
            visible.stage(device, &values, span, transposed);
        }
        let score = LoadScore::on(&mut device.sub, next_keys);
        Trip {
            score,
            scored: next,
            values: next_values,
            sum,
            pending: product,
        }
    }
}

struct FixedExp;

impl<Chips: M, K: AxisName, const KEYS: usize>
    Op<(&Scores<Chips, Groups, Rows, GROUP_ROWS, K, KEYS>, f32)> for FixedExp
{
    type Output = Weights<Chips, Groups, Rows, GROUP_ROWS, K, KEYS>;

    fn forward(
        &self,
        device: &mut Device,
        (scores, scale): (&Scores<Chips, Groups, Rows, GROUP_ROWS, K, KEYS>, f32),
    ) -> Self::Output {
        let values = device
            .sub
            .begin(scores.view())
            .fetch::<m![Rows % { GROUP_ROWS }, K % { KEYS } / 16], m![K % 16]>()
            .fetch_cast::<f32>()
            .collect::<m![Rows % { GROUP_ROWS }, K % { KEYS } / 8], m![K % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![Rows % { GROUP_ROWS }, K % { KEYS } / 4], m![K % 4]>()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), scale)
            .vector_fp_binary(FpBinaryOp::AddF, -BASE)
            .vector_fp_unary(FpUnaryOp::Exp)
            .vector_widen_concat::<m![Rows % { GROUP_ROWS }, K % { KEYS } / 8], m![K % 8]>()
            .vector_final()
            .cast::<bf16, m![K % 8 # 16]>()
            .commit_trim::<m![K % 8]>()
            .commit();
        Weights { values }
    }
}

struct AddMain;

impl<Chips: M> Op<(&Sums<Chips>, &Sums<Chips>)> for AddMain {
    type Output = Sums<Chips>;

    fn forward(
        &self,
        device: &mut Device,
        (sum, product): (&Sums<Chips>, &Sums<Chips>),
    ) -> Self::Output {
        device
            .main
            .begin_interleaved::<Term, _, _, _, _, _>(sum.view(), product.view())
            .fetch::<m![Rows % { SLICE_ROWS }, Term, Channel / 8], m![Channel % 8]>()
            .collect::<m![Rows % { SLICE_ROWS }, Term, Channel / 8], m![Channel % 8]>()
            .vector_init()
            .vector_intra_slice_unzip::<Term, m![Rows % { SLICE_ROWS }, Channel / 8]>()
            .vector_narrow_split::<m![Rows % { SLICE_ROWS }, Channel / 8, Channel % 8 / 4], m![Channel % 4]>()
            .vector_fp_zip(FpBinaryOp::AddF)
            .vector_widen_concat::<m![Rows % { SLICE_ROWS }, Channel / 8], m![Channel % 8]>()
            .vector_final()
            .commit_trim::<m![Channel % 8]>()
            .commit()
    }
}

struct AddSub;

impl<Chips: M> Op<(&Sums<Chips>, &Sums<Chips>)> for AddSub {
    type Output = Sums<Chips>;

    fn forward(
        &self,
        device: &mut Device,
        (sum, product): (&Sums<Chips>, &Sums<Chips>),
    ) -> Self::Output {
        device
            .sub
            .begin_interleaved::<Term, _, _, _, _, _>(sum.view(), product.view())
            .fetch::<m![Rows % { SLICE_ROWS }, Term, Channel / 8], m![Channel % 8]>()
            .collect::<m![Rows % { SLICE_ROWS }, Term, Channel / 8], m![Channel % 8]>()
            .vector_init()
            .vector_intra_slice_unzip::<Term, m![Rows % { SLICE_ROWS }, Channel / 8]>()
            .vector_narrow_split::<m![Rows % { SLICE_ROWS }, Channel / 8, Channel % 8 / 4], m![Channel % 4]>()
            .vector_fp_zip(FpBinaryOp::AddF)
            .vector_widen_concat::<m![Rows % { SLICE_ROWS }, Channel / 8], m![Channel % 8]>()
            .vector_final()
            .commit_trim::<m![Channel % 8]>()
            .commit()
    }
}

struct Register;

impl Register {
    fn on<const T: Tu, Chips: M, K: AxisName, const KEYS: usize>(
        context: &mut TuContext<T>,
        value: &Transposed<Chips, K, KEYS>,
    ) -> ValueRegister<Chips, K, KEYS> {
        context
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

struct AverageSub;

impl<Chips: M> Op<&Sums<Chips>> for AverageSub {
    type Output = Attended<Chips>;

    fn forward(&self, device: &mut Device, sum: &Sums<Chips>) -> Self::Output {
        let ones = sum
            .view()
            .tile::<m![Channel], 8, m![Rows % { SLICE_ROWS }, Channel = 8 # Channel]>(Head::SIZE);
        // SAFETY: every ones channel holds the row's mass.
        let mass = unsafe {
            ones.reshape::<
                Chips,
                Cluster,
                QuerySlices<Groups, Rows, GROUP_ROWS, SLICE_ROWS>,
                m![Rows % { SLICE_ROWS }, [1 # 8] # Channel],
            >()
        };
        let total: MassTotal<Chips> = device
            .sub
            .begin(mass)
            .fetch::<m![Rows % { SLICE_ROWS }], m![1 # 8]>()
            .collect::<m![Rows % { SLICE_ROWS }], m![1 # 8]>()
            .to_vrf();
        let values = sum
            .view()
            .tile::<m![Channel], { Head::SIZE }, m![Rows % { SLICE_ROWS }, Channel = { Head::SIZE } # Channel]>(0);
        // SAFETY: the value channels are consecutive; only the axis is renamed.
        let values = unsafe {
            values.reshape::<
                Chips,
                Cluster,
                QuerySlices<Groups, Rows, GROUP_ROWS, SLICE_ROWS>,
                m![Rows % { SLICE_ROWS }, Head # Channel],
            >()
        };
        device
            .sub
            .begin(values)
            .fetch::<m![Rows % { SLICE_ROWS }, Head / 8], m![Head % 8]>()
            .collect::<m![Rows % { SLICE_ROWS }, Head / 8], m![Head % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![Rows % { SLICE_ROWS }, Head / 4], m![Head % 4]>()
            .vector_fp_div(&total)
            .vector_widen_concat::<m![Rows % { SLICE_ROWS }, Head / 8], m![Head % 8]>()
            .vector_final()
            .cast::<bf16, m![Head % 8 # 16]>()
            .commit_trim::<m![Head % 8]>()
            .commit()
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
    )> for Attention<PhantomData<Heads>, F32<BITS>, { Strategy::Items }, { Flash::FixedBase }>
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
    )> for Attention<PhantomData<Heads>, F32<BITS>, { Strategy::Items }, { Flash::FixedBase }>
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
        let live = keys.div_ceil(Span::SIZE);
        let short = V::PREFIX && live >= 5 && keys - (live - 1) * Span::SIZE <= HalfSpan::SIZE;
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

fn transpose_values<Chips: M, K: AxisName, const KEYS: usize>(
    device: &mut Device,
    value: &Key<Chips, Groups, Head, K, KEYS>,
    transposed: &mut Transposed<Chips, K, KEYS>,
) {
    let channels = transposed.view_mut().tile::<
        m![Channel / 8],
        16,
        m![K % { KEYS } / 16, Channel % 8, Channel / 8 = 16 #{!} (Channel / 8), K % 16],
    >(0);
    // SAFETY: the first 16 channel groups are the 128 head channels in order; only the axis is renamed.
    let channels = unsafe {
        channels.reshape::<
            Chips,
            Cluster,
            Slices<Groups, K, KEYS>,
            m![K % { KEYS } / 16, Head % 8, Head / 8 #{!} (Channel / 8), K % 16],
        >()
    };
    device
        .sub
        .begin(value.view())
        .fetch::<m![Head / 16, K % { KEYS }], m![Head % 16]>()
        .collect::<m![Head / 16, K % { KEYS }], m![Head % 16]>()
        .transpose::<m![Head / 16, K % { KEYS } / 4, Head % 16], m![K % 4 # 16]>()
        .commit_trim::<m![K % 4]>()
        .commit_view(channels);
}

fn stage_visible_values<Chips: M, K: AxisName, const KEYS: usize>(
    device: &mut Device,
    kept: &Key<Chips, Groups, Head, K, KEYS>,
    seen: &Seen<Chips, Groups, K, KEYS>,
    transposed: &mut Transposed<Chips, K, KEYS>,
) {
    transpose_values(device, kept, transposed);
    let mass = transposed.view_mut().tile::<
        m![Channel / 8],
        1,
        m![K % { KEYS } / 16, Channel % 8, Channel / 8 = 1 #{!} (Channel / 8), K % 16],
    >(16);
    // SAFETY: all 8 mass channels hold the same visibility; only the broadcast axis is renamed.
    let mass = unsafe {
        mass.reshape::<
            Chips,
            Cluster,
            Slices<Groups, K, KEYS>,
            m![K % { KEYS } / 16, { Broadcast<8> }, Channel / 8 = 1 #{!} (Channel / 8), K % 16],
        >()
    };
    device
        .sub
        .begin(seen.view())
        .fetch::<m![{ Broadcast<8> }, K % { KEYS } / 16], m![K % 16]>()
        .collect::<m![{ Broadcast<8> }, K % { KEYS } / 16], m![K % 16]>()
        .commit_trim::<m![K % 16]>()
        .commit_view(mass);
}

fn finish_half<
    Spans: AxisName,
    Pairs: AxisName,
    V: Visibility<Spans, Chips>,
    Chips: M,
    const SCALE: usize,
    const HALF: bool,
    U: Unit<Pairs>,
    F: FnOnce(&mut Device) -> InDm<Chips>,
>(
    device: &mut Device,
    sweep: &Sweep<'_, Spans, Pairs, V, Chips, SCALE, HALF>,
    (trip, rows, transposed): (Trip<Chips>, Query<Chips>, &mut Transposed<Chips>),
    (unit, following): (usize, F),
) -> (Ready<Chips>, Pending<Chips>) {
    let (key, value, visible, live) = (sweep.key, sweep.value, sweep.visible, sweep.live);
    let scale = const { f32::from_bits(SCALE as u32) };
    let half = (
        U::tokens::<_, _, HalfSpan, 32, { HalfSpan::SIZE }>(device, key, unit, live - 1),
        U::tokens::<_, _, HalfSpan, 32, { HalfSpan::SIZE }>(device, value, unit, live - 1),
    );
    let seen: Seen<Chips, Groups, HalfSpan, 32> =
        Keep::<{ HalfSpan::SIZE }>::seen(device, visible.keys(), live - 1);
    let Trip {
        score,
        scored,
        values,
        sum,
        pending,
    } = trip;
    let next = Calculate.forward(device, (score, &rows));
    let weights = FixedExp.forward(device, (&scored, scale));
    drop(scored);
    let sum = AddSub.forward(device, (&sum, &pending));
    drop(pending);
    let kept = Clear.forward(device, (&half.1, &seen));
    drop(half.1);
    let vreg = Register::on(&mut device.main, &*transposed);
    let product = Multiply.forward(device, (weights, vreg));
    visible.stage(device, &values, live - 2, transposed);
    drop(values);
    let score = LoadScore::on(&mut device.sub, half.0);
    let pending = product;
    let scored = next;
    let InDm {
        rows: next_rows,
        keys,
        first,
        second,
    } = following(device);
    let next = Calculate.forward(device, (score, &rows));
    let weights = FixedExp.forward(device, (&scored, scale));
    drop((scored, rows));
    let vreg = Register::on(&mut device.main, &*transposed);
    let product = Multiply.forward(device, (weights, vreg));
    let score = LoadScore::on(&mut device.sub, keys);
    let mut cleared = Transposed::<Chips, HalfSpan, 32>::new();
    stage_visible_values(device, &kept, &seen, &mut cleared);
    drop((kept, seen));
    let (scored, rows) = (next, next_rows);
    let next = Calculate.forward(device, (score, &rows));
    let weights = FixedExp.forward(device, (&scored, scale));
    drop(scored);
    let sum = AddSub.forward(device, (&sum, &pending));
    drop(pending);
    let sum = AddSub.forward(device, (&sum, &product));
    drop(product);
    let vreg = Register::on(&mut device.sub, &cleared);
    drop(cleared);
    let product = Multiply.forward(device, (weights, vreg));
    {
        let first = first;
        visible.stage(device, &first, 0, transposed);
    }
    (
        Ready {
            rows,
            scored: next,
            second,
        },
        Pending { sum, product },
    )
}

fn finish_unit<Chips: M>(
    device: &mut Device,
    sum: Sums<Chips>,
    product: Sums<Chips>,
) -> Attended<Chips> {
    let total = AddMain.forward(device, (&sum, &product));
    drop((sum, product));
    Average::<Head, { Head::SIZE }>(PhantomData).forward(device, &total)
}
