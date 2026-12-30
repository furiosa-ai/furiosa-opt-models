//! A unit's last span when its live keys fit the span's first half: those 1,024 keys over the same
//! 32 key slices, 32 a slice, so the span's scores, weights and values take half the work.
//!
//! - The visible keys are a prefix, so the keys past the half are absent and enter no sum; the
//!   running maximum then covers fewer absent keys, which may round the weights differently.
//! - The product of the half span is the full span's [`Product`], so the unit finishes as before.

use crate::primitives::{Transport, contramap};
use furiosa_opt_std::prelude::*;

use super::{
    Attended, Copies, Groups, Head, Key, Landed, LoadScore, Query, Ready, Score, Seen, Softmax,
    Span, Sweep, Transposed, Trip, Unit, Visibility, absorb, accumulate, average, calculate, clear,
    decay, maximum, multiply, raise, register, visible_values, weigh,
};
use crate::Module;
use core::marker::PhantomData;

axes![HalfSpan = 1024];

/// A unit's last trips when its last span holds no live key past its first half: the trip of the
/// span before it, landing the half; then the half while `following` lands the next unit.
pub(super) struct Finish<'a, U, S>(pub(super) PhantomData<U>, pub(super) &'a S);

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
>
    Module<(
        (Trip<Chips>, Query<Chips>, &mut Transposed<Chips>),
        (usize, F),
        S,
    )> for Finish<'_, U, Sweep<'_, Spans, Pairs, V, Chips, SCALE, HALF>>
{
    type Output = Ready<Chips>;

    fn forward(
        &self,
        device: &mut Device,
        ((trip, rows, transposed), (unit, following), store): (
            (Trip<Chips>, Query<Chips>, &mut Transposed<Chips>),
            (usize, F),
            S,
        ),
    ) -> Ready<Chips> {
        let (key, value, visible, live) = (self.1.key, self.1.value, self.1.visible, self.1.live);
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
        let top = raise(device, &scored, previous, scale);
        let next = calculate(device, score, &rows);
        let (weights, softmax) = weigh(device, softmax, (scored, top), scale);
        let vreg = register(device, &*transposed);
        let product = multiply(device, weights, vreg);
        visible.stage(device, &values, live - 2, transposed);
        drop(values);
        let score = load_half(device, half.0);
        let (softmax, previous, _sum) = absorb(device, softmax, product);
        let (scored, values) = (next, half.1);
        let seen: Seen<Chips, Groups, HalfSpan, 32> = {
            let seen = visible
                .keys()
                .view()
                .tile::<m![Spans], 1, m![Spans = 1 # Spans, Span]>(live - 1)
                .tile::<m![Span], { HalfSpan::SIZE }, m![Spans = 1 # Spans, Span = 1024 # Span]>(0);
            // SAFETY: the tile's keys are the span's first half in order; only the axis is renamed.
            let seen = unsafe { seen.reshape::<Chips, m![Spans = 1 # Spans, HalfSpan # Span]>() };
            let seen = contramap::<
                DmTensor<bf16, Chips, m![2], Copies<HalfSpan, 32>, m![HalfSpan % 32]>,
                { Transport::Tdma },
                (),
                _,
            >(device, seen);
            // SAFETY: both clusters and every query group hold the same visibility; only broadcast
            // axes are named.
            unsafe { seen.reshape() }
        };
        let Landed {
            rows: next_rows,
            keys,
            first,
            later,
            values: next_values,
        } = following(device);
        let top = raise(device, &scored, previous, scale);
        let next = calculate(device, score, &rows);
        drop(rows);
        let (weights, softmax) = weigh(device, softmax, (scored, top), scale);
        let vreg = register(device, &*transposed);
        let product = multiply(device, weights, vreg);
        let score = LoadScore.forward::<{ Tu::Sub }, _>(device, keys);
        let cleared = {
            let kept = clear(device, &values, &seen);
            let mut half_transposed = Transposed::<Chips, HalfSpan, 32>::new();
            visible_values(device, (&kept, &seen), &mut half_transposed);
            half_transposed
        };
        drop(values);
        let (softmax, previous, retired) = absorb(device, softmax, product);
        let (scored, rows, values) = (next, next_rows, next_values);
        let top = raise(device, &scored, previous, scale);
        let next = calculate(device, score, &rows);
        let (weights, softmax) = weigh(device, softmax, (scored, top), scale);
        let vreg = register(device, &cleared);
        drop(cleared);
        let product = multiply(device, weights, vreg);
        {
            let first = first;
            visible.stage(device, &first, 0, transposed);
        }
        let (finished, sum) = {
            let Softmax {
                max: (held, top),
                sum,
            } = softmax;
            let raised = maximum(device, &top);
            let factor = decay::<16, _, _, _, _>(device, &held, &raised);
            drop((held, top, raised));
            let next = accumulate(device, &sum, &product, &factor);
            drop((factor, product));
            let finished = average::<Head, { Head::SIZE }, _, _, _, _, _, _>(device, &next);
            (finished, sum)
        };
        let _sums = (sum, retired);
        store(device, &finished);
        Ready {
            rows,
            scored: next,
            later,
            values,
        }
    }
}

fn load_half<Chips: M>(
    device: &mut Device,
    key: Key<Chips, Groups, Head, HalfSpan, 32>,
) -> Score<Chips, Groups, Head, HalfSpan, 32> {
    Score(contramap::<
        TrfTensor<_, _, _, _, _, _>,
        { Transport::Direct(Tu::Sub) },
        (),
        _,
    >(device, key.view()))
}
