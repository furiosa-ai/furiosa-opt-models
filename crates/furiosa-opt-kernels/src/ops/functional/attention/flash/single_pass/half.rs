//! A unit's last span when its live keys fit the span's first half: those 1,024 keys over the same
//! 32 key slices, 32 a slice, so the span's scores, weights and values take half the work.
//!
//! - The visible keys are a prefix, so the keys past the half are absent and enter no sum; the
//!   running maximum then covers fewer absent keys, which may round the weights differently.
//! - The product of the half span is the full span's [`Product`], so the unit finishes as before.

use crate::ops::primitives::Contramap;
use crate::ops::primitives::method::{Direct, Sub};
use furiosa_opt_std::prelude::*;

use super::{
    Absorb, Accumulate, Attended, Average, Calculate, Clear, Copies, Decay, Groups, Head, Key,
    Landed, LoadScore, Maximum, Multiply, Query, Raise, Ready, Register, Score, Seen, Softmax,
    Span, Sweep, Transposed, Trip, Unit, Visibility, VisibleValues, Weigh,
};
use crate::Module;
use core::marker::PhantomData;

axes![HalfSpan = 1024];

struct LoadHalf;

impl<Chips: M> Module<Key<Chips, Groups, Head, HalfSpan, 32>> for LoadHalf {
    type Output = Score<Chips, Groups, Head, HalfSpan, 32>;

    fn forward(
        &self,
        device: &mut Device,
        key: Key<Chips, Groups, Head, HalfSpan, 32>,
    ) -> Self::Output {
        Score(
            Contramap::<TrfTensor<_, _, _, _, _, _>, Direct<Sub>>::new()
                .forward(device, key.view()),
        )
    }
}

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
        let top = Raise.forward(device, (&scored, previous, scale));
        let next = Calculate.forward(device, (score, &rows));
        let (weights, softmax) = Weigh.forward(device, (softmax, (scored, top), scale));
        let vreg = Register.forward(device, &*transposed);
        let product = Multiply.forward(device, (weights, vreg));
        visible.stage(device, &values, live - 2, transposed);
        drop(values);
        let score = LoadHalf.forward(device, half.0);
        let (softmax, previous, _sum) = Absorb.forward(device, (softmax, product));
        let (scored, values) = (next, half.1);
        let seen: Seen<Chips, Groups, HalfSpan, 32> = {
            let seen = visible
                .keys()
                .view()
                .tile::<m![Spans], 1, m![Spans = 1 # Spans, Span]>(live - 1)
                .tile::<m![Span], { HalfSpan::SIZE }, m![Spans = 1 # Spans, Span = 1024 # Span]>(0);
            // SAFETY: the tile's keys are the span's first half in order; only the axis is renamed.
            let seen = unsafe { seen.reshape::<Chips, m![Spans = 1 # Spans, HalfSpan # Span]>() };
            let seen: DmTensor<bf16, Chips, m![2], Copies<HalfSpan, 32>, m![HalfSpan % 32]> =
                seen.to_dm(&mut device.tdma);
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
        let top = Raise.forward(device, (&scored, previous, scale));
        let next = Calculate.forward(device, (score, &rows));
        drop(rows);
        let (weights, softmax) = Weigh.forward(device, (softmax, (scored, top), scale));
        let vreg = Register.forward(device, &*transposed);
        let product = Multiply.forward(device, (weights, vreg));
        let score = LoadScore.forward(device, Sub, keys);
        let cleared = {
            let kept = Clear.forward(device, (&values, &seen));
            let mut half_transposed = Transposed::<Chips, HalfSpan, 32>::new();
            VisibleValues.forward(device, ((&kept, &seen), &mut half_transposed));
            half_transposed
        };
        drop(values);
        let (softmax, previous, retired) = Absorb.forward(device, (softmax, product));
        let (scored, rows, values) = (next, next_rows, next_values);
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
