//! A unit's last span when its live keys fit the span's first half: those 1,024 keys over the same
//! 32 key slices, 32 a slice, so the span's scores, weights and values take half the work.
//!
//! - The visible keys are a prefix, so the keys past the half are absent and enter no sum; the
//!   running maximum then covers fewer absent keys, which may round the weights differently.
//! - The product of the half span is the full span's [`Product`], so the unit finishes as before.

use crate::primitives::{Transport, contramap};
use crate::tensor::{prelude::*, view};

use super::{
    Attended, Copies, Groups, Head, Key, Keyed, Landed, Query, Ready, Rowed, Score, Seen, Softmax,
    Span, Sweep, Transposed, Trip, Unit, Visibility,
};

axes![HalfSpan = 1024];

impl<
    Spans: AxisName,
    Pairs: AxisName,
    V: Visibility<Spans, Chips>,
    Chips: M,
    const SCALE: usize,
    const HALF: bool,
> Sweep<'_, Spans, Pairs, V, Chips, SCALE, HALF>
{
    /// A unit's last trips when its last span holds no live key past its first half: the trip of the
    /// span before it, landing the half; then the half while `following` lands the next unit.
    pub(super) fn half<U: Unit<Pairs>>(
        &self,
        device: &mut Device,
        (trip, rows, transposed): (Trip<Chips>, Query<Chips>, &mut Transposed<Chips>),
        (unit, following): (usize, impl FnOnce(&mut Device) -> Landed<Chips>),
        store: impl FnOnce(&mut Device, &Attended<Chips>),
    ) -> Ready<Chips> {
        let (key, value, visible, live) = (self.key, self.value, self.visible, self.live);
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
        let top = Trip::raise(device, &scored, previous, scale);
        let next = Rowed::calculate(device, score, &rows);
        let (weights, softmax) = Trip::weigh(device, softmax, (scored, top), scale);
        let vreg = Trip::register(device, &*transposed);
        let product = Trip::multiply(device, weights, vreg);
        visible.stage(device, &values, live - 2, transposed);
        drop(values);
        let score = Trip::load_half(device, half.0);
        let (softmax, previous, _sum) = Rowed::absorb(device, softmax, product);
        let (scored, values) = (next, half.1);
        let seen: Seen<Chips, Groups, HalfSpan, 32> = {
            let seen = view::tile::<
                m![Span],
                { HalfSpan::SIZE },
                m![Spans = 1 # Spans, Span = 1024 # Span],
                _,
            >(
                view::tile::<m![Spans], 1, m![Spans = 1 # Spans, Span], _>(
                    visible.keys().view(),
                    live - 1,
                ),
                0,
            );
            // The tile's keys are the span's first half in order; only the axis is renamed.
            let seen = view::relabel::<
                HbmTensorView<_, Chips, m![Spans = 1 # Spans, HalfSpan # Span]>,
                _,
            >(seen);
            let seen = contramap::<
                DmTensor<bf16, Chips, m![2], Copies<HalfSpan, 32>, m![HalfSpan % 32]>,
                { Transport::Tdma },
                (),
                _,
            >(device, seen);
            // Both clusters and every query group hold the same visibility; only broadcast
            // axes are named.
            view::relabel(seen)
        };
        let Landed {
            rows: next_rows,
            keys,
            first,
            later,
            values: next_values,
        } = following(device);
        let top = Trip::raise(device, &scored, previous, scale);
        let next = Rowed::calculate(device, score, &rows);
        drop(rows);
        let (weights, softmax) = Trip::weigh(device, softmax, (scored, top), scale);
        let vreg = Trip::register(device, &*transposed);
        let product = Trip::multiply(device, weights, vreg);
        let score = Trip::load_score::<{ Tu::Sub }>(device, keys);
        let cleared = {
            let kept = Keyed::clear(device, &values, &seen);
            let mut half_transposed = Transposed::<Chips, HalfSpan, 32>::new();
            Trip::visible_values(device, (&kept, &seen), &mut half_transposed);
            half_transposed
        };
        drop(values);
        let (softmax, previous, retired) = Rowed::absorb(device, softmax, product);
        let (scored, rows, values) = (next, next_rows, next_values);
        let top = Trip::raise(device, &scored, previous, scale);
        let next = Rowed::calculate(device, score, &rows);
        let (weights, softmax) = Trip::weigh(device, softmax, (scored, top), scale);
        let vreg = Trip::register(device, &cleared);
        drop(cleared);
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
            let raised = Rowed::operand(device, &top);
            let factor = Rowed::decay::<16, _>(device, &held, &raised);
            drop((held, top, raised));
            let next = Rowed::accumulate(device, &sum, &product, &factor);
            drop((factor, product));
            let finished = Rowed::average::<Head, { Head::SIZE }, _, _, _>(device, &next);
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

impl<Chips: M> Trip<Chips> {
    #[inline(always)]
    fn load_half(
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
}
