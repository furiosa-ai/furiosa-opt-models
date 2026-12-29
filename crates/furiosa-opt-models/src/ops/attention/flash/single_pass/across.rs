//! Attended rows that belong to another chip, sent there as each unit finishes.
//!
//! Two chips attend half the heads each, of every row. A unit's rows leave data memory straight
//! for the chip that keeps them, beside that chip's own heads. The link is slower than the memory:
//! sent as soon as they are attended, the rows would hold up the next unit's keys. They wait until
//! that unit has landed the one after it, when the DMA has nothing else to move.

use super::*;
use crate::ops::collective::{ChipMap, Pieces};
use crate::tensor::parallel::Shard;
use core::marker::PhantomData;

const CHIPS: usize = 2;

type Source = Symbol<Shard<CHIPS>>;
type Owner<S> = m![{ Symbol<Pieces<S, CHIPS>> } / ({ Symbol<S> })];
/// The rows a chip keeps.
type Kept<S, W> = HbmTensor<bf16, ChipMap<CHIPS>, m![S, W]>;

/// What follows the attention, landed under its last unit, which leaves the DMA idle once its own
/// transfers are done.
pub(crate) trait Follow {
    type Room;

    /// Data memory for it, made only then: beside the whole tile's units there may be none.
    fn room(&self) -> Self::Room;

    fn land(&self, device: &mut Device, room: &mut Self::Room);
}

/// The whole tile's rows go to the chips that keep them, all heads `W` of each; the tail's stay
/// where they were attended, for they are copies of a few rows.
pub(crate) struct Across<'a, S: AxisName, W: AxisName, R: AxisName, Pairs: AxisName> {
    pub whole: &'a mut Kept<S, W>,
    pub tail: &'a mut Queries<R, Pairs, ChipMap<CHIPS>>,
}

impl<S: AxisName, W: AxisName, R: AxisName, Pairs: AxisName> Across<'_, S, W, R, Pairs> {
    /// Pair `pair` of the whole tile.
    fn whole(&mut self, device: &mut Device, attended: &Attended<ChipMap<CHIPS>>, pair: usize) {
        const {
            assert!(
                CHIPS * S::SIZE == Rows::SIZE && W::SIZE == CHIPS * Pairs::SIZE * 2 * Head::SIZE,
                "the tile is every chip's rows, a row every chip's heads"
            )
        };
        // SAFETY: the tile's rows are the chips' parts in order.
        let attended = unsafe {
            attended
                .view()
                .reshape::<ChipMap<CHIPS>, Cluster, m![{ Owner<S> }, S / 512, S % 512 / 16], m![
                    S % 16,
                    Head
                ]>()
        };
        // SAFETY: chip `t` keeps part `t` of the rows, each the chips' heads in order.
        let target = unsafe {
            self.whole
                .view_mut()
                .reshape::<m![{ Owner<S> }], m![S, { Source }, Pairs, Duo, Head]>()
        }
        .tile::<m![Pairs], 1, m![S, { Source }, Pairs = 1 #{!} Pairs, Duo, Head]>(pair);
        attended.to_hbm_view(&mut device.tdma, target);
    }
}

impl<
    Spans: AxisName,
    Pairs: AxisName,
    V: Visibility<Spans, ChipMap<CHIPS>>,
    const SCALE: usize,
    const HALF: bool,
> Sweep<'_, Spans, Pairs, V, ChipMap<CHIPS>, SCALE, HALF>
{
    fn across<S: AxisName, W: AxisName, R: AxisName, Next: Follow, const TAIL: usize>(
        &self,
        device: &mut Device,
        query: &Queries<R, Pairs, ChipMap<CHIPS>>,
        output: &mut Across<'_, S, W, R, Pairs>,
        next: &Next,
    ) -> Next::Room {
        type Rest = Attended<ChipMap<CHIPS>>;
        const {
            assert!(
                R::SIZE == Rows::SIZE + TailRows::SIZE,
                "the rows are one whole tile and the tail"
            );
            assert!(TAIL <= TailRows::SIZE && Pairs::SIZE >= <Tail as Unit<Pairs>>::PAIRS);
        };
        let tokens = (query, self.key, self.value);
        let keep = |_: &mut Device, attended: Rest| attended;
        let mut transposed = ones(device);
        let landed = Landing::<Whole>(PhantomData).forward(device, (tokens, 0, 0));
        let ready = self.start(device, landed, &mut transposed);
        let (mut ready, mut held) = UnitSweep::<Whole, _>(PhantomData, self).forward(
            device,
            (
                (ready, &mut transposed),
                (0, |device: &mut Device| {
                    Landing::<Whole>(PhantomData).forward(device, (tokens, 0, 1))
                }),
                keep,
            ),
        );
        #[unroll]
        for pair in 1..const { Pairs::SIZE - 1 } {
            let sent = held;
            (ready, held) = UnitSweep::<Whole, _>(PhantomData, self).forward(
                device,
                (
                    (ready, &mut transposed),
                    (pair, |device: &mut Device| {
                        let landed =
                            Landing::<Whole>(PhantomData).forward(device, (tokens, 0, pair + 1));
                        output.whole(device, &sent, pair - 1);
                        landed
                    }),
                    keep,
                ),
            );
        }
        let state = (ready, &mut transposed, held);
        if const { TAIL <= 512 && Pairs::SIZE <= 8 } {
            self.tail::<S, W, R, Next, Few>(device, state, tokens, output, next)
        } else {
            self.tail::<S, W, R, Next, Tail>(device, state, tokens, output, next)
        }
    }

    /// The whole tile's last pair, then the tail in units of `U`. The last unit lands itself again,
    /// for a unit's shape has a successor.
    fn tail<S: AxisName, W: AxisName, R: AxisName, Next: Follow, U: half::Halves<Pairs>>(
        &self,
        device: &mut Device,
        (ready, transposed, held): (
            Ready<ChipMap<CHIPS>>,
            &mut Transposed<ChipMap<CHIPS>>,
            Attended<ChipMap<CHIPS>>,
        ),
        tokens: (
            &Queries<R, Pairs, ChipMap<CHIPS>>,
            &Tokens<Spans, Pairs, ChipMap<CHIPS>>,
            &Tokens<Spans, Pairs, ChipMap<CHIPS>>,
        ),
        output: &mut Across<'_, S, W, R, Pairs>,
        next: &Next,
    ) -> Next::Room {
        type Rest = Attended<ChipMap<CHIPS>>;
        let units = const {
            assert!(Pairs::SIZE.div_ceil(U::PAIRS) <= 2, "one unit, or two");
            Pairs::SIZE.div_ceil(U::PAIRS)
        };
        let keep = |_: &mut Device, attended: Rest| attended;
        let last = const { Pairs::SIZE - 1 };
        let (ready, held) = UnitSweep::<Whole, _>(PhantomData, self).forward(
            device,
            (
                (ready, &mut *transposed),
                (last, |device: &mut Device| {
                    let landed = Landing::<U>(PhantomData).forward(device, (tokens, Rows::SIZE, 0));
                    output.whole(device, &held, last - 1);
                    landed
                }),
                keep,
            ),
        );
        let mut room = next.room();
        let (ready, attended) = UnitSweep::<U, _>(PhantomData, self).forward(
            device,
            (
                (ready, &mut *transposed),
                (0, |device: &mut Device| {
                    let landed =
                        Landing::<U>(PhantomData).forward(device, (tokens, Rows::SIZE, units - 1));
                    output.whole(device, &held, last);
                    if const { Pairs::SIZE.div_ceil(U::PAIRS) == 1 } {
                        next.land(device, &mut room);
                    }
                    landed
                }),
                keep,
            ),
        );
        U::store(device, &attended, (&mut *output.tail, Rows::SIZE), 0);
        if const { Pairs::SIZE.div_ceil(U::PAIRS) == 2 } {
            let (_, attended) = UnitSweep::<U, _>(PhantomData, self).forward(
                device,
                (
                    (ready, transposed),
                    (1, |device: &mut Device| {
                        let landed =
                            Landing::<U>(PhantomData).forward(device, (tokens, Rows::SIZE, 1));
                        next.land(device, &mut room);
                        landed
                    }),
                    keep,
                ),
            );
            U::store(device, &attended, (&mut *output.tail, Rows::SIZE), 1);
        }
        room
    }
}

/// Up to 512 rows of eight head pairs or fewer at once, a query group each. The groups past the
/// last pair hold no rows: they compute on whatever is there, and nothing reads them.
struct Few;

type Row = m![Rows % 512];

impl<Pairs: AxisName> Unit<Pairs> for Few {
    const PAIRS: usize = 8;

    fn queries<Q: AxisName, Chips: M>(
        device: &mut Device,
        query: &Queries<Q, Pairs, Chips>,
        from: usize,
        _: usize,
    ) -> Query<Chips> {
        let tile = query
            .view()
            .tile::<m![Q], 512, m![Q = 512 # Q, Pairs, Duo, Head]>(from);
        // SAFETY: the tile's rows are a query group's in order; only the row axis is renamed.
        let tile = unsafe { tile.reshape::<Chips, m![{ Row } # Q, Pairs, Duo, Head]>() };
        let landed: DmTensor<
            bf16,
            Chips,
            Cluster,
            m![Pairs # 8, Rows % 512 / 16],
            m![Rows % 16, Head],
        > = tile.to_dm(&mut device.tdma);
        // SAFETY: pair p fills query group p; what the other groups hold is not read.
        unsafe { landed.reshape() }
    }

    fn tokens<Spans: AxisName, Chips: M>(
        device: &mut Device,
        tokens: &Tokens<Spans, Pairs, Chips>,
        _: usize,
        span: usize,
    ) -> Key<Chips> {
        let landed: DmTensor<bf16, Chips, Cluster, m![Pairs # 8, Span / 64], m![Span % 64, Head]> =
            tokens
                .view()
                .tile::<m![Spans], 1, m![Pairs, Duo, Spans = 1 # Spans, Span, Head]>(span)
                .to_dm(&mut device.tdma);
        // SAFETY: as for the queries.
        unsafe { landed.reshape() }
    }

    fn store<O: AxisName, Chips: M>(
        device: &mut Device,
        attended: &Attended<Chips>,
        (output, to): (&mut Queries<O, Pairs, Chips>, usize),
        _: usize,
    ) {
        // SAFETY: as for the queries.
        let attended = unsafe {
            attended
                .view()
                .reshape::<Chips, Cluster, m![Pairs # 8, Rows % 512 / 16], m![Rows % 16, Head]>()
        };
        let tile = output
            .view_mut()
            .tile::<m![O], 512, m![O = 512 #{!} O, Pairs, Duo, Head]>(to);
        // SAFETY: as for the queries.
        let tile = unsafe { tile.reshape::<Chips, m![{ Row } #{!} O, Pairs, Duo, Head]>() };
        attended.to_hbm_view(&mut device.tdma, tile);
    }
}

impl<Pairs: AxisName> half::Halves<Pairs> for Few {
    fn half<Spans: AxisName, Chips: M>(
        device: &mut Device,
        tokens: &Tokens<Spans, Pairs, Chips>,
        _: usize,
        span: usize,
    ) -> half::Key<Chips> {
        use super::half::HalfSpan;
        let keys = tokens
            .view()
            .tile::<m![Spans], 1, m![Pairs, Duo, Spans = 1 # Spans, Span, Head]>(span)
            .tile::<m![Span], { HalfSpan::SIZE }, m![
                Pairs,
                Duo,
                Spans = 1 # Spans,
                Span = 1024 # Span,
                Head
            ]>(0);
        // SAFETY: the tile's keys are the span's first half in order; only the axis is renamed.
        let keys = unsafe {
            keys.reshape::<Chips, m![Pairs, Duo, Spans = 1 # Spans, HalfSpan # Span, Head]>()
        };
        let landed: DmTensor<
            bf16,
            Chips,
            Cluster,
            m![Pairs # 8, HalfSpan / 32],
            m![HalfSpan % 32, Head],
        > = keys.to_dm(&mut device.tdma);
        // SAFETY: as for the queries.
        unsafe { landed.reshape() }
    }
}

/// Every query row over the visible keys, into `output`; `SCALE` holds the bits of the FP32 scale.
/// Of the tail, the first `TAIL` rows are attended. `next` lands what follows meanwhile.
pub(crate) fn attend<S, W, R, Spans, Pairs, Next, const SCALE: usize, const TAIL: usize>(
    device: &mut Device,
    tokens: (
        &Queries<R, Pairs, ChipMap<CHIPS>>,
        &Tokens<Spans, Pairs, ChipMap<CHIPS>>,
        &Tokens<Spans, Pairs, ChipMap<CHIPS>>,
        (
            &Visible<Spans, ChipMap<CHIPS>>,
            &KeyCount<Spans, ChipMap<CHIPS>>,
        ),
    ),
    mut output: Across<'_, S, W, R, Pairs>,
    next: &Next,
) -> Next::Room
where
    S: AxisName,
    W: AxisName,
    R: AxisName,
    Spans: AxisName,
    Pairs: AxisName,
    Next: Follow,
{
    let (query, key, value, (visible, spans)) = tokens;
    let keys = spans.extent();
    let live = (keys + Span::SIZE - 1) / Span::SIZE;
    // The last span's live keys within its first half take the half span's geometry.
    if keys - (live - 1) * Span::SIZE <= half::HalfSpan::SIZE {
        Sweep::<_, _, _, _, SCALE, true> {
            key,
            value,
            visible,
            live,
        }
        .across::<S, W, R, Next, TAIL>(device, query, &mut output, next)
    } else {
        Sweep::<_, _, _, _, SCALE, false> {
            key,
            value,
            visible,
            live,
        }
        .across::<S, W, R, Next, TAIL>(device, query, &mut output, next)
    }
}
