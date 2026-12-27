//! Exact online softmax: a query tile scores one key span at a time under a rising row maximum.

use super::super::mapping::*;
use super::key_spans;
use crate::Module;

use crate::ops::functional::activation::elementwise::Zero;

use crate::ops::primitives::method::{Direct, Main, Sub, Switch, Tdma};
use crate::ops::primitives::{Across, Contramap, Fold, Interleave, Monoid, ZipWith, at, at_mut};

use core::marker::PhantomData;
use furiosa_opt_std::prelude::*;

/// `1 / sqrt(Head)`.
const SCALE: f32 = core::f32::consts::FRAC_1_SQRT_2 / 8.0;
const _: () = assert!(Head::SIZE == 128);
const NEG_LARGE: f32 = -1.0e30;

/// Row groups of a head in a query tile that holds `Slots` head slots.
#[derive(Clone, Debug)]
struct TileGroups<Slots>(PhantomData<Slots>);

impl<Slots: AxisName> AxisName for TileGroups<Slots> {
    const NAME: Ident = Ident::new("TileGroups");
    const SIZE: usize = QueryTile::SIZE / (Slots::SIZE * Row::SIZE);
}

/// The query tiles of a cluster's head slots, `Slots` slots at a time: one with whole query tiles,
/// or four with a query tail each. A tile attends one key span of its heads at a time, in `Copies`
/// of it.
struct Lane<'a, Slots, Copies> {
    query: &'a Heads<JoinedGroups>,
    key: &'a Heads<KeyGroups>,
    value: &'a ValueHeads,
    visible: &'a Visible,
    /// The row maximum of no rows.
    floor: &'a Peaks,
    /// Query rows before the first tile's, in tiles.
    first: usize,
    layout: PhantomData<(Slots, Copies)>,
}

impl<Slots: AxisName, Copies: M> Lane<'_, Slots, Copies> {
    /// Tiles that hold the same query rows of different slots, one after the other.
    const GROUPS: usize = ClusterHeads::SIZE.div_ceil(Slots::SIZE);

    /// Attends `count` tiles to `spans` key spans each. A tile's last span is weighed beside the
    /// scores of the next tile's first, so `Main` does not wait between two tiles.
    ///
    /// Every step reads one score buffer and writes the other, so a loop trip takes two steps: it
    /// returns its state to the buffers it came in, which it cannot reuse in between.
    fn attend(
        &self,
        device: &mut Device,
        spans: usize,
        count: usize,
        mut attended: JoinedHeads,
    ) -> JoinedHeads {
        let once = count.min(1);
        // The last tile starts itself again, and nothing reads those scores.
        let next = |tile: usize| (tile + 1).min(count - 1);
        let mut queries = self.queries(device, 0);
        let mut scored = self.start(device, &queries);
        for pair in 0..count / 2 {
            let (even, odd) = (2 * pair, 2 * pair + 1);
            let odd_queries = self.queries(device, odd);
            for k in 0..spans / 2 - 1 {
                scored = self.pair(device, (even, 2 * k), spans, &queries, &scored);
            }
            for _ in 0..once {
                scored = self.approach(device, (even, odd), spans, &queries, &scored);
            }
            for _ in 0..once {
                let ended = self.span::<true>(device, (odd, 1), (odd, 0), &odd_queries, &scored);
                attended = self.store(device, even, &ended, attended);
                scored = self.span::<false>(device, (odd, 2), (odd, 1), &odd_queries, &ended);
            }
            queries = self.queries(device, next(odd));
            for k in 1..spans / 2 {
                scored = self.pair(device, (odd, 2 * k - 1), spans, &odd_queries, &scored);
            }
            for _ in 0..once {
                let (key, values) = ((next(odd), 0), (odd, spans - 1));
                let before = self.span::<false>(device, key, values, &odd_queries, &scored);
                let (key, values) = ((next(odd), 1), (next(odd), 0));
                scored = self.span::<true>(device, key, values, &queries, &before);
                attended = self.store(device, odd, &scored, attended);
            }
        }
        if count % 2 == 1 {
            // Nothing follows this tile, so its last pair may load the last keys for no one.
            let tile = count - 1;
            for k in 0..spans / 2 {
                scored = self.pair(device, (tile, 2 * k), spans, &queries, &scored);
            }
            let ended = self.span::<true>(device, (tile, 1), (tile, 0), &queries, &scored);
            attended = self.store(device, tile, &ended, attended);
        }
        attended
    }

    /// Scores the first span of tile 0.
    fn start(&self, device: &mut Device, queries: &QueryRows) -> Scored {
        let key = self.keys(device, (0, 0));
        let key = fill_key(device, key);
        let scores = score_span(device, queries, &key);
        let next_key = self.keys(device, (0, 1));
        let next = self.values(device, (0, 0));
        let previous = Contramap::<PeakRegister, Direct<Sub>>::new().forward(device, self.floor);
        let sums = Zero::<Sums>::new().forward(device, ());
        let peak = raise_peak(device, &scores, &previous);
        let key = fill_key(device, next_key);
        let values = stage_values(device, next);
        let values = Contramap::<ValueRegister, Direct<Sub>>::new().forward(device, &values);
        Scored {
            scores,
            values,
            previous,
            peak,
            sums,
            key,
        }
    }

    /// Spans `k` and `k + 1` of a tile.
    fn pair(
        &self,
        device: &mut Device,
        (tile, k): (usize, usize),
        spans: usize,
        queries: &QueryRows,
        scored: &Scored,
    ) -> Scored {
        let key = (tile, (k + 3).min(spans - 1));
        let scored = self.span::<false>(device, (tile, k + 2), (tile, k + 1), queries, scored);
        self.span::<false>(device, key, (tile, k + 2), queries, &scored)
    }

    /// The two spans of `tile` before its last, after which come the keys of `next`.
    fn approach(
        &self,
        device: &mut Device,
        (tile, next): (usize, usize),
        spans: usize,
        queries: &QueryRows,
        scored: &Scored,
    ) -> Scored {
        let (key, values) = ((tile, spans - 1), (tile, spans - 2));
        let scored = self.span::<false>(device, key, values, queries, scored);
        self.span::<false>(device, (next, 0), (tile, spans - 1), queries, &scored)
    }

    /// Adds the scored span to its tile's sums. Beside its weights on `Sub`, `Main` scores the next
    /// span for `queries`. That one takes its values from `values`, and the one after it its keys
    /// from `key`. After the `LAST` span of a tile the next starts from no maximum, whose decay
    /// clears the sums.
    fn span<const LAST: bool>(
        &self,
        device: &mut Device,
        key: (usize, usize),
        values: (usize, usize),
        queries: &QueryRows,
        scored: &Scored,
    ) -> Scored {
        // A load waits for all that `Main` was given before it: here the row maximum, not a score.
        let next_key = self.keys(device, key);
        let next = self.values(device, values);
        // `Main` has time under the exponential, and the engine is free until that starts.
        let factor = ZipWith::<Peaks>::on(Main, |peak, previous: &PeakRegister| {
            peak.sub(previous).neg_exp()
        })
        .forward(device, (scored.peak.view(), &scored.previous));
        let scores = score_span(device, queries, &scored.key);
        let weights = weigh_span(device, &scored.scores, &scored.peak);
        let product = Fold::<{ Monoid::Sum }, Sums>::dot(Direct::<Main>::new())
            .forward(device, (&weights, &scored.values));
        let peak = if LAST { self.floor } else { &scored.peak };
        let previous = Contramap::<PeakRegister, Direct<Sub>>::new().forward(device, peak);
        let factor = Contramap::<PeakRegister, Direct<Sub>>::new().forward(device, &factor);
        let key = fill_key(device, next_key);
        let values = stage_values(device, next);
        let sums =
            ZipWith::<Sums, Interleave<m![QueryRow / 8, Channel / 8], m![QueryRow % 8]>>::on(
                Main,
                |pair, factor: &PeakRegister| pair.mul(factor, ()).zip_add(),
            )
            .forward(device, (scored.sums.view(), product.view(), &factor));
        let peak = raise_peak(device, &scores, &previous);
        // The contraction no longer reads its bank.
        let values = Contramap::<ValueRegister, Direct<Sub>>::new().forward(device, &values);
        Scored {
            scores,
            values,
            previous,
            peak,
            sums,
            key,
        }
    }

    /// Slot group and row tile of `tile`.
    fn place(&self, tile: usize) -> (usize, usize) {
        (tile % Self::GROUPS, self.first + tile / Self::GROUPS)
    }

    fn queries(&self, device: &mut Device, tile: usize) -> QueryRows {
        let rows = at::<
            m![{ HeadCluster }],
            m![HeadPad % 8 / ({ Symbol<Slots> })],
            m![HeadPad % ({ Symbol<Slots> })],
            m![JoinedGroups / ({ Symbol<TileGroups<Slots>> })],
            m![JoinedGroups % ({ Symbol<TileGroups<Slots>> }), Row, Head],
            _,
            _,
            _,
        >(self.query.view(), self.place(tile));
        let tile = Contramap::<
            Dm<
                HeadCluster,
                m![HeadPad % ({ Symbol<Slots> }), JoinedGroups % ({ Symbol<TileGroups<Slots>> })],
                m![Row, Head],
            >,
            Tdma,
        >::new()
        .forward(device, rows);
        // SAFETY: `QueryGroup * QueryShare * QueryRow` rows follow in order.
        unsafe { tile.reshape() }
    }

    /// Key span `k` of the heads of `tile`, a copy for each query slice group.
    fn keys(&self, device: &mut Device, (tile, k): (usize, usize)) -> KeyRows {
        let span = at::<
            m![{ HeadCluster }],
            m![HeadPad % 8 / ({ Symbol<Slots> })],
            m![HeadPad % ({ Symbol<Slots> })],
            m![KeyGroups / 160],
            m![KeyGroups % 160, Row, Head],
            _,
            _,
            _,
        >(self.key.view(), (self.place(tile).0, k % KeySpans::SIZE));
        let span = Contramap::<
            Dm<
                HeadCluster,
                m![HeadPad % ({ Symbol<Slots> }), { Copies }, KeyGroups % 160 / 5],
                m![KeyGroups % 5, Row, Head],
            >,
            Tdma,
        >::new()
        .forward(device, span);
        // SAFETY: slots by copies are `QueryGroup`, and a span is `KeyShare * KeyBlock` rows.
        unsafe { span.reshape() }
    }

    /// Value span `k` of the heads of `tile`, and its channels' place above eight copies of its
    /// visibility.
    fn values(&self, device: &mut Device, (tile, k): (usize, usize)) -> (ValueSquares, Values) {
        let span = at::<
            m![ValueHalf],
            m![KeyGroups / 160],
            m![KeyGroups % 160, Row / 8],
            m![ValueLanes / 128 / ({ Symbol<Slots> })],
            m![ValueLanes / 128 % ({ Symbol<Slots> }), ValueLanes % 128 / 8, Row % 8, ValueLanes % 8],
            _,
            _,
            _,
        >(self.value.view(), (k % KeySpans::SIZE, self.place(tile).0));
        let span = Contramap::<
            Dm<
                m![ValueHalf],
                m![ValueLanes / 128 % ({ Symbol<Slots> }), { Copies }, KeyGroups % 160 / 5],
                m![
                    KeyGroups % 5,
                    Row / 8,
                    ValueLanes % 128 / 8,
                    Row % 8,
                    ValueLanes % 8
                ],
            >,
            Tdma,
        >::new()
        .forward(device, span);
        // SAFETY: slots by copies are `QueryGroup`, and a span is `KeyShare * KeyBlock` rows.
        let span: ValueSquares = unsafe { span.reshape() };
        let mut staged = Values::new();
        let ones = staged
            .view_mut()
            .tile::<m![Channel], 8, m![Channel = 8 #{!} Channel, KeyBlock]>(Head::SIZE);
        // SAFETY: trailing 8 channels hold one visibility copy per query slice group.
        let ones = unsafe {
            ones.reshape::<Chip, EachCluster, m![8, KeyShare], Pair<
                Padding<Symbol<Ones>, Symbol<Channel>, { PaddingKind::Bottom }>,
                Symbol<KeyBlock>,
            >>()
        };
        self.visible
            .view()
            .tile::<m![KeySpans], 1, m![KeySpans = 1 # KeySpans, KeyShare, Ones, KeyBlock]>(k)
            .to_dm_view(&mut device.tdma, ones);
        (span, staged)
    }

    /// Stores the means of `tile`, whose sums the step after its last span clears.
    fn store(
        &self,
        device: &mut Device,
        tile: usize,
        ended: &Scored,
        mut into: JoinedHeads,
    ) -> JoinedHeads {
        let means = mean_of(device, &ended.sums);
        // SAFETY: `QueryRow == Row`, and a tile's slots and row groups lie over the slices in order.
        let means: Dm<HeadCluster, TileSlice<Slots>, m![Row, Head]> = unsafe { means.reshape() };
        // Turned to 32 features by row, a slice's store is one run.
        let means = Contramap::<Dm<_, _, m![Head / 32, Row, Head % 32]>, Direct<Sub>>::new()
            .forward(device, means.view());
        // Slot `h` of cluster `c` leaves as attended head `2 * h + c`.
        let (group, rows) = self.place(tile);
        let to = at_mut::<
            m![1],
            m![JoinedGroups / ({ Symbol<TileGroups<Slots>> })],
            m![JoinedGroups % ({ Symbol<TileGroups<Slots>> })],
            m![HeadSlot / ({ Symbol<Slots> })],
            m![HeadSlot % ({ Symbol<Slots> }), { HeadCluster }, Head / 32, Row, Head % 32],
            _,
            _,
            _,
        >(into.view_mut(), (rows, group));
        means.view().to_hbm_view(&mut device.tdma, to);
        into
    }
}

/// The slices of a tile's rows, by head slot and row group.
type TileSlice<Slots> =
    m![HeadSlot % ({ Symbol<Slots> }), JoinedGroups % ({ Symbol<TileGroups<Slots>> })];

/// A scored key span, and what the next one starts from.
struct Scored {
    scores: Scores,
    values: ValueRegister,
    /// The row maximum before this span, in registers, and with it.
    previous: PeakRegister,
    peak: Peaks,
    /// The value sums before this span.
    sums: Sums,
    /// The register of the next span's keys.
    key: KeyRegister,
}

fn fill_key(device: &mut Device, key: KeyRows) -> KeyRegister {
    Contramap::<KeyRegister, Direct<Sub>>::new().forward(device, &key)
}

/// Unscaled scores of a query tile against one key span.
fn score_span(device: &mut Device, query: &QueryRows, key: &KeyRegister) -> Scores {
    Fold::<{ Monoid::Sum }, Scores>::dot(Switch::<Main>::new()).forward(device, (query, key))
}

fn stage_values(device: &mut Device, (span, mut staged): (ValueSquares, Values)) -> Values {
    let head = staged
        .view_mut()
        .tile::<m![Channel], 128, m![Channel = 128 #{!} Channel, KeyBlock]>(0);
    // SAFETY: leading 128 channels of `Channel = 136` hold the value head.
    let head = unsafe {
        head.reshape::<Chip, HeadCluster, KeySlices, Pair<
            Padding<Symbol<Head>, Symbol<Channel>, { PaddingKind::Bottom }>,
            Symbol<KeyBlock>,
        >>()
    };
    Contramap::<PaddedValues, Direct<Sub>>::new().forward(device, (span.view(), head));
    staged
}

/// Weighs a span under its raised maximum `peak`.
fn weigh_span(device: &mut Device, scores: &Scores, peak: &Peaks) -> Weights {
    let spread = Contramap::<PeakCopies, Switch<Sub>>::new().forward(device, peak);
    // SAFETY: every key slice of a query group holds the same copy.
    let spread: Vrf<HeadCluster, KeySlices, m![QueryShare, QueryRow]> = unsafe { spread.reshape() };
    ZipWith::<Weights>::on(Sub, |score, peak: &Vrf<_, _, _>| {
        score.fma_neg_scale(peak, SCALE).neg_exp()
    })
    .forward(device, (scores.view(), &spread))
}

fn raise_peak(device: &mut Device, scores: &Scores, previous: &PeakRegister) -> Peaks {
    Fold::<{ Monoid::Max }, Peaks, Across<m![QueryShare], KeyBlock>>::on(Main, |score| {
        score.mul(SCALE)
    })
    .forward(device, (scores.view(), previous))
}

/// Exact online softmax over an odd number of key spans.
pub(in super::super) fn attend(
    device: &mut Device,
    (query, key, value): (&Heads<JoinedGroups>, &Heads<KeyGroups>, &ValueHeads),
    visible: &Visible,
    live_joined_rows: usize,
) -> JoinedHeads {
    let attended = JoinedHeads::new();
    let spans = key_spans(live_joined_rows);
    let tails = live_joined_rows.div_ceil(QueryTail::SIZE);
    let mut floor = Peaks::new();
    floor.view_mut().memset(NEG_LARGE, &mut device.sub);
    let slots = Lane::<HeadOne, m![8]> {
        query,
        key,
        value,
        visible,
        floor: &floor,
        first: 0,
        layout: PhantomData,
    };
    let count = tails / 4 * Lane::<HeadOne, m![8]>::GROUPS;
    let attended = slots.attend(device, spans, count, attended);
    let quads = Lane::<HeadQuad, m![2]> {
        query,
        key,
        value,
        visible,
        floor: &floor,
        // Full capacity leaves no tail, and a chain of no tiles still reads its first.
        first: (tails / 4 * 4).min(const { JoinedCap::SIZE / QueryTail::SIZE - 1 }),
        layout: PhantomData,
    };
    let count = tails % 4 * Lane::<HeadQuad, m![2]>::GROUPS;
    quads.attend(device, spans, count, attended)
}

/// Weighted value sums over the visible softmax mass in their trailing channels.
fn mean_of(device: &mut Device, sums: &Sums) -> Means {
    let ones = sums
        .view()
        .tile::<m![Channel], 8, m![QueryRow, Channel = 8 # Channel]>(Head::SIZE);
    // SAFETY: trailing 8 channels hold the replicated per-row softmax mass.
    let mass = unsafe {
        ones.reshape::<Chip, HeadCluster, QuerySlices, m![QueryRow, [1 # 8] # Channel]>()
    };
    let mass = Contramap::<MassRegister, Direct<Sub>>::new().forward(device, mass);
    let values = sums
        .view()
        .tile::<m![Channel], 128, m![QueryRow, Channel = 128 # Channel]>(0);
    // SAFETY: leading 128 channels hold the weighted value sums.
    let values = unsafe {
        values.reshape::<Chip, HeadCluster, QuerySlices, Pair<
            Symbol<QueryRow>,
            Padding<Symbol<Head>, Symbol<Channel>, { PaddingKind::Top }>,
        >>()
    };
    ZipWith::<Means>::on(Sub, |sum, mass: &Vrf<_, _, _>| sum.div(mass))
        .forward(device, (values, &mass))
}
