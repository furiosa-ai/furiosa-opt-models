//! Attention of the joint rows, a query tile and a key span at a time.
//!
//! - [`Tiles::attend_bounded`] takes `exp(score)` itself for a weight. Softmax does not see a
//!   factor that a whole row shares, so this is exact where the head gains
//!   [bound the scores][bound]. The exponential needs no more than its own scores, and takes them
//!   on their way out of the contraction.
//! - [`Tiles::attend_online`] holds for any score: it divides the weights of a row by the
//!   exponential of its rising maximum, which each span waits for.
//!
//! [bound]: crate::models::diffusion::minimax_h3::block::bounds_scores

use core::marker::PhantomData;

use super::super::block::mapping::*;
use super::{SCALE, at, at_mut};
use crate::primitives::contract::{LaneMode, Nest};
use crate::primitives::contramap::{Columns, Fill, SwitchConfig};
use crate::primitives::hardware::ve::{Packets, Routed, Turned};
use crate::primitives::order::Lanes as _;
use crate::primitives::reduce::{Along, Slices};
use crate::primitives::{
    Contract, Reduce, Transport, ZipWith, contract, contramap, reduce, zip_with,
};
use crate::tensor::{alloc, prelude::*};

const NEG_LARGE: f32 = -1.0e30;

/// The largest score of each query row, whose keys lie over several slices. A packet goes to the next
/// owner of the rows each, so none waits for the float stage of another.
type RowPeaks = Slices<
    Packets<m![QueryRow, KeyBlock / 8, QueryShare], m![KeyBlock % 8]>,
    Along<
        KeyBlock,
        Packets<m![QueryRow, KeyBlock / 8], m![KeyBlock % 8]>,
        m![QueryRow],
        Turned<m![QueryRow / 2], m![QueryRow % 2]>,
    >,
>;
type Stream = m![QueryRow / 2, KeyBlock / 16, QueryShare, Head / 16];
type Added = m![QueryRow / 2, KeyBlock / 16, QueryShare, KeyBlock % 16 / 8];
/// A score of every row of a query tile, held by rows, and every key of a span, in registers.
type Scoring = Nest<
    Routed<
        Stream,
        Packets<
            m![{ Stream }, QueryRow % 2],
            m![Head % 16],
            m![Head % 16],
            m![QueryRow / 2, KeyBlock / 16, Head / 16],
            m![QueryRow % 2, Head % 16],
        >,
    >,
    Packets<m![{ Stream }, KeyBlock % 16 / 8], m![QueryRow % 2, Head % 16]>,
    Packets<Added, m![QueryRow % 2]>,
    Packets<m![{ Added }, QueryRow % 2], m![KeyBlock % 8]>,
>;

/// The weights of a span, and the keys and the values of the next one.
type Weighed = (Weights, KeyRows, (ValueSquares, Values));
/// What a span leaves to the next: its scores, and the registers of its keys and values.
type State = (Weighed, KeyRegister, ValueRegister);

/// Query tiles of `Slots` head slots and the key spans they attend. `Copies` query slice groups
/// share a head slot.
pub(super) struct Tiles<'a, Slots, Copies> {
    pub(super) heads: &'a HeadStore,
    pub(super) visible: &'a Visible,
    /// Key spans, an odd number.
    pub(super) spans: usize,
    /// The row tile of the first query tile, and the number of query tiles.
    pub(super) first: usize,
    pub(super) count: usize,
    pub(super) slots: PhantomData<fn() -> (Slots, Copies)>,
}

impl<Slots: AxisName, Copies: M> Tiles<'_, Slots, Copies> {
    /// Slot group and row tile of a query tile: tiles of the same query rows follow each other.
    fn place(&self, tile: usize) -> (usize, usize) {
        let groups = const { ClusterHeads::SIZE.div_ceil(Slots::SIZE) };
        (tile % groups, self.first + tile / groups)
    }

    fn queries(&self, device: &mut Device, tile: usize) -> QueryRows {
        let (query, ..) = self.heads;
        let rows = at::<
            m![{ HeadCluster }],
            m![HeadPad % 8 / ({ Symbol<Slots> })],
            m![HeadPad % ({ Symbol<Slots> })],
            m![JoinedGroups / ({ Symbol<TileGroups<Slots>> })],
            m![JoinedGroups % ({ Symbol<TileGroups<Slots>> }), Row, Head],
            _,
            _,
            _,
        >(query.view(), self.place(tile));
        let tile = contramap::<TileHeads<Slots>, { Transport::Tdma }, (), _>(device, rows);
        tile.relabel()
    }

    /// Key span `k` of the heads of `tile`, a copy for each query slice group.
    fn keys(&self, device: &mut Device, (tile, k): (usize, usize)) -> KeyRows {
        let (_, key, _) = self.heads;
        let span = at::<
            m![{ HeadCluster }],
            m![HeadPad % 8 / ({ Symbol<Slots> })],
            m![HeadPad % ({ Symbol<Slots> })],
            m![KeyGroups / 160],
            m![KeyGroups % 160, Row, Head],
            _,
            _,
            _,
        >(key.view(), (self.place(tile).0, k % KeySpans::SIZE));
        let span = contramap::<SpanHeads<Slots, Copies>, { Transport::Tdma }, (), _>(device, span);
        span.relabel()
    }

    /// Value span `k` of the heads of `tile`, and its channels' place above eight copies of its
    /// visibility.
    fn values(&self, device: &mut Device, (tile, k): (usize, usize)) -> (ValueSquares, Values) {
        let (.., value) = self.heads;
        let span = at::<
            m![ValueHalf],
            m![KeyGroups / 160],
            m![KeyGroups % 160, Row / 8],
            m![ValueLanes / 128 / ({ Symbol<Slots> })],
            ValueSquare<Slots>,
            _,
            _,
            _,
        >(value.view(), (k % KeySpans::SIZE, self.place(tile).0));
        let span = contramap::<SpanValues<Slots, Copies>, { Transport::Tdma }, (), _>(device, span);
        let span: ValueSquares = span.relabel();
        let mut staged = alloc::<Values>();
        let ones = staged
            .view_mut()
            .tile::<m![Channel], 8, OnesPlace>(Head::SIZE);
        // SAFETY: trailing 8 channels hold one visibility copy per query slice group.
        let ones = unsafe { ones.reshape::<Chip, EachCluster, m![8, KeyShare], OnesValues>() };
        let from = self.visible.view().tile::<m![KeySpans], 1, VisibleSpan>(k);
        contramap::<_, { Transport::Tdma }, (), _>(device, (from, ones));
        (span, staged)
    }

    /// The channels of a value span, in their place.
    fn turn(device: &mut Device, (span, mut staged): (ValueSquares, Values)) -> Values {
        let head = staged.view_mut().tile::<m![Channel], 128, HeadPlace>(0);
        // SAFETY: leading 128 channels of `Channel = 136` hold the value head.
        let head = unsafe { head.reshape::<Chip, HeadCluster, KeySlices, HeadValues>() };
        contramap::<
            PaddedValues,
            { Transport::Te(Tu::Sub) },
            Columns<bf16, m![1], m![Head], m![KeyBlock]>,
            _,
        >(device, (span.view(), head));
        staged
    }

    /// Stores the means of `tile`.
    fn store(&self, device: &mut Device, tile: usize, sums: &Sums, into: &mut JoinedHeads) {
        let ones = sums
            .view()
            .tile::<m![Channel], 8, m![QueryRow, Channel = 8 # Channel]>(Head::SIZE);
        // SAFETY: trailing 8 channels hold the replicated per-row softmax mass.
        let mass = unsafe { ones.reshape::<Chip, HeadCluster, QuerySlices, MassPlace>() };
        let mass = contramap::<MassRegister, { Transport::Direct(Tu::Sub) }, (), _>(device, mass);
        let values = sums
            .view()
            .tile::<m![Channel], 128, m![QueryRow, Channel = 128 # Channel]>(0);
        // SAFETY: leading 128 channels hold the weighted value sums.
        let values = unsafe { values.reshape::<Chip, HeadCluster, QuerySlices, MeanPlace>() };
        let means = zip_with(
            device,
            ZipWith::<Means>::on(|sum, mass: &Vrf<_, _, _>| sum.div(mass)),
            (values, &mass),
        );
        let means: Dm<HeadCluster, TileSlice<Slots>, m![Row, Head]> = means.relabel();
        // Turned to 32 features by row, a slice's store is one run.
        let means = contramap::<
            Dm<_, _, m![Head / 32, Row, Head % 32]>,
            { Transport::Direct(Tu::Sub) },
            (),
            _,
        >(device, means.view());
        // Slot `h` of cluster `c` leaves as attended head `2 * h + c`.
        let (group, rows) = self.place(tile);
        let to = at_mut::<
            m![1],
            m![JoinedGroups / ({ Symbol<TileGroups<Slots>> })],
            m![JoinedGroups % ({ Symbol<TileGroups<Slots>> })],
            m![HeadSlot / ({ Symbol<Slots> })],
            AttendedHeads<Slots>,
            _,
            _,
            _,
        >(into.view_mut(), (rows, group));
        contramap::<_, { Transport::Tdma }, (), _>(device, (means.view(), to));
    }

    /// Attends every tile, for a block whose head gains bound its scores.
    pub(super) fn attend_bounded(
        &self,
        device: &mut Device,
        mut attended: JoinedHeads,
    ) -> JoinedHeads {
        // The weights of a span for `queries`, from its keys in registers. The keys and values of
        // span `next` load beside them.
        let score = |device: &mut Device,
                     queries: &QueryRows,
                     key: &KeyRegister,
                     next: (usize, usize)|
         -> Weighed {
            let route = SwitchConfig::Broadcast01 {
                slice1: KeyShare::SIZE,
                slice0: 1,
                time0: const { Head::SIZE / 16 },
            };
            let weights = contract(
                device,
                Contract::<Weights, { Transport::Switch(Tu::Main) }, Scoring>::then(
                    LaneMode::Interleaved,
                    |score| score.plain().fp(|x| x.mul(SCALE).exp()),
                ),
                ((queries.view(), route), key, ()),
            );
            let values = self.values(device, next);
            let keys = self.keys(device, next);
            (weights, keys, values)
        };
        // Adds a span to the `sums` of its tile, or starts them, and fills the registers of the
        // next one. A fill waits for the contraction that reads its bank.
        let weigh = |device: &mut Device,
                     sums: Option<&Sums>,
                     (weights, keys, values): Weighed,
                     value: &ValueRegister|
         -> (Sums, KeyRegister, ValueRegister) {
            let span = contract(
                device,
                Contract::<Sums, { Transport::Direct(Tu::Main) }>::new(),
                (&weights, value),
            );
            let key = hold_keys(device, &keys);
            let values = Self::turn(device, values);
            let value = hold_values(device, &values);
            let sums = match sums {
                Some(sums) => zip_with(
                    device,
                    ZipWith::<Sums, SumRuns>::on(|pair| pair.zip_add()),
                    (sums.view(), span.view()),
                ),
                None => span,
            };
            (sums, key, value)
        };
        // A trip starts at a weighing: a wait at its start is for all that `Sub` was given, and the
        // score before it outlasts the fills. The state holds the keys' register, which nothing
        // reads, so that each register keeps its bank.
        let step = |device: &mut Device,
                    sums: Option<&Sums>,
                    queries: &QueryRows,
                    (scores, _, value): State,
                    next: (usize, usize)|
         -> (Sums, State) {
            let (sums, key, value) = weigh(device, sums, scores, &value);
            let scores = score(device, queries, &key, next);
            (sums, (scores, key, value))
        };
        let mut queries = self.queries(device, 0);
        // The sums of a tile's first span and the scores of its second. The end of a tile starts
        // the next, so a loop over spans takes the state of the loop over tiles as it comes.
        let (mut sums, mut state) = {
            let values = self.values(device, (0, 0));
            let keys = self.keys(device, (0, 0));
            let key = hold_keys(device, &keys);
            let values = Self::turn(device, values);
            let value = hold_values(device, &values);
            let scores = score(device, &queries, &key, (0, 1));
            step(device, None, &queries, (scores, key, value), (0, 2))
        };
        for tile in 0..self.count {
            for pair in 0..self.spans / 2 - 1 {
                let k = 2 * pair + 1;
                let half;
                (half, state) = step(device, Some(&sums), &queries, state, (tile, k + 2));
                (sums, state) = step(device, Some(&half), &queries, state, (tile, k + 3));
            }
            // The last tile starts itself again, and nothing reads that span.
            let after = (tile + 1).min(self.count - 1);
            let (half, (scores, _, value)) = step(device, Some(&sums), &queries, state, (after, 0));
            queries = self.queries(device, after);
            let (ended, key, value) = weigh(device, Some(&half), scores, &value);
            self.store(device, tile, &ended, &mut attended);
            let scores = score(device, &queries, &key, (after, 1));
            (sums, state) = step(device, None, &queries, (scores, key, value), (after, 2));
        }
        attended
    }

    /// Attends every tile, whatever its scores, as an online softmax: a row's weights and sums
    /// follow its rising maximum.
    pub(super) fn attend_online(
        &self,
        device: &mut Device,
        mut attended: JoinedHeads,
    ) -> JoinedHeads {
        // The row maximum of no rows.
        let floor = contramap::<Peaks, { Transport::Direct(Tu::Sub) }, (), _>(
            &mut *device,
            Fill::<{ NEG_LARGE.to_bits() }>,
        );
        // Decays the sums before the scored span, weighs the scored one and scores the next. The
        // weights outlast the score, so what they read is copied first, beside the decay.
        let advance = |device: &mut Device,
                       queries: &QueryRows,
                       scored: &Scored,
                       weights: &mut Weights|
         -> (Peaks, Scores) {
            let spread = contramap::<PeakCopies, { Transport::Switch(Tu::Sub) }, (), _>(
                device,
                &scored.peak,
            );
            let spread: PeakSpread = spread.relabel();
            let factor = zip_with(
                device,
                ZipWith::<Peaks>::on(|peak, previous: &PeakRegister| peak.sub(previous).neg_exp()),
                (scored.peak.view(), &scored.previous),
            );
            zip_with(
                device,
                ZipWith::<Weights, (), { Tu::Sub }>::on(|score, peak: &PeakSpread| {
                    score.mul_add(-SCALE, peak).neg_exp()
                }),
                (scored.scores.view(), &spread, weights.view_mut()),
            );
            let scores = contract(
                device,
                Contract::<Scores, { Transport::Switch(Tu::Main) }>::new(),
                (queries, &scored.key),
            );
            (factor, scores)
        };
        // Adds the scored span to its tile's sums. Beside its weights on `Sub`, `Main`
        // scores the next span for `queries`. That one takes its values from `next_values`,
        // and the one after it its keys from `next_key`. It rises from `peak`: after the
        // last span of a tile that is the maximum of no rows, whose decay clears the sums.
        let span = |device: &mut Device,
                    next_key: (usize, usize),
                    next_values: (usize, usize),
                    queries: &QueryRows,
                    scored: &Scored,
                    peak: &Peaks|
         -> Scored {
            // Placed before the loads, which would leave no room for it in one piece.
            let mut weights = alloc::<Weights>();
            // A load waits for all that `Main` was given before it: here the row maximum,
            // not a score.
            let next_key = self.keys(device, next_key);
            let next = self.values(device, next_values);
            let (factor, scores) = advance(device, queries, scored, &mut weights);
            let product = contract(
                device,
                Contract::<Sums, { Transport::Direct(Tu::Main) }>::new(),
                (&weights, &scored.values),
            );
            let previous =
                contramap::<PeakRegister, { Transport::Direct(Tu::Sub) }, (), _>(device, peak);
            let factor =
                contramap::<PeakRegister, { Transport::Direct(Tu::Sub) }, (), _>(device, &factor);
            let key = hold_keys(device, &next_key);
            let values = Self::turn(device, next);
            let sums = zip_with(
                device,
                ZipWith::<Sums, SumRuns>::with(|pair, factor: &PeakRegister| {
                    pair.mul(factor, ()).zip_add()
                }),
                (scored.sums.view(), product.view(), &factor),
            );
            let peak = reduce(
                device,
                Reduce::<{ ReduceOp::Max }, Peaks, RowPeaks>::on(
                    |score| score.fours().mul(SCALE),
                    |peak| peak.pad().max(&previous),
                ),
                scores.view(),
            );
            // The contraction no longer reads its bank.
            let values = hold_values(device, &values);
            Scored {
                scores,
                values,
                previous,
                peak,
                sums,
                key,
            }
        };
        // A tile's last span is weighed beside the scores of the next tile's first, so
        // `Main` does not wait between two tiles. Every step reads one score buffer and
        // writes the other, so a loop trip takes two steps: it returns its state to the
        // buffers it came in, which it cannot reuse in between.
        let once = self.count.min(1);
        // The last tile starts itself again, and nothing reads those scores.
        let next = |tile: usize| (tile + 1).min(self.count - 1);
        let mut tile_queries = self.queries(device, 0);
        // The first span of tile 0.
        let mut scored = {
            let key = self.keys(device, (0, 0));
            let key = hold_keys(device, &key);
            let scores = contract(
                device,
                Contract::<Scores, { Transport::Switch(Tu::Main) }>::new(),
                (&tile_queries, &key),
            );
            let next_key = self.keys(device, (0, 1));
            let next = self.values(device, (0, 0));
            let previous =
                contramap::<PeakRegister, { Transport::Direct(Tu::Sub) }, (), _>(device, &floor);
            let sums = contramap::<Sums, { Transport::Direct(Tu::Sub) }, (), _>(device, Fill::<0>);
            let peak = reduce(
                device,
                Reduce::<{ ReduceOp::Max }, Peaks, RowPeaks>::on(
                    |score| score.fours().mul(SCALE),
                    |peak| peak.pad().max(&previous),
                ),
                scores.view(),
            );
            let key = hold_keys(device, &next_key);
            let values = Self::turn(device, next);
            let values = hold_values(device, &values);
            Scored {
                scores,
                values,
                previous,
                peak,
                sums,
                key,
            }
        };
        for pair in 0..self.count / 2 {
            let (even, odd) = (2 * pair, 2 * pair + 1);
            let odd_queries = self.queries(device, odd);
            for k in 0..self.spans / 2 - 1 {
                let k = 2 * k;
                let key = (even, (k + 3).min(self.spans - 1));
                let before = span(
                    device,
                    (even, k + 2),
                    (even, k + 1),
                    &tile_queries,
                    &scored,
                    &scored.peak,
                );
                scored = span(
                    device,
                    key,
                    (even, k + 2),
                    &tile_queries,
                    &before,
                    &before.peak,
                );
            }
            // The two spans before the last, after which come the keys of the next tile.
            for _ in 0..once {
                let (key, values) = ((even, self.spans - 1), (even, self.spans - 2));
                let before = span(device, key, values, &tile_queries, &scored, &scored.peak);
                scored = span(
                    device,
                    (odd, 0),
                    (even, self.spans - 1),
                    &tile_queries,
                    &before,
                    &before.peak,
                );
            }
            for _ in 0..once {
                let ended = span(device, (odd, 1), (odd, 0), &odd_queries, &scored, &floor);
                self.store(device, even, &ended.sums, &mut attended);
                scored = span(
                    device,
                    (odd, 2),
                    (odd, 1),
                    &odd_queries,
                    &ended,
                    &ended.peak,
                );
            }
            tile_queries = self.queries(device, next(odd));
            for k in 1..self.spans / 2 {
                let k = 2 * k - 1;
                let key = (odd, (k + 3).min(self.spans - 1));
                let before = span(
                    device,
                    (odd, k + 2),
                    (odd, k + 1),
                    &odd_queries,
                    &scored,
                    &scored.peak,
                );
                scored = span(
                    device,
                    key,
                    (odd, k + 2),
                    &odd_queries,
                    &before,
                    &before.peak,
                );
            }
            for _ in 0..once {
                let (key, values) = ((next(odd), 0), (odd, self.spans - 1));
                let before = span(device, key, values, &odd_queries, &scored, &scored.peak);
                let (key, values) = ((next(odd), 1), (next(odd), 0));
                scored = span(device, key, values, &tile_queries, &before, &floor);
                self.store(device, odd, &scored.sums, &mut attended);
            }
        }
        if self.count % 2 == 1 {
            // Nothing follows this tile, so its last pair may load the last keys for no
            // one.
            let tile = self.count - 1;
            for k in 0..self.spans / 2 {
                let k = 2 * k;
                let key = (tile, (k + 3).min(self.spans - 1));
                let before = span(
                    device,
                    (tile, k + 2),
                    (tile, k + 1),
                    &tile_queries,
                    &scored,
                    &scored.peak,
                );
                scored = span(
                    device,
                    key,
                    (tile, k + 2),
                    &tile_queries,
                    &before,
                    &before.peak,
                );
            }
            let ended = span(device, (tile, 1), (tile, 0), &tile_queries, &scored, &floor);
            self.store(device, tile, &ended.sums, &mut attended);
        }
        attended
    }
}

/// The registers of a key span.
fn hold_keys(device: &mut Device, keys: &KeyRows) -> KeyRegister {
    contramap::<KeyRegister, { Transport::Direct(Tu::Sub) }, (), _>(device, keys)
}

/// The registers of a value span.
fn hold_values(device: &mut Device, values: &Values) -> ValueRegister {
    contramap::<ValueRegister, { Transport::Direct(Tu::Sub) }, (), _>(device, values)
}
