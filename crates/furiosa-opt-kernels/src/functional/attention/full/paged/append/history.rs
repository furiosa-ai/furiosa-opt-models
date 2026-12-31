use super::*;
use crate::functional::embedding::{
    embedding,
    gather::{Prefix, Read},
};
use crate::primitives::contract::{LaneMode, Nest};
use crate::primitives::contramap::{Columns, Fill, SwitchConfig};
use crate::primitives::order::{Lanes as _, Packets, Turned};
use crate::primitives::tag;
use crate::primitives::{Contract, Map, Transport, ZipWith, contract, contramap, map, zip_with};
use crate::tensor::{alloc, dm, hbm, view};
use std::marker::PhantomData;

pub(super) type DmSlices<KvHeads> = m![KvHeads % 4, Cache / Block # 64];
pub(super) type Tokens<KvHeads, Head> =
    DmTensor<bf16, Chip, Cluster<KvHeads>, DmSlices<KvHeads>, m![Cache % Block, Head]>;
/// Each token's distance to the end of its keys, negative where it lies before the end.
pub(super) type Distance<KvHeads> =
    DmTensor<i32, Chip, Cluster<KvHeads>, DmSlices<KvHeads>, m![Cache % Block]>;
/// Tokens tagged where their distance is not negative, across every head channel.
pub(super) type Ended<KvHeads, Head> =
    VrfTensor<i4, Chip, Cluster<KvHeads>, DmSlices<KvHeads>, m![Cache % Block, Head]>;

/// The panel axis of a `P`-wide block, and one panel's tile of each block owner.
type Panels<P> = m![{ Symbol<<P as Panel>::Span> }];
type PanelOf<P> = m![{ Symbol<<P as Panel>::Span> } = 1 # ({ Symbol<<P as Panel>::Span> })];
type PanelSlot<P> = m![{ Symbol<<P as Panel>::Span> } = 1 #{!} ({ Symbol<<P as Panel>::Span> })];
type KeyTile<Head, P> = m![{ PanelOf<P> }, Cache % 2, Head];
type ValueTile<Head, P> = m![{ PanelOf<P> }, Cache % 16, Head % 16];
type Keys<P> = m![{ Symbol<<P as Panel>::Keys> }];
type PanelCount<P, W> = m![{ Symbol<<P as Panel>::Count<W>> }];
type Tiles<T> = m![{ Symbol<T> }];
pub(crate) type Group<KvHeads, Groups, Head, T> =
    DmTensor<bf16, Chip, Cluster<KvHeads>, Slice<KvHeads, Groups>, m![{ Tiles<T> }, Row % 8, Head]>;

pub(crate) type InDm<KvHeads, Head, P> = DmTensor<
    bf16,
    Chip,
    Cluster<KvHeads>,
    m![KvHeads % 4, { Keys<P> } % 128 / Block # 64],
    m![{ Keys<P> } / 128, Block, KeyValue, Head],
>;
type Staged<KvHeads, Head, P> = DmTensor<
    bf16,
    Chip,
    Cluster<KvHeads>,
    fresh::KeyStage<KvHeads>,
    m![{ Panels<P> }, Cache % 2, Head],
>;
/// A value for every key of a `P`-wide block in each row of `T` query tiles.
pub(crate) type Keyed<KvHeads, Groups, P, T> = DmTensor<
    bf16,
    Chip,
    Cluster<KvHeads>,
    Slice<KvHeads, Groups>,
    m![{ Tiles<T> }, Row % 8, { Keys<P> }],
>;

/// Each of `T` tiles' scaled scores over a `P`-wide block, one row of 128 keys per panel, in F32
/// until their exponents, as a work item keeps them.
pub(crate) type PanelScores<KvHeads, Groups, P, T> = DmTensor<
    f32,
    Chip,
    Cluster<KvHeads>,
    Slice<KvHeads, Groups>,
    m![{ Tiles<T> }, Row % 8, { Panels<P> }, Cache],
>;
/// Each of `T` tiles' weighted values of every panel of a `P`-wide block.
pub(crate) type Partials<KvHeads, Groups, Head, P, T> = DmTensor<
    f32,
    Chip,
    Cluster<KvHeads>,
    Slice<KvHeads, Groups>,
    m![{ Tiles<T> }, { Panels<P> }, Row % 8, Head],
>;

/// The score windows of a `P`-wide block: its 512-key windows, or the block when it is narrower.
struct ScoreWindows<P>(PhantomData<fn() -> P>);

impl<P> Clone for ScoreWindows<P> {
    fn clone(&self) -> Self {
        Self(PhantomData)
    }
}

impl<P> std::fmt::Debug for ScoreWindows<P> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("ScoreWindows")
    }
}

impl<P: Panel> AxisName for ScoreWindows<P> {
    // Each count its own name, as `Whole` names each width's block count.
    const NAME: Ident = match Self::SIZE {
        1 => Ident::new("ScoreWindow"),
        2 => Ident::new("ScoreWindows2"),
        _ => Ident::new("ScoreWindows4"),
    };
    const SIZE: usize = {
        let keys = <P::Keys as AxisName>::SIZE;
        let window = <<P::Window as Panel>::Keys as AxisName>::SIZE;
        assert!(window > 0, "score windows must not be empty");
        assert!(
            window <= Keys512::SIZE,
            "score windows are at most 512 keys"
        );
        assert!(
            keys % window == 0,
            "score windows must partition their block"
        );
        let count = keys / window;
        assert!(
            count == 1 || count == 2 || count == 4,
            "score window count must be 1, 2, or 4"
        );
        count
    };
}

type Windowed<P> = m![{ Symbol<ScoreWindows<P>> }];
type WindowSlot<P> = m![{ Symbol<ScoreWindows<P>> } = 1 #{!} ({ Symbol<ScoreWindows<P>> })];

/// Where a 1024-key block's values wait: 16 keys of every head dimension a slice.
type Runs<KvHeads> = m![KvHeads % 4, Span1024, Cache / 16];
/// Sixteen head dimensions of every key of a 1024-key block.
type Dims<KvHeads, Groups, Head> = TrfTensor<
    bf16,
    Chip,
    Cluster<KvHeads>,
    Slice<KvHeads, Groups>,
    m![Head % 8],
    m![Head % 16 / 8, Span1024, Cache],
>;
type DimsTile<Head> = m![Head / 16 = 1 # 8, Head % 16, Cache % 16];
type Weighted<KvHeads, Groups, Head, T> = DmTensor<
    f32,
    Chip,
    Cluster<KvHeads>,
    Slice<KvHeads, Groups>,
    m![{ Tiles<T> }, Span128, Row % 8, Head],
>;

/// The partial last panel's key mask: tagged where a key lies at or past the committed history.
pub(crate) type TailMask<KvHeads, Groups> =
    VrfTensor<i4, Chip, Cluster<KvHeads>, Slice<KvHeads, Groups>, m![Cache]>;

impl<KvHeads: AxisName, Head: AxisName> Cached<KvHeads, Head> {
    #[inline(always)]
    pub(crate) fn last(
        context: &mut Device,
        input: (
            Layer<&Blocks<KvHeads, Head>>,
            &HbmTensor<i32, Chip, m![Cache / Block]>,
            &Index,
        ),
        at: usize,
    ) -> (Tokens<KvHeads, Head>, Tokens<KvHeads, Head>) {
        let (pool, entries, length) = input;
        // The caller bounds every block offset by the pool and initializes the live prefix.
        let packed: DmTensor<
            bf16,
            Chip,
            Cluster<KvHeads>,
            DmSlices<KvHeads>,
            m![Block, KeyValue, Head],
        > = embedding(
            &mut *context,
            Prefix {
                read: Read {
                    pool,
                    indices: entries,
                    output: PhantomData,
                },
                lengths: length,
                offset: (at * 128) as i32,
                sparse: PhantomData::<m![Cache]>,
            },
        );
        let rows = view::relabel::<
            DmTensorView<
                _,
                Chip,
                Cluster<KvHeads>,
                DmSlices<KvHeads>,
                m![Cache % Block, KeyValue, Head],
            >,
            _,
        >(packed.view());
        let mut keys = alloc::<Tokens<KvHeads, Head>>();
        let mut values = alloc::<Tokens<KvHeads, Head>>();
        contramap::<_, { Transport::Tdma }, (), _>(
            context,
            (
                view::tile::<m![KeyValue], 1, m![Cache % Block, KeyValue = 1 # 2, Head], _>(
                    rows.clone(),
                    0,
                ),
                keys.view_mut(),
            ),
        );
        contramap::<_, { Transport::Tdma }, (), _>(
            context,
            (
                view::tile::<m![KeyValue], 1, m![Cache % Block, KeyValue = 1 # 2, Head], _>(
                    rows, 1,
                ),
                values.view_mut(),
            ),
        );
        (keys, values)
    }

    /// The table's entries of block `at` of width `P`.
    #[inline(always)]
    fn entries<P: Panel, W: AxisName>(
        table: &Table<W>,
        at: usize,
    ) -> view::Alias<'_, HbmTensor<i32, Chip, m![{ Keys<P> } / Block]>> {
        // Read in place, so no device copy makes the processor wait before it checks the entries.
        view::alias_tile::<
            PanelCount<P, W>,
            1,
            m![{ Keys<P> } / Block],
            m![{ Keys<P> } / Block],
            _,
            _,
            _,
        >(table, at)
    }

    /// Whole history block `at` of width `P`, every row of it committed history: read whole, so no
    /// length is staged for it.
    #[inline(always)]
    pub(crate) fn gathered<P: Panel, W: AxisName>(
        context: &mut Device,
        (table, pool): (&Table<W>, Layer<&Blocks<KvHeads, Head>>),
        at: usize,
    ) -> InDm<KvHeads, Head, P> {
        // A whole block lies below h, so every gathered row is committed history.
        embedding(
            context,
            Read {
                pool,
                indices: &Self::entries::<P, W>(table, at),
                output: PhantomData,
            },
        )
    }

    /// History block `at` of width `P` up to the history's `length`: the rows past it are unspecified.
    #[inline(always)]
    pub(crate) fn gather_lead<P: Panel, W: AxisName>(
        context: &mut Device,
        (table, pool, length): (&Table<W>, Layer<&Blocks<KvHeads, Head>>, &Index),
        at: usize,
    ) -> InDm<KvHeads, Head, P> {
        // The prefix reads committed history only; the table stays readable past it.
        embedding(
            context,
            Prefix {
                read: Read {
                    pool,
                    indices: &Self::entries::<P, W>(table, at),
                    output: PhantomData,
                },
                lengths: length,
                offset: (at * P::Span::SIZE * Cache::SIZE) as i32,
                sparse: PhantomData::<Keys<P>>,
            },
        )
    }
}

impl<KvHeads: AxisName, Groups: AxisName, Head: AxisName> Scoring<KvHeads, Groups, Head> {
    /// Each of `T` tiles' probabilities over a `P`-wide block of staged keys, exponentiated against
    /// the tile's running lse. Each score window's scores stay F32 from their contraction to their
    /// exponents, so a block's scores take at most 512 F32 keys a row however wide the block.
    #[inline(always)]
    fn probabilities<P: Panel, T: AxisName>(
        &self,
        context: &mut Device,
        keys: &Staged<KvHeads, Head, P>,
        query: &Group<KvHeads, Groups, Head, T>,
        running: &state::Running<KvHeads, Groups, T>,
    ) -> Keyed<KvHeads, Groups, P, T> {
        let fill = |context: &mut Device, s| {
            Scoring::<_, Groups, Head>::fill_keys(
                context,
                view::tile::<Panels<P>, 1, KeyTile<Head, P>, _>(keys.view(), s),
            )
        };
        let mut probabilities = alloc::<Keyed<KvHeads, Groups, P, T>>();
        // One fill closure serves every window: a closure made inside an unrolled loop does not
        // lower.
        #[unroll]
        for w in 0..ScoreWindows::<P>::SIZE {
            let first = w * <P::Window as Panel>::Span::SIZE;
            let mut scores = alloc::<PanelScores<KvHeads, Groups, P::Window, T>>();
            // Each panel's fill is issued before the previous panel's contractions, so the two
            // overlap.
            let key = fill(context, first);
            self.score_block::<P::Window, _, _>(context, (key, &fill, first), query, &mut scores);
            let rows = view::relabel::<
                DmTensorView<
                    _,
                    Chip,
                    Cluster<KvHeads>,
                    Slice<KvHeads, Groups>,
                    m![{ Tiles<T> }, Row % 8, { Keys<P::Window> }],
                >,
                _,
            >(scores.view());
            #[unroll]
            for t in 0..T::SIZE {
                // The running lse replaces the block maximum as the shift: only a score 88 above
                // overflows.
                let top = Queried::operand(
                    context,
                    view::tile::<m![{ Symbol<T> }], 1, TileStatistic<T>, _>(running.view(), t),
                );
                let slot = view::tile::<
                    Windowed<P>,
                    1,
                    m![{ TileSlot<T> }, Row % 8, { WindowSlot<P> }, { Keys<P::Window> }],
                    _,
                >(
                    view::tile::<
                        m![{ Symbol<T> }],
                        1,
                        m![{ TileSlot<T> }, Row % 8, { Windowed<P> }, { Keys<P::Window> }],
                        _,
                    >(
                        view::relabel::<
                            DmTensorViewMut<
                                _,
                                Chip,
                                Cluster<KvHeads>,
                                Slice<KvHeads, Groups>,
                                m![{ Tiles<T> }, Row % 8, { Windowed<P> }, { Keys<P::Window> }],
                            >,
                            _,
                        >(probabilities.view_mut()),
                        t,
                    ),
                    w,
                );
                Queried::exponents(context, (rows.clone(), &top), slot, t);
            }
        }
        probabilities
    }
}

impl<KvHeads: AxisName, Groups: AxisName> Queried<KvHeads, Groups> {
    /// Each tile row's total over a `P`-wide block of probabilities, one contraction against ones: a
    /// vector-engine sum takes a pass of four lanes a cycle per tile.
    #[inline(always)]
    pub(crate) fn totals<P: Panel, T: AxisName>(
        context: &mut Device,
        probabilities: &Keyed<KvHeads, Groups, P, T>,
    ) -> state::Running<KvHeads, Groups, T> {
        let mut ones =
            dm::<bf16, Chip, Cluster<KvHeads>, Slice<KvHeads, Groups>, m![{ Keys<P> } % 32]>();
        contramap::<DmTensor<_, _, _, _, _>, { Transport::Direct(Tu::Sub) }, (), _>(
            context,
            (
                Fill::<{ bf16::from_f32(1.0).to_bits() as u32 }>,
                ones.view_mut(),
            ),
        );
        let ones: TrfTensor<
            bf16,
            Chip,
            Cluster<KvHeads>,
            Slice<KvHeads, Groups>,
            m![1],
            m![{ Keys<P> } % 32],
        > = contramap::<TrfTensor<_, _, _, _, _, _>, { Transport::Direct(Tu::Sub) }, (), _>(
            context,
            ones.view(),
        );
        let mut total = alloc::<state::Running<KvHeads, Groups, T>>();
        contract(
            context,
            Contract::<
                state::Running<KvHeads, Groups, T>,
                { Transport::Direct(Tu::Main) },
                Nest<
                    Packets<
                        m![{ Tiles<T> }, Row % 8, { Keys<P> } / 32, { Keys<P> } % 32 / 16],
                        m![{ Keys<P> } % 16],
                        m![{ Keys<P> } % 16],
                        m![{ Tiles<T> }, Row % 8, { Keys<P> } / 32],
                        m![{ Keys<P> } % 32],
                    >,
                    Packets<m![{ Tiles<T> }, Row % 8, { Keys<P> } / 32], m![{ Keys<P> } % 32]>,
                    Packets<m![{ Tiles<T> }, Row % 8], m![1]>,
                    Packets<m![{ Tiles<T> }, Row % 8], m![1 # 8]>,
                >,
            >::then(LaneMode::Sequential, |x| x.plain()),
            (probabilities.view(), &ones, total.view_mut()),
        );
        total
    }
}

impl<KvHeads: AxisName, Groups: AxisName, Head: AxisName> Scoring<KvHeads, Groups, Head> {
    /// Folds full history block `at` of width `P` into each of `T` query tiles' state: one gather
    /// and one register-file fill per panel serve every tile, and each tile normalizes one row.
    #[inline(always)]
    pub(crate) fn fold_block<P: Panel, T: AxisName, W: AxisName>(
        &self,
        context: &mut Device,
        input: (&Table<W>, Layer<&Blocks<KvHeads, Head>>),
        at: usize,
        query: &Group<KvHeads, Groups, Head, T>,
        state: (
            &mut state::Carry<KvHeads, Groups, Head, T>,
            &mut state::Running<KvHeads, Groups, T>,
        ),
    ) {
        let (carry, running) = state;
        let in_dm = Cached::gathered::<P, _>(context, input, at);
        let rows = view::relabel::<
            DmTensorView<
                _,
                Chip,
                Cluster<KvHeads>,
                DmSlices<KvHeads>,
                m![{ Panels<P> }, Cache % Block, KeyValue, Head],
            >,
            _,
        >(in_dm.view());
        let mut keys = alloc::<Staged<KvHeads, Head, P>>();
        let mut values = dm::<
            bf16,
            Chip,
            Cluster<KvHeads>,
            fresh::ValueSlice<KvHeads, Head>,
            m![{ Panels<P> }, Cache % 16, Head % 16],
        >();
        contramap::<_, { Transport::Tdma }, (), _>(
            context,
            (
                view::tile::<
                    m![KeyValue],
                    1,
                    m![{ Panels<P> }, Cache % Block, KeyValue = 1 # 2, Head],
                    _,
                >(rows.clone(), 0),
                keys.view_mut(),
            ),
        );
        contramap::<_, { Transport::Tdma }, (), _>(
            context,
            (
                view::tile::<
                    m![KeyValue],
                    1,
                    m![{ Panels<P> }, Cache % Block, KeyValue = 1 # 2, Head],
                    _,
                >(rows, 1),
                values.view_mut(),
            ),
        );
        let probabilities = self.probabilities::<P, _>(context, &keys, query, &*running);
        let partials = Scoring::weigh_block::<P, _, _>(
            context,
            |context: &mut Device, s| {
                Scoring::<_, Groups, _>::fill_values(
                    context,
                    view::tile::<Panels<P>, 1, ValueTile<Head, P>, _>(values.view(), s),
                )
            },
            &probabilities,
        );
        let total = Queried::totals::<P, _>(context, &probabilities);
        Scoring::absorb(context, (carry, running), &partials, &total);
    }

    /// [`FoldBlock`] for a 1024-key [`Gathered`] block, each value fill 16 head dimensions of every
    /// key, so each contraction sums the whole block and no per-panel partials remain.
    #[inline(always)]
    pub(crate) fn fold_full<T: AxisName>(
        &self,
        context: &mut Device,
        in_dm: &InDm<KvHeads, Head, Wide>,
        query: &Group<KvHeads, Groups, Head, T>,
        state: (
            &mut state::Carry<KvHeads, Groups, Head, T>,
            &mut state::Running<KvHeads, Groups, T>,
        ),
    ) {
        let (carry, running) = state;
        let rows = view::relabel::<
            DmTensorView<
                _,
                Chip,
                Cluster<KvHeads>,
                DmSlices<KvHeads>,
                m![{ Panels<Wide> }, Cache % Block, KeyValue, Head],
            >,
            _,
        >(in_dm.view());
        let mut keys = alloc::<Staged<KvHeads, Head, Wide>>();
        let mut values = dm::<bf16, Chip, Cluster<KvHeads>, Runs<KvHeads>, m![Cache % 16, Head]>();
        contramap::<_, { Transport::Tdma }, (), _>(
            context,
            (
                view::tile::<m![KeyValue], 1, m![Span1024, Cache % Block, KeyValue = 1 # 2, Head], _>(
                    rows.clone(),
                    0,
                ),
                keys.view_mut(),
            ),
        );
        contramap::<_, { Transport::Tdma }, (), _>(
            context,
            (
                view::tile::<m![KeyValue], 1, m![Span1024, Cache % Block, KeyValue = 1 # 2, Head], _>(
                    rows, 1,
                ),
                values.view_mut(),
            ),
        );
        let mut transposed = dm::<
            bf16,
            Chip,
            Cluster<KvHeads>,
            Runs<KvHeads>,
            m![Head / 16, Head % 16, Cache % 16],
        >();
        contramap::<
            DmTensor<_, _, _, _, m![Head, Cache % 16]>,
            { Transport::Te(Tu::Main) },
            Columns<bf16, m![1], m![Head], m![Cache % 16]>,
            _,
        >(context, (values.view(), transposed.view_mut()));
        let fill_dims = |context: &mut Device,
                         values: DmTensorView<
            '_,
            bf16,
            Chip,
            Cluster<KvHeads>,
            Runs<KvHeads>,
            DimsTile<Head>,
        >|
         -> Dims<KvHeads, Groups, Head> {
            contramap::<
                TrfTensor<_, _, _, _, _, _>,
                { Transport::Switch(Tu::Sub) },
                Packets<
                    m![Head % 8, Head % 16 / 8, Span1024, Cache / 16],
                    m![Cache % 16],
                    m![Cache % 16],
                    m![Head % 8, Head % 16 / 8],
                    m![Cache % 16],
                >,
                _,
            >(
                context,
                (
                    values,
                    SwitchConfig::Broadcast01 {
                        slice1: 8,
                        slice0: 8,
                        time0: 1,
                    },
                ),
            )
        };
        // The values transpose under the first window's key fill; the first value fill follows the
        // softmax, whose key fills hold the register file until then.
        let probabilities = self.probabilities::<Wide, _>(context, &keys, query, &*running);
        let mut value = fill_dims(
            context,
            view::tile::<m![Head / 16], 1, DimsTile<Head>, _>(transposed.view(), 0),
        );
        let panels = view::relabel::<
            DmTensorView<
                _,
                Chip,
                Cluster<KvHeads>,
                Slice<KvHeads, Groups>,
                m![{ Tiles<T> }, Row % 8, Span1024, Cache],
            >,
            _,
        >(probabilities.view());
        // Two rows of 16 keys a packet: the fetch reads 32 contiguous bytes a row, as fast as the
        // DPE consumes them, where 8-key pieces halve the rate.
        type Pairs<T> = Packets<
            m![{ Tiles<T> }, Row % 8 / 2, Span1024, Cache / 16, Row % 2],
            m![Cache % 16],
            m![Cache % 16],
            m![{ Tiles<T> }, Row % 8 / 2, Span1024, Cache / 16],
            m![Row % 2, Cache % 16],
        >;
        type Products<Head, T> = Packets<
            m![{ Tiles<T> }, Row % 8 / 2, Span1024, Cache / 16, Head % 16 / 8],
            m![Row % 2, Cache % 16],
        >;
        type Added<Head, T> = Packets<m![{ Tiles<T> }, Row % 8 / 2, Head % 16 / 8], m![Row % 2]>;
        type Sums<Head, T> = Packets<
            m![{ Tiles<T> }, Row % 8 / 2, Head % 16 / 8, Head % 8],
            m![Row % 2 # 8],
            Turned<m![{ Tiles<T> }, Row % 8 / 2, Head % 16 / 2, Row % 2], m![Head % 2]>,
        >;
        let mut weighted = alloc::<Weighted<KvHeads, Groups, Head, T>>();
        // Every tile's probabilities over a 1024-key block times the block's head dimensions `d`,
        // one contraction, into those dimensions of `weighted`.
        let weigh_dims = |context: &mut Device,
                          probabilities: &DmTensorView<
            '_,
            bf16,
            Chip,
            Cluster<KvHeads>,
            Slice<KvHeads, Groups>,
            m![{ Tiles<T> }, Row % 8, Span1024, Cache],
        >,
                          value: &Dims<KvHeads, Groups, Head>,
                          weighted: &mut Weighted<KvHeads, Groups, Head, T>,
                          d: usize| {
            contract(
                context,
                Contract::<
                    Weighted<KvHeads, Groups, Head, T>,
                    { Transport::Direct(Tu::Main) },
                    Nest<Pairs<T>, Products<Head, T>, Added<Head, T>, Sums<Head, T>>,
                >::then(LaneMode::Sequential, |x| x.plain()),
                (
                    probabilities.clone(),
                    value,
                    view::tile::<
                        m![Head / 16],
                        1,
                        m![{ Tiles<T> }, Span128, Row % 8, Head / 16 = 1 #{!} 8, Head % 16],
                        _,
                    >(weighted.view_mut(), d),
                ),
            );
        };
        #[unroll]
        for d in 1..Head::SIZE / 16 {
            let next = fill_dims(
                context,
                view::tile::<m![Head / 16], 1, DimsTile<Head>, _>(transposed.view(), d),
            );
            weigh_dims(context, &panels, &value, &mut weighted, d - 1);
            value = next;
        }
        weigh_dims(context, &panels, &value, &mut weighted, Head::SIZE / 16 - 1);
        let total = Queried::totals::<Wide, _>(context, &probabilities);
        Scoring::absorb(context, (carry, running), &weighted, &total);
    }

    /// Panel `s`'s scaled scores of every tile of the group, one contraction for all tiles.
    #[inline(always)]
    pub(crate) fn score<P: Panel, T: AxisName, Q: M>(
        &self,
        context: &mut Device,
        query: DmTensorView<'_, bf16, Chip, Cluster<KvHeads>, Slice<KvHeads, Groups>, Q>,
        key: &fresh::Keys<KvHeads, Groups, Head>,
        scores: &mut PanelScores<KvHeads, Groups, P, T>,
        s: usize,
    ) {
        self.score_each::<T, _, _>(
            context,
            query,
            key,
            view::tile::<Panels<P>, 1, m![{ Tiles<T> }, Row % 8, { PanelSlot<P> }, Cache], _>(
                scores.view_mut(),
                s,
            ),
        );
    }

    /// One panel's scaled scores of the `T` tiles `query` holds in F32, one contraction, into `scores`.
    #[inline(always)]
    pub(crate) fn score_each<T: AxisName, Q: M, E: M>(
        &self,
        context: &mut Device,
        query: DmTensorView<'_, bf16, Chip, Cluster<KvHeads>, Slice<KvHeads, Groups>, Q>,
        key: &fresh::Keys<KvHeads, Groups, Head>,
        scores: DmTensorViewMut<'_, f32, Chip, Cluster<KvHeads>, Slice<KvHeads, Groups>, E>,
    ) {
        contract(
            context,
            Contract::<
                DmTensor<f32, Chip, Cluster<KvHeads>, Slice<KvHeads, Groups>, m![1]>,
                { Transport::Direct(Tu::Main) },
                Nest<
                    Packets<
                        m![{ Tiles<T> }, Row % 8 / 2, Cache / 8 % 8, Head / 16, Row % 2],
                        m![Head % 16],
                        m![Head % 16],
                        m![{ Tiles<T> }, Row % 8 / 2, Cache / 8 % 8, Head / 16],
                        m![Row % 2, Head % 16],
                    >,
                    Packets<
                        m![{ Tiles<T> }, Row % 8 / 2, Cache / 8 % 8, Head / 16, Cache / 64],
                        m![Row % 2, Head % 16],
                    >,
                    Packets<m![{ Tiles<T> }, Row % 8 / 2, Cache / 8 % 8, Cache / 64], m![Row % 2]>,
                    Packets<
                        m![{ Tiles<T> }, Row % 8 / 2, Cache / 8 % 8, Cache / 64, Row % 2],
                        m![Cache % 8],
                    >,
                >,
            >::then(LaneMode::Interleaved, |x| {
                x.plain().fp(|x| x.mul(self.scale))
            }),
            (query, key, scores),
        );
    }

    /// Panel `s`'s probabilities times its values for every tile of the group, one contraction.
    #[inline(always)]
    pub(crate) fn weigh<P: Panel, T: AxisName>(
        context: &mut Device,
        probabilities: &DmTensorView<
            '_,
            bf16,
            Chip,
            Cluster<KvHeads>,
            Slice<KvHeads, Groups>,
            m![{ Tiles<T> }, Row % 8, { Panels<P> }, Cache],
        >,
        value: &fresh::Values<KvHeads, Groups, Head>,
        partials: &mut DmTensor<
            f32,
            Chip,
            Cluster<KvHeads>,
            Slice<KvHeads, Groups>,
            m![{ Tiles<T> }, { Panels<P> }, Row % 8, Head],
        >,
        s: usize,
    ) {
        Scoring::weigh_each::<T, _, _>(
            context,
            view::tile::<Panels<P>, 1, m![{ Tiles<T> }, Row % 8, { PanelOf<P> }, Cache], _>(
                probabilities.clone(),
                s,
            ),
            value,
            view::tile::<Panels<P>, 1, m![{ Tiles<T> }, { PanelSlot<P> }, Row % 8, Head], _>(
                partials.view_mut(),
                s,
            ),
        );
    }

    /// One panel's probabilities of the `T` tiles `probabilities` holds times its values, one
    /// contraction, into `partials`.
    #[inline(always)]
    pub(crate) fn weigh_each<T: AxisName, Q: M, E: M>(
        context: &mut Device,
        probabilities: DmTensorView<'_, bf16, Chip, Cluster<KvHeads>, Slice<KvHeads, Groups>, Q>,
        value: &fresh::Values<KvHeads, Groups, Head>,
        partials: DmTensorViewMut<'_, f32, Chip, Cluster<KvHeads>, Slice<KvHeads, Groups>, E>,
    ) {
        contract(
            context,
            Contract::<
                DmTensor<f32, Chip, Cluster<KvHeads>, Slice<KvHeads, Groups>, m![1]>,
                { Transport::Direct(Tu::Main) },
                Nest<
                    Packets<
                        m![{ Tiles<T> }, Row % 2, Head / 32, Cache / 8, Row % 8 / 4],
                        m![Row % 4 / 2, Cache % 8],
                        m![Row % 4 / 2, Cache % 8],
                        m![{ Tiles<T> }, Row % 2, Head / 32, Cache / 8],
                        m![Row % 8 / 2, Cache % 8],
                    >,
                    Packets<
                        m![{ Tiles<T> }, Row % 2, Head / 32, Cache / 8, Head % 32 / 8],
                        m![Row % 8 / 2, Cache % 8],
                    >,
                    Packets<m![{ Tiles<T> }, Row % 2, Head / 32, Head % 32 / 8], m![Row % 8 / 2]>,
                    Packets<
                        m![{ Tiles<T> }, Row % 2, Head / 32, Head % 32 / 8, Head % 8],
                        m![Row % 8 / 2 # 8],
                        Turned<m![{ Tiles<T> }, Row % 2, Head / 2, Row % 8 / 2], m![Head % 2]>,
                    >,
                >,
            >::then(LaneMode::Sequential, |x| x.plain()),
            (probabilities, value, partials),
        );
    }
}

impl<KvHeads: AxisName, Groups: AxisName> Queried<KvHeads, Groups> {
    #[inline(always)]
    pub(crate) fn last_keys<W: AxisName>(
        context: &mut Device,
        length: &HbmTensor<i32, Chip, m![Cache]>,
        slots: &SlotTable<W>,
        at: usize,
    ) -> TailMask<KvHeads, Groups> {
        let length = contramap::<
            DmTensor<i32, Chip, Cluster<KvHeads>, Slice<KvHeads, Groups>, m![Cache]>,
            { Transport::Tdma },
            (),
            _,
        >(context, length);
        let length: VrfTensor<i32, Chip, Cluster<KvHeads>, Slice<KvHeads, Groups>, m![Cache]> =
            contramap::<VrfTensor<_, _, _, _, _>, { Transport::Direct(Tu::Sub) }, (), _>(
                context,
                length.view(),
            );
        let slots = contramap::<
            DmTensor<i32, Chip, Cluster<KvHeads>, Slice<KvHeads, Groups>, m![Cache]>,
            { Transport::Tdma },
            (),
            _,
        >(
            context,
            view::tile::<
                m![{ Symbol<Chunks<W>> }],
                1,
                m![{ Symbol<Chunks<W>> } = 1 # ({ Symbol<Chunks<W>> }), Cache],
                _,
            >(slots.view(), at),
        );
        let distance: DmTensor<i32, Chip, Cluster<KvHeads>, Slice<KvHeads, Groups>, m![Cache]> =
            zip_with(
                context,
                ZipWith::<DmTensor<i32, _, _, _, _>>::words(|x, length| x.sub_sat(length)),
                (slots.view(), &length),
            );
        map(
            context,
            Map::<VrfTensor<i4, _, _, _, _>>::tags([
                Cmp::Less(0i32),
                Cmp::False,
                Cmp::False,
                Cmp::False,
            ]),
            distance.view(),
        )
    }

    /// `scores` with every key `mask` does not tag set to −∞.
    #[inline(always)]
    pub(crate) fn mask_scores(
        context: &mut Device,
        scores: &Scores<KvHeads, Groups>,
        mask: &TailMask<KvHeads, Groups>,
    ) -> Scores<KvHeads, Groups> {
        let mut output = alloc::<Scores<KvHeads, Groups>>();
        for row in 0..8 {
            zip_with(
                context,
                ZipWith::<DmTensor<f32, _, _, _, m![Cache]>>::eights(|x, mask| {
                    x.tagged(mask)
                        .and(tag::imm(state::PRESENT, 0.0f32))
                        .plus(tag::imm(state::PRESENT, f32::NEG_INFINITY))
                }),
                (
                    view::tile::<m![Row % 8], 1, m![Row % 8 = 1 # 8, Cache], _>(scores.view(), row),
                    mask,
                    view::tile::<m![Row % 8], 1, m![Row % 8 = 1 #{!} 8, Cache], _>(
                        output.view_mut(),
                        row,
                    ),
                ),
            );
        }
        output
    }
}

impl<KvHeads: AxisName, Head: AxisName> Cached<KvHeads, Head> {
    /// A partial last panel's keys and values in HBM, each token at or past the committed history
    /// zeroed: both read one mask.
    #[inline(always)]
    pub(crate) fn clean<W: AxisName>(
        context: &mut Device,
        (key, value): (&Tokens<KvHeads, Head>, &Tokens<KvHeads, Head>),
        input: (&SlotTable<W>, &HbmTensor<i32, Chip, m![Cache]>, usize),
    ) -> (
        HbmTensor<bf16, Chip, m![Cache, KvHeads, Head]>,
        HbmTensor<bf16, Chip, m![Cache, KvHeads, Head]>,
    ) {
        let (slots, length, at) = input;
        let length = contramap::<
            DmTensor<i32, Chip, Cluster<KvHeads>, DmSlices<KvHeads>, m![Cache % Block]>,
            { Transport::Tdma },
            (),
            _,
        >(context, length);
        let length: VrfTensor<i32, Chip, Cluster<KvHeads>, DmSlices<KvHeads>, m![Cache % Block]> =
            contramap::<VrfTensor<_, _, _, _, _>, { Transport::Direct(Tu::Sub) }, (), _>(
                context,
                length.view(),
            );
        let slots = contramap::<
            DmTensor<i32, Chip, Cluster<KvHeads>, DmSlices<KvHeads>, m![Cache % Block]>,
            { Transport::Tdma },
            (),
            _,
        >(
            context,
            view::tile::<
                m![{ Symbol<Chunks<W>> }],
                1,
                m![{ Symbol<Chunks<W>> } = 1 # ({ Symbol<Chunks<W>> }), Cache],
                _,
            >(slots.view(), at),
        );
        let distance: Distance<KvHeads> = zip_with(
            context,
            ZipWith::<DmTensor<i32, _, _, _, _>>::words(|x, length| x.sub_sat(length)),
            (slots.view(), &length),
        );
        let ended = Cached::<_, Head>::end(context, &distance);
        (
            Cached::zero(context, key, &ended),
            Cached::zero(context, value, &ended),
        )
    }
}

impl<Head: AxisName, KvHeads: AxisName> Cached<KvHeads, Head> {
    /// Tags each token whose distance is not negative, across every head channel.
    #[inline(always)]
    pub(super) fn end(context: &mut Device, distance: &Distance<KvHeads>) -> Ended<KvHeads, Head> {
        let distance: VrfTensor<
            i32,
            Chip,
            Cluster<KvHeads>,
            DmSlices<KvHeads>,
            m![Cache % Block, 1 # 8],
        > = contramap::<VrfTensor<_, _, _, _, _>, { Transport::Direct(Tu::Sub) }, (), _>(
            context,
            distance.view(),
        );
        let mut zeros: DmTensor<
            i32,
            Chip,
            Cluster<KvHeads>,
            DmSlices<KvHeads>,
            m![Cache % Block, Head],
        > = dm();
        contramap::<DmTensor<_, _, _, _, _>, { Transport::Direct(Tu::Sub) }, (), _>(
            context,
            (Fill::<0>, zeros.view_mut()),
        );
        let expanded: DmTensor<
            i32,
            Chip,
            Cluster<KvHeads>,
            DmSlices<KvHeads>,
            m![Cache % Block, Head],
        > = zip_with(
            context,
            ZipWith::<DmTensor<i32, _, _, _, _>>::words(|x, distance| x.add_sat(distance)),
            (zeros.view(), &distance),
        );
        map(
            context,
            Map::<VrfTensor<i4, _, _, _, _>>::tags([
                Cmp::Less(0i32),
                Cmp::False,
                Cmp::False,
                Cmp::False,
            ]),
            expanded.view(),
        )
    }
}

impl<KvHeads: AxisName, Head: AxisName> Cached<KvHeads, Head> {
    /// `tokens` in HBM, every token `ended` tags zero.
    #[inline(always)]
    pub(super) fn zero(
        context: &mut Device,
        tokens: &Tokens<KvHeads, Head>,
        ended: &Ended<KvHeads, Head>,
    ) -> HbmTensor<bf16, Chip, m![Cache, KvHeads, Head]> {
        let zeroed: Tokens<KvHeads, Head> = zip_with(
            context,
            ZipWith::<DmTensor<bf16, _, _, _, _>>::eights(|x, ended| {
                x.tagged(ended).and(tag::imm(state::PRESENT, 0.0f32))
            }),
            (tokens.view(), ended),
        );
        let mut output = hbm();
        contramap::<_, { Transport::Tdma }, (), _>(context, (zeroed.view(), output.view_mut()));
        output
    }
}
