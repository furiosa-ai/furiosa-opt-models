use super::Scoring;
use super::chunks::{Cache, Chunks, Domain, Epoch, Query, Record, Run, Runs, SlotTable};
use crate::primitives::contramap::Fill;
use crate::primitives::{Map, Transport, contramap, map};
use crate::tensor::cache::{Block, Blocks, KeyValue, Layer};
use crate::tensor::{Chip, alloc, dm, prelude::*, scalar::Index, view};
use std::marker::PhantomData;

mod causal;
mod fresh;
mod history;
mod panel;
mod state;
mod wide_causal;

axes![Row = 128];
// Query tiles that share each history block's fills, and the one tile of a chunk's remainder.
axes![TileGroup = 4, SingleTile = 1, Span128 = 1];
// Two tile groups of a 1024-row chunk that share every history block.
axes![TilePair = 8, Halves = 2];

/// The slices that hold the `Groups` query heads of each of `KvHeads` heads: what a step over scores
/// alone runs on.
struct Queried<KvHeads, Groups>(PhantomData<(KvHeads, Groups)>);

/// The keys or values of `KvHeads` heads, before any query meets them.
struct Cached<KvHeads, Head>(PhantomData<(KvHeads, Head)>);

/// A number of query tiles attended together, and the block their own fresh keys form.
trait Group<KvHeads: AxisName, Groups: AxisName, Head: AxisName>: AxisName + Sized {
    type Fresh: Panel;
    /// The causal mask over the group's own fresh panels: below a tile's diagonal every key
    /// counts, on it the causal tile; a tile reads no panel past its own, so those stay visible.
    fn mask<All: AxisName, W: AxisName>(
        context: &mut Device,
        input: &Input<'_, KvHeads, Groups, Head, All, W>,
    ) -> GroupMask<KvHeads, Groups, Head, Self>;
    /// Writes the group's query tiles, from batch row `row`, in data memory.
    fn stage<All: AxisName>(
        context: &mut Device,
        query: &HbmTensor<bf16, Chip, m![All, KvHeads, Groups, Head]>,
        row: usize,
    ) -> history::Group<KvHeads, Groups, Head, Self>;
    /// The scaled scores of the group's causal block, whose first panel's keys are filled.
    fn scores(
        attention: &Scoring<KvHeads, Groups, Head>,
        context: &mut Device,
        source: (
            &mut impl PanelSource<KvHeads, Groups, Head, Self::Fresh>,
            fresh::Keys<KvHeads, Groups, Head>,
        ),
        queries: &history::Group<KvHeads, Groups, Head, Self>,
    ) -> history::PanelScores<KvHeads, Groups, Self::Fresh, Self>;
    /// Masks and normalizes the causal block's scores and seeds the group's state with the
    /// block's weighted values.
    fn seed(
        context: &mut Device,
        block: (
            &history::PanelScores<KvHeads, Groups, Self::Fresh, Self>,
            &GroupMask<KvHeads, Groups, Head, Self>,
        ),
        source: &mut impl PanelSource<KvHeads, Groups, Head, Self::Fresh>,
        state: (
            &mut state::Carry<KvHeads, Groups, Head, Self>,
            &mut state::Running<KvHeads, Groups, Self>,
        ),
    );
    /// Folds the chunk's own panels between the last whole block before the record's first tile
    /// and that tile; four tiles always start at a whole block, so they have none.
    fn within<All: AxisName, W: AxisName>(
        _: &mut Device,
        _: &Input<'_, KvHeads, Groups, Head, All, W>,
        _: Record,
        _: &history::Group<KvHeads, Groups, Head, Self>,
        _: (
            &mut state::Carry<KvHeads, Groups, Head, Self>,
            &mut state::Running<KvHeads, Groups, Self>,
        ),
    ) {
    }
}
impl<KvHeads: AxisName, Groups: AxisName, Head: AxisName> Group<KvHeads, Groups, Head>
    for TileGroup
{
    type Fresh = Half;
    fn mask<All: AxisName, W: AxisName>(
        context: &mut Device,
        input: &Input<'_, KvHeads, Groups, Head, All, W>,
    ) -> GroupMask<KvHeads, Groups, Head, Self> {
        // A tile's prefix is visible panels and its causal tile, so only that tile arrives, a
        // sixteenth of the group mask's bytes, and is placed on the diagonal of a zeroed mask.
        let diagonal = input.diagonal(context);
        let mut mask = alloc::<GroupMask<KvHeads, Groups, Head, Self>>();
        contramap::<DmTensor<_, _, _, _, _>, { Transport::Direct(Tu::Sub) }, (), _>(
            context,
            (Fill::<0>, mask.view_mut()),
        );
        #[unroll]
        for t in 0..Self::SIZE {
            contramap::<
                DmTensor<_, _, _, _, m![Row % 8, Cache]>,
                { Transport::Direct(Tu::Main) },
                (),
                _,
            >(
                context,
                (
                    diagonal.view(),
                    view::tile::<
                        Panels<Half>,
                        1,
                        m![{ TileSlot<Self> }, Row % 8, { KeptSlot<Half> }, Cache],
                        _,
                    >(
                        view::tile::<
                            m![{ Symbol<Self> }],
                            1,
                            m![{ TileSlot<Self> }, Row % 8, { Panels<Half> }, Cache],
                            _,
                        >(mask.view_mut(), t),
                        t,
                    ),
                ),
            );
        }
        mask
    }
    fn stage<All: AxisName>(
        context: &mut Device,
        query: &HbmTensor<bf16, Chip, m![All, KvHeads, Groups, Head]>,
        row: usize,
    ) -> history::Group<KvHeads, Groups, Head, Self> {
        contramap::<history::Group<KvHeads, Groups, Head, Self>, { Transport::Tdma }, (), _>(
            context,
            Self::queries::<KvHeads, Groups, Head, All>(query, row),
        )
    }
    /// Panel s for the tiles from s on, the tiles that see it; the scores of a tile before a
    /// panel stay unwritten.
    fn scores(
        attention: &Scoring<KvHeads, Groups, Head>,
        context: &mut Device,
        (source, first): (
            &mut impl PanelSource<KvHeads, Groups, Head, Self::Fresh>,
            fresh::Keys<KvHeads, Groups, Head>,
        ),
        queries: &history::Group<KvHeads, Groups, Head, Self>,
    ) -> history::PanelScores<KvHeads, Groups, Self::Fresh, Self> {
        let mut scores = alloc::<history::PanelScores<KvHeads, Groups, Half, Self>>();
        let second = source.key(context, 1);
        attention.score::<Half, _, _>(context, queries.view(), &first, &mut scores, 0);
        let third = source.key(context, 2);
        attention.tail_score::<Tail3, { Tail3::SIZE }>(context, queries, &second, &mut scores, 1);
        let fourth = source.key(context, 3);
        attention.tail_score::<Tail2, { Tail2::SIZE }>(context, queries, &third, &mut scores, 2);
        attention.tail_score::<SingleTile, { SingleTile::SIZE }>(
            context,
            queries,
            &fourth,
            &mut scores,
            3,
        );
        scores
    }
    /// Tile t sees panels 0..=t, so its softmax, weighing and sum read only those.
    fn seed(
        context: &mut Device,
        (scores, mask): (
            &history::PanelScores<KvHeads, Groups, Self::Fresh, Self>,
            &GroupMask<KvHeads, Groups, Head, Self>,
        ),
        source: &mut impl PanelSource<KvHeads, Groups, Head, Self::Fresh>,
        (carry, running): (
            &mut state::Carry<KvHeads, Groups, Head, Self>,
            &mut state::Running<KvHeads, Groups, Self>,
        ),
    ) {
        let (score_rows, mask_rows) = (
            view::relabel::<
                DmTensorView<
                    _,
                    Chip,
                    Cluster<KvHeads>,
                    Slice<KvHeads, Groups>,
                    m![{ Symbol<Self> }, Row % 8, { Keys<Half> }],
                >,
                _,
            >(scores.view()),
            view::relabel::<
                DmTensorView<
                    _,
                    Chip,
                    Cluster<KvHeads>,
                    Slice<KvHeads, Groups>,
                    m![{ Symbol<Self> }, Row % 8, { Keys<Half> }],
                >,
                _,
            >(mask.view()),
        );
        let mut probabilities = alloc::<history::Keyed<KvHeads, Groups, Half, Self>>();
        let mut total = alloc::<state::Running<KvHeads, Groups, Self>>();
        Queried::causal_softmax::<Cache, { Cache::SIZE }, _, _, _>(
            context,
            (score_rows.clone(), mask_rows.clone()),
            (
                &mut probabilities,
                &mut total,
                view::tile::<m![{ Symbol<Self> }], 1, TileStatisticSlot<Self>, _>(
                    running.view_mut(),
                    0,
                ),
            ),
            0,
        );
        Queried::causal_softmax::<Keys256, { Keys256::SIZE }, _, _, _>(
            context,
            (score_rows.clone(), mask_rows.clone()),
            (
                &mut probabilities,
                &mut total,
                view::tile::<m![{ Symbol<Self> }], 1, TileStatisticSlot<Self>, _>(
                    running.view_mut(),
                    1,
                ),
            ),
            1,
        );
        Queried::causal_softmax::<Keys384, { Keys384::SIZE }, _, _, _>(
            context,
            (score_rows.clone(), mask_rows.clone()),
            (
                &mut probabilities,
                &mut total,
                view::tile::<m![{ Symbol<Self> }], 1, TileStatisticSlot<Self>, _>(
                    running.view_mut(),
                    2,
                ),
            ),
            2,
        );
        Queried::causal_softmax::<Keys512, { Keys512::SIZE }, _, _, _>(
            context,
            (score_rows.clone(), mask_rows.clone()),
            (
                &mut probabilities,
                &mut total,
                view::tile::<m![{ Symbol<Self> }], 1, TileStatisticSlot<Self>, _>(
                    running.view_mut(),
                    3,
                ),
            ),
            3,
        );
        let partials = {
            let probabilities = view::relabel::<
                DmTensorView<
                    _,
                    Chip,
                    Cluster<KvHeads>,
                    Slice<KvHeads, Groups>,
                    m![{ Symbol<Self> }, Row % 8, { Panels<Half> }, Cache],
                >,
                _,
            >(probabilities.view());
            let mut partials = alloc::<history::Partials<KvHeads, Groups, Head, Half, Self>>();
            let first = source.value(context, 0);
            let second = source.value(context, 1);
            Scoring::weigh::<Half, _>(context, &probabilities, &first, &mut partials, 0);
            let third = source.value(context, 2);
            Scoring::tail_weigh::<Tail3, { Tail3::SIZE }>(
                context,
                &probabilities,
                &second,
                &mut partials,
                1,
            );
            let fourth = source.value(context, 3);
            Scoring::tail_weigh::<Tail2, { Tail2::SIZE }>(
                context,
                &probabilities,
                &third,
                &mut partials,
                2,
            );
            Scoring::tail_weigh::<SingleTile, { SingleTile::SIZE }>(
                context,
                &probabilities,
                &fourth,
                &mut partials,
                3,
            );
            partials
        };
        Scoring::seed_lead::<Span128, 1, _, _>(context, &mut *carry, &partials, &total, 0);
        Scoring::seed_lead::<Span256, 2, _, _>(context, &mut *carry, &partials, &total, 1);
        Scoring::seed_lead::<Span384, 3, _, _>(context, &mut *carry, &partials, &total, 2);
        Scoring::seed_lead::<Span512, 4, _, _>(context, &mut *carry, &partials, &total, 3);
    }
}

impl TileGroup {
    /// The group's four query tiles from batch row `row`, in place.
    fn queries<KvHeads: AxisName, Groups: AxisName, Head: AxisName, All: AxisName>(
        query: &HbmTensor<bf16, Chip, m![All, KvHeads, Groups, Head]>,
        row: usize,
    ) -> HbmTensorView<
        '_,
        bf16,
        Chip,
        m![{ Symbol<TileGroup> } # (All / Row), Row, KvHeads, Groups, Head],
    > {
        view::relabel::<
            HbmTensorView<
                _,
                Chip,
                m![{ Symbol<TileGroup> } # (All / Row), Row, KvHeads, Groups, Head],
            >,
            _,
        >(view::tile::<
            m![All],
            512,
            m![All = 512 # All, KvHeads, Groups, Head],
            _,
        >(query.view(), row))
    }
}
impl<KvHeads: AxisName, Groups: AxisName, Head: AxisName> Group<KvHeads, Groups, Head>
    for SingleTile
{
    type Fresh = Narrow;
    fn mask<All: AxisName, W: AxisName>(
        context: &mut Device,
        input: &Input<'_, KvHeads, Groups, Head, All, W>,
    ) -> GroupMask<KvHeads, Groups, Head, Self> {
        view::relabel(input.diagonal(context))
    }
    fn stage<All: AxisName>(
        context: &mut Device,
        query: &HbmTensor<bf16, Chip, m![All, KvHeads, Groups, Head]>,
        row: usize,
    ) -> history::Group<KvHeads, Groups, Head, Self> {
        let query = view::relabel::<HbmTensorView<_, Chip, m![Row # All, KvHeads, Groups, Head]>, _>(
            view::tile::<m![All], 128, m![All = 128 # All, KvHeads, Groups, Head], _>(
                query.view(),
                row,
            ),
        );
        let in_dm = contramap::<
            DmTensor<bf16, Chip, Cluster<KvHeads>, Slice<KvHeads, Groups>, m![Row % 8, Head]>,
            { Transport::Tdma },
            (),
            _,
        >(context, query);
        view::relabel(in_dm)
    }
    fn scores(
        attention: &Scoring<KvHeads, Groups, Head>,
        context: &mut Device,
        source: (
            &mut impl PanelSource<KvHeads, Groups, Head, Self::Fresh>,
            fresh::Keys<KvHeads, Groups, Head>,
        ),
        queries: &history::Group<KvHeads, Groups, Head, Self>,
    ) -> history::PanelScores<KvHeads, Groups, Self::Fresh, Self> {
        let (source, first) = source;
        let mut scores = alloc::<history::PanelScores<KvHeads, Groups, Narrow, Self>>();
        attention.score_block::<Narrow, _, _>(
            context,
            (first, |context: &mut Device, s| source.key(context, s), 0),
            queries,
            &mut scores,
        );
        scores
    }
    fn seed(
        context: &mut Device,
        (scores, mask): (
            &history::PanelScores<KvHeads, Groups, Self::Fresh, Self>,
            &GroupMask<KvHeads, Groups, Head, Self>,
        ),
        source: &mut impl PanelSource<KvHeads, Groups, Head, Self::Fresh>,
        (carry, running): (
            &mut state::Carry<KvHeads, Groups, Head, Self>,
            &mut state::Running<KvHeads, Groups, Self>,
        ),
    ) {
        let (score_rows, mask_rows) = (
            view::relabel::<
                DmTensorView<
                    _,
                    Chip,
                    Cluster<KvHeads>,
                    Slice<KvHeads, Groups>,
                    m![{ Symbol<Self> }, Row % 8, { Keys<Narrow> }],
                >,
                _,
            >(scores.view()),
            view::relabel::<
                DmTensorView<
                    _,
                    Chip,
                    Cluster<KvHeads>,
                    Slice<KvHeads, Groups>,
                    m![{ Symbol<Self> }, Row % 8, { Keys<Narrow> }],
                >,
                _,
            >(mask.view()),
        );
        let mut masked = dm::<
            f32,
            Chip,
            Cluster<KvHeads>,
            Slice<KvHeads, Groups>,
            m![{ Symbol<Self> }, Row % 8, { Keys<Narrow> }],
        >();
        let mut probabilities = alloc::<history::Keyed<KvHeads, Groups, Narrow, Self>>();
        let mut total = alloc::<state::Running<KvHeads, Groups, Self>>();
        #[unroll]
        for t in 0..Self::SIZE {
            Queried::mask(
                context,
                (score_rows.clone(), mask_rows.clone()),
                &mut masked,
                t,
            );
            let top = Queried::maximum::<Cache, _>(
                context,
                view::tile::<
                    m![{ Symbol<Self> }],
                    1,
                    m![{ TileOf<Self> }, Row % 8, { Symbol<Cache> }],
                    _,
                >(masked.view(), t),
            );
            Queried::exponentiate(
                context,
                (masked.view(), &top),
                (&mut probabilities, &mut total),
                t,
            );
            let lse = view::tile::<m![{ Symbol<Self> }], 1, TileStatisticSlot<Self>, _>(
                running.view_mut(),
                t,
            );
            Queried::lse(
                context,
                (
                    view::tile::<m![{ Symbol<Self> }], 1, TileStatistic<Self>, _>(total.view(), t),
                    &top,
                ),
                lse,
            );
        }
        let partials = Scoring::weigh_block::<Narrow, _, _>(
            context,
            |context: &mut Device, s| source.value(context, s),
            &probabilities,
        );
        Scoring::seed(context, carry, &partials, &total);
    }
    /// The panels of the tiles a single tile follows inside a block, each its own softmax.
    fn within<All: AxisName, W: AxisName>(
        context: &mut Device,
        input: &Input<'_, KvHeads, Groups, Head, All, W>,
        record: Record,
        queries: &history::Group<KvHeads, Groups, Head, Self>,
        (carry, running): (
            &mut state::Carry<KvHeads, Groups, Head, Self>,
            &mut state::Running<KvHeads, Groups, Self>,
        ),
    ) {
        let query =
            view::tile::<m![{ Symbol<Self> }], 1, TileRows<Head, Self>, _>(queries.view(), 0);
        let within = record.within();
        for r in 0..within.count() {
            let j = within.start() + r;
            let key = Scoring::<KvHeads, Groups, Head>::load_keys(
                context,
                Cache::rows(input.key, input.start + j * 128),
            );
            let mut scores = alloc::<Scores<KvHeads, Groups>>();
            input
                .attention
                .scores(context, query.clone(), &key, scores.view_mut());
            let (probabilities, lse) = Queried::softmax(context, scores.view());
            let value = Scoring::<KvHeads, Groups, Head>::load_values(
                context,
                Cache::rows(input.value, input.start + j * 128),
            );
            let partial = Scoring::weight(context, probabilities.view(), &value);
            Scoring::fold(
                context,
                (&mut *carry, &mut *running, 0),
                (partial.view(), lse.view()),
            );
        }
    }
}
const _: () = assert!(TileGroup::SIZE == Span512::SIZE && SingleTile::SIZE == Span128::SIZE);
axes![Span512 = 4, Keys512 = 512, Span1024 = 8, Keys1024 = 1024];
axes![Span2048 = 16, Keys2048 = 2048];
// What a four-tile group's causal block's tiles see: the keys and panels before their own end,
// and the tiles from a panel's own on.
axes![
    Keys256 = 256,
    Keys384 = 384,
    Span256 = 2,
    Span384 = 3,
    Tail2 = 2,
    Tail3 = 3
];

/// A history block width: `Span` 128-key panels normalized as one `Keys`-wide row, of which
/// the table of `W` windows of history holds `Count<W>`; its F32 scores are held a `Window`-wide
/// block at a time, at most 512 keys.
pub(crate) trait Panel: 'static {
    type Span: AxisName;
    type Keys: AxisName;
    type Count<W: AxisName>: AxisName;
    type Window: Panel;
}
pub(crate) struct Half;
impl Panel for Half {
    type Span = Span512;
    type Keys = Keys512;
    type Count<W: AxisName> = Whole<W, 512>;
    type Window = Half;
}
pub(crate) struct Wide;
impl Panel for Wide {
    type Span = Span1024;
    type Keys = Keys1024;
    type Count<W: AxisName> = Whole<W, 1024>;
    type Window = Half;
}
pub(crate) struct Narrow;
impl Panel for Narrow {
    type Span = Span128;
    type Keys = Cache;
    type Count<W: AxisName> = Chunks<W>;
    type Window = Narrow;
}
pub(crate) struct Double;
impl Panel for Double {
    type Span = Span2048;
    type Keys = Keys2048;
    type Count<W: AxisName> = Whole<W, 2048>;
    type Window = Half;
}
const _: () = assert!(
    Keys2048::SIZE == Span2048::SIZE * Cache::SIZE
        && Keys512::SIZE == Span512::SIZE * Cache::SIZE
        && Keys1024::SIZE == Span1024::SIZE * Cache::SIZE
);

/// The whole `KEYS`-wide blocks of `W` windows of history.
#[derive(Clone, Debug)]
pub(crate) struct Whole<W, const KEYS: usize>(PhantomData<W>);

impl<W: AxisName, const KEYS: usize> AxisName for Whole<W, KEYS> {
    const NAME: Ident = match KEYS {
        512 => Ident::new("Count512"),
        1024 => Ident::new("Count1024"),
        _ => Ident::new("Count2048"),
    };
    const SIZE: usize = Chunks::<W>::SIZE * Cache::SIZE / KEYS;
}
/// The panel and key axes of a `P`-wide block.
type Panels<P> = m![{ Symbol<<P as Panel>::Span> }];
type Keys<P> = m![{ Symbol<<P as Panel>::Keys> }];
/// One tile of an owner over a group's query-tile axis `T`: read, and written in place.
type TileOf<T> = m![{ Symbol<T> } = 1 # ({ Symbol<T> })];
type TileSlot<T> = m![{ Symbol<T> } = 1 #{!} ({ Symbol<T> })];
type TileRows<Head, T> = m![{ TileOf<T> }, Row % 8, Head];
type TileRowSlot<Head, T> = m![{ TileSlot<T> }, Row % 8, Head];
type TileStatistic<T> = m![{ TileOf<T> }, Row % 8, 1 # 8];
type TileStatisticSlot<T> = m![{ TileSlot<T> }, Row % 8, 1 # 8];
type CachePanel<KvHeads, Head> = HbmTensor<bf16, Chip, m![Cache, KvHeads, Head]>;
type Cluster<KvHeads> = m![KvHeads / 4];
/// A slice's KV head of its cluster's four, its query group of four, and its eight rows of a tile;
/// fewer query groups leave the slices of the absent ones empty.
type Slice<KvHeads, Groups> = m![KvHeads % 4, Groups # 4, Row / 8];
type Scalar<KvHeads, Groups> =
    VrfTensor<f32, Chip, Cluster<KvHeads>, Slice<KvHeads, Groups>, m![Row % 8, 1 # 8]>;
type Local<KvHeads, Groups> =
    DmTensor<f32, Chip, Cluster<KvHeads>, Slice<KvHeads, Groups>, m![Row % 8, 1 # 8]>;
/// One tile's scaled scores over a 128-key panel, in F32 until their exponents.
type Scores<KvHeads, Groups> =
    DmTensor<f32, Chip, Cluster<KvHeads>, Slice<KvHeads, Groups>, m![Row % 8, Cache]>;
type Partial<KvHeads, Groups, Head> =
    DmTensor<f32, Chip, Cluster<KvHeads>, Slice<KvHeads, Groups>, m![Row % 8, Head]>;
pub(crate) type Table<W> = HbmTensor<i32, Chip, m![{ Symbol<Chunks<W>> }, Cache / Block]>;

pub type Causal = HbmTensor<i8, Chip, m![Row, Cache]>;
type GroupMask<KvHeads, Groups, Head, T> = DmTensor<
    i8,
    Chip,
    Cluster<KvHeads>,
    Slice<KvHeads, Groups>,
    m![{ Symbol<T> }, Row % 8, { Panels<<T as Group<KvHeads, Groups, Head>>::Fresh> }, Cache],
>;

pub(crate) struct Input<
    'a,
    KvHeads: AxisName,
    Groups: AxisName,
    Head: AxisName,
    All: AxisName,
    W: AxisName,
> {
    pub attention: &'a Scoring<KvHeads, Groups, Head>,
    pub query: &'a HbmTensor<bf16, Chip, m![All, KvHeads, Groups, Head]>,
    pub key: &'a HbmTensor<bf16, Chip, m![All, KvHeads, Head]>,
    pub value: &'a HbmTensor<bf16, Chip, m![All, KvHeads, Head]>,
    pub start: usize,
    pub causal: &'a Causal,
    pub table: &'a Table<W>,
    /// The history key count as the history gathers read it.
    pub history: &'a Index,
    /// The committed history length in every lane: the partial last history panel keeps only the
    /// keys the history gather defines, since the fresh rows are attended from `key` and `value`.
    pub lanes: &'a HbmTensor<i32, Chip, m![Cache]>,
    pub slots: &'a SlotTable<W>,
}

/// The attended rows of a batch `All`.
pub(crate) type Output<KvHeads, Groups, Head, All> =
    HbmTensor<bf16, Chip, m![All, KvHeads, Groups, Head]>;

/// A chunk's committed history as a record reads it: the runs of its whole blocks, and the cleaned
/// keys and values of its partial last panel.
type Committed<'a, KvHeads, Head, W> = (
    Runs<W>,
    (&'a CachePanel<KvHeads, Head>, &'a CachePanel<KvHeads, Head>),
);

/// One group's half of a pair's owner, read and written in place.
type HalfOf<E> = m![{ Symbol<Halves> } = 1 # ({ Symbol<Halves> }), { Symbol<TileGroup> },
    Row % 8, { E }];
type HalfSlot<E> = m![{ Symbol<Halves> } = 1 #{!} ({ Symbol<Halves> }), { Symbol<TileGroup> },
    Row % 8, { E }];

impl Cache {
    /// The 128 fresh key or value rows from `row` as one cache panel.
    fn rows<KvHeads: AxisName, Head: AxisName, All: AxisName>(
        tensor: &HbmTensor<bf16, Chip, m![All, KvHeads, Head]>,
        row: usize,
    ) -> HbmTensorView<'_, bf16, Chip, m![Cache # All, KvHeads, Head]> {
        view::relabel::<HbmTensorView<_, Chip, m![Cache # All, KvHeads, Head]>, _>(view::tile::<
            m![All],
            128,
            m![All = 128 # All, KvHeads, Head],
            _,
        >(
            tensor.view(),
            row,
        ))
    }
}

/// A chunk's fresh panels in the layouts their register-file fills read, a slot a panel.
type Kept<KvHeads, Head> = (
    DmTensor<
        bf16,
        Chip,
        Cluster<KvHeads>,
        fresh::Switched<KvHeads, Head>,
        m![{ Panels<Wide> }, Cache % 8, Head % 32],
    >,
    DmTensor<
        bf16,
        Chip,
        Cluster<KvHeads>,
        fresh::ValueSlice<KvHeads, Head>,
        m![{ Panels<Wide> }, Head % 16, Cache % 16],
    >,
);
type KeptPanel<P> = m![{ Symbol<<P as Panel>::Span> } = 1 # ({ Symbol<<P as Panel>::Span> })];
type KeptSlot<P> = m![{ Symbol<<P as Panel>::Span> } = 1 #{!} ({ Symbol<<P as Panel>::Span> })];

/// Where a fresh block's panel `s` comes from, as one register-file fill of keys or values.
trait PanelSource<KvHeads: AxisName, Groups: AxisName, Head: AxisName, P: Panel> {
    fn key(&mut self, context: &mut Device, s: usize) -> fresh::Keys<KvHeads, Groups, Head>;
    fn value(&mut self, context: &mut Device, s: usize) -> fresh::Values<KvHeads, Groups, Head>;
}

/// The fresh rows from `start`, loaded and relaid once, their fill layouts kept in `kept` from
/// a slot on for a later block to [`Reuse`]; panel `s` is tile `tile + s` of `record`.
struct Load<
    'a,
    'b,
    KvHeads: AxisName,
    Groups: AxisName,
    Head: AxisName,
    All: AxisName,
    W: AxisName,
    P: Panel,
> {
    input: &'a Input<'b, KvHeads, Groups, Head, All, W>,
    start: usize,
    kept: (&'a mut Kept<KvHeads, Head>, usize),
    block: PhantomData<P>,
    record: Record,
    tile: usize,
}
impl<KvHeads: AxisName, Groups: AxisName, Head: AxisName, All: AxisName, W: AxisName, P: Panel>
    PanelSource<KvHeads, Groups, Head, P> for Load<'_, '_, KvHeads, Groups, Head, All, W, P>
{
    fn key(&mut self, context: &mut Device, s: usize) -> fresh::Keys<KvHeads, Groups, Head> {
        let staged = contramap::<
            DmTensor<bf16, Chip, Cluster<KvHeads>, fresh::KeyStage<KvHeads>, m![Cache % 2, Head]>,
            { Transport::Tdma },
            (),
            _,
        >(context, Cache::rows(self.input.key, self.start + s * 128));
        Cached::switch_keys(
            context,
            staged.view(),
            view::tile::<Panels<Wide>, 1, m![{ KeptSlot<Wide> }, Cache % 8, Head % 32], _>(
                self.kept.0.0.view_mut(),
                self.kept.1 + s,
            ),
        );
        Reuse::<KvHeads, Head, P>(&*self.kept.0, self.kept.1, PhantomData).key(context, s)
    }
    fn value(&mut self, context: &mut Device, s: usize) -> fresh::Values<KvHeads, Groups, Head> {
        let values = Cache::rows(self.input.value, self.start + s * 128);
        let mut staged = alloc::<fresh::Staged<KvHeads, Head>>();
        Cached::stage_values(context, values.clone(), staged.view_mut());
        // Rows past the chunk's last may hold any bits, and a key's zero probability times NaN is
        // NaN; only the chunk's last tile holds such rows.
        for _ in 0..self.record.cut(self.tile + s) {
            Cached::stage_cut(
                context,
                (values.clone(), (self.input.causal, self.record.last())),
                staged.view_mut(),
            );
        }
        Cached::transpose_values(
            context,
            staged.view(),
            view::tile::<Panels<Wide>, 1, m![{ KeptSlot<Wide> }, Head % 16, Cache % 16], _>(
                self.kept.0.1.view_mut(),
                self.kept.1 + s,
            ),
        );
        Reuse::<KvHeads, Head, P>(&*self.kept.0, self.kept.1, PhantomData).value(context, s)
    }
}

/// A block's panels already relaid, filled straight from their kept layouts from a slot on.
struct Reuse<'a, KvHeads: AxisName, Head: AxisName, P: Panel>(
    &'a Kept<KvHeads, Head>,
    usize,
    PhantomData<P>,
);
impl<KvHeads: AxisName, Groups: AxisName, Head: AxisName, P: Panel>
    PanelSource<KvHeads, Groups, Head, P> for Reuse<'_, KvHeads, Head, P>
{
    fn key(&mut self, context: &mut Device, s: usize) -> fresh::Keys<KvHeads, Groups, Head> {
        Scoring::<_, Groups, _>::register_keys(
            context,
            view::tile::<Panels<Wide>, 1, m![{ KeptPanel<Wide> }, Cache % 8, Head % 32], _>(
                self.0.0.view(),
                self.1 + s,
            ),
        )
    }
    fn value(&mut self, context: &mut Device, s: usize) -> fresh::Values<KvHeads, Groups, Head> {
        Scoring::<_, Groups, _>::register_values(
            context,
            view::tile::<Panels<Wide>, 1, m![{ KeptPanel<Wide> }, Head % 16, Cache % 16], _>(
                self.0.1.view(),
                self.1 + s,
            ),
        )
    }
}

impl<KvHeads: AxisName, Groups: AxisName, Head: AxisName> Scoring<KvHeads, Groups, Head> {
    /// Panel `s`'s scaled scores of a four-tile group's `R` tiles from `s` on, the tiles that see it;
    /// `N` is `R`'s size.
    #[inline(always)]
    fn tail_score<R: AxisName, const N: usize>(
        &self,
        context: &mut Device,
        queries: &history::Group<KvHeads, Groups, Head, TileGroup>,
        key: &fresh::Keys<KvHeads, Groups, Head>,
        scores: &mut history::PanelScores<KvHeads, Groups, Half, TileGroup>,
        s: usize,
    ) {
        self.score_each::<R, _, _>(context, // SAFETY: `R` names the `N` tiles the window holds.
        view::relabel::<DmTensorView<_, Chip, Cluster<KvHeads>, Slice<KvHeads, Groups>, m![{ Symbol<R> } # ({ Symbol<TileGroup> }), Row % 8, Head]>, _>(view::tile::<m![{ Symbol<TileGroup> }], N, m![{ Symbol<TileGroup> } = { N } # ({ Symbol<TileGroup> }), Row % 8, Head], _>(queries
                .view(), s)), key, // SAFETY: `R` names the `N` tiles the window holds.
        view::relabel::<DmTensorViewMut<_, Chip, Cluster<KvHeads>, Slice<KvHeads, Groups>, m![{ Symbol<R> } #{!} ({ Symbol<TileGroup> }), Row % 8,
                            { KeptSlot<Half> }, Cache]>, _>(view::tile::<m![{ Symbol<TileGroup> }], N, m![{ Symbol<TileGroup> } = { N } #{!} ({ Symbol<TileGroup> }), Row % 8, { KeptSlot<Half> }, Cache], _>(view::tile::<Panels<Half>, 1, m![{ Symbol<TileGroup> }, Row % 8, { KeptSlot<Half> }, Cache], _>(scores.view_mut(), s), s)));
    }

    /// Panel `s`'s probabilities times its values for a four-tile group's `R` tiles from `s` on, the
    /// tiles that see it; `N` is `R`'s size.
    #[inline(always)]
    fn tail_weigh<R: AxisName, const N: usize>(
        context: &mut Device,
        probabilities: &DmTensorView<
            '_,
            bf16,
            Chip,
            Cluster<KvHeads>,
            Slice<KvHeads, Groups>,
            m![{ Symbol<TileGroup> }, Row % 8, { Panels<Half> }, Cache],
        >,
        value: &fresh::Values<KvHeads, Groups, Head>,
        partials: &mut history::Partials<KvHeads, Groups, Head, Half, TileGroup>,
        s: usize,
    ) {
        Scoring::weigh_each::<R, _, _>(
            context, // SAFETY: `R` names the `N` tiles the window holds.
            view::relabel::<
                DmTensorView<
                    _,
                    Chip,
                    Cluster<KvHeads>,
                    Slice<KvHeads, Groups>,
                    m![{ Symbol<R> } # ({ Symbol<TileGroup> }), Row % 8,
                            { KeptPanel<Half> }, Cache],
                >,
                _,
            >(view::tile::<
                m![{ Symbol<TileGroup> }],
                N,
                m![{ Symbol<TileGroup> } = { N } # ({ Symbol<TileGroup> }), Row % 8, { KeptPanel<Half> }, Cache],
                _,
            >(
                view::tile::<
                    Panels<Half>,
                    1,
                    m![{ Symbol<TileGroup> }, Row % 8, { KeptPanel<Half> }, Cache],
                    _,
                >(probabilities.clone(), s),
                s,
            )),
            value, // SAFETY: as the probabilities, to write.
            view::relabel::<
                DmTensorViewMut<
                    _,
                    Chip,
                    Cluster<KvHeads>,
                    Slice<KvHeads, Groups>,
                    m![{ Symbol<R> } #{!} ({ Symbol<TileGroup> }), { KeptSlot<Half> },
                            Row % 8, Head],
                >,
                _,
            >(view::tile::<
                m![{ Symbol<TileGroup> }],
                N,
                m![{ Symbol<TileGroup> } = { N } #{!} ({ Symbol<TileGroup> }), { KeptSlot<Half> }, Row % 8, Head],
                _,
            >(
                view::tile::<
                    Panels<Half>,
                    1,
                    m![{ Symbol<TileGroup> }, { KeptSlot<Half> }, Row % 8, Head],
                    _,
                >(partials.view_mut(), s),
                s,
            )),
        );
    }
}

impl<KvHeads: AxisName, Groups: AxisName, Head: AxisName, All: AxisName, W: AxisName>
    Input<'_, KvHeads, Groups, Head, All, W>
{
    /// The causal tile of a query tile over its own keys, written for every query head.
    #[inline(always)]
    fn diagonal(
        &self,
        context: &mut Device,
    ) -> DmTensor<i8, Chip, Cluster<KvHeads>, Slice<KvHeads, Groups>, m![Row % 8, Cache]> {
        contramap::<
            DmTensor<i8, Chip, Cluster<KvHeads>, Slice<KvHeads, Groups>, m![Row % 8, Cache]>,
            { Transport::Tdma },
            (),
            _,
        >(context, self.causal)
    }

    /// Attends a chunk's query records over its fresh keys, not their pool slots, and the pool's
    /// history, pairs to single tiles; with `keeps` 1 the one-guest record runs `boundary`.
    #[inline(always)]
    pub(super) fn attend<Sequences: AxisName, H>(
        &self,
        context: &mut Device,
        epoch: &Epoch<'_, Sequences, W>,
        pool: Layer<&Blocks<KvHeads, Head>>,
        output: &mut Output<KvHeads, Groups, Head, All>,
        (boundary, keeps): (&mut H, usize),
    ) where
        H: FnMut(&mut Device),
    {
        let runs = epoch.runs();
        let mut last_key = alloc::<CachePanel<KvHeads, Head>>();
        let mut last_value = alloc::<CachePanel<KvHeads, Head>>();
        let partial = runs.partial();
        for _ in 0..partial.count() {
            let p = partial.start();
            let entries = view::alias_tile::<
                m![{ Symbol<Chunks<W>> }],
                1,
                m![Cache / Block],
                m![Cache / Block],
                _,
                _,
                _,
            >(self.table, p);
            let (key, value) = Cached::last(context, (pool, &entries, self.history), p);
            (last_key, last_value) =
                Cached::clean(context, (&key, &value), (self.slots, self.lanes, p));
        }
        let committed = (runs, (&last_key, &last_value));
        // Pairs cover whole chunks with or without history: a pair stores its tiles after both
        // groups, so the second group's loads do not queue behind the first group's stores.
        const { assert!(All::SIZE >= TilePair::SIZE * Row::SIZE) };
        for r in 0..runs.records::<{ Domain::Pair }>() {
            self.attend_pairs(
                context,
                (pool, &mut *output),
                (committed, epoch.record::<{ Domain::Pair }>(r)),
                (&mut *boundary, keeps),
            );
        }
        // A chunk holds two groups, or one and its remainder tiles, so the block before any of them
        // is the first group's own fresh panels: each record keeps its fill layouts beside them.
        const _: () = assert!(Query::SIZE <= 2 * TileGroup::SIZE * Row::SIZE);
        let mut kept: Kept<KvHeads, Head> = (dm(), dm());
        for r in 0..runs.records::<{ Domain::Group }>() {
            self.grouped::<TileGroup, _>(
                context,
                (pool, &mut *output),
                committed,
                epoch.record::<{ Domain::Group }>(r),
                (&mut *boundary, keeps),
                (&mut kept, r * TileGroup::SIZE),
            );
        }
        for r in 0..runs.records::<{ Domain::Single }>() {
            self.grouped::<SingleTile, _>(
                context,
                (pool, &mut *output),
                committed,
                epoch.record::<{ Domain::Single }>(r),
                (&mut *boundary, keeps),
                (&mut kept, TileGroup::SIZE + r),
            );
        }
    }

    /// Attends `T` consecutive query tiles from the record's first: each tile's fresh keys, then every
    /// history block and full panel once for all of them, then the partial last panel per tile.
    #[inline(always)]
    fn grouped<T: Group<KvHeads, Groups, Head>, H>(
        &self,
        context: &mut Device,
        (pool, output): (
            Layer<&Blocks<KvHeads, Head>>,
            &mut Output<KvHeads, Groups, Head, All>,
        ),
        (runs, last): Committed<'_, KvHeads, Head, W>,
        record: Record,
        boundary: (&mut H, usize),
        (kept, slot): (&mut Kept<KvHeads, Head>, usize),
    ) where
        H: FnMut(&mut Device),
    {
        let first = record.first();
        let mut source = Load::<_, _, _, _, _, T::Fresh> {
            input: self,
            start: self.start + first * 128,
            kept: (&mut *kept, slot),
            block: PhantomData,
            record,
            tile: 0,
        };
        // The first key panel loads ahead of the queries, so its fill runs under their copy.
        let key = source.key(context, 0);
        let queries = T::stage::<All>(context, self.query, self.start + first * 128);
        let mut carry = alloc::<state::Carry<KvHeads, Groups, Head, T>>();
        let mut running = alloc::<state::Running<KvHeads, Groups, T>>();
        let (boundary, keeps) = boundary;
        self.seed::<T, _>(
            context,
            (key, &mut source),
            &queries,
            (&mut carry, &mut running),
            (|| record.guest(), boundary, keeps),
        );
        // At most one block precedes a group's tiles: the previous group's panels.
        for _ in 0..record.preceding() {
            self.attention.preceding::<Half, T, _>(
                context,
                &mut Reuse::<KvHeads, Head, _>(&*kept, 0, PhantomData),
                &queries,
                (&mut carry, &mut running),
            );
        }
        T::within::<All, W>(context, self, record, &queries, (&mut carry, &mut running));
        let double = runs.double();
        for b in 0..double.count() {
            self.attention.fold_block::<Double, _, _>(
                context,
                (self.table, pool),
                double.start() + b,
                &queries,
                (&mut carry, &mut running),
            );
        }
        self.fold_history(
            context,
            pool,
            (runs.wide(), (runs, last)),
            (&queries, &mut carry, &mut running),
        );
        #[unroll]
        for i in 0..T::SIZE {
            let attended: DmTensor<
                bf16,
                Chip,
                Cluster<KvHeads>,
                Slice<KvHeads, Groups>,
                m![Row % 8, Head],
            > = map(
                context,
                Map::<DmTensor<bf16, _, _, _, _>>::cast(),
                view::tile::<m![{ Symbol<T> }], 1, TileRows<Head, T>, _>(carry.view(), i),
            );
            let tile: DmTensorView<
                '_,
                bf16,
                Chip,
                Cluster<KvHeads>,
                Slice<KvHeads, Groups>,
                m![{ Symbol<SingleTile> }, Row % 8, Head],
            > = view::relabel(attended.view());
            let row = self.start + (first + i) * 128;
            contramap::<_, { Transport::Tdma }, (), _>(
                context,
                (
                    tile,
                    view::relabel::<
                        HbmTensorViewMut<
                            _,
                            Chip,
                            m![ { Symbol<SingleTile> } #{!} (All / Row), Row, KvHeads, Groups, Head ],
                        >,
                        _,
                    >(view::tile::<
                        m![All],
                        128,
                        m![All = 128 #{!} All, KvHeads, Groups, Head],
                        _,
                    >(output.view_mut(), row)),
                ),
            );
        }
    }

    /// A pair's record's two tile groups, each history block (at most 1024 keys: no pair owner holds
    /// a 2048-key block) read once for both; with `keeps` 1 group 0 runs `boundary` `guest` times.
    #[inline(always)]
    fn attend_pairs<H>(
        &self,
        context: &mut Device,
        (pool, output): (
            Layer<&Blocks<KvHeads, Head>>,
            &mut Output<KvHeads, Groups, Head, All>,
        ),
        ((runs, last), record): (Committed<'_, KvHeads, Head, W>, Record),
        (boundary, keeps): (&mut H, usize),
    ) where
        H: FnMut(&mut Device),
    {
        let row = self.start + record.first() * 128;
        let (queries, mut carry, mut running) = self.attend_fresh(&mut *context, row, record);
        for _ in 0..keeps {
            for _ in 0..record.guest() {
                boundary(&mut *context);
            }
        }
        for _ in 0..runs.early().count() {
            let early =
                Cached::gather_lead::<Wide, _>(context, (self.table, pool, self.history), 0);
            self.attention
                .fold_full(context, &early, &queries, (&mut carry, &mut running));
        }
        self.fold_history(
            context,
            pool,
            (runs.rest(), (runs, last)),
            (&queries, &mut carry, &mut running),
        );
        // One cast and one store of the pair's 1024 rows: a store per tile held each next cast
        // behind it, and each transfer queues before its bytes.
        let attended: DmTensor<
            bf16,
            Chip,
            Cluster<KvHeads>,
            Slice<KvHeads, Groups>,
            m![{ Symbol<TilePair> }, Row % 8, Head],
        > = map(
            context,
            Map::<DmTensor<bf16, _, _, _, _>>::cast(),
            carry.view(),
        );
        let row = self.start + record.first() * 128;
        contramap::<_, { Transport::Tdma }, (), _>(
            context,
            (
                attended.view(),
                view::relabel::<
                    HbmTensorViewMut<
                        _,
                        Chip,
                        m![{ Symbol<TilePair> } #{!} (All / Row), Row, KvHeads, Groups, Head],
                    >,
                    _,
                >(view::tile::<
                    m![All],
                    1024,
                    m![All = 1024 #{!} All, KvHeads, Groups, Head],
                    _,
                >(output.view_mut(), row)),
            ),
        );
    }

    /// Folds the run `wide` of 1024-key blocks, then the chunk's 512-key block and full 128-key panels,
    /// into all `T` query tiles at once, then the partial last panel into each tile.
    #[inline(always)]
    fn fold_history<T: AxisName>(
        &self,
        context: &mut Device,
        pool: Layer<&Blocks<KvHeads, Head>>,
        (wide, (runs, last)): (Run, Committed<'_, KvHeads, Head, W>),
        (queries, carry, running): (
            &history::Group<KvHeads, Groups, Head, T>,
            &mut state::Carry<KvHeads, Groups, Head, T>,
            &mut state::Running<KvHeads, Groups, T>,
        ),
    ) {
        let blocks = (self.table, pool);
        for b in 0..wide.count() {
            let block = Cached::gathered::<Wide, _>(context, blocks, wide.start() + b);
            self.attention
                .fold_full(context, &block, queries, (&mut *carry, &mut *running));
        }
        let half = runs.half();
        for b in 0..half.count() {
            self.attention.fold_block::<Half, _, _>(
                context,
                blocks,
                half.start() + b,
                queries,
                (&mut *carry, &mut *running),
            );
        }
        let narrow = runs.single();
        for r in 0..narrow.count() {
            self.attention.fold_block::<Narrow, _, _>(
                context,
                blocks,
                narrow.start() + r,
                queries,
                (&mut *carry, &mut *running),
            );
        }
        // Only the partial last panel, masked to the committed keys, is attended per tile; its key
        // and value fills and its mask serve every tile.
        let partial = runs.partial();
        for _ in 0..partial.count() {
            let key = Scoring::<KvHeads, Groups, Head>::load_keys(context, last.0.view());
            let mask = Queried::<KvHeads, Groups>::last_keys(
                context,
                self.lanes,
                self.slots,
                partial.start(),
            );
            let value = Scoring::<KvHeads, Groups, Head>::load_values(context, last.1.view());
            #[unroll]
            for i in 0..T::SIZE {
                let query =
                    view::tile::<m![{ Symbol<T> }], 1, TileRows<Head, T>, _>(queries.view(), i);
                let mut scores = alloc::<Scores<KvHeads, Groups>>();
                self.attention
                    .scores(context, query, &key, scores.view_mut());
                let scores = Queried::mask_scores(context, &scores, &mask);
                let (probabilities, lse) = Queried::softmax(context, scores.view());
                let partial = Scoring::weight(context, probabilities.view(), &value);
                Scoring::fold(
                    context,
                    (&mut *carry, &mut *running, i),
                    (partial.view(), lse.view()),
                );
            }
        }
    }
}

impl<KvHeads: AxisName, Groups: AxisName, Head: AxisName> Scoring<KvHeads, Groups, Head> {
    /// Folds a block of `P::Span` fresh panels, all before the group's first row, into every tile of
    /// the group as one unmasked block.
    #[inline(always)]
    fn preceding<P: Panel, T: AxisName, S: PanelSource<KvHeads, Groups, Head, P>>(
        &self,
        context: &mut Device,
        source: &mut S,
        queries: &history::Group<KvHeads, Groups, Head, T>,
        (carry, running): (
            &mut state::Carry<KvHeads, Groups, Head, T>,
            &mut state::Running<KvHeads, Groups, T>,
        ),
    ) {
        let key = source.key(context, 0);
        let mut scores = alloc::<history::PanelScores<KvHeads, Groups, P, T>>();
        self.score_block::<P, _, _>(
            context,
            (key, |context: &mut Device, s| source.key(context, s), 0),
            queries,
            &mut scores,
        );
        let score_rows = view::relabel::<
            DmTensorView<
                _,
                Chip,
                Cluster<KvHeads>,
                Slice<KvHeads, Groups>,
                m![{ Symbol<T> }, Row % 8, { Keys<P> }],
            >,
            _,
        >(scores.view());
        let mut probabilities = alloc::<history::Keyed<KvHeads, Groups, P, T>>();
        let mut total = alloc::<state::Running<KvHeads, Groups, T>>();
        #[unroll]
        for t in 0..T::SIZE {
            let top = Queried::operand(
                context,
                view::tile::<m![{ Symbol<T> }], 1, TileStatistic<T>, _>(running.view(), t),
            );
            Queried::exponentiate(
                context,
                (score_rows.clone(), &top),
                (&mut probabilities, &mut total),
                t,
            );
        }
        let partials = Scoring::weigh_block::<P, _, _>(
            context,
            |context: &mut Device, s| source.value(context, s),
            &probabilities,
        );
        Scoring::absorb(context, (carry, running), &partials, &total);
    }

    /// The scaled scores of a block's `P::Span` panels for every tile of the group, into `scores`:
    /// one fill of the source's panels from `first`, the first already made, and one contraction per
    /// panel.
    #[inline(always)]
    fn score_block<
        P: Panel,
        T: AxisName,
        F: FnMut(&mut Device, usize) -> fresh::Keys<KvHeads, Groups, Head>,
    >(
        &self,
        context: &mut Device,
        (mut key, mut fill, first): (fresh::Keys<KvHeads, Groups, Head>, F, usize),
        queries: &history::Group<KvHeads, Groups, Head, T>,
        scores: &mut history::PanelScores<KvHeads, Groups, P, T>,
    ) {
        #[unroll]
        for s in 1..P::Span::SIZE {
            let next = fill(context, first + s);
            self.score::<P, _, _>(context, queries.view(), &key, &mut *scores, s - 1);
            key = next;
        }
        self.score::<P, _, _>(context, queries.view(), &key, scores, P::Span::SIZE - 1);
    }

    /// Each tile's per-panel weighted values of a block's panels under the block's probabilities:
    /// one value fill and one contraction per panel.
    #[inline(always)]
    fn weigh_block<
        P: Panel,
        T: AxisName,
        F: FnMut(&mut Device, usize) -> fresh::Values<KvHeads, Groups, Head>,
    >(
        context: &mut Device,
        mut fill: F,
        probabilities: &history::Keyed<KvHeads, Groups, P, T>,
    ) -> history::Partials<KvHeads, Groups, Head, P, T> {
        let probabilities = view::relabel::<
            DmTensorView<
                _,
                Chip,
                Cluster<KvHeads>,
                Slice<KvHeads, Groups>,
                m![{ Symbol<T> }, Row % 8, { Panels<P> }, Cache],
            >,
            _,
        >(probabilities.view());
        let mut partials = alloc::<history::Partials<KvHeads, Groups, Head, P, T>>();
        let mut value = fill(context, 0);
        #[unroll]
        for s in 1..P::Span::SIZE {
            let next = fill(context, s);
            Scoring::weigh::<P, _>(context, &probabilities, &value, &mut partials, s - 1);
            value = next;
        }
        Scoring::weigh::<P, _>(
            context,
            &probabilities,
            &value,
            &mut partials,
            P::Span::SIZE - 1,
        );
        partials
    }
}
