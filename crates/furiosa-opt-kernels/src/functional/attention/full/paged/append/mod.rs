use crate::primitives::hardware::layout::Dm;
use crate::primitives::{Map, Transport, contramap, map};
use furiosa_opt_std::prelude::*;

use super::Attention;
use super::chunks::{Cache, Chunks, Epoch, Record, Run, Runs, SlotTable};
use crate::Module;
use crate::functional::embedding::gather::Gather;
use crate::tensor::Chip;
use crate::tensor::cache::Block;
use crate::tensor::cache::KeyValue;
use crate::tensor::scalar::Value;

use super::chunks::Query;
use std::marker::PhantomData;

use crate::tensor::cache::{Blocks, Layer};
use causal::causal_block;

mod causal;
mod fresh;
mod history;
mod panel;
mod state;
mod wide_causal;

axes![Rows = 128];
// Query tiles that share each history block's fills, and the one tile of a chunk's remainder.
axes![TileGroup = 4, SingleTile = 1, Span128 = 1];
// Two tile groups of a 1024-row chunk that share every history block.
axes![TilePair = 8, Halves = 2];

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
    fn to_dm<All: AxisName>(
        context: &mut Device,
        query: &HbmTensor<bf16, Chip, m![All, KvHeads, Groups, Head]>,
        row: usize,
    ) -> history::Group<KvHeads, Groups, Head, Self>;
    /// The scaled scores of the group's causal block, whose first panel's keys are filled.
    fn scores(
        attention: &Attention<KvHeads, Groups, Head>,
        context: &mut Device,
        source: (
            &mut impl Source<KvHeads, Groups, Head, Self::Fresh>,
            fresh::Keys<KvHeads, Groups, Head>,
        ),
        queries: &impl QueryTiles<KvHeads, Groups, Head>,
    ) -> history::PanelScores<KvHeads, Groups, Self::Fresh, Self>;
    /// Masks and normalizes the causal block's scores and seeds the group's state with the
    /// block's weighted values.
    fn seed(
        context: &mut Device,
        block: (
            &history::PanelScores<KvHeads, Groups, Self::Fresh, Self>,
            &GroupMask<KvHeads, Groups, Head, Self>,
        ),
        source: &mut impl Source<KvHeads, Groups, Head, Self::Fresh>,
        state: (
            &mut impl state::Tiles<KvHeads, Groups, Head>,
            &mut impl state::Tiles<KvHeads, Groups, Head>,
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
        let diagonal = diagonal(context, input);
        let mut mask = GroupMask::<KvHeads, Groups, Head, Self>::new();
        mask.view_mut().memset(0, &mut context.sub);
        #[unroll]
        for t in 0..Self::SIZE {
            contramap::<DmTensor<_, _, _, _, m![Rows % 8, Cache]>, { Transport::Direct(Tu::Main) }, (), _>(context, (
                    diagonal.view(),
                    mask
                        .view_mut()
                        .tile::<m![{ Symbol<Self> }], 1, m![{ TileSlot<Self> }, Rows % 8, { Panels<Half> }, Cache]>(t)
                        .tile::<Panels<Half>, 1, m![{ TileSlot<Self> }, Rows % 8, { KeptSlot<Half> }, Cache]>(t),
                ));
        }
        mask
    }
    fn to_dm<All: AxisName>(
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
        attention: &Attention<KvHeads, Groups, Head>,
        context: &mut Device,
        (source, first): (
            &mut impl Source<KvHeads, Groups, Head, Self::Fresh>,
            fresh::Keys<KvHeads, Groups, Head>,
        ),
        queries: &impl QueryTiles<KvHeads, Groups, Head>,
    ) -> history::PanelScores<KvHeads, Groups, Self::Fresh, Self> {
        let mut scores = history::PanelScores::<KvHeads, Groups, Half, Self>::new();
        let second = source.key(context, 1);
        history::score::<Half, _, _, _, _, _>(
            context,
            attention,
            queries.group(),
            &first,
            &mut scores,
            0,
        );
        let third = source.key(context, 2);
        tail_score::<Tail3, { Tail3::SIZE }, _, _, _, _>(
            context,
            attention,
            queries,
            &second,
            &mut scores,
            1,
        );
        let fourth = source.key(context, 3);
        tail_score::<Tail2, { Tail2::SIZE }, _, _, _, _>(
            context,
            attention,
            queries,
            &third,
            &mut scores,
            2,
        );
        tail_score::<SingleTile, { SingleTile::SIZE }, _, _, _, _>(
            context,
            attention,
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
        source: &mut impl Source<KvHeads, Groups, Head, Self::Fresh>,
        (carry, running): (
            &mut impl state::Tiles<KvHeads, Groups, Head>,
            &mut impl state::Tiles<KvHeads, Groups, Head>,
        ),
    ) {
        // SAFETY: the panel axis is outer to Cache, so each row keeps every key in its block order.
        let (score_rows, mask_rows) = (
            unsafe {
                scores.view().reshape::<
                Chip,
                Cluster<KvHeads>,
                Slice<KvHeads, Groups>,
                m![{ Symbol<Self> }, Rows % 8, { Keys<Half> }],
            >()
            },
            // SAFETY: as the scores.
            unsafe {
                mask.view().reshape::<
                Chip,
                Cluster<KvHeads>,
                Slice<KvHeads, Groups>,
                m![{ Symbol<Self> }, Rows % 8, { Keys<Half> }],
            >()
            },
        );
        let mut probabilities = history::Keyed::<KvHeads, Groups, Half, Self>::new();
        let mut total = state::Running::<KvHeads, Groups, Self>::new();
        panel::causal_softmax::<Cache, { Cache::SIZE }, _, _, _, _, _>(
            context,
            (score_rows.clone(), mask_rows.clone()),
            (&mut probabilities, &mut total, running.tile_mut(0)),
            0,
        );
        panel::causal_softmax::<Keys256, { Keys256::SIZE }, _, _, _, _, _>(
            context,
            (score_rows.clone(), mask_rows.clone()),
            (&mut probabilities, &mut total, running.tile_mut(1)),
            1,
        );
        panel::causal_softmax::<Keys384, { Keys384::SIZE }, _, _, _, _, _>(
            context,
            (score_rows.clone(), mask_rows.clone()),
            (&mut probabilities, &mut total, running.tile_mut(2)),
            2,
        );
        panel::causal_softmax::<Keys512, { Keys512::SIZE }, _, _, _, _, _>(
            context,
            (score_rows.clone(), mask_rows.clone()),
            (&mut probabilities, &mut total, running.tile_mut(3)),
            3,
        );
        let partials = {
            // SAFETY: the inverse relabel of the key rows.
            let probabilities = unsafe {
                probabilities.view().reshape::<
                Chip,
                Cluster<KvHeads>,
                Slice<KvHeads, Groups>,
                m![{ Symbol<Self> }, Rows % 8, { Panels<Half> }, Cache],
            >()
            };
            let mut partials = history::Partials::<KvHeads, Groups, Head, Half, Self>::new();
            let first = source.value(context, 0);
            let second = source.value(context, 1);
            history::weigh::<Half, _, _, _, _>(context, &probabilities, &first, &mut partials, 0);
            let third = source.value(context, 2);
            tail_weigh::<Tail3, { Tail3::SIZE }, _, _, _>(
                context,
                &probabilities,
                &second,
                &mut partials,
                1,
            );
            let fourth = source.value(context, 3);
            tail_weigh::<Tail2, { Tail2::SIZE }, _, _, _>(
                context,
                &probabilities,
                &third,
                &mut partials,
                2,
            );
            tail_weigh::<SingleTile, { SingleTile::SIZE }, _, _, _>(
                context,
                &probabilities,
                &fourth,
                &mut partials,
                3,
            );
            partials
        };
        state::seed_prefix::<Span128, 1, _, _, _, _, _, _>(
            context,
            &mut *carry,
            &partials,
            &total,
            0,
        );
        state::seed_prefix::<Span256, 2, _, _, _, _, _, _>(
            context,
            &mut *carry,
            &partials,
            &total,
            1,
        );
        state::seed_prefix::<Span384, 3, _, _, _, _, _, _>(
            context,
            &mut *carry,
            &partials,
            &total,
            2,
        );
        state::seed_prefix::<Span512, 4, _, _, _, _, _, _>(
            context,
            &mut *carry,
            &partials,
            &total,
            3,
        );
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
        m![{ Symbol<TileGroup> } # (All / Rows), Rows, KvHeads, Groups, Head],
    > {
        // SAFETY: the group's tiles are four contiguous 128-row query panels from any row.
        unsafe {
            query
                .view()
                .tile::<m![All], 512, m![All = 512 # All, KvHeads, Groups, Head]>(row).reshape::<Chip, m![{ Symbol<TileGroup> } # (All / Rows), Rows, KvHeads, Groups, Head]>()
        }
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
        Dm::<_, _, _, _>::reshape(diagonal(context, input))
    }
    fn to_dm<All: AxisName>(
        context: &mut Device,
        query: &HbmTensor<bf16, Chip, m![All, KvHeads, Groups, Head]>,
        row: usize,
    ) -> history::Group<KvHeads, Groups, Head, Self> {
        // SAFETY: the tile is one contiguous 128-row query panel.
        let query = unsafe {
            query
                .view()
                .tile::<m![All], 128, m![All = 128 # All, KvHeads, Groups, Head]>(row)
                .reshape::<Chip, m![Rows # All, KvHeads, Groups, Head]>()
        };
        let in_dm = contramap::<
            DmTensor<bf16, Chip, Cluster<KvHeads>, Slice<KvHeads, Groups>, m![Rows % 8, Head]>,
            { Transport::Tdma },
            (),
            _,
        >(context, query);
        Dm::<_, _, _, _>::reshape(in_dm)
    }
    fn scores(
        attention: &Attention<KvHeads, Groups, Head>,
        context: &mut Device,
        source: (
            &mut impl Source<KvHeads, Groups, Head, Self::Fresh>,
            fresh::Keys<KvHeads, Groups, Head>,
        ),
        queries: &impl QueryTiles<KvHeads, Groups, Head>,
    ) -> history::PanelScores<KvHeads, Groups, Self::Fresh, Self> {
        let (source, first) = source;
        let mut scores = history::PanelScores::<KvHeads, Groups, Narrow, Self>::new();
        score_block::<Narrow, _, _, _, _, _, _>(
            context,
            attention,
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
        source: &mut impl Source<KvHeads, Groups, Head, Self::Fresh>,
        (carry, running): (
            &mut impl state::Tiles<KvHeads, Groups, Head>,
            &mut impl state::Tiles<KvHeads, Groups, Head>,
        ),
    ) {
        let (score_rows, mask_rows) = (
            Dm::<
                Chip,
                Cluster<KvHeads>,
                Slice<KvHeads, Groups>,
                m![{ Symbol<Self> }, Rows % 8, { Keys<Narrow> }],
            >::view_as(scores.view()),
            Dm::<
                Chip,
                Cluster<KvHeads>,
                Slice<KvHeads, Groups>,
                m![{ Symbol<Self> }, Rows % 8, { Keys<Narrow> }],
            >::view_as(mask.view()),
        );
        let mut masked = DmTensor::<
            f32,
            Chip,
            Cluster<KvHeads>,
            Slice<KvHeads, Groups>,
            m![{ Symbol<Self> }, Rows % 8, { Keys<Narrow> }],
        >::new();
        let mut probabilities = history::Keyed::<KvHeads, Groups, Narrow, Self>::new();
        let mut total = state::Running::<KvHeads, Groups, Self>::new();
        #[unroll]
        for t in 0..Self::SIZE {
            panel::mask(
                context,
                (score_rows.clone(), mask_rows.clone()),
                &mut masked,
                t,
            );
            let top = panel::maximum::<Cache, _, _, _>(context, masked
                    .view()
                    .tile::<
                        m![{ Symbol<Self> }],
                        1,
                        m![{ TileOf<Self> }, Rows % 8, { Symbol<Cache> }],
                    >(t));
            panel::exponentiate(
                context,
                (masked.view(), &top),
                (&mut probabilities, &mut total),
                t,
            );
            let lse = running.tile_mut(t);
            panel::log_sum_exp(
                context,
                (
                    total
                        .view()
                        .tile::<m![{ Symbol<Self> }], 1, TileStatistic<Self>>(t),
                    &top,
                ),
                lse,
            );
        }
        let partials = weigh_block::<Narrow, _, _, _, _, _>(
            context,
            |context: &mut Device, s| source.value(context, s),
            &probabilities,
        );
        state::seed(context, carry, &partials, &total);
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
        let query = queries
            .view()
            .tile::<m![{ Symbol<Self> }], 1, TileRows<Head, Self>>(0);
        let within = record.within();
        for r in 0..within.count() {
            let j = within.start() + r;
            let key = fresh::load_keys::<KvHeads, Groups, Head, _>(
                context,
                Cache::rows(input.key, input.start + j * 128),
            );
            let mut scores = Scores::<KvHeads, Groups>::new();
            fresh::fresh_scores(
                context,
                input.attention,
                query.clone(),
                &key,
                scores.view_mut(),
            );
            let (probabilities, lse) = panel::normalize(context, scores.view());
            let value = fresh::load_values::<KvHeads, Groups, Head, _>(
                context,
                Cache::rows(input.value, input.start + j * 128),
            );
            let partial = panel::weight(context, probabilities.view(), &value);
            state::merge(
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
type TileRows<Head, T> = m![{ TileOf<T> }, Rows % 8, Head];
type TileRowSlot<Head, T> = m![{ TileSlot<T> }, Rows % 8, Head];
type TileStatistic<T> = m![{ TileOf<T> }, Rows % 8, 1 # 8];
type TileStatisticSlot<T> = m![{ TileSlot<T> }, Rows % 8, 1 # 8];
type CachePanel<KvHeads, Head> = HbmTensor<bf16, Chip, m![Cache, KvHeads, Head]>;
type Cluster<KvHeads> = m![KvHeads / 4];
/// A slice's KV head of its cluster's four, its query group of four, and its eight rows of a tile;
/// fewer query groups leave the slices of the absent ones empty.
type Slice<KvHeads, Groups> = m![KvHeads % 4, Groups # 4, Rows / 8];
type Scalar<KvHeads, Groups> =
    VrfTensor<f32, Chip, Cluster<KvHeads>, Slice<KvHeads, Groups>, m![Rows % 8, 1 # 8]>;
type Local<KvHeads, Groups> =
    DmTensor<f32, Chip, Cluster<KvHeads>, Slice<KvHeads, Groups>, m![Rows % 8, 1 # 8]>;
/// One tile's scaled scores over a 128-key panel, in F32 until their exponents.
type Scores<KvHeads, Groups> =
    DmTensor<f32, Chip, Cluster<KvHeads>, Slice<KvHeads, Groups>, m![Rows % 8, Cache]>;
type Partial<KvHeads, Groups, Head> =
    DmTensor<f32, Chip, Cluster<KvHeads>, Slice<KvHeads, Groups>, m![Rows % 8, Head]>;
pub(crate) type Table<W> = HbmTensor<i32, Chip, m![{ Symbol<Chunks<W>> }, Cache / Block]>;

pub(crate) type Causal = HbmTensor<i8, Chip, m![Cache, Cache]>;
type GroupMask<KvHeads, Groups, Head, T> = DmTensor<
    i8,
    Chip,
    Cluster<KvHeads>,
    Slice<KvHeads, Groups>,
    m![{ Symbol<T> }, Rows % 8, { Panels<<T as Group<KvHeads, Groups, Head>>::Fresh> }, Cache],
>;

pub(crate) struct Input<
    'a,
    KvHeads: AxisName,
    Groups: AxisName,
    Head: AxisName,
    All: AxisName,
    W: AxisName,
> {
    pub attention: &'a Attention<KvHeads, Groups, Head>,
    pub query: &'a HbmTensor<bf16, Chip, m![All, KvHeads, Groups, Head]>,
    pub key: &'a HbmTensor<bf16, Chip, m![All, KvHeads, Head]>,
    pub value: &'a HbmTensor<bf16, Chip, m![All, KvHeads, Head]>,
    pub start: usize,
    pub causal: &'a Causal,
    pub table: &'a Table<W>,
    /// The history key count as the history gathers read it.
    pub history: &'a Value,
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
    Rows % 8, { E }];
type HalfSlot<E> = m![{ Symbol<Halves> } = 1 #{!} ({ Symbol<Halves> }), { Symbol<TileGroup> },
    Rows % 8, { E }];

/// A group's queries.
trait QueryTiles<KvHeads: AxisName, Groups: AxisName, Head: AxisName> {
    type Group: M;
    type From<R: AxisName>: M;
    fn group(
        &self,
    ) -> DmTensorView<'_, bf16, Chip, Cluster<KvHeads>, Slice<KvHeads, Groups>, Self::Group>;
    /// Tiles `s..s + N` as a run of `R`, `N` = `R::SIZE`.
    fn from<R: AxisName, const N: usize>(
        &self,
        s: usize,
    ) -> DmTensorView<'_, bf16, Chip, Cluster<KvHeads>, Slice<KvHeads, Groups>, Self::From<R>>;
}
impl<KvHeads: AxisName, Groups: AxisName, Head: AxisName, T: AxisName>
    QueryTiles<KvHeads, Groups, Head> for history::Group<KvHeads, Groups, Head, T>
{
    type Group = m![{ Symbol<T> }, Rows % 8, Head];
    type From<R: AxisName> = m![{ Symbol<R> } # ({ Symbol<T> }), Rows % 8, Head];
    fn group(
        &self,
    ) -> DmTensorView<'_, bf16, Chip, Cluster<KvHeads>, Slice<KvHeads, Groups>, Self::Group> {
        self.view()
    }
    fn from<R: AxisName, const N: usize>(
        &self,
        s: usize,
    ) -> DmTensorView<'_, bf16, Chip, Cluster<KvHeads>, Slice<KvHeads, Groups>, Self::From<R>> {
        // SAFETY: the tiles from `s` keep their positions in the group's footprint.
        unsafe {
            self.view()
            .tile::<
                m![{ Symbol<T> }],
                N,
                m![{ Symbol<T> } = { N } # ({ Symbol<T> }), Rows % 8, Head],
            >(s).reshape()
        }
    }
}

impl Cache {
    /// The 128 fresh key or value rows from `row` as one cache panel.
    fn rows<KvHeads: AxisName, Head: AxisName, All: AxisName>(
        tensor: &HbmTensor<bf16, Chip, m![All, KvHeads, Head]>,
        row: usize,
    ) -> HbmTensorView<'_, bf16, Chip, m![Cache # All, KvHeads, Head]> {
        // SAFETY: the row relabel keeps the batch padding and every live row coordinate.
        unsafe {
            tensor
                .view()
                .tile::<m![All], 128, m![All = 128 # All, KvHeads, Head]>(row)
                .reshape::<Chip, m![Cache # All, KvHeads, Head]>()
        }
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
trait Source<KvHeads: AxisName, Groups: AxisName, Head: AxisName, P: Panel> {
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
    Source<KvHeads, Groups, Head, P> for Load<'_, '_, KvHeads, Groups, Head, All, W, P>
{
    fn key(&mut self, context: &mut Device, s: usize) -> fresh::Keys<KvHeads, Groups, Head> {
        let staged = contramap::<
            DmTensor<bf16, Chip, Cluster<KvHeads>, fresh::KeyStage<KvHeads>, m![Cache % 2, Head]>,
            { Transport::Tdma },
            (),
            _,
        >(context, Cache::rows(self.input.key, self.start + s * 128));
        fresh::switch_keys(
            context,
            staged.view(),
            self.kept
                .0
                .0
                .view_mut()
                .tile::<Panels<Wide>, 1, m![{ KeptSlot<Wide> }, Cache % 8, Head % 32]>(
                    self.kept.1 + s,
                ),
        );
        Reuse::<KvHeads, Head, P>(&*self.kept.0, self.kept.1, PhantomData).key(context, s)
    }
    fn value(&mut self, context: &mut Device, s: usize) -> fresh::Values<KvHeads, Groups, Head> {
        let values = Cache::rows(self.input.value, self.start + s * 128);
        let mut staged = fresh::Staged::<KvHeads, Head>::new();
        fresh::stage_values(context, values.clone(), staged.view_mut());
        // Rows past the chunk's last may hold any bits, and a key's zero probability times NaN is
        // NaN; only the chunk's last tile holds such rows.
        for _ in 0..self.record.cut(self.tile + s) {
            fresh::stage_cut(
                context,
                (values.clone(), (self.input.causal, self.record.last())),
                staged.view_mut(),
            );
        }
        fresh::transpose_values(
            context,
            staged.view(),
            self.kept
                .0
                .1
                .view_mut()
                .tile::<Panels<Wide>, 1, m![{ KeptSlot<Wide> }, Head % 16, Cache % 16]>(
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
impl<KvHeads: AxisName, Groups: AxisName, Head: AxisName, P: Panel> Source<KvHeads, Groups, Head, P>
    for Reuse<'_, KvHeads, Head, P>
{
    fn key(&mut self, context: &mut Device, s: usize) -> fresh::Keys<KvHeads, Groups, Head> {
        fresh::register_keys::<Groups, _, _, _>(
            context,
            self.0
                .0
                .view()
                .tile::<Panels<Wide>, 1, m![{ KeptPanel<Wide> }, Cache % 8, Head % 32]>(self.1 + s),
        )
    }
    fn value(&mut self, context: &mut Device, s: usize) -> fresh::Values<KvHeads, Groups, Head> {
        fresh::register_values::<Groups, _, _, _>(
            context,
            self.0
                .1
                .view()
                .tile::<Panels<Wide>, 1, m![{ KeptPanel<Wide> }, Head % 16, Cache % 16]>(
                    self.1 + s,
                ),
        )
    }
}

/// Panel `s`'s scaled scores of a four-tile group's `R` tiles from `s` on, the tiles that see it;
/// `N` is `R`'s size.
fn tail_score<
    R: AxisName,
    const N: usize,
    KvHeads: AxisName,
    Groups: AxisName,
    Head: AxisName,
    Q: QueryTiles<KvHeads, Groups, Head>,
>(
    context: &mut Device,
    attention: &Attention<KvHeads, Groups, Head>,
    queries: &Q,
    key: &fresh::Keys<KvHeads, Groups, Head>,
    scores: &mut history::PanelScores<KvHeads, Groups, Half, TileGroup>,
    s: usize,
) {
    history::score_tiles::<R, _, _, _, _, _>(
        context,
        attention,
        queries.from::<R, N>(s),
        key,
        // SAFETY: `R` names the `N` tiles the window holds.
        unsafe {
            scores.view_mut()
                    .tile::<Panels<Half>, 1,
                        m![{ Symbol<TileGroup> }, Rows % 8, { KeptSlot<Half> }, Cache]>(s)
                    .tile::<m![{ Symbol<TileGroup> }], N,
                        m![{ Symbol<TileGroup> } = { N } #{!} ({ Symbol<TileGroup> }),
                            Rows % 8, { KeptSlot<Half> }, Cache]>(s).reshape::<Chip, Cluster<KvHeads>, Slice<KvHeads, Groups>,
                        m![{ Symbol<R> } #{!} ({ Symbol<TileGroup> }), Rows % 8,
                            { KeptSlot<Half> }, Cache]>()
        },
    );
}

/// Panel `s`'s probabilities times its values for a four-tile group's `R` tiles from `s` on, the
/// tiles that see it; `N` is `R`'s size.
fn tail_weigh<R: AxisName, const N: usize, KvHeads: AxisName, Groups: AxisName, Head: AxisName>(
    context: &mut Device,
    probabilities: &DmTensorView<
        '_,
        bf16,
        Chip,
        Cluster<KvHeads>,
        Slice<KvHeads, Groups>,
        m![{ Symbol<TileGroup> }, Rows % 8, { Panels<Half> }, Cache],
    >,
    value: &fresh::Values<KvHeads, Groups, Head>,
    partials: &mut history::Partials<KvHeads, Groups, Head, Half, TileGroup>,
    s: usize,
) {
    history::weigh_tiles::<R, _, _, _, _, _>(
        context,
        // SAFETY: `R` names the `N` tiles the window holds.
        unsafe {
            probabilities.clone()
                    .tile::<Panels<Half>, 1,
                        m![{ Symbol<TileGroup> }, Rows % 8, { KeptPanel<Half> }, Cache]>(s)
                    .tile::<m![{ Symbol<TileGroup> }], N,
                        m![{ Symbol<TileGroup> } = { N } # ({ Symbol<TileGroup> }),
                            Rows % 8, { KeptPanel<Half> }, Cache]>(s).reshape::<Chip, Cluster<KvHeads>, Slice<KvHeads, Groups>,
                        m![{ Symbol<R> } # ({ Symbol<TileGroup> }), Rows % 8,
                            { KeptPanel<Half> }, Cache]>()
        },
        value,
        // SAFETY: as the probabilities, to write.
        unsafe {
            partials.view_mut()
                    .tile::<Panels<Half>, 1,
                        m![{ Symbol<TileGroup> }, { KeptSlot<Half> }, Rows % 8, Head]>(s)
                    .tile::<m![{ Symbol<TileGroup> }], N,
                        m![{ Symbol<TileGroup> } = { N } #{!} ({ Symbol<TileGroup> }),
                            { KeptSlot<Half> }, Rows % 8, Head]>(s).reshape::<Chip, Cluster<KvHeads>, Slice<KvHeads, Groups>,
                        m![{ Symbol<R> } #{!} ({ Symbol<TileGroup> }), { KeptSlot<Half> },
                            Rows % 8, Head]>()
        },
    );
}

/// The causal tile of a query tile over its own keys, written for every query head.
fn diagonal<KvHeads: AxisName, Groups: AxisName, Head: AxisName, All: AxisName, W: AxisName>(
    context: &mut Device,
    input: &Input<'_, KvHeads, Groups, Head, All, W>,
) -> DmTensor<i8, Chip, Cluster<KvHeads>, Slice<KvHeads, Groups>, m![Rows % 8, Cache]> {
    // SAFETY: the two row axes have the same contiguous 128-element order.
    contramap::<
        DmTensor<i8, Chip, Cluster<KvHeads>, Slice<KvHeads, Groups>, m![Rows % 8, Cache]>,
        { Transport::Tdma },
        (),
        _,
    >(context, unsafe {
        input.causal.view().reshape::<Chip, m![Rows, Cache]>()
    })
}

/// Attends a chunk's query records over its fresh keys, not their pool slots, and the pool's
/// history, pairs to single tiles; with `keeps` 1 the one-guest record runs `boundary`.
pub(super) fn attend<
    KvHeads: AxisName,
    Groups: AxisName,
    Head: AxisName,
    All: AxisName,
    Sequences: AxisName,
    W: AxisName,
    H,
    S,
>(
    context: &mut Device,
    (input, epoch): (
        Input<'_, KvHeads, Groups, Head, All, W>,
        &Epoch<'_, Sequences, W>,
    ),
    pool: (&Gather, Layer<&Blocks<KvHeads, Head>>),
    output: &mut Output<KvHeads, Groups, Head, All>,
    ((boundary, state), keeps): ((&H, &mut S), usize),
) where
    H: for<'s> Module<&'s mut S, Output = ()>,
{
    let runs = epoch.runs();
    let mut last_key = CachePanel::<KvHeads, Head>::new();
    let mut last_value = CachePanel::<KvHeads, Head>::new();
    let partial = runs.partial();
    for _ in 0..partial.count() {
        let p = partial.start();
        // SAFETY: one immutable run of the table's entries, read in place.
        let entries: HbmTensor<i32, Chip, m![Cache / Block]> = unsafe {
            input
                    .table
                    .view()
                    .tile::<m![{ Symbol<Chunks<W>> }], 1,
                        m![{ Symbol<Chunks<W>> } = 1 # ({ Symbol<Chunks<W>> }), Cache / Block]>(p)
                    .alias()
        };
        let (key, value) = history::last_panel(context, (pool, &entries, input.history), p);
        (last_key, last_value) =
            history::clean(context, (&key, &value), (input.slots, input.lanes, p));
    }
    let committed = (runs, (&last_key, &last_value));
    // Pairs cover whole chunks with or without history: a pair stores its tiles after both
    // groups, so the second group's loads do not queue behind the first group's stores.
    const { assert!(All::SIZE >= TilePair::SIZE * Rows::SIZE) };
    for r in 0..runs.records::<TilePair>() {
        attend_pairs(
            context,
            &input,
            (pool, &mut *output),
            (committed, epoch.record::<TilePair>(r)),
            ((boundary, &mut *state), keeps),
        );
    }
    // A chunk holds two groups, or one and its remainder tiles, so the block before any of them
    // is the first group's own fresh panels: each record keeps its fill layouts beside them.
    const _: () = assert!(Query::SIZE <= 2 * TileGroup::SIZE * Rows::SIZE);
    let mut kept: Kept<KvHeads, Head> = (DmTensor::new(), DmTensor::new());
    for r in 0..runs.records::<TileGroup>() {
        grouped::<TileGroup, _, _, _, _, _, _, _>(
            context,
            &input,
            (pool, &mut *output),
            committed,
            epoch.record::<TileGroup>(r),
            ((boundary, &mut *state), keeps),
            (&mut kept, r * TileGroup::SIZE),
        );
    }
    for r in 0..runs.records::<SingleTile>() {
        grouped::<SingleTile, _, _, _, _, _, _, _>(
            context,
            &input,
            (pool, &mut *output),
            committed,
            epoch.record::<SingleTile>(r),
            ((boundary, &mut *state), keeps),
            (&mut kept, TileGroup::SIZE + r),
        );
    }
}

/// Attends `T` consecutive query tiles from the record's first: each tile's fresh keys, then every
/// history block and full panel once for all of them, then the partial last panel per tile.
fn grouped<
    T: Group<KvHeads, Groups, Head>,
    KvHeads: AxisName,
    Groups: AxisName,
    Head: AxisName,
    All: AxisName,
    W: AxisName,
    H,
    S,
>(
    context: &mut Device,
    input: &Input<'_, KvHeads, Groups, Head, All, W>,
    (pool, output): (
        (&Gather, Layer<&Blocks<KvHeads, Head>>),
        &mut Output<KvHeads, Groups, Head, All>,
    ),
    (runs, last): Committed<'_, KvHeads, Head, W>,
    record: Record,
    boundary: ((&H, &mut S), usize),
    (kept, slot): (&mut Kept<KvHeads, Head>, usize),
) where
    H: for<'s> Module<&'s mut S, Output = ()>,
{
    let first = record.first();
    let mut source = Load::<_, _, _, _, _, T::Fresh> {
        input,
        start: input.start + first * 128,
        kept: (&mut *kept, slot),
        block: PhantomData,
        record,
        tile: 0,
    };
    // The first key panel loads ahead of the queries, so its fill runs under their copy.
    let key = source.key(context, 0);
    let queries = T::to_dm::<All>(context, input.query, input.start + first * 128);
    let mut carry = state::Carry::<KvHeads, Groups, Head, T>::new();
    let mut running = state::Running::<KvHeads, Groups, T>::new();
    let (boundary, keeps) = boundary;
    causal_block::<_, _, _, T, _, _, _, _>(
        context,
        input,
        (key, &mut source),
        &queries,
        (&mut carry, &mut running),
        (|| record.guest(), boundary, keeps),
    );
    // At most one block precedes a group's tiles: the previous group's panels.
    for _ in 0..record.preceding() {
        preceding::<Half, T, _, _, _, _, _, _, _>(
            context,
            input.attention,
            &mut Reuse::<KvHeads, Head, _>(&*kept, 0, PhantomData),
            &queries,
            (&mut carry, &mut running),
        );
    }
    T::within::<All, W>(context, input, record, &queries, (&mut carry, &mut running));
    let double = runs.double();
    for b in 0..double.count() {
        history::fold_block::<Double, _, _, _, _, _>(
            context,
            input.attention,
            (input.table, pool),
            double.start() + b,
            &queries,
            (&mut carry, &mut running),
        );
    }
    fold_history(
        context,
        input,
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
            m![Rows % 8, Head],
        > = map(
            context,
            Map::<DmTensor<bf16, _, _, _, _>>::cast(),
            carry
                .view()
                .tile::<m![{ Symbol<T> }], 1, TileRows<Head, T>>(i),
        );
        let tile: DmTensorView<
            '_,
            bf16,
            Chip,
            Cluster<KvHeads>,
            Slice<KvHeads, Groups>,
            m![{ Symbol<SingleTile> }, Rows % 8, Head],
        > = Dm::<_, _, _, _>::view_as(attended.view());
        let row = input.start + (first + i) * 128;
        // SAFETY: whole tiles of consecutive rows, renamed in order.
        contramap::<_, { Transport::Tdma }, (), _>(
            context,
            (tile, unsafe {
                output
                    .view_mut()
                    .tile::<m![All], 128, m![All = 128 #{!} All, KvHeads, Groups, Head]>(row)
                    .reshape::<Chip, m![
                        { Symbol<SingleTile> } #{!} (All / Rows),
                        Rows,
                        KvHeads,
                        Groups,
                        Head
                    ]>()
            }),
        );
    }
}

/// A pair's record's two tile groups, each history block (at most 1024 keys: no pair owner holds
/// a 2048-key block) read once for both; with `keeps` 1 group 0 runs `boundary` `guest` times.
fn attend_pairs<
    KvHeads: AxisName,
    Groups: AxisName,
    Head: AxisName,
    All: AxisName,
    W: AxisName,
    H,
    S,
>(
    context: &mut Device,
    input: &Input<'_, KvHeads, Groups, Head, All, W>,
    (pool, output): (
        (&Gather, Layer<&Blocks<KvHeads, Head>>),
        &mut Output<KvHeads, Groups, Head, All>,
    ),
    ((runs, last), record): (Committed<'_, KvHeads, Head, W>, Record),
    (boundary, keeps): ((&H, &mut S), usize),
) where
    H: for<'s> Module<&'s mut S, Output = ()>,
{
    let row = input.start + record.first() * 128;
    let (queries, mut carry, mut running) =
        wide_causal::attend_pair_fresh(&mut *context, input, row, record);
    for _ in 0..keeps {
        for _ in 0..record.guest() {
            Module::forward(boundary.0, &mut *context, &mut *boundary.1);
        }
    }
    for _ in 0..runs.early().count() {
        let early = history::gathered_prefix::<Wide, _, _, _>(
            context,
            (input.table, pool, input.history),
            0,
        );
        history::fold_wide(
            context,
            input.attention,
            &early,
            &queries,
            (&mut carry, &mut running),
        );
    }
    fold_history(
        context,
        input,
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
        m![{ Symbol<TilePair> }, Rows % 8, Head],
    > = map(
        context,
        Map::<DmTensor<bf16, _, _, _, _>>::cast(),
        carry.view(),
    );
    let row = input.start + record.first() * 128;
    // SAFETY: whole tiles of consecutive rows, renamed in order.
    contramap::<_, { Transport::Tdma }, (), _>(
        context,
        (attended.view(), unsafe {
            output
                    .view_mut()
                    .tile::<m![All], 1024, m![All = 1024 #{!} All, KvHeads, Groups, Head]>(row).reshape::<Chip,
                        m![{ Symbol<TilePair> } #{!} (All / Rows), Rows, KvHeads, Groups, Head]>()
        }),
    );
}

/// Folds the run `wide` of 1024-key blocks, then the chunk's 512-key block and full 128-key panels,
/// into all `T` query tiles at once, then the partial last panel into each tile.
fn fold_history<
    KvHeads: AxisName,
    Groups: AxisName,
    Head: AxisName,
    T: AxisName,
    All: AxisName,
    W: AxisName,
>(
    context: &mut Device,
    input: &Input<'_, KvHeads, Groups, Head, All, W>,
    pool: (&Gather, Layer<&Blocks<KvHeads, Head>>),
    (wide, (runs, last)): (Run, Committed<'_, KvHeads, Head, W>),
    (queries, carry, running): (
        &history::Group<KvHeads, Groups, Head, T>,
        &mut state::Carry<KvHeads, Groups, Head, T>,
        &mut state::Running<KvHeads, Groups, T>,
    ),
) {
    let blocks = (input.table, pool);
    for b in 0..wide.count() {
        let block = history::gathered::<Wide, _, _, _>(context, blocks, wide.start() + b);
        history::fold_wide(
            context,
            input.attention,
            &block,
            queries,
            (&mut *carry, &mut *running),
        );
    }
    let half = runs.half();
    for b in 0..half.count() {
        history::fold_block::<Half, _, _, _, _, _>(
            context,
            input.attention,
            blocks,
            half.start() + b,
            queries,
            (&mut *carry, &mut *running),
        );
    }
    let narrow = runs.narrow();
    for r in 0..narrow.count() {
        history::fold_block::<Narrow, _, _, _, _, _>(
            context,
            input.attention,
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
        let key = fresh::load_keys::<KvHeads, Groups, Head, _>(context, last.0.view());
        let mask = history::last_keys::<KvHeads, Groups, _>(
            context,
            input.lanes,
            input.slots,
            partial.start(),
        );
        let value = fresh::load_values::<KvHeads, Groups, Head, _>(context, last.1.view());
        #[unroll]
        for i in 0..T::SIZE {
            let query = queries
                .view()
                .tile::<m![{ Symbol<T> }], 1, TileRows<Head, T>>(i);
            let mut scores = Scores::<KvHeads, Groups>::new();
            fresh::fresh_scores(context, input.attention, query, &key, scores.view_mut());
            let scores = history::mask_scores(context, &scores, &mask);
            let (probabilities, lse) = panel::normalize(context, scores.view());
            let partial = panel::weight(context, probabilities.view(), &value);
            state::merge(
                context,
                (&mut *carry, &mut *running, i),
                (partial.view(), lse.view()),
            );
        }
    }
}

/// Folds a block of `P::Span` fresh panels, all before the group's first row, into every tile of
/// the group as one unmasked block.
fn preceding<
    P: Panel,
    T: AxisName,
    KvHeads: AxisName,
    Groups: AxisName,
    Head: AxisName,
    S: Source<KvHeads, Groups, Head, P>,
    Q: QueryTiles<KvHeads, Groups, Head>,
    C: state::Tiles<KvHeads, Groups, Head>,
    R: state::Tiles<KvHeads, Groups, Head>,
>(
    context: &mut Device,
    attention: &Attention<KvHeads, Groups, Head>,
    source: &mut S,
    queries: &Q,
    (carry, running): (&mut C, &mut R),
) {
    let key = source.key(context, 0);
    let mut scores = history::PanelScores::<KvHeads, Groups, P, T>::new();
    score_block::<P, _, _, _, _, _, _>(
        context,
        attention,
        (key, |context: &mut Device, s| source.key(context, s), 0),
        queries,
        &mut scores,
    );
    // SAFETY: the panel axis is outer to Cache, so each row keeps every key in its block order.
    let score_rows = unsafe {
        scores.view().reshape::<
        Chip,
        Cluster<KvHeads>,
        Slice<KvHeads, Groups>,
        m![{ Symbol<T> }, Rows % 8, { Keys<P> }],
    >()
    };
    let mut probabilities = history::Keyed::<KvHeads, Groups, P, T>::new();
    let mut total = state::Running::<KvHeads, Groups, T>::new();
    #[unroll]
    for t in 0..T::SIZE {
        let top = state::operand(context, running.tile(t));
        panel::exponentiate(
            context,
            (score_rows.clone(), &top),
            (&mut probabilities, &mut total),
            t,
        );
    }
    let partials = weigh_block::<P, _, _, _, _, _>(
        context,
        |context: &mut Device, s| source.value(context, s),
        &probabilities,
    );
    state::absorb(context, (carry, running), &partials, &total);
}

/// The scaled scores of a block's `P::Span` panels for every tile of the group, into `scores`:
/// one fill of the source's panels from `first`, the first already made, and one contraction per
/// panel.
fn score_block<
    P: Panel,
    KvHeads: AxisName,
    Groups: AxisName,
    Head: AxisName,
    T: AxisName,
    F: FnMut(&mut Device, usize) -> fresh::Keys<KvHeads, Groups, Head>,
    Q: QueryTiles<KvHeads, Groups, Head>,
>(
    context: &mut Device,
    attention: &Attention<KvHeads, Groups, Head>,
    (mut key, mut fill, first): (fresh::Keys<KvHeads, Groups, Head>, F, usize),
    queries: &Q,
    scores: &mut history::PanelScores<KvHeads, Groups, P, T>,
) {
    #[unroll]
    for s in 1..P::Span::SIZE {
        let next = fill(context, first + s);
        history::score::<P, _, _, _, _, _>(
            context,
            attention,
            queries.group(),
            &key,
            &mut *scores,
            s - 1,
        );
        key = next;
    }
    history::score::<P, _, _, _, _, _>(
        context,
        attention,
        queries.group(),
        &key,
        scores,
        P::Span::SIZE - 1,
    );
}

/// Each tile's per-panel weighted values of a block's panels under the block's probabilities:
/// one value fill and one contraction per panel.
fn weigh_block<
    P: Panel,
    KvHeads: AxisName,
    Groups: AxisName,
    Head: AxisName,
    T: AxisName,
    F: FnMut(&mut Device, usize) -> fresh::Values<KvHeads, Groups, Head>,
>(
    context: &mut Device,
    mut fill: F,
    probabilities: &history::Keyed<KvHeads, Groups, P, T>,
) -> history::Partials<KvHeads, Groups, Head, P, T> {
    // SAFETY: the inverse relabel of the key rows.
    let probabilities = unsafe {
        probabilities.view().reshape::<
        Chip,
        Cluster<KvHeads>,
        Slice<KvHeads, Groups>,
        m![{ Symbol<T> }, Rows % 8, { Panels<P> }, Cache],
    >()
    };
    let mut partials = history::Partials::<KvHeads, Groups, Head, P, T>::new();
    let mut value = fill(context, 0);
    #[unroll]
    for s in 1..P::Span::SIZE {
        let next = fill(context, s);
        history::weigh::<P, _, _, _, _>(context, &probabilities, &value, &mut partials, s - 1);
        value = next;
    }
    history::weigh::<P, _, _, _, _>(
        context,
        &probabilities,
        &value,
        &mut partials,
        P::Span::SIZE - 1,
    );
    partials
}

#[cfg(test)]
mod tests {
    use super::super::chunks::{self, Words};
    use super::*;
    use crate::tensor::cache::{Blocks, Layer};
    use crate::tensor::live::{Rows, tests::count};
    use crate::tests::DEVICE;
    use furiosa_opt_std::runtime::launch;
    axes![KvHeads = 8, Groups = 4, Pairs = 2, Head = 128, Windows = 80];
    type FixtureRows = Rows<1024>;
    type Sequences = Rows<1>;
    type Queries<G> = HbmTensor<bf16, Chip, m![Query, KvHeads, G, Head]>;
    type Fresh = HbmTensor<bf16, Chip, m![FixtureRows, KvHeads, Head]>;
    type Output<G> = HbmTensor<bf16, Chip, m![FixtureRows, KvHeads, G, Head]>;

    #[derive(DeviceSend)]
    struct Chunk<G: AxisName> {
        query: Queries<G>,
        key: Fresh,
        value: Fresh,
        causal: Causal,
        table: Table<Windows>,
        h: Value,
        work: HbmTensor<i32, Chip, m![{ Symbol<Words<Sequences, Windows>> }]>,
        lanes: HbmTensor<i32, Chip, m![Cache]>,
        slots: SlotTable<Windows>,
    }

    #[device(chip = 1)]
    fn attend_chunk<G: AxisName>(
        device: &mut Device,
        chunk: &Chunk<G>,
        blocks: &mut Blocks<KvHeads, Head>,
        output: &mut Output<G>,
    ) {
        // SAFETY: fixture query rows are contiguous and share the same length.
        let query = unsafe {
            chunk
                .query
                .view()
                .reshape::<Chip, m![FixtureRows, KvHeads, G, Head]>()
                .alias()
        };
        // A local: device code cannot read the constant that `&Attention {..}` is promoted to.
        let attention = Attention {
            heads: PhantomData,
            scale: 0.08837890625f32,
        };
        super::attend(
            device,
            (
                Input::<KvHeads, G, Head, FixtureRows, Windows> {
                    attention: &attention,
                    query: &query,
                    key: &chunk.key,
                    value: &chunk.value,
                    start: 0,
                    causal: &chunk.causal,
                    table: &chunk.table,
                    history: &chunk.h,
                    lanes: &chunk.lanes,
                    slots: &chunk.slots,
                },
                &Epoch::new(&chunk.work, 0),
            ),
            (
                &Gather,
                Layer {
                    blocks: &*blocks,
                    entry: 0,
                },
            ),
            output,
            ((&super::super::Idle, &mut ()), 0),
        );
    }

    fn kv(k: usize, head: usize) -> f32 {
        ((k * 3 + head * 5) % 29) as f32 / 32.0 - 0.4375
    }

    fn value(k: usize, head: usize) -> f32 {
        ((k * 7 + head * 3) % 31) as f32 / 16.0 - 0.9375
    }

    /// Exact in bf16, and distinct for every 16-channel run of a head.
    fn scale(channel: usize) -> f32 {
        (1 + channel / 16) as f32 / (8 << (channel % 4)) as f32
    }

    fn query_value(j: usize, head: usize, group: usize) -> f32 {
        ((j + head * 3 + group * 5) % 15) as f32 / 32.0 - 0.21875
    }

    /// The attended rows of a chunk of `q` rows of `G` query groups a KV head, each query `gain`
    /// times `query_value`, over `h` keys of a poisoned, shuffled pool; scratch rows past the
    /// chunk's hold `past`, or else a NaN query and the next key's key and value, and live row
    /// `nan` holds a NaN value.
    async fn attend<G: AxisName>(
        context: &mut Device,
        (q, h, gain): (usize, usize, f32),
        (past, nan): (Option<f32>, Option<usize>),
    ) -> Vec<bf16> {
        let scratch = |row: usize, own: f32, next: f32| {
            bf16::from_f32(if row < q { own } else { past.unwrap_or(next) })
        };
        let blocks = 256;
        let physical = |logical: usize| (logical * 17 + 7) % blocks;
        let mut allocation = Blocks::<KvHeads, Head>::from_buffers([HbmBuffer::alloc(
            &mut *context,
            blocks * Blocks::<KvHeads, Head>::BLOCK_BYTES,
        )
        .unwrap()])
        .unwrap();
        let mut data: Vec<bf16> = (0..blocks * 16 * 2 * 8 * 128)
            .map(|at| bf16::from_f32([f32::NAN, f32::INFINITY, f32::NEG_INFINITY][at % 3]))
            .collect();
        for k in 0..q + h {
            let token = physical(k / 16) * 16 + k % 16;
            for head in 0..8 {
                for channel in 0..128 {
                    let at = (token * 2 * 8 + head) * 128 + channel;
                    data[at] = bf16::from_f32(kv(k, head));
                    data[at + 8 * 128] = bf16::from_f32(value(k, head) * scale(channel));
                }
            }
        }
        allocation
            .write(&mut *context, 0..blocks, data.iter().copied())
            .await
            .unwrap();
        let table: Table<Windows> =
            HostTensor::<i32, m![{ Symbol<Chunks<Windows>> }, Cache / Block]>::from_vec(
                (0..Chunks::<Windows>::SIZE * 8)
                    .map(|i| i32::try_from(physical(i % blocks) * 16 * 2 * 8 * 128 * 2).unwrap()),
            )
            .to_hbm(&mut context.pdma)
            .await
            .expect("host transfer");
        let slots = HostTensor::<i32, m![{ Symbol<Chunks<Windows>> }, Cache]>::from_vec(0..40960)
            .to_hbm(&mut context.pdma)
            .await
            .expect("host transfer");
        let groups = G::SIZE;
        let query: Queries<G> = HostTensor::<bf16, m![Query, KvHeads, G, Head]>::from_vec(
            (0..1024 * 8 * groups * 128).map(|at| {
                let j = at / (8 * groups * 128);
                let own = gain * query_value(j, at / (groups * 128) % 8, at / 128 % groups);
                scratch(j, own, f32::NAN)
            }),
        )
        .to_hbm(&mut context.pdma)
        .await
        .expect("host transfer");
        let lanes: HbmTensor<i32, Chip, m![Cache]> =
            HostTensor::<i32, m![Cache]>::from_vec([i32::try_from(h).unwrap(); 128])
                .to_hbm(&mut context.pdma)
                .await
                .expect("host transfer");
        let mut output: Output<G> =
            HostTensor::<bf16, m![FixtureRows, KvHeads, G, Head]>::from_vec(vec![
                bf16::from_f32(
                    f32::INFINITY
                );
                1024 * 8
                    * groups
                    * 128
            ])
            .to_hbm(&mut context.pdma)
            .await
            .expect("host transfer");
        let fresh: HbmTensor<bf16, Chip, m![FixtureRows, KvHeads, Head]> =
            HostTensor::<bf16, m![FixtureRows, KvHeads, Head]>::from_vec((0..1024 * 8 * 128).map(
                |at| {
                    let (row, head) = (at / (8 * 128), at / 128 % 8);
                    scratch(row, kv(h + row, head), kv(h + row, head))
                },
            ))
            .to_hbm(&mut context.pdma)
            .await
            .expect("host transfer");
        let values: HbmTensor<bf16, Chip, m![FixtureRows, KvHeads, Head]> =
            HostTensor::<bf16, m![FixtureRows, KvHeads, Head]>::from_vec((0..1024 * 8 * 128).map(
                |at| {
                    let (row, head) = (at / (8 * 128), at / 128 % 8);
                    let own = match nan == Some(row) {
                        true => f32::NAN,
                        false => value(h + row, head) * scale(at % 128),
                    };
                    scratch(row, own, own)
                },
            ))
            .to_hbm(&mut context.pdma)
            .await
            .expect("host transfer");
        let causal: Causal = HostTensor::<i8, m![Cache, Cache]>::from_vec(
            (0..128 * 128).map(|at| i8::from(at % 128 > at / 128)),
        )
        .to_hbm(&mut context.pdma)
        .await
        .expect("host transfer");
        let mut packing = chunks::Packing::<Windows>::new::<Sequences>();
        (packing.count, packing.q[0], packing.h[0]) = (1, q as i32, h as i32);
        let [.., (work, _)] = packing.reads().unwrap();
        let chunk = Chunk {
            query,
            key: fresh,
            value: values,
            causal,
            table,
            h: count(h)
                .to_hbm(&mut context.pdma)
                .await
                .expect("host transfer"),
            work: HostTensor::<i32, m![{ Symbol<Words<Sequences, Windows>> }]>::from_vec(work)
                .to_hbm(&mut context.pdma)
                .await
                .expect("host transfer"),
            lanes,
            slots,
        };
        launch(
            attend_chunk,
            (&mut *context, &chunk, &mut allocation, &mut output),
        )
        .await
        .expect("device launch");
        output
            .to_host::<m![FixtureRows, KvHeads, G, Head]>(&mut context.pdma)
            .await
            .expect("host transfer")
            .into_vec()
    }

    /// Scratch rows of NaN or infinities past live rows that end inside a 128-key panel give the
    /// finite outputs zeroed rows give, and a NaN value in the last live row reaches its output.
    #[tokio::test(flavor = "current_thread")]
    async fn ignores_scratch_rows_past_the_live_ones() {
        let _lease = DEVICE.lock().await;
        let mut context = crate::tests::open(attend_chunk.topology());
        ignores_scratch_rows::<Groups>(&mut context).await;
        ignores_scratch_rows::<Pairs>(&mut context).await;
    }

    /// The scratch rows' check at `G` query groups a KV head.
    async fn ignores_scratch_rows<G: AxisName>(context: &mut Device) {
        let cases = [
            (1, 0),
            (127, 130),
            (129, 0),
            (300, 1100),
            (384, 0),
            (613, 2049),
            (1000, 0),
        ];
        let row = 8 * G::SIZE * 128;
        for (q, h) in cases {
            let zeroed = attend::<G>(&mut *context, (q, h, 1.0), (Some(0.0), None)).await;
            let runs = [
                (f32::NAN, None),
                (f32::INFINITY, None),
                (f32::NAN, Some(q - 1)),
            ];
            for (past, nan) in runs {
                let got = attend::<G>(&mut *context, (q, h, 1.0), (Some(past), nan)).await;
                let clean = nan.unwrap_or(q) * row;
                for (at, (got, zeroed)) in got[..clean].iter().zip(&zeroed[..clean]).enumerate() {
                    let (got, zeroed) = (got.to_f32(), zeroed.to_f32());
                    assert!(
                        got.is_finite() && got == zeroed,
                        "{} groups q={q} h={h} past={past} row={}: {got} != {zeroed}",
                        G::SIZE,
                        at / row
                    );
                }
                assert!(
                    got[clean..q * row].iter().all(|got| got.to_f32().is_nan()),
                    "{} groups q={q} h={h}: the last row's NaN value does not reach its output",
                    G::SIZE
                );
            }
        }
    }

    /// A chunk of any tile count attends causally over its own rows and every history block
    /// width (2048, 1024, 512 and 128 keys, a partial panel), below, at and above each width's
    /// edge, the pool holding NaN or infinities past the history and its blocks out of order: at
    /// four query groups a KV head, and at two, whose slices are half empty.
    #[tokio::test(flavor = "current_thread")]
    async fn attends_causally_with_poisoned_padding() {
        let _lease = DEVICE.lock().await;
        let mut context = crate::tests::open(attend_chunk.topology());
        attends_causally::<Groups>(&mut context, 1.0).await;
        attends_causally::<Pairs>(&mut context, 1.0).await;
    }

    /// The same chunks attend as precisely at the scores a trained model's heads reach, tens
    /// rather than the fixture's fractions: queries 32 times larger, scores up to 35.
    #[tokio::test(flavor = "current_thread")]
    async fn attends_causally_at_trained_scores() {
        let _lease = DEVICE.lock().await;
        let mut context = crate::tests::open(attend_chunk.topology());
        attends_causally::<Groups>(&mut context, 32.0).await;
        attends_causally::<Pairs>(&mut context, 32.0).await;
    }

    /// Row `j`'s attended value of `head` and `group` before its channel's scale, its query
    /// `gain` times `query_value`, over `keys` keys, with a stable F32 softmax.
    fn reference(gain: f32, (j, head, group): (usize, usize, usize), keys: usize) -> f32 {
        let score = |k| gain * query_value(j, head, group) * kv(k, head) * 128.0 / 128.0f32.sqrt();
        let scores: Vec<_> = (0..keys).map(score).collect();
        let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let (sum, weighted) =
            scores
                .iter()
                .enumerate()
                .fold((0.0f32, 0.0f32), |(sum, weighted), (k, score)| {
                    let weight = (*score - max).exp();
                    (sum + weight, weighted + weight * value(k, head))
                });
        weighted / sum
    }

    /// The causal check at `G` query groups a KV head, each query `gain` times `query_value`,
    /// against the stable softmax of those F32 scores. Each case prints its largest output error.
    async fn attends_causally<G: AxisName>(context: &mut Device, gain: f32) {
        let cases = [
            (128, 0),
            (256, 0),
            (896, 0),
            (1024, 0),
            (1024, 1024),
            (128, 3000),
            (384, 1100),
            (1024, 2100),
            (2, 2048),
            (129, 127),
            (257, 513),
            (513, 1023),
            (641, 1024),
            (769, 2047),
            (897, 128),
            (1023, 2049),
        ];
        let mut failures = Vec::new();
        for (q, h) in cases {
            let got = attend::<G>(&mut *context, (q, h, gain), (None, None)).await;
            let mut max_error = 0.0f32;
            for j in 0..q {
                for head in 0..8 {
                    for group in 0..G::SIZE {
                        let attended = reference(gain, (j, head, group), h + j + 1);
                        for channel in 0..128 {
                            let expected = attended * scale(channel);
                            let at = ((j * 8 + head) * G::SIZE + group) * 128 + channel;
                            let actual = got[at].to_f32();
                            assert!(
                                actual.is_finite(),
                                "{} groups q={q} h={h} row={j} head={head} group={group} channel={channel}",
                                G::SIZE
                            );
                            let error = (actual - expected).abs();
                            max_error = max_error.max(error);
                            if error > 0.004 && failures.len() < 8 {
                                failures.push(format!(
                                    "{} groups gain={gain} q={q} h={h} row={j} \
                                     head={head} group={group} channel={channel}: \
                                     actual={actual} f32_reference={expected}",
                                    G::SIZE,
                                ));
                            }
                        }
                    }
                }
            }
            println!(
                "{} groups gain={gain} q={q} h={h} max_error={max_error}",
                G::SIZE
            );
        }
        assert!(failures.is_empty(), "{}", failures.join("\n"));
    }
}
