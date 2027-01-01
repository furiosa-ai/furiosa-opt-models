//! Decode attention over work items: an item is one row's keys on an aligned group of slices.
//!
//! - A launch's decode rows split by history length into two domains, and every launch runs
//!   both, a domain without rows no wave: rows of short histories pack two to a group of four-slice
//!   columns ([`packed`]), longer ones take groups of 16-slice columns ([`wide`]).
//! - Each domain runs one body over its waves; its wave count, span and limits are launch values.
//!   A row longer than a wide item takes consecutive items, which a merge combines after the waves.
//! - The packed domain runs first, and the caller's boundary work runs once, behind the launch's
//!   last history: in the wide domain's last wave, or the packed one's when no row is wide.
//! - A column holds at most four query groups of a KV head: a row of more groups attends them a
//!   [`GroupTile`] at a time, each tile an item row of its own over the row's history.

// Public types are bounded by traits that only this crate implements.
#![allow(private_bounds, private_interfaces)]

use super::*;
use crate::functional::attention::{DECODES, ScaledDotProductAttention};
use crate::primitives::tag::Guard;
use crate::tensor::scalar::{F32, Index};
use crate::tensor::{hbm, view, view::Alias};
use core::marker::PhantomData;
pub use slots::Records;
pub use wide::{WideTime64, WideTime128};

mod attend;
pub mod packed;
pub mod slots;
pub mod wide;

/// The `N` waves a domain's items are compiled for.
#[derive(Clone, Debug)]
pub struct Waves<const N: usize>;

impl<const N: usize> AxisName for Waves<N> {
    const NAME: Ident = Ident::new("Waves");
    const SIZE: usize = N;
}

const CLEARED: Guard = Guard::clear(0);
const ADMITTED: Guard = Guard::set(0);
const SECOND_CLEARED: Guard = Guard::clear(1);
/// Rows past the attended rows' last ones take no writes: both domains' sinks lie in them.
pub const SINKS: usize = if packed::SINKS > wide::SINKS {
    packed::SINKS
} else {
    wide::SINKS
};

/// A launch's rows of every (KV head, group): its query rows, and the rows attention returns.
type HeadRows<R, KvHeads, G, Head, Chips = Chip> = HbmTensor<bf16, Chips, m![R, KvHeads, G, Head]>;

/// The query groups of one tile of `G`, at most four: an item attends a tile of each KV head.
#[derive(Clone, Debug)]
pub struct GroupTile<G>(PhantomData<G>);

impl<G: AxisName> GroupTile<G> {
    /// The tiles of `G`.
    pub const TILES: usize = G::SIZE.div_ceil(4);
}

impl<G: AxisName> AxisName for GroupTile<G> {
    const NAME: Ident = G::NAME;
    const SIZE: usize = G::SIZE / Self::TILES;
}

/// The rows of `R`, each as its tiles of `G`'s groups in turn: an item row a tile.
#[derive(Clone, Debug)]
pub struct Tiled<R, G>(PhantomData<(R, G)>);

impl<R: AxisName, G: AxisName> AxisName for Tiled<R, G> {
    const NAME: Ident = R::NAME;
    const SIZE: usize = R::SIZE * GroupTile::<G>::TILES;
}

/// A launch's decode rows as items of its domains: the rows, and each domain's launch counts and
/// tables, `Waves` wide waves.
#[derive(DeviceSend)]
pub struct Items<
    KvHeads: AxisName,
    G: AxisName,
    Head: AxisName,
    Waves: AxisName,
    Chips: M + 'static = Chip,
    Time: AxisName = WideTime64,
    D: Records = bf16,
> {
    pub rows: Index<Chips>,
    pub packed: packed::Packed<KvHeads, Head, Chips>,
    pub wide: wide::Wide<KvHeads, Head, Waves, Chips, Time>,
    pub slots: D::Slots<KvHeads, Head, Waves, Chips>,
    pub groups: PhantomData<G>,
}

/// The counts of an [`Items`], which a launch reads once, at its start.
#[derive(Clone, Copy)]
pub struct Shape<S = ()> {
    pub(crate) packed: packed::Shape,
    pub(crate) wide: wide::Shape,
    pub(crate) slots: S,
}

pub type ItemsShape<S = ()> = Shape<S>;

impl Shape {
    /// The most wide waves a launch of at most `rows` rows of `G` query groups a KV head uses when
    /// each row attends at most `keys` keys, whether its rows share the choice of their items or
    /// each has its own: the capacity that holds any such launch.
    pub const fn waves<G: AxisName>(rows: usize, keys: usize) -> usize {
        let rows = rows * GroupTile::<G>::TILES;
        let waves = wide::Shape::most(rows, keys);
        // A batch-invariant load serves every call its line admits.
        assert!(
            rows <= DECODES && packed::Shape::fixes(rows) && wide::Shape::fixes(rows, keys, waves),
            "a fixed tiling of every row over the whole context exceeds the compiled items"
        );
        waves
    }
}

impl<
    KvHeads: AxisName,
    G: AxisName,
    Head: AxisName,
    Waves: AxisName,
    Chips: M + 'static,
    Time: AxisName,
    D: Records,
> Items<KvHeads, G, Head, Waves, Chips, Time, D>
{
    /// Bytes of each HBM allocation a layer's items make: every wide item's f32 output, and its
    /// log-sum-exp.
    pub(crate) const SCRATCH: [usize; 2] =
        wide::Wide::<KvHeads, Head, Waves, Chips, Time>::scratch::<GroupTile<G>>();

    /// The rows the items attend, from row 0.
    pub fn rows(&self) -> &Index<Chips> {
        &self.rows
    }

    /// The launch's counts.
    pub fn shape(&self) -> Shape<D::Shape> {
        Shape {
            packed: self.packed.shape(),
            wide: self.wide.shape(),
            slots: D::shape(&self.slots),
        }
    }
}

/// The KV heads each of a chip's two clusters holds, at most four: half of a launch's heads, or its
/// one head on the first cluster.
#[derive(Clone, Debug)]
pub(crate) struct LocalHeads<KvHeads>(PhantomData<KvHeads>);

impl<KvHeads: AxisName> AxisName for LocalHeads<KvHeads> {
    const NAME: Ident = Ident::new("LocalHeads");
    const SIZE: usize = {
        let half = KvHeads::SIZE.div_ceil(2);
        if half < 4 { half } else { 4 }
    };
}

/// [`LocalHeads`] as a mapping a KV head's coordinates divide by.
type Local<KvHeads> = Symbol<LocalHeads<KvHeads>>;

#[allow(
    dead_code,
    reason = "the lint misses uses of inherent associated types"
)]
impl<KvHeads: AxisName, Groups: AxisName, Head: AxisName> Scoring<KvHeads, Groups, Head> {
    /// The cluster of each KV head, the first one only for a single head.
    type ItemCluster = m![KvHeads / ({ Local<KvHeads> }) # 2];

    /// Attends each decode row of `items` over its history in `pool` into `attended`, a group tile `Q`
    /// a query row; `boundary` runs once the last history is in flight.
    pub(crate) fn items<
        Waves: AxisName,
        QRows: AxisName,
        ORows: AxisName,
        Q: AxisName,
        Chips: M + 'static,
        Kv: Records,
        Time: AxisName,
        H,
    >(
        &self,
        context: &mut Device,
        (query, (items, shape, pool), attended, boundary): (
            &HeadRows<QRows, KvHeads, Q, Head, Chips>,
            (
                &Items<KvHeads, Groups, Head, Waves, Chips, Time, Kv>,
                Shape<Kv::Shape>,
                Layer<&Blocks<KvHeads, Head, Block, Kv, Chips>>,
            ),
            &mut HeadRows<ORows, KvHeads, Q, Head, Chips>,
            &mut H,
        ),
    ) where
        H: FnMut(&mut Device),
    {
        const {
            assert!(
                Groups::SIZE <= 4 || Groups::SIZE.is_multiple_of(4),
                "a row's query groups split into tiles of four"
            );
            assert!(
                Q::SIZE == GroupTile::<Groups>::SIZE,
                "an item row holds one group tile of every KV head"
            );
            assert!(
                KvHeads::SIZE >= 4 && KvHeads::SIZE <= 8,
                "a launch's KV heads fill the two clusters, two to four a cluster"
            );
        };
        let tile: Scoring<KvHeads, Q, Head> = Scoring {
            heads: PhantomData,
            scale: self.scale,
        };
        let [packed_guests, wide_guests] = Kv::last(shape.wide.waves, shape.slots);
        let packed = (&items.packed, shape.packed, pool);
        tile.packed(
            &mut *context,
            (
                (query, &mut *attended),
                packed,
                (&mut *boundary, packed_guests),
            ),
        );
        let wide = (&items.wide, shape.wide, pool);
        tile.wide(
            &mut *context,
            ((query, &mut *attended), wide, (&mut *boundary, wide_guests)),
        );
        Kv::attend(
            &tile,
            context,
            (
                (query, attended),
                (&items.slots, shape.slots, pool),
                (boundary, 1),
            ),
        );
    }
}

#[derive(Clone, Debug)]
pub struct ReachRows<Rows>(PhantomData<Rows>);

impl<Rows: AxisName> AxisName for ReachRows<Rows> {
    const NAME: Ident = Ident::new("ItemsReachRows");
    const SIZE: usize = Rows::SIZE + SINKS;
}

/// The live rows of `query` attended over their items, at the score multiplier of bits `SCALE`.
impl<
    KvHeads: AxisName,
    Groups: AxisName,
    Head: AxisName,
    Waves: AxisName,
    Rows: AxisName,
    Queries: Cells,
    Chips: M + 'static,
    Kv: Records,
    Time: AxisName,
    const SCALE: usize,
> ScaledDotProductAttention
    for (
        &HbmTensor<bf16, Chips, m![Rows, { Queries }]>,
        Layer<&Blocks<KvHeads, Head, Block, Kv, Chips>>,
        &Items<KvHeads, Groups, Head, Waves, Chips, Time, Kv>,
        Shape<Kv::Shape>,
        F32<SCALE>,
    )
{
    type Output = HbmTensor<bf16, Chips, m![Rows, { Queries }]>;

    #[inline(always)]
    fn execute(self, device: &mut Device) -> Self::Output {
        let (query, pool, items, shape, _) = self;
        const {
            assert!(Queries::SIZE == KvHeads::SIZE * Groups::SIZE * Head::SIZE);
            assert!(Groups::SIZE <= 4);
        }
        let q_heads = view::alias::<m![Rows, KvHeads, Groups, Head], _, _, _>(query);
        let mut out_reach: HeadRows<ReachRows<Rows>, KvHeads, Groups, Head, Chips> = hbm();
        let att: Scoring<KvHeads, Groups, Head> = Scoring {
            heads: PhantomData,
            scale: f32::from_bits(SCALE as u32),
        };
        att.items(
            device,
            (
                &q_heads,
                (items, shape, pool),
                &mut out_reach,
                &mut |_: &mut Device| {},
            ),
        );
        // The rows past `Rows` are the sinks.
        view::head::<m![Rows], m![{ Queries }], _, _, _>(out_reach)
    }
}

/// A table nothing writes once derived.
struct Table<'a, Index: AxisName, Cells: M, Chips: M>(
    &'a HbmTensor<i32, Chips, m![Index, { Cells }]>,
);

impl<'a, Index: AxisName, Cells: M + 'static, Chips: M> Table<'a, Index, Cells, Chips> {
    /// Row `at`.
    #[inline(always)]
    fn row(&self, at: usize) -> Alias<'a, HbmTensor<i32, Chips, Cells>> {
        view::alias_tile::<m![Index], 1, Cells, Cells, _, _, _>(self.0, at)
    }

    /// Rows `2 pair` and `2 pair + 1`.
    #[inline(always)]
    fn pair(&self, pair: usize) -> Alias<'a, HbmTensor<i32, Chips, m![Index % 2, { Cells }]>> {
        view::alias_tile::<
            m![Index / 2],
            1,
            m![Index % 2, { Cells }],
            m![Index % 2, { Cells }],
            _,
            _,
            _,
        >(self.0, pair)
    }
}
